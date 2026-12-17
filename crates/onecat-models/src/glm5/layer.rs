// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — one GLM-5.3-Flash decoder layer on the four mHC residual streams:
//
//   collapse(hc_attn, input_layernorm) → attention → expand
//   collapse(hc_ffn, post_attention_layernorm) → dense MLP or MoE → expand
//
// The attention is KDA (the sparse-MLA variant joins with its own state and kernels).

use anyhow::{Result, bail};
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_plan::{LayerKind, ModelConfig};
use onecat_weights::WeightArena;

use super::{
    Glm5Exec, Glm5GatedMlp, Glm5HcScratch, Glm5HcSpec, Glm5HyperConn, Glm5KdaBatch, Glm5KdaLayer,
    Glm5KdaScratch, Glm5KdaSpec, Glm5KdaState, Glm5MlpScratch, Glm5MoeLayer, Glm5MoeScratch,
    Glm5MoeSpec, Glm5Workspace,
};

/// Model-level numbers of a decoder layer, taken from `config.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Glm5LayerSpec {
    pub hc: Glm5HcSpec,
    pub kda: Glm5KdaSpec,
    pub moe: Glm5MoeSpec,
    /// Intermediate size of the dense MLP of the first layers.
    pub dense_inter: i32,
    pub swiglu_limit: f32,
}

impl Glm5LayerSpec {
    pub fn from_model_config(cfg: &ModelConfig) -> Self {
        Self {
            hc: Glm5HcSpec::from_model_config(cfg),
            kda: Glm5KdaSpec::from_model_config(cfg),
            moe: Glm5MoeSpec::from_model_config(cfg),
            dense_inter: cfg.intermediate_size as i32,
            swiglu_limit: cfg.swiglu_limit,
        }
    }
}

enum Glm5Mlp {
    Dense(Glm5GatedMlp),
    Moe(Glm5MoeLayer),
}

/// Activations of the layers of a stage, reused by every layer one after another.
pub struct Glm5LayerScratch {
    hc: Glm5HcScratch,
    workspace: Glm5Workspace,
    block_in: DeviceBuffer,
    block_out: DeviceBuffer,
    kda: Glm5KdaScratch,
    dense: Glm5MlpScratch,
    moe: Glm5MoeScratch,
}

impl Glm5LayerScratch {
    pub fn new(sess: &Session, spec: &Glm5LayerSpec, max_tokens: i32) -> Result<Self> {
        let row_bytes = max_tokens as usize * spec.hc.hidden_size as usize * 2;
        Ok(Self {
            hc: Glm5HcScratch::new(sess, max_tokens)?,
            workspace: Glm5Workspace::new(sess)?,
            block_in: sess.alloc_buffer(row_bytes)?,
            block_out: sess.alloc_buffer(row_bytes)?,
            kda: Glm5KdaScratch::new(sess, &spec.kda, max_tokens)?,
            dense: Glm5MlpScratch::new(sess, spec.hc.hidden_size, spec.dense_inter, max_tokens)?,
            moe: Glm5MoeScratch::new(sess, &spec.moe, max_tokens)?,
        })
    }
}

/// Recurrent or cached state of one layer's attention.
pub enum Glm5LayerState {
    Kda(Glm5KdaState),
}

/// Weights of `layers.{l}` bound into the arena.
pub struct Glm5Layer {
    spec: Glm5LayerSpec,
    input_norm: DevicePtr,
    post_attention_norm: DevicePtr,
    hc_attn: Glm5HyperConn,
    hc_ffn: Glm5HyperConn,
    attention: Glm5KdaLayer,
    mlp: Glm5Mlp,
}

impl Glm5Layer {
    /// Binds layer `layer` from `arena`; `cfg` says which attention it has.
    pub fn resolve(
        arena: &WeightArena,
        cfg: &ModelConfig,
        spec: &Glm5LayerSpec,
        layer: usize,
    ) -> Result<Self> {
        if cfg.layer_types[layer] != LayerKind::KdaAttention {
            bail!("layer {layer} is not a KDA layer");
        }
        let prefix = format!("layers.{layer}");
        let norm = |name: &str| -> Result<DevicePtr> {
            let (meta, ptr) = arena.get(&format!("{prefix}.{name}.weight"))?;
            if meta.shape != [i64::from(spec.hc.hidden_size)] {
                bail!("'{prefix}.{name}.weight' has shape {:?}", meta.shape);
            }
            Ok(DevicePtr::from_raw(ptr))
        };
        let mlp = if arena.has(&format!("{prefix}.mlp.gate_up_proj.weight")) {
            Glm5Mlp::Dense(Glm5GatedMlp::resolve(
                arena,
                &format!("{prefix}.mlp"),
                spec.hc.hidden_size,
                spec.dense_inter,
                spec.swiglu_limit,
            )?)
        } else {
            Glm5Mlp::Moe(Glm5MoeLayer::resolve(arena, &spec.moe, layer)?)
        };
        Ok(Self {
            spec: *spec,
            input_norm: norm("input_layernorm")?,
            post_attention_norm: norm("post_attention_layernorm")?,
            hc_attn: Glm5HyperConn::resolve(arena, &spec.hc, &format!("{prefix}.hc_attn"))?,
            hc_ffn: Glm5HyperConn::resolve(arena, &spec.hc, &format!("{prefix}.hc_ffn"))?,
            attention: Glm5KdaLayer::resolve(arena, &spec.kda, layer)?,
            mlp,
        })
    }

    /// Advances the streams `hidden` (`[T, 4, hidden]` FP32, in place) by this layer.
    pub fn forward(
        &self,
        sess: &Session,
        scratch: &Glm5LayerScratch,
        state: &Glm5LayerState,
        batch: &Glm5KdaBatch,
        hidden: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let num_tokens = batch.num_tokens;
        let exec = Glm5Exec {
            sess,
            workspace: &scratch.workspace,
            stream,
        };
        let hc = &self.spec.hc;
        let block_in = DeviceMutPtr::from_buf(&scratch.block_in);
        let block_out = DeviceMutPtr::from_buf(&scratch.block_out);
        let streams = hidden.as_const();

        self.hc_attn.collapse(
            &scratch.hc,
            streams,
            self.input_norm,
            block_in,
            num_tokens,
            stream,
        )?;
        let Glm5LayerState::Kda(kda_state) = state;
        self.attention.forward(
            &exec,
            &scratch.kda,
            kda_state,
            batch,
            DevicePtr::from_buf(&scratch.block_in),
            block_out,
        )?;
        scratch.hc.expand(
            hc,
            DevicePtr::from_buf(&scratch.block_out),
            hidden,
            num_tokens,
            stream,
        )?;

        self.hc_ffn.collapse(
            &scratch.hc,
            streams,
            self.post_attention_norm,
            block_in,
            num_tokens,
            stream,
        )?;
        let mlp_out = match &self.mlp {
            Glm5Mlp::Dense(mlp) => {
                mlp.forward(
                    &exec,
                    &scratch.dense,
                    DevicePtr::from_buf(&scratch.block_in),
                    num_tokens,
                )?;
                DevicePtr::from_buf(&scratch.dense.out)
            }
            Glm5Mlp::Moe(moe) => {
                moe.forward(
                    &exec,
                    &scratch.moe,
                    DevicePtr::from_buf(&scratch.block_in),
                    block_out,
                    num_tokens,
                )?;
                DevicePtr::from_buf(&scratch.block_out)
            }
        };
        scratch.hc.expand(hc, mlp_out, hidden, num_tokens, stream)
    }
}
