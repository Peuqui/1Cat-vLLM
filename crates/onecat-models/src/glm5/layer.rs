// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — one GLM-5.3-Flash decoder layer on the four mHC residual streams:
//
//   collapse(hc_attn, input_layernorm) → attention → expand
//   collapse(hc_ffn, post_attention_layernorm) → dense MLP or MoE → expand
//
// The attention is KDA (recurrent state) here; the sparse-MLA layers join with their own PR.

use anyhow::{Result, bail};
use onecat_ops::{DeviceMutPtr, DevicePtr, DeviceView, OnecatStream, Session};
use onecat_plan::{GlmScratchDims, GlmStageScratchSlots, LayerKind, ModelConfig};
use onecat_weights::WeightArena;

use super::{
    Glm5Exec, Glm5GatedMlp, Glm5HcScratch, Glm5HcSpec, Glm5HyperConn, Glm5KdaBatch, Glm5KdaLayer,
    Glm5KdaScratch, Glm5KdaSpec, Glm5KdaState, Glm5MlpScratch, Glm5MoeLayer, Glm5MoeScratch,
    Glm5MoeSpec, Glm5Workspace,
};
use crate::blocks::Nvfp4ExpertsPrepack;
use crate::blocks::scratch_arena::ScratchArena;

/// Model-level numbers of a decoder layer, taken from `config.json`.
#[derive(Debug, Clone, Copy)]
pub struct Glm5LayerSpec {
    pub hc: Glm5HcSpec,
    pub kda: Glm5KdaSpec,
    pub moe: Glm5MoeSpec,
    /// Intermediate size of the dense MLP of the first layers.
    pub dense_inter: i32,
    pub swiglu_limit: f32,
    scratch_dims: GlmScratchDims,
}

impl Glm5LayerSpec {
    pub fn from_model_config(cfg: &ModelConfig) -> Self {
        Self {
            hc: Glm5HcSpec::from_model_config(cfg),
            kda: Glm5KdaSpec::from_model_config(cfg),
            moe: Glm5MoeSpec::from_model_config(cfg),
            dense_inter: cfg.intermediate_size as i32,
            swiglu_limit: cfg.swiglu_limit,
            scratch_dims: GlmScratchDims::from_model_config(cfg),
        }
    }

    /// The model numbers the planner sizes the scratch with.
    pub fn scratch_dims(&self) -> GlmScratchDims {
        self.scratch_dims
    }
}

/// The tokens of one step. All pointers are `i32` on the device: `state_slots` `[num_seqs]` (the
/// slot of each sequence in the KDA state), `query_start_loc` `[num_seqs + 1]` (offsets of the
/// sequences in the token list).
#[derive(Debug, Clone, Copy)]
pub struct Glm5Batch {
    pub state_slots: DevicePtr,
    pub query_start_loc: DevicePtr,
    pub num_seqs: i32,
    pub num_tokens: i32,
}

impl Glm5Batch {
    fn kda(&self) -> Glm5KdaBatch {
        Glm5KdaBatch {
            state_slots: self.state_slots,
            query_start_loc: self.query_start_loc,
            num_seqs: self.num_seqs,
            num_tokens: self.num_tokens,
        }
    }
}

enum Glm5Mlp {
    Dense(Glm5GatedMlp),
    Moe(Glm5MoeLayer),
}

/// Activations of the layers of a stage, reused by every layer one after another. The buffers are
/// views into the stage's one scratch allocation (`GlmStageScratchLayout`): those of different
/// phases (KDA, MLA, dense MLP, MoE) share memory, which is sound because the layers run
/// strictly one after another on ONE stream. Giving a block its own stream or an event, or
/// capturing a prefill graph that overlaps two layers, breaks that and needs the buffers of the
/// overlapping phases to be persistent (`onecat-plan/src/scratch_layout.rs`).
pub struct Glm5LayerScratch {
    hc: Glm5HcScratch,
    /// The GEMM / expert workspace of each block kind, in the memory of its phase: the blocks of a
    /// layer run one after another, and the memory between a block's launches belongs to its
    /// other buffers (`onecat-plan/src/glm_scratch_steps.rs`).
    kda_workspace: Glm5Workspace,
    dense_workspace: Glm5Workspace,
    moe_workspace: Glm5Workspace,
    pub(super) block_in: DeviceView,
    block_out: DeviceView,
    kda: Glm5KdaScratch,
    dense: Glm5MlpScratch,
    pub(super) moe: Glm5MoeScratch,
}

impl Glm5LayerScratch {
    /// Cuts the buffers at `slots`; a layer kind the stage does not hold gets none.
    pub fn from_slots(
        arena: &ScratchArena,
        max_tokens: i32,
        slots: &GlmStageScratchSlots,
    ) -> Result<Self> {
        Ok(Self {
            hc: Glm5HcScratch::from_slots(arena, max_tokens, &slots.hc)?,
            kda_workspace: Glm5Workspace::from_view(arena.view(slots.kda.workspace)?),
            dense_workspace: Glm5Workspace::from_view(arena.view(slots.dense_workspace)?),
            moe_workspace: Glm5Workspace::from_view(arena.view(slots.moe.workspace)?),
            block_in: arena.view(slots.block_in)?,
            block_out: arena.view(slots.block_out)?,
            kda: Glm5KdaScratch::from_slots(arena, max_tokens, &slots.kda)?,
            dense: Glm5MlpScratch::from_slots(arena, &slots.dense)?,
            moe: Glm5MoeScratch::from_slots(arena, max_tokens, &slots.moe)?,
        })
    }
}

/// Recurrent state of one layer's attention.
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
        prepack: &mut Nvfp4ExpertsPrepack,
        stream: OnecatStream,
    ) -> Result<Self> {
        let prefix = format!("layers.{layer}");
        let norm = |name: &str| -> Result<DevicePtr> {
            super::hc::bind_tensor(
                arena,
                &format!("{prefix}.{name}.weight"),
                super::hc::FP16,
                &[i64::from(spec.hc.hidden_size)],
            )
        };
        // The config says which MLP a layer has, as for the planner; a pack that holds the other
        // kind fails when its tensors are bound.
        let dense = cfg.glm_dense_mlp(layer)?;
        let mlp = if dense {
            Glm5Mlp::Dense(Glm5GatedMlp::resolve(
                arena,
                &format!("{prefix}.mlp"),
                spec.hc.hidden_size,
                spec.dense_inter,
                spec.swiglu_limit,
            )?)
        } else {
            Glm5Mlp::Moe(Glm5MoeLayer::resolve(
                arena, &spec.moe, layer, prepack, stream,
            )?)
        };
        Ok(Self {
            spec: *spec,
            input_norm: norm("input_layernorm")?,
            post_attention_norm: norm("post_attention_layernorm")?,
            hc_attn: Glm5HyperConn::resolve(arena, &spec.hc, &format!("{prefix}.hc_attn"))?,
            hc_ffn: Glm5HyperConn::resolve(arena, &spec.hc, &format!("{prefix}.hc_ffn"))?,
            attention: match cfg.layer_types[layer] {
                LayerKind::KdaAttention => Glm5KdaLayer::resolve(arena, &spec.kda, layer)?,
                kind => bail!("layer {layer} has attention {kind:?}, only KDA layers are bound"),
            },
            mlp,
        })
    }

    /// Advances the streams `hidden` (`[T, 4, hidden]` FP32, in place) by this layer.
    pub fn forward(
        &self,
        sess: &Session,
        scratch: &Glm5LayerScratch,
        state: &Glm5LayerState,
        batch: &Glm5Batch,
        hidden: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_attention(sess, scratch, state, batch, hidden, stream)?;
        self.forward_mlp(sess, scratch, batch.num_tokens, hidden, stream)
    }

    /// First half: collapse, attention, expand.
    fn forward_attention(
        &self,
        sess: &Session,
        scratch: &Glm5LayerScratch,
        state: &Glm5LayerState,
        batch: &Glm5Batch,
        hidden: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let num_tokens = batch.num_tokens;
        let exec = Glm5Exec {
            sess,
            workspace: &scratch.kda_workspace,
            stream,
        };
        let block_out = scratch.block_out.mut_ptr();
        self.hc_attn.collapse(
            &scratch.hc,
            hidden.as_const(),
            self.input_norm,
            scratch.block_in.mut_ptr(),
            num_tokens,
            stream,
        )?;
        self.attend(
            &exec,
            scratch,
            state,
            batch,
            scratch.block_in.ptr(),
            block_out,
        )?;
        scratch.hc.expand(
            &self.spec.hc,
            scratch.block_out.ptr(),
            hidden,
            num_tokens,
            stream,
        )
    }

    /// Second half: collapse, dense MLP or MoE, expand.
    fn forward_mlp(
        &self,
        sess: &Session,
        scratch: &Glm5LayerScratch,
        num_tokens: i32,
        hidden: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let exec = Glm5Exec {
            sess,
            workspace: match self.mlp {
                Glm5Mlp::Dense(_) => &scratch.dense_workspace,
                Glm5Mlp::Moe(_) => &scratch.moe_workspace,
            },
            stream,
        };
        let block_out = scratch.block_out.mut_ptr();
        self.hc_ffn.collapse(
            &scratch.hc,
            hidden.as_const(),
            self.post_attention_norm,
            scratch.block_in.mut_ptr(),
            num_tokens,
            stream,
        )?;
        let mlp_out = match &self.mlp {
            Glm5Mlp::Dense(mlp) => {
                mlp.forward(&exec, &scratch.dense, scratch.block_in.ptr(), num_tokens)?;
                scratch.dense.out.ptr()
            }
            Glm5Mlp::Moe(moe) => {
                moe.forward(
                    &exec,
                    &scratch.moe,
                    scratch.block_in.ptr(),
                    block_out,
                    num_tokens,
                )?;
                scratch.block_out.ptr()
            }
        };
        scratch
            .hc
            .expand(&self.spec.hc, mlp_out, hidden, num_tokens, stream)
    }

    fn attend(
        &self,
        exec: &Glm5Exec,
        scratch: &Glm5LayerScratch,
        state: &Glm5LayerState,
        batch: &Glm5Batch,
        input: DevicePtr,
        output: DeviceMutPtr,
    ) -> Result<()> {
        let Glm5LayerState::Kda(state) = state;
        self.attention
            .forward(exec, &scratch.kda, state, &batch.kda(), input, output)
    }
}
