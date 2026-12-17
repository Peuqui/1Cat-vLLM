// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — one GLM-5.3-Flash decoder layer on the four mHC residual streams:
//
//   collapse(hc_attn, input_layernorm) → attention → expand
//   collapse(hc_ffn, post_attention_layernorm) → dense MLP or MoE → expand
//
// The attention is KDA (recurrent state) or sparse MLA (paged latent cache and indexer), as
// `layer_types` says.

use anyhow::{Result, bail};
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_plan::{
    GlmScratchDims, GlmStageLayers, GlmStageScratchBytes, INDEXER_SCORES_BUDGET_BYTES, LayerKind,
    ModelConfig, glm_stage_scratch_bytes,
};
use onecat_weights::WeightArena;

use super::{
    Glm5Exec, Glm5GatedMlp, Glm5HcScratch, Glm5HcSpec, Glm5HyperConn, Glm5IndexerScratch,
    Glm5KdaBatch, Glm5KdaLayer, Glm5KdaScratch, Glm5KdaSpec, Glm5KdaState, Glm5MlaBatch,
    Glm5MlaCache, Glm5MlaLayer, Glm5MlaScratch, Glm5MlaSpec, Glm5MlpScratch, Glm5MoeLayer,
    Glm5MoeScratch, Glm5MoeSpec, Glm5Workspace,
};
use crate::blocks::Nvfp4ExpertsPrepack;

/// Model-level numbers of a decoder layer, taken from `config.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Glm5LayerSpec {
    pub hc: Glm5HcSpec,
    pub kda: Glm5KdaSpec,
    pub mla: Glm5MlaSpec,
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
            mla: Glm5MlaSpec::from_model_config(cfg),
            moe: Glm5MoeSpec::from_model_config(cfg),
            dense_inter: cfg.intermediate_size as i32,
            swiglu_limit: cfg.swiglu_limit,
        }
    }

    /// The model numbers the planner sizes the scratch with.
    pub fn scratch_dims(&self) -> GlmScratchDims {
        GlmScratchDims {
            hidden: self.hc.hidden_size as usize,
            kda_heads: self.kda.num_heads as usize,
            kda_head_dim: self.kda.head_dim as usize,
            mla: self.mla.dims(),
            indexer: self.mla.indexer.dims(),
            num_experts: self.moe.num_experts as usize,
            top_k: self.moe.top_k as usize,
            shared_inter: self.moe.shared_inter as usize,
            dense_inter: self.dense_inter as usize,
        }
    }
}

/// The tokens of one step, for either attention. All pointers are `i32` on the device:
/// `block_table` `[num_seqs, max_blocks_per_seq]`, `state_slots` `[num_seqs]` (the slot of each
/// sequence in the KDA state and in the indexer rings), `query_start_loc` `[num_seqs + 1]`
/// (offsets of the sequences in the token list), `token_to_seq` and `positions` `[num_tokens]`.
#[derive(Debug, Clone, Copy)]
pub struct Glm5Batch {
    pub block_table: DevicePtr,
    pub state_slots: DevicePtr,
    pub query_start_loc: DevicePtr,
    pub token_to_seq: DevicePtr,
    pub positions: DevicePtr,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub max_blocks_per_seq: i32,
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

    fn mla(&self) -> Glm5MlaBatch {
        Glm5MlaBatch {
            block_table: self.block_table,
            state_slots: self.state_slots,
            token_to_seq: self.token_to_seq,
            positions: self.positions,
            num_tokens: self.num_tokens,
            max_blocks_per_seq: self.max_blocks_per_seq,
        }
    }
}

enum Glm5Attention {
    Kda(Glm5KdaLayer),
    Mla(Glm5MlaLayer),
}

enum Glm5Mlp {
    Dense(Glm5GatedMlp),
    Moe(Glm5MoeLayer),
}

/// Activations of the layers of a stage, reused by every layer one after another.
pub struct Glm5LayerScratch {
    hc: Glm5HcScratch,
    workspace: Glm5Workspace,
    pub(super) block_in: DeviceBuffer,
    block_out: DeviceBuffer,
    kda: Glm5KdaScratch,
    mla: Glm5MlaScratch,
    dense: Glm5MlpScratch,
    pub(super) moe: Glm5MoeScratch,
}

impl Glm5LayerScratch {
    pub(super) fn hc(&self) -> &Glm5HcScratch {
        &self.hc
    }

    pub(super) fn workspace(&self) -> &Glm5Workspace {
        &self.workspace
    }

    /// `max_context` bounds the positions the indexer of the MLA layers scores.
    pub fn new(
        sess: &Session,
        spec: &Glm5LayerSpec,
        max_tokens: i32,
        max_context: i32,
        layers: &GlmStageLayers,
    ) -> Result<Self> {
        Self::from_plan(
            sess,
            &Glm5ScratchPlan::new(spec, layers, max_tokens, max_context),
        )
    }

    /// Allocates the buffers of `plan`; a layer kind the stage does not hold gets none.
    pub(super) fn from_plan(sess: &Session, plan: &Glm5ScratchPlan) -> Result<Self> {
        let (bytes, max_tokens) = (&plan.bytes, plan.max_tokens);
        Ok(Self {
            hc: Glm5HcScratch::new(sess, max_tokens)?,
            workspace: Glm5Workspace::new(sess)?,
            block_in: sess.alloc_buffer(bytes.block_row)?,
            block_out: sess.alloc_buffer(bytes.block_row)?,
            kda: Glm5KdaScratch::from_bytes(sess, max_tokens, &bytes.kda)?,
            mla: Glm5MlaScratch::from_bytes(
                sess,
                max_tokens,
                &bytes.mla,
                Glm5IndexerScratch::from_bytes(
                    sess,
                    max_tokens,
                    plan.max_pools,
                    plan.score_rows,
                    &bytes.mla.indexer,
                )?,
            )?,
            dense: Glm5MlpScratch::from_bytes(sess, &bytes.dense)?,
            moe: Glm5MoeScratch::from_bytes(sess, max_tokens, &bytes.moe)?,
        })
    }

    /// Bytes allocated, for the comparison with the planner's formula.
    #[cfg(test)]
    pub(super) fn allocated_bytes(&self) -> usize {
        self.hc.allocated_bytes()
            + self.workspace.allocated_bytes()
            + self.block_in.len()
            + self.block_out.len()
            + self.kda.allocated_bytes()
            + self.mla.allocated_bytes()
            + self.dense.allocated_bytes()
            + self.moe.allocated_bytes()
    }
}

/// The sizes of a stage's scratch (`glm_stage_scratch_bytes`, the planner's formula) with the
/// indexer's score geometry for the longest context: what `Glm5StageScratch` and its layers
/// allocate.
pub(super) struct Glm5ScratchPlan {
    pub(super) bytes: GlmStageScratchBytes,
    max_tokens: i32,
    max_pools: i32,
    score_rows: i32,
}

impl Glm5ScratchPlan {
    pub(super) fn new(
        spec: &Glm5LayerSpec,
        layers: &GlmStageLayers,
        max_tokens: i32,
        max_context: i32,
    ) -> Self {
        let (max_pools, score_rows, scores_bytes) = if layers.has_mla {
            let (pools, rows, indexer) = spec.mla.indexer.scratch_bytes(
                max_tokens,
                max_context,
                INDEXER_SCORES_BUDGET_BYTES,
            );
            (pools, rows, indexer.scores)
        } else {
            (0, 0, 0)
        };
        Self {
            bytes: glm_stage_scratch_bytes(
                &spec.scratch_dims(),
                layers,
                max_tokens as usize,
                scores_bytes,
            ),
            max_tokens,
            max_pools,
            score_rows,
        }
    }
}

/// Recurrent or cached state of one layer's attention.
pub enum Glm5LayerState {
    Kda(Glm5KdaState),
    Mla(Glm5MlaCache),
}

/// Weights of `layers.{l}` bound into the arena.
pub struct Glm5Layer {
    spec: Glm5LayerSpec,
    input_norm: DevicePtr,
    post_attention_norm: DevicePtr,
    hc_attn: Glm5HyperConn,
    hc_ffn: Glm5HyperConn,
    attention: Glm5Attention,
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
                LayerKind::KdaAttention => {
                    Glm5Attention::Kda(Glm5KdaLayer::resolve(arena, &spec.kda, layer)?)
                }
                LayerKind::MlaAttention => {
                    Glm5Attention::Mla(Glm5MlaLayer::resolve(arena, &spec.mla, layer)?)
                }
                kind => bail!("layer {layer} has attention {kind:?}, GLM has KDA and MLA"),
            },
            mlp,
        })
    }

    /// Whether the feed-forward block is the dense MLP (a MoE otherwise).
    pub(super) fn has_dense_mlp(&self) -> bool {
        matches!(self.mlp, Glm5Mlp::Dense(_))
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
            workspace: &scratch.workspace,
            stream,
        };
        let block_out = DeviceMutPtr::from_buf(&scratch.block_out);
        self.hc_attn.collapse(
            &scratch.hc,
            hidden.as_const(),
            self.input_norm,
            DeviceMutPtr::from_buf(&scratch.block_in),
            num_tokens,
            stream,
        )?;
        self.attend(
            &exec,
            scratch,
            state,
            batch,
            DevicePtr::from_buf(&scratch.block_in),
            block_out,
        )?;
        scratch.hc.expand(
            &self.spec.hc,
            DevicePtr::from_buf(&scratch.block_out),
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
            workspace: &scratch.workspace,
            stream,
        };
        let block_out = DeviceMutPtr::from_buf(&scratch.block_out);
        self.hc_ffn.collapse(
            &scratch.hc,
            hidden.as_const(),
            self.post_attention_norm,
            DeviceMutPtr::from_buf(&scratch.block_in),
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
        match (&self.attention, state) {
            (Glm5Attention::Kda(layer), Glm5LayerState::Kda(state)) => {
                layer.forward(exec, &scratch.kda, state, &batch.kda(), input, output)
            }
            (Glm5Attention::Mla(layer), Glm5LayerState::Mla(cache)) => {
                layer.forward(exec, &scratch.mla, cache, &batch.mla(), input, output)
            }
            _ => bail!("the layer's state does not belong to its attention"),
        }
    }
}
