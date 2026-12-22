// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — one GLM-5.3-Flash decoder layer on the four mHC residual streams:
//
//   collapse(hc_attn, input_layernorm) → attention → expand
//   collapse(hc_ffn, post_attention_layernorm) → dense MLP or MoE → expand
//
// The attention is KDA (recurrent state) or sparse MLA (paged latent cache and indexer), as
// `layer_types` says.

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, DeviceView, OnecatDtype, OnecatStream, Session};
use onecat_plan::{
    GlmScratchDims, GlmStageLayers, GlmStageScratchBytes, GlmStageScratchSlots, GlmTpDims,
    INDEXER_SCORES_BUDGET_BYTES, IndexerOwned, LayerKind, ModelConfig, glm_stage_scratch_bytes,
};
use onecat_weights::WeightArena;

use super::spec_state::KdaReplayRows;
use super::{
    Glm5Exec, Glm5GatedMlp, Glm5HcScratch, Glm5HcSpec, Glm5HyperConn, Glm5KdaBatch, Glm5KdaLayer,
    Glm5KdaScratch, Glm5KdaSpec, Glm5KdaState, Glm5MlaBatch, Glm5MlaCache, Glm5MlaLayer,
    Glm5MlaScratch, Glm5MlaSpec, Glm5MlpScratch, Glm5MoeLayer, Glm5MoeScratch, Glm5MoeSpec,
    Glm5Workspace,
};
use crate::blocks::scratch_arena::ScratchArena;
use crate::blocks::{Nvfp4ExpertsPrepack, require_comm};

/// Model-level numbers of a decoder layer of one rank, taken from `config.json` and divided by the
/// stage's width (`GlmTpDims`, the one place that says what a rank holds).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Glm5LayerSpec {
    pub hc: Glm5HcSpec,
    pub kda: Glm5KdaSpec,
    pub mla: Glm5MlaSpec,
    pub moe: Glm5MoeSpec,
    /// Intermediate size of the dense MLP of the first layers, the rank's share.
    pub dense_inter: i32,
    pub swiglu_limit: f32,
    /// What a rank of the stage holds; its `width` is the number of cards that sum the blocks'
    /// partial outputs.
    pub tp: GlmTpDims,
    scratch: GlmScratchDims,
}

impl Glm5LayerSpec {
    pub fn from_model_config(cfg: &ModelConfig, tp: &GlmTpDims) -> Self {
        Self {
            hc: Glm5HcSpec::from_model_config(cfg),
            kda: Glm5KdaSpec::from_model_config(cfg, tp),
            mla: Glm5MlaSpec::from_model_config(cfg, tp),
            moe: Glm5MoeSpec::from_model_config(cfg, tp),
            dense_inter: tp.dense_inter as i32,
            swiglu_limit: cfg.swiglu_limit,
            tp: *tp,
            scratch: GlmScratchDims::from_model_config(cfg, tp),
        }
    }

    /// The numbers the planner sizes the scratch with: the planner's own construction from the
    /// same `GlmTpDims`.
    pub fn scratch_dims(&self) -> GlmScratchDims {
        self.scratch
    }
}

/// The tokens of one step, for either attention. All pointers are `i32` on the device:
/// `block_table` `[num_seqs, max_blocks_per_seq]`, `state_slots` `[num_seqs]` (the slot of each
/// sequence in the KDA state and in the indexer rings), `query_start_loc` `[num_seqs + 1]`
/// (offsets of the sequences in the token list), `token_to_seq` and `positions` `[num_tokens]`.
/// `kda_replay` makes the step a speculative verify for the KDA layers (`spec_state.rs`).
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
    pub kda_replay: Option<KdaReplayRows>,
}

impl Glm5Batch {
    fn kda(&self) -> Glm5KdaBatch {
        Glm5KdaBatch {
            state_slots: self.state_slots,
            query_start_loc: self.query_start_loc,
            num_seqs: self.num_seqs,
            num_tokens: self.num_tokens,
            replay: self.kda_replay,
        }
    }

    fn mla(&self) -> Glm5MlaBatch {
        Glm5MlaBatch {
            block_table: self.block_table,
            state_slots: self.state_slots,
            token_to_seq: self.token_to_seq,
            positions: self.positions,
            num_seqs: self.num_seqs,
            num_tokens: self.num_tokens,
            max_blocks_per_seq: self.max_blocks_per_seq,
        }
    }
}

/// The communicator a block that sums its output over a stage of `width` cards launches on:
/// `None` for one card (no collective starts), an error naming `what` when a wider stage has
/// none.
pub(super) fn collective_comm<'a>(
    width: usize,
    comm: Option<&'a Comm>,
    what: &str,
) -> Result<Option<&'a Comm>> {
    if width == 1 {
        return Ok(None);
    }
    require_comm(comm, what).map(Some)
}

enum Glm5Attention {
    Kda(Glm5KdaLayer),
    Mla(Glm5MlaLayer),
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
    mla_workspace: Glm5Workspace,
    dense_workspace: Glm5Workspace,
    moe_workspace: Glm5Workspace,
    pub(super) block_in: DeviceView,
    block_out: DeviceView,
    kda: Glm5KdaScratch,
    mla: Glm5MlaScratch,
    dense: Glm5MlpScratch,
    pub(super) moe: Glm5MoeScratch,
}

impl Glm5LayerScratch {
    pub(super) fn hc(&self) -> &Glm5HcScratch {
        &self.hc
    }

    /// Cuts the buffers at `slots`; a layer kind the stage does not hold gets none.
    pub fn from_slots(
        arena: &ScratchArena,
        plan: &Glm5ScratchPlan,
        slots: &GlmStageScratchSlots,
    ) -> Result<Self> {
        let max_tokens = plan.max_tokens;
        Ok(Self {
            hc: Glm5HcScratch::from_slots(arena, max_tokens, &slots.hc)?,
            kda_workspace: Glm5Workspace::from_view(arena.view(slots.kda.workspace)?),
            mla_workspace: Glm5Workspace::from_view(arena.view(slots.mla.workspace)?),
            dense_workspace: Glm5Workspace::from_view(arena.view(slots.dense_workspace)?),
            moe_workspace: Glm5Workspace::from_view(arena.view(slots.moe.workspace)?),
            block_in: arena.view(slots.block_in)?,
            block_out: arena.view(slots.block_out)?,
            kda: Glm5KdaScratch::from_slots(arena, max_tokens, &slots.kda)?,
            mla: Glm5MlaScratch::from_slots(
                arena,
                max_tokens,
                plan.max_pools,
                plan.score_rows,
                plan.owned,
                &slots.mla,
            )?,
            dense: Glm5MlpScratch::from_slots(arena, &slots.dense)?,
            moe: Glm5MoeScratch::from_slots(arena, max_tokens, &slots.moe)?,
        })
    }
}

/// The sizes of a stage's scratch (`glm_stage_scratch_bytes`, the planner's formula) with the
/// indexer's score geometry for the longest context: what `Glm5StageScratch` and its layers
/// allocate, and where (`layout`).
pub struct Glm5ScratchPlan {
    pub bytes: GlmStageScratchBytes,
    max_tokens: i32,
    max_pools: i32,
    score_rows: i32,
    owned: IndexerOwned,
}

impl Glm5ScratchPlan {
    pub fn new(
        spec: &Glm5LayerSpec,
        layers: &GlmStageLayers,
        max_tokens: i32,
        max_context: i32,
        owned: IndexerOwned,
    ) -> Self {
        let (max_pools, score_rows, scores_bytes) = if layers.has_mla {
            let (pools, rows, indexer) = spec.mla.indexer.scratch_bytes(
                max_tokens,
                max_context,
                INDEXER_SCORES_BUDGET_BYTES,
                owned,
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
                owned,
            ),
            max_tokens,
            max_pools,
            score_rows,
            owned,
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

    /// Applies the tokens the last verify accepted to a KDA layer's state (nothing for MLA, whose
    /// caches are addressed by position); `batch` carries the replay rows and no tokens.
    pub(super) fn flush_kda_replay(
        &self,
        sess: &Session,
        scratch: &Glm5LayerScratch,
        state: &Glm5LayerState,
        batch: &Glm5KdaBatch,
        stream: OnecatStream,
    ) -> Result<()> {
        match (&self.attention, state) {
            (Glm5Attention::Kda(layer), Glm5LayerState::Kda(state)) => {
                layer.flush_replay(sess, &scratch.kda, state, batch, stream)
            }
            (Glm5Attention::Mla(_), Glm5LayerState::Mla(_)) => Ok(()),
            _ => bail!("the layer's state does not belong to its attention"),
        }
    }

    /// Whether the feed-forward block is the dense MLP (a MoE otherwise).
    pub(super) fn has_dense_mlp(&self) -> bool {
        matches!(self.mlp, Glm5Mlp::Dense(_))
    }

    /// Advances the streams `hidden` (`[T, 4, hidden]` FP32, in place) by this layer. `comm` joins
    /// the cards of the stage; a stage of one card needs none.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        sess: &Session,
        scratch: &Glm5LayerScratch,
        state: &Glm5LayerState,
        batch: &Glm5Batch,
        hidden: DeviceMutPtr,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_attention(sess, scratch, state, batch, hidden, comm, stream)?;
        self.forward_mlp(sess, scratch, batch.num_tokens, hidden, comm, stream)
    }

    /// Sums the partial output `buf` of a block (`[num_tokens, hidden]` FP16) over the cards of
    /// the stage: every rank computed its slice of the heads or of the intermediate width.
    fn sum_block_output(
        &self,
        comm: Option<&Comm>,
        what: &str,
        buf: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(comm) = collective_comm(self.spec.tp.width, comm, what)? else {
            return Ok(());
        };
        ops_comm::all_reduce(
            comm,
            buf.as_const(),
            buf,
            num_tokens as usize * self.spec.hc.hidden_size as usize,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )
    }

    /// First half: collapse, attention, sum over the stage's cards, expand.
    #[allow(clippy::too_many_arguments)]
    fn forward_attention(
        &self,
        sess: &Session,
        scratch: &Glm5LayerScratch,
        state: &Glm5LayerState,
        batch: &Glm5Batch,
        hidden: DeviceMutPtr,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        let num_tokens = batch.num_tokens;
        let exec = Glm5Exec {
            sess,
            workspace: match self.attention {
                Glm5Attention::Kda(_) => &scratch.kda_workspace,
                Glm5Attention::Mla(_) => &scratch.mla_workspace,
            },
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
        self.sum_block_output(
            comm,
            match self.attention {
                Glm5Attention::Kda(_) => "GLM KDA output all_reduce",
                Glm5Attention::Mla(_) => "GLM MLA output all_reduce",
            },
            block_out,
            num_tokens,
            stream,
        )?;
        scratch.hc.expand(
            &self.spec.hc,
            scratch.block_out.ptr(),
            hidden,
            num_tokens,
            stream,
        )
    }

    /// Second half: collapse, dense MLP or MoE, sum over the stage's cards, expand.
    fn forward_mlp(
        &self,
        sess: &Session,
        scratch: &Glm5LayerScratch,
        num_tokens: i32,
        hidden: DeviceMutPtr,
        comm: Option<&Comm>,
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
                self.sum_block_output(
                    comm,
                    "GLM dense MLP output all_reduce",
                    scratch.dense.out.mut_ptr(),
                    num_tokens,
                    stream,
                )?;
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
                // The shared expert and the routed experts are summed into `block_out` before
                // the one collective: both are partial sums of the rank's slice.
                self.sum_block_output(
                    comm,
                    "GLM MoE output all_reduce",
                    block_out,
                    num_tokens,
                    stream,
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
