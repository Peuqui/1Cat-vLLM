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
use onecat_ops::mem as ops_mem;
use onecat_ops::ssm::{self as ops_ssm, KdaChunkCount};
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, DeviceView, OnecatDtype, OnecatStream, Session,
};
use onecat_plan::{
    GlmScratchBytes, GlmScratchDims, GlmStageLayers, GlmStageScratchBytes, GlmStageScratchSlots,
    GlmTpDims, INDEXER_SCORES_BUDGET_BYTES, IndexerOwned, LayerKind, ModelConfig, glm_split_rows,
    glm_stage_scratch_bytes,
};
use onecat_weights::WeightArena;

use super::feed_forward::Glm5FeedForward;
use super::overlap::{Glm5Overlap, MAX_ATTENTION_CHUNKS, row_ranges};
use super::reduce_overlap::{self, Glm5ReduceHandoff};
use super::spec_state::KdaReplayRows;
use super::{
    Glm5Exec, Glm5HcScratch, Glm5HcSpec, Glm5HyperConn, Glm5KdaBatch, Glm5KdaLayer, Glm5KdaScratch,
    Glm5KdaSpec, Glm5KdaState, Glm5MlaBatch, Glm5MlaCache, Glm5MlaLayer, Glm5MlaScratch,
    Glm5MlaSpec, Glm5MlpScratch, Glm5MoeScratch, Glm5MoeSpec, Glm5Workspace,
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
/// `kda_chunks` is what the KDA chunk kernel takes of the step, counted from the host copy of
/// `query_start_loc` (`ops_ssm::kda_chunk_count`); the default leaves every token to the recurrent
/// kernel. `kda_replay` makes the step a speculative verify for the KDA layers (`spec_state.rs`).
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
    pub kda_chunks: KdaChunkCount,
    pub kda_replay: Option<KdaReplayRows>,
}

impl Glm5Batch {
    pub(super) fn kda(&self) -> Glm5KdaBatch {
        Glm5KdaBatch {
            state_slots: self.state_slots,
            query_start_loc: self.query_start_loc,
            num_seqs: self.num_seqs,
            num_tokens: self.num_tokens,
            chunks: self.kda_chunks,
            replay: self.kda_replay,
        }
    }

    /// Whether the attention may be cut into row chunks: one sequence, no KDA replay, so the rows
    /// of the step are one run of that sequence and a chunk is a shorter run of it.
    pub(super) fn is_one_plain_sequence(&self) -> bool {
        self.num_seqs == 1 && self.kda_replay.is_none()
    }

    /// The rows `first..first + rows` of a batch of one sequence as a batch of their own: the
    /// sequence goes on where the rows before them left it (the KDA state, the KV cache and the
    /// positions carry it), as in a prefill split into engine chunks. `query_start_loc` is the
    /// `[0, rows]` of that chunk. A step whose KDA chunk kernel has chunks to compute counts them
    /// again for the rows of the chunk; a step without keeps every token on the recurrent kernel.
    pub(super) fn rows(&self, first: i32, rows: i32, query_start_loc: DevicePtr) -> Result<Self> {
        let offset = first as usize * std::mem::size_of::<i32>();
        let kda_chunks = if self.kda_chunks.chunks > 0 {
            ops_ssm::kda_chunk_count(&[0, rows], 1)?
        } else {
            KdaChunkCount::default()
        };
        Ok(Self {
            query_start_loc,
            token_to_seq: self.token_to_seq.byte_add(offset),
            positions: self.positions.byte_add(offset),
            num_tokens: rows,
            kda_chunks,
            ..*self
        })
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

/// Sums the partial output `buf` of a block (`[num_tokens, hidden]` FP16) over the cards of the
/// stage: every rank computed its slice of the heads or of the intermediate width.
pub(super) fn sum_over_stage(
    spec: &Glm5LayerSpec,
    comm: Option<&Comm>,
    what: &str,
    buf: DeviceMutPtr,
    num_tokens: i32,
    stream: OnecatStream,
) -> Result<()> {
    let Some(comm) = collective_comm(spec.tp.width, comm, what)? else {
        return Ok(());
    };
    ops_comm::all_reduce(
        comm,
        buf.as_const(),
        buf,
        num_tokens as usize * spec.hc.hidden_size as usize,
        OnecatDtype::ONECAT_DTYPE_FP16,
        stream,
    )
}

enum Glm5Attention {
    Kda(Glm5KdaLayer),
    Mla(Glm5MlaLayer),
}

/// Activations of the layers of a stage, reused by every layer one after another. The buffers are
/// views into the stage's one scratch allocation (`GlmStageScratchLayout`): those of different
/// phases (KDA, MLA, dense MLP, MoE) share memory, which is sound because the layers run
/// strictly one after another on ONE stream. Giving a block its own stream or an event, or
/// capturing a prefill graph that overlaps two layers, breaks that and needs the buffers of the
/// overlapping phases to be persistent (`onecat-plan/src/scratch_layout.rs`). The halves of a split
/// step run on two streams, in a partition of their own (`prefill_split.rs`).
pub struct Glm5LayerScratch {
    hc: Glm5HcScratch,
    /// The GEMM / expert workspace of each block kind, in the memory of its phase: the blocks of a
    /// layer run one after another, and the memory between a block's launches belongs to its
    /// other buffers (`onecat-plan/src/glm_scratch_steps.rs`).
    kda_workspace: Glm5Workspace,
    mla_workspace: Glm5Workspace,
    pub(super) dense_workspace: Glm5Workspace,
    pub(super) moe_workspace: Glm5Workspace,
    pub(super) block_in: DeviceView,
    pub(super) block_out: DeviceView,
    kda: Glm5KdaScratch,
    mla: Glm5MlaScratch,
    pub(super) dense: Glm5MlpScratch,
    pub(super) moe: Glm5MoeScratch,
    /// How the MoE block is cut: decided once from the architecture of the stage's cards.
    pub(super) overlap: Glm5Overlap,
    /// Hand-over between the compute stream and the comm stream while the all-reduce of one row
    /// chunk of the MoE output runs under the experts of the next (`reduce_overlap.rs`).
    pub(super) handoff: Glm5ReduceHandoff,
    /// `[0, rows]` of every row chunk of the attention, `MAX_ATTENTION_CHUNKS` pairs: the
    /// `query_start_loc` of the one sequence a chunk holds (`Glm5Layer::forward_attention_in_chunks`).
    /// Written on the compute stream before the chunks, so the layers share it in stream order.
    row_bounds: DeviceBuffer,
}

impl Glm5LayerScratch {
    pub(super) fn hc(&self) -> &Glm5HcScratch {
        &self.hc
    }

    /// The MLA block's scratch, for the tests that look inside a step of an MLA layer.
    #[cfg(test)]
    pub(super) fn mla(&self) -> &Glm5MlaScratch {
        &self.mla
    }

    /// Cuts the buffers at `slots`; a layer kind the stage does not hold gets none.
    pub fn from_slots(
        sess: &Session,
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
            overlap: Glm5Overlap::for_device(sess.device_id())?,
            handoff: Glm5ReduceHandoff::new(sess)?,
            row_bounds: sess.alloc_buffer(MAX_ATTENTION_CHUNKS * 2 * std::mem::size_of::<i32>())?,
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
    /// The plan of one half of a split step (`with_halves`); `None` on a stage that never splits.
    pub(super) half: Option<Box<Glm5ScratchPlan>>,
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
            half: None,
        }
    }

    /// Adds the halves of split steps, on a stage that splits its prefill (`glm_split_rows`, the
    /// planner's rule): each half holds its rows of a step, without embedding, tower and head.
    pub(super) fn with_halves(
        mut self,
        spec: &Glm5LayerSpec,
        layers: &GlmStageLayers,
        prefill_overlap: bool,
        max_context: i32,
    ) -> Self {
        self.half =
            glm_split_rows(prefill_overlap, spec.tp.width, self.max_tokens as usize).map(|rows| {
                let layers = layers.of_half();
                let rows = rows as i32;
                Box::new(Self::new(spec, &layers, rows, max_context, self.owned))
            });
        self
    }

    /// The bytes of the two partitions of the stage's scratch, as the planner sums them.
    pub(super) fn partitions(&self) -> GlmScratchBytes {
        GlmScratchBytes {
            one_pass: self.bytes,
            half: self.half.as_ref().map(|half| half.bytes),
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
    hc_attn: Glm5HyperConn,
    attention: Glm5Attention,
    feed_forward: Glm5FeedForward,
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
        let input_norm = super::hc::bind_tensor(
            arena,
            &format!("{prefix}.input_layernorm.weight"),
            super::hc::FP16,
            &[i64::from(spec.hc.hidden_size)],
        )?;
        Ok(Self {
            spec: *spec,
            input_norm,
            hc_attn: Glm5HyperConn::resolve(arena, &spec.hc, &format!("{prefix}.hc_attn"))?,
            feed_forward: Glm5FeedForward::resolve(arena, cfg, spec, layer, prepack, stream)?,
            attention: match cfg.layer_types[layer] {
                LayerKind::KdaAttention => {
                    Glm5Attention::Kda(Glm5KdaLayer::resolve(arena, &spec.kda, layer)?)
                }
                LayerKind::MlaAttention => {
                    Glm5Attention::Mla(Glm5MlaLayer::resolve(arena, &spec.mla, layer)?)
                }
                kind => bail!("layer {layer} has attention {kind:?}, GLM has KDA and MLA"),
            },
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
        self.feed_forward.is_dense()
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
        self.feed_forward
            .forward(sess, scratch, batch.num_tokens, hidden, comm, stream)
    }

    /// First half: collapse, attention, sum over the stage's cards, expand. The attention of a KDA
    /// layer is cut into row chunks where the stage's rule says so
    /// (`Glm5Overlap::kda_attention_chunks`); an MLA layer is not cut (`overlap.rs`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_attention(
        &self,
        sess: &Session,
        scratch: &Glm5LayerScratch,
        state: &Glm5LayerState,
        batch: &Glm5Batch,
        hidden: DeviceMutPtr,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        let chunks = match self.attention {
            Glm5Attention::Kda(_) => scratch.overlap.kda_attention_chunks(
                batch.num_tokens,
                batch.is_one_plain_sequence(),
                comm.is_some_and(Comm::has_copy_path),
            ),
            Glm5Attention::Mla(_) => 1,
        };
        self.forward_attention_in_chunks(sess, scratch, state, batch, hidden, comm, stream, chunks)
    }

    /// `forward_attention` with the attention cut into `chunks` row chunks (1 = one block, one
    /// all-reduce): the all-reduce of a chunk runs on the comm stream under the attention of the
    /// next (`reduce_overlap.rs`). More than one chunk needs a KDA layer and
    /// `Glm5Batch::is_one_plain_sequence`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_attention_in_chunks(
        &self,
        sess: &Session,
        scratch: &Glm5LayerScratch,
        state: &Glm5LayerState,
        batch: &Glm5Batch,
        hidden: DeviceMutPtr,
        comm: Option<&Comm>,
        stream: OnecatStream,
        chunks: i32,
    ) -> Result<()> {
        if chunks <= 1 {
            let computed = &mut || Ok(());
            return self.forward_attention_in_one(
                sess, scratch, state, batch, hidden, comm, stream, computed,
            );
        }
        if !(matches!(self.attention, Glm5Attention::Kda(_)) && batch.is_one_plain_sequence()) {
            bail!("only the attention of a KDA layer over one plain sequence is cut into chunks");
        }
        let num_tokens = batch.num_tokens;
        let exec = self.attention_exec(sess, scratch, stream);
        self.collapse_attention(scratch, hidden, num_tokens, stream)?;
        let ranges = row_ranges(num_tokens, chunks);
        let mut bounds = [0i32; MAX_ATTENTION_CHUNKS * 2];
        for (index, &(_, rows)) in ranges.iter().enumerate() {
            bounds[index * 2 + 1] = rows;
        }
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&scratch.row_bounds),
            &bounds,
            stream,
        )?;
        let row_bytes = self.spec.hc.hidden_size as usize * 2;
        for (index, &(first, rows)) in ranges.iter().enumerate() {
            let offset = first as usize * row_bytes;
            let chunk_out = scratch.block_out.mut_ptr().byte_add(offset);
            let bounds = DevicePtr::from_buf(&scratch.row_bounds)
                .byte_add(index * 2 * std::mem::size_of::<i32>());
            self.attend(
                &exec,
                scratch,
                state,
                &batch.rows(first, rows, bounds)?,
                scratch.block_in.ptr().byte_add(offset),
                chunk_out,
                comm,
            )?;
            reduce_overlap::start_reduce(
                &self.spec,
                sess,
                &scratch.handoff,
                comm,
                self.attention_sum_name(),
                chunk_out,
                rows,
                stream,
            )?;
        }
        reduce_overlap::finish_reduce(sess, &scratch.handoff, stream)?;
        self.expand_attention(scratch, hidden, num_tokens, stream)
    }

    /// The attention half as one block with one all-reduce. `computed` is called once, when the
    /// block's compute is issued and before its all-reduce: the seam at which the halves of a split
    /// step hand the compute to each other (`prefill_split.rs`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_attention_in_one(
        &self,
        sess: &Session,
        scratch: &Glm5LayerScratch,
        state: &Glm5LayerState,
        batch: &Glm5Batch,
        hidden: DeviceMutPtr,
        comm: Option<&Comm>,
        stream: OnecatStream,
        computed: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        let num_tokens = batch.num_tokens;
        let block_out = scratch.block_out.mut_ptr();
        self.collapse_attention(scratch, hidden, num_tokens, stream)?;
        self.attend(
            &self.attention_exec(sess, scratch, stream),
            scratch,
            state,
            batch,
            scratch.block_in.ptr(),
            block_out,
            comm,
        )?;
        computed()?;
        sum_over_stage(
            &self.spec,
            comm,
            self.attention_sum_name(),
            block_out,
            num_tokens,
            stream,
        )?;
        self.expand_attention(scratch, hidden, num_tokens, stream)
    }

    /// The feed-forward half as one block with one all-reduce, with the seam of
    /// `forward_attention_in_one`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_feed_forward_in_one(
        &self,
        sess: &Session,
        scratch: &Glm5LayerScratch,
        num_tokens: i32,
        hidden: DeviceMutPtr,
        comm: Option<&Comm>,
        stream: OnecatStream,
        computed: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        self.feed_forward
            .forward_in_one(sess, scratch, num_tokens, hidden, comm, stream, computed)
    }

    fn attention_exec<'a>(
        &self,
        sess: &'a Session,
        scratch: &'a Glm5LayerScratch,
        stream: OnecatStream,
    ) -> Glm5Exec<'a> {
        Glm5Exec {
            sess,
            workspace: match self.attention {
                Glm5Attention::Kda(_) => &scratch.kda_workspace,
                Glm5Attention::Mla(_) => &scratch.mla_workspace,
            },
            stream,
        }
    }

    fn attention_sum_name(&self) -> &'static str {
        match self.attention {
            Glm5Attention::Kda(_) => "GLM KDA output all_reduce",
            Glm5Attention::Mla(_) => "GLM MLA output all_reduce",
        }
    }

    fn collapse_attention(
        &self,
        scratch: &Glm5LayerScratch,
        hidden: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.hc_attn.collapse(
            &scratch.hc,
            hidden.as_const(),
            self.input_norm,
            scratch.block_in.mut_ptr(),
            num_tokens,
            stream,
        )
    }

    fn expand_attention(
        &self,
        scratch: &Glm5LayerScratch,
        hidden: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        scratch.hc.expand(
            &self.spec.hc,
            scratch.block_out.ptr(),
            hidden,
            num_tokens,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        exec: &Glm5Exec,
        scratch: &Glm5LayerScratch,
        state: &Glm5LayerState,
        batch: &Glm5Batch,
        input: DevicePtr,
        output: DeviceMutPtr,
        comm: Option<&Comm>,
    ) -> Result<()> {
        match (&self.attention, state) {
            (Glm5Attention::Kda(layer), Glm5LayerState::Kda(state)) => {
                layer.forward(exec, &scratch.kda, state, &batch.kda(), input, output)
            }
            (Glm5Attention::Mla(layer), Glm5LayerState::Mla(cache)) => {
                let comm = collective_comm(self.spec.tp.width, comm, "GLM indexer all_gather")?;
                layer.forward(exec, &scratch.mla, cache, &batch.mla(), input, output, comm)
            }
            _ => bail!("the layer's state does not belong to its attention"),
        }
    }
}
