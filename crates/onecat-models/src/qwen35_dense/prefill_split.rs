// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Qwen3.5 / Qwen3.8 Dense micro-batch prefill overlap (model side).
//
// Half B runs on a `Qwen35PrefillLaneRunner` with its own session, stream and scratch; the model-
// independent part (cutting the step, stream choreography, interleaved layer loop) lives in
// `crate::prefill_split`. Here: the per-half metadata of this model and the join of B's rows into
// the main scratch.

use std::sync::Arc;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_plan::ModelConfig;

use crate::blocks::LayerCancelPacer;
use crate::blocks::dense_ops::DENSE_LINEAR_EX_MAX_TOKENS;
use crate::prefill_split::{
    PrefillPartnerLease, SplitPlan, SplitSync, partner_capacity, plan_split, split_reserve_bytes,
    split_rows, with_main_copy_path,
};
use crate::{PrefillLaneRunner, StepInput};

use super::Qwen35DenseRank;
use super::layers::LayerFlow;
use super::ops_helpers::{PrefillNorm, fused_push_serves};
use super::prefill_lane::Qwen35PrefillLaneRunner;
use super::types::Qwen35Shared;

/// VRAM the split takes from the KV pool for chunks of up to `max_step_tokens` rows: the partner of
/// half B is a dense prefill lane runner for half the rows, and the all-reduces of both halves
/// stage on the copy path.
pub(super) fn split_reserve(
    tp_size: usize,
    model_cfg: &ModelConfig,
    max_step_tokens: usize,
) -> usize {
    let lane = onecat_plan::lane::estimate_dense_lane_reserve_bytes(
        tp_size,
        model_cfg,
        partner_capacity(max_step_tokens),
    );
    split_reserve_bytes(lane, tp_size, max_step_tokens, model_cfg.hidden_size)
}

/// Why the micro-batch split cannot run on a rank of this configuration (empty when it can); the
/// one place that decides, for the KV reserve and the split alike. The family itself needs GDN
/// layers (`uses_prefill_partner`). `min_tokens` is the switch, `prefill_chunk` the largest chunk.
pub(super) fn split_blockers(
    tp_size: usize,
    dflash2_active: bool,
    min_tokens: usize,
    prefill_chunk: usize,
) -> Vec<&'static str> {
    let mut blockers = Vec::new();
    if tp_size < 2 {
        blockers.push("tensor parallel size is 1");
    }
    if dflash2_active {
        blockers.push("DFlash2 speculation is active");
    }
    if !(min_tokens..=prefill_chunk).any(halves_keep_kernel_class) {
        blockers.push(
            "no chunk from the switch up to the prefill chunk splits into halves of the GEMM \
             kernel class of the whole chunk",
        );
    }
    blockers
}

/// The MTP speculative batch of a rank and what is sized with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SpecSizing {
    pub(super) mtp_max_batch: usize,
    pub(super) usable_gdn_slots: usize,
    pub(super) phys_gdn_slots: usize,
    pub(super) max_step_tokens: usize,
}

/// Steps the MTP batch down (16 -> 8 -> ... -> 1) while the KV pool holds fewer than
/// `min_kv_blocks` blocks, then takes the split's reserve for the final step size from the pool.
/// The reserve does not weigh into the step-down: it comes out of the KV pool only, so the switch
/// keeps the batch and the GDN slots of the switch off.
///
/// `sizing_for(batch)` sizes a smaller batch, `split_reserve(max_step_tokens)` is 0 with the switch
/// off, and `kv_budget(sizing, split_reserve, log)` returns the KV blocks and the prefix snapshot
/// bytes; this function returns the final sizing with both.
pub(super) fn fit_mtp_batch(
    mut sizing: SpecSizing,
    spec_enabled: bool,
    min_kv_blocks: usize,
    sizing_for: impl Fn(usize) -> SpecSizing,
    split_reserve: impl Fn(usize) -> usize,
    kv_budget: impl Fn(SpecSizing, usize, bool) -> (usize, usize),
) -> (SpecSizing, usize, usize) {
    while spec_enabled && sizing.mtp_max_batch > 1 && kv_budget(sizing, 0, false).0 < min_kv_blocks
    {
        sizing = sizing_for(sizing.mtp_max_batch / 2);
    }
    let (kv_blocks, prefix_budget_bytes) =
        kv_budget(sizing, split_reserve(sizing.max_step_tokens), true);
    (sizing, kv_blocks, prefix_budget_bytes)
}

/// Whether both halves of a chunk of `chunk_tokens` rows take the GEMM kernels of the whole chunk
/// (the dense linear EX kernel up to `DENSE_LINEAR_EX_MAX_TOKENS` rows, the tiled GEMMs above), so
/// that they take the kernels of that pass and round like one pass of their own size. Half B has at
/// least the rows of half A and at most those of the chunk, so half A decides. A chunk whose halves
/// would cross that line runs in one pass.
pub(super) fn halves_keep_kernel_class(chunk_tokens: usize) -> bool {
    let (tokens_a, _) = split_rows(chunk_tokens);
    let linear_ex = |rows: usize| rows <= DENSE_LINEAR_EX_MAX_TOKENS as usize;
    tokens_a > 0 && linear_ex(tokens_a) == linear_ex(chunk_tokens)
}

/// The split of `input` for this model: `plan_split`, for chunks whose halves keep the kernel class.
pub(super) fn plan_dense_split(
    input: &StepInput,
    min_tokens: usize,
    partner_max_tokens: usize,
) -> Option<SplitPlan> {
    if !halves_keep_kernel_class(input.num_tokens as usize) {
        return None;
    }
    plan_split(input, min_tokens, partner_max_tokens)
}

/// How both halves of a chunk of `chunk_tokens` rows reduce, so that they round like one pass of
/// their own size: where one pass over the chunk takes the fused PUSH RS+Norm+AG kernel (which two
/// concurrent streams must not use), on the copy path with its rounding per row.
pub(super) fn halves_norm(tp_size: usize, chunk_tokens: i32, hidden_size: i32) -> PrefillNorm {
    if fused_push_serves(tp_size, chunk_tokens, hidden_size) {
        PrefillNorm::CopyPathRows
    } else {
        PrefillNorm::AllReduce
    }
}

pub(super) struct PrefillSplit {
    partner: Qwen35PrefillLaneRunner,
    d_a_seq_lens: DeviceBuffer,
    d_a_q_start: DeviceBuffer,
    min_tokens: usize,
    pending: Option<SplitPlan>,
    // Declared after `partner`: it owns the session the partner was created from.
    sync: SplitSync,
}

impl PrefillSplit {
    /// The group half B reduces through.
    pub(super) fn partner_comm(&self) -> Option<&Comm> {
        self.sync.comm_b()
    }

    pub(super) fn new(
        sess: &Session,
        partner_ctx: PrefillPartnerLease,
        shared: Arc<Qwen35Shared>,
        max_step_tokens: usize,
        min_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let sync = SplitSync::new(partner_ctx, shared.layers.len())?;
        let partner = Qwen35PrefillLaneRunner::new(
            shared,
            sync.sess_b(),
            partner_capacity(max_step_tokens),
            true,
            sync.sess_b().compute_stream(),
        )?;
        Ok(Self {
            partner,
            d_a_seq_lens: sess.alloc_zeroed(16, stream)?,
            d_a_q_start: sess.alloc_zeroed(16, stream)?,
            min_tokens,
            pending: None,
            sync,
        })
    }
}

impl Qwen35DenseRank {
    /// Called at the end of `prepare_step`: arms the micro-batch split for this step or clears it.
    pub(super) fn prepare_prefill_split(&mut self, input: &StepInput) {
        if let Some(split) = self.split.as_mut() {
            split.pending =
                plan_dense_split(input, split.min_tokens, split.partner.max_chunk_tokens());
        }
    }

    /// True when `forward_prepared_cancelable` must run the armed split instead of one pass.
    #[inline]
    pub(super) fn split_armed(&self) -> bool {
        self.split.as_ref().is_some_and(|s| s.pending.is_some())
    }

    /// Runs the armed split on the main stream (half A) and the partner stream (half B).
    /// Returns `Ok(false)` when cooperatively aborted via `cancel`.
    pub(super) fn forward_split(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        cancel: Option<crate::StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Some(mut split) = self.split.take() else {
            anyhow::bail!("forward_split without prefill split state");
        };
        let result = with_main_copy_path(comm, || {
            self.forward_split_inner(&mut split, sess, comm, cancel, stream)
        });
        self.split = Some(split);
        result
    }

    fn forward_split_inner(
        &self,
        split: &mut PrefillSplit,
        sess: &Session,
        comm: Option<&Comm>,
        cancel: Option<crate::StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Some(pend) = split.pending.take() else {
            anyhow::bail!("forward_split without armed split");
        };
        tracing::debug!(
            tokens_a = pend.tokens_a,
            tokens_b = pend.tokens_b,
            "prefill micro-batch split"
        );
        let num_layers = self.shared.layers.len();
        let stream_b = split.sync.stream_b();

        // Half A: main scratch/step_io, per-half sequence metadata.
        let mut ptrs_a = self.target_forward_ptrs(DevicePtr::null());
        split
            .d_a_seq_lens
            .copy_from_host_slice(&[pend.seq_len_a], stream)?;
        split
            .d_a_q_start
            .copy_from_host_slice(&[0i32, pend.tokens_a as i32], stream)?;
        ptrs_a.seq_lens = DevicePtr::from_buf(&split.d_a_seq_lens);
        ptrs_a.query_start_loc = DevicePtr::from_buf(&split.d_a_q_start);

        // Half B: everything A's prepare queued on the main stream (slot zeroing, replays) first.
        split.sync.fork(stream)?;
        let view_a = self.exec_view();
        let prefill_norm = halves_norm(
            self.shared.tp_size,
            (pend.tokens_a + pend.tokens_b) as i32,
            self.shared.hidden_size,
        );
        // Everything that queues work of half B; the main stream joins it whatever the outcome.
        let completed = split.sync.issue_then_join(stream, || {
            let ptrs_b = split.partner.prepare_chunk_inputs(&pend.step_b, stream_b)?;
            let view_b = split.partner.exec_view();
            let ctx_a = view_a.begin_layer_pass(
                sess,
                comm,
                1,
                pend.tokens_a as i32,
                pend.tokens_a as i32,
                pend.seq_len_a,
                pend.max_blocks_per_seq,
                &ptrs_a,
                prefill_norm,
                stream,
            )?;
            let ctx_b = view_b.begin_layer_pass(
                split.sync.sess_b(),
                split.sync.comm_b(),
                1,
                pend.tokens_b as i32,
                pend.tokens_b as i32,
                pend.total_max_kv_len,
                pend.max_blocks_per_seq,
                &ptrs_b,
                prefill_norm,
                stream_b,
            )?;

            let mut pacer =
                LayerCancelPacer::new(cancel, pend.tokens_a as i32 + pend.tokens_b as i32);
            let mut flow_a = LayerFlow::default();
            let mut flow_b = LayerFlow::default();
            split.sync.run_layers(
                num_layers,
                &mut pacer,
                stream,
                |i, after_attention| view_a.run_layer(&ctx_a, &mut flow_a, i, after_attention),
                |i| view_b.run_layer(&ctx_b, &mut flow_b, i, &mut || Ok(())),
            )
        })?;

        // B's rows become part of the main scratch so LM head / MTP see the whole chunk exactly like
        // a single pass.
        if !completed {
            return Ok(false);
        }
        let row_bytes = (self.shared.hidden_size as usize) * 2;
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf_offset(&self.scratch.d_hidden, pend.tokens_a * row_bytes),
            DevicePtr::from_buf(&split.partner.scratch().d_hidden),
            pend.tokens_b * row_bytes,
            stream,
        )?;
        Ok(true)
    }
}

#[cfg(test)]
#[path = "prefill_split_tests.rs"]
mod tests;
