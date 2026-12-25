// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Qwen4-MoE micro-batch prefill overlap (model side).
//
// Half B runs on a `Qwen4PrefillLaneRunner` with its own session, stream and scratch; the model-
// independent part (cutting the step, stream choreography, interleaved layer loop) lives in
// `crate::prefill_split`. Here: Qwen4's per-half metadata and the join of B's rows into the main scratch.

use anyhow::{Context, Result};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_plan::{ModelConfig, SM70ExecutionPlan};

use crate::blocks::{LayerCancelPacer, SplitSave};
use crate::prefill_split::{
    PrefillPartnerLease, SplitPlan, SplitSync, partner_capacity, plan_split,
    resolve_split_min_tokens, save_rows, split_reserve_bytes, with_main_copy_path,
};
use crate::{GraphCaptureDims, PrefillLaneRunner, StepInput};

use super::Qwen4MoeRank;
use super::layer_pass::LayerFlow;
use super::prefill_lane::Qwen4PrefillLaneRunner;
use super::shared::{Qwen4ExecView, Qwen4Shared};
use std::sync::Arc;

pub(super) struct PrefillSplit {
    partner: Qwen4PrefillLaneRunner,
    d_a_seq_lens: DeviceBuffer,
    d_a_seq_lens_cb: DeviceBuffer,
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

    /// The split of one rank, `None` when the switch is off (`min_tokens == 0`).
    pub(super) fn for_rank(
        sess: &Session,
        partner: Option<PrefillPartnerLease>,
        shared: &Arc<Qwen4Shared>,
        max_step_tokens: usize,
        min_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        if min_tokens == 0 {
            return Ok(None);
        }
        let partner =
            partner.context("prefill overlap enabled but the engine passed no partner")?;
        let shared = Arc::clone(shared);
        Self::new(sess, partner, shared, max_step_tokens, min_tokens, stream).map(Some)
    }

    pub(super) fn new(
        sess: &Session,
        partner_ctx: PrefillPartnerLease,
        shared: Arc<Qwen4Shared>,
        max_step_tokens: usize,
        min_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let sync = SplitSync::new(partner_ctx, shared.layers.len())?;
        let partner = Qwen4PrefillLaneRunner::new(
            sync.sess_b(),
            shared,
            partner_capacity(max_step_tokens),
            true,
            sync.sess_b().compute_stream(),
        )?;
        Ok(Self {
            partner,
            d_a_seq_lens: sess.alloc_zeroed(16, stream)?,
            d_a_seq_lens_cb: sess.alloc_zeroed(16, stream)?,
            d_a_q_start: sess.alloc_zeroed(16, stream)?,
            min_tokens,
            pending: None,
            sync,
        })
    }
}

/// Why the micro-batch split cannot run on a rank of this configuration (empty when it can); the
/// one place that decides, for the KV reserve and the split alike.
pub(super) fn split_blockers(
    tp_size: usize,
    use_hc: bool,
    dflash2_active: bool,
    tiered_kv_active: bool,
    qsa_index_sharded: bool,
) -> Vec<&'static str> {
    let mut blockers = Vec::new();
    if tp_size < 2 {
        blockers.push("tensor parallel size is 1");
    }
    if !use_hc {
        blockers.push("the model has no hyper-connection layers");
    }
    if dflash2_active {
        blockers.push("DFlash2 speculation is active");
    }
    // Both halves would run at once on tier lane 0, which assumes one pass at a time.
    if tiered_kv_active {
        blockers.push("the active-sparse tiered host KV is on");
    }
    // The sharded selection runs collectives of its own, not verified on two streams.
    if qsa_index_sharded {
        blockers.push("the QSA index is sharded");
    }
    blockers
}

/// The chunk length from which a rank splits, `0` with the switch off; a switch that cannot take
/// effect on this configuration is an error (see [`split_blockers`]).
pub(super) fn split_min_tokens(
    plan: &SM70ExecutionPlan,
    use_hc: bool,
    dflash2_active: bool,
) -> Result<usize> {
    let tiered_kv_active = plan.host_kv.active_sparse_enabled();
    resolve_split_min_tokens(
        plan.prefill_overlap_min_tokens,
        "Qwen4-MoE",
        &split_blockers(
            plan.tp_size,
            use_hc,
            dflash2_active,
            tiered_kv_active,
            plan.scheduler.qsa_index.is_sharded(),
        ),
    )
}

/// VRAM the split takes from the KV pool for chunks of up to `max_step_tokens` rows (`0` with the
/// switch off): the partner of half B is a layers-only prefill lane runner for half the rows, and
/// the all-reduces of both halves stage on the copy path.
pub(super) fn split_reserve(
    min_tokens: usize,
    tp_size: usize,
    model_cfg: &ModelConfig,
    max_step_tokens: usize,
) -> usize {
    if min_tokens == 0 {
        return 0;
    }
    let lane = onecat_plan::lane::estimate_qwen4_lane_reserve_bytes(
        tp_size,
        model_cfg,
        partner_capacity(max_step_tokens),
        true,
    );
    split_reserve_bytes(lane, tp_size, max_step_tokens, model_cfg.hidden_size)
}

impl Qwen4MoeRank {
    /// Called at the end of `prepare_step`: arms the micro-batch split for this step or clears it.
    pub(super) fn prepare_prefill_split(&mut self, input: &StepInput) {
        if let Some(split) = self.overlap.as_mut() {
            split.pending = plan_split(input, split.min_tokens, split.partner.max_chunk_tokens());
        }
    }

    /// True when `forward_prepared_cancelable` must run the armed split instead of one pass.
    #[inline]
    pub(super) fn split_armed(&self) -> bool {
        self.overlap.as_ref().is_some_and(|s| s.pending.is_some())
    }

    /// `(rows, tokens)` of the pass that saves the state a step is to save after `rows` of its
    /// `num_tokens` rows: half B with the split armed, which carries on from half A. A save inside
    /// half A runs the step as one pass.
    pub(super) fn split_save_rows(&mut self, rows: i32, num_tokens: i32) -> (i32, i32) {
        match self.overlap.as_mut() {
            Some(split) => save_rows(&mut split.pending, rows, num_tokens),
            None => (rows, num_tokens),
        }
    }

    /// The pass of a step over all layers: the armed split, or one pass on `stream`.
    /// Returns `Ok(false)` when cooperatively aborted via `cancel`.
    pub(super) fn forward_prompt_pass(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        cancel: Option<crate::StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let GraphCaptureDims {
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
        } = dims;
        let save = self.split.take();
        if self.split_armed() {
            let _ = self.lm_head.ensure_p2p_ll_ready(comm, true)?;
            self.forward_split(sess, comm, save, cancel, stream)
        } else {
            let ptrs = self.resolve_target_step_ptrs(false, DevicePtr::null())?;
            let p2p_ll = self.lm_head.ensure_p2p_ll_ready(comm, true)?;
            let sp_hc_graph_safe = self.dflash2.is_some() || self.mtp.is_some();
            let mut view = self.exec_view(sp_hc_graph_safe);
            view.split = save;
            view.forward_target_layers_range_with_ptrs(
                sess,
                comm,
                p2p_ll,
                &ptrs,
                0,
                self.shared.layers.len(),
                true,
                true,
                num_seqs,
                num_tokens,
                max_q_len,
                max_kv_len,
                max_blocks_per_seq,
                cancel,
                stream,
            )
        }
    }

    /// Runs the armed split on the main stream (half A) and the partner stream (half B); `save` is
    /// the state half B saves on its way, in its own rows.
    /// Returns `Ok(false)` when cooperatively aborted via `cancel`.
    pub(super) fn forward_split(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        save: Option<SplitSave>,
        cancel: Option<crate::StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Some(mut split) = self.overlap.take() else {
            anyhow::bail!("forward_split without prefill split state");
        };
        let result = with_main_copy_path(comm, || {
            self.forward_split_inner(&mut split, sess, comm, save, cancel, stream)
        });
        self.overlap = Some(split);
        result
    }

    fn forward_split_inner(
        &self,
        split: &mut PrefillSplit,
        sess: &Session,
        comm: Option<&Comm>,
        save: Option<SplitSave>,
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
        let sh = &self.shared;
        let num_layers = sh.layers.len();
        let stream_b = split.sync.stream_b();

        // Half A: main scratch/step_io, per-half sequence metadata.
        let mut ptrs_a = self.resolve_target_step_ptrs(false, DevicePtr::null())?;
        split
            .d_a_seq_lens
            .copy_from_host_slice(&[pend.seq_len_a], stream)?;
        split
            .d_a_seq_lens_cb
            .copy_from_host_slice(&[pend.seq_len_a / 4], stream)?;
        split
            .d_a_q_start
            .copy_from_host_slice(&[0i32, pend.tokens_a as i32], stream)?;
        ptrs_a.seq_lens = DevicePtr::from_buf(&split.d_a_seq_lens);
        ptrs_a.seq_lens_cb = DevicePtr::from_buf(&split.d_a_seq_lens_cb);
        ptrs_a.q_start = DevicePtr::from_buf(&split.d_a_q_start);

        // Half B: everything A's prepare queued on the main stream (slot zeroing, replays) first.
        split.sync.fork(stream)?;
        let view_a = self.exec_view(self.dflash2.is_some() || self.mtp.is_some());
        // Everything that queues work of half B; the main stream joins it whatever the outcome.
        let completed = split.sync.issue_then_join(stream, || {
            let ptrs_b =
                split
                    .partner
                    .prepare_chunk_inputs(split.sync.sess_b(), &pend.step_b, stream_b)?;
            // `prepare_step` looked up the PLE rows of the whole chunk in one pass (n-gram context
            // included); half B reads them from row a instead of looking its rows up again.
            let view_b = Qwen4ExecView {
                ple_scratch: self.ple_scratch.as_ref(),
                ple_first_row: pend.tokens_a,
                // Half A has written its rows when B's layer starts, so B's state after `k` of its
                // rows is the chunk's state after `tokens_a + k`.
                split: save,
                ..split.partner.exec_view()
            };
            let ple_copy_async = self
                .ple_scratch
                .as_ref()
                .is_some_and(|p| p.pending_async_wait.get());
            let ctx_a = view_a.begin_layer_pass(
                sess,
                comm,
                None,
                &ptrs_a,
                0,
                num_layers,
                true,
                true,
                1,
                pend.tokens_a as i32,
                pend.tokens_a as i32,
                pend.seq_len_a,
                pend.max_blocks_per_seq,
                stream,
            )?;
            let ctx_b = view_b.begin_layer_pass(
                split.sync.sess_b(),
                split.sync.comm_b(),
                None,
                &ptrs_b,
                0,
                num_layers,
                true,
                true,
                1,
                pend.tokens_b as i32,
                pend.tokens_b as i32,
                pend.total_max_kv_len,
                pend.max_blocks_per_seq,
                stream_b,
            )?;

            let mut pacer =
                LayerCancelPacer::new(cancel, pend.tokens_a as i32 + pend.tokens_b as i32);
            let mut flow_a = LayerFlow::default();
            let mut flow_b = LayerFlow::default();
            let completed = split.sync.run_layers(
                num_layers,
                &mut pacer,
                stream,
                |i, after_attention| view_a.run_layer(&ctx_a, &mut flow_a, i, after_attention),
                |i| {
                    // B reads the chunk's PLE rows after A (it waits for A's attention of the
                    // layer): the next chunk's copy may overwrite them only once B is done too.
                    view_b.run_layer(&ctx_b, &mut flow_b, i, &mut || Ok(()))?;
                    if let (Some(ple), Some(rows)) = (sh.ple.as_deref(), view_b.ple_scratch)
                        && ple_copy_async
                        && i == ple.layer_idx
                    {
                        rows.d_emb_safe.record(stream_b)?;
                    }
                    Ok(())
                },
            )?;
            if completed {
                view_a.finish_layer_pass(&ctx_a, &flow_a)?;
                view_b.finish_layer_pass(&ctx_b, &flow_b)?;
            }
            Ok(completed)
        })?;

        // B's rows become part of the main scratch so LM head / MTP sync see the whole chunk exactly
        // like a single pass. An abort can leave the chunk's PLE copy unconsumed (layer 1 waits for
        // it): the main stream settles it after the join.
        if !completed {
            view_a.settle_pending_ple_wait(stream)?;
            return Ok(false);
        }
        let hidden_row_bytes = (sh.hidden_size as usize) * 2;
        let partner_scratch = split.partner.scratch();
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf_offset(&self.scratch.d_hidden, pend.tokens_a * hidden_row_bytes),
            DevicePtr::from_buf(&partner_scratch.d_hidden),
            pend.tokens_b * hidden_row_bytes,
            stream,
        )?;
        if self.mtp.as_ref().is_some_and(|m| m.shared.use_hc) {
            let hyper_row_bytes = (sh.hyper_dim as usize) * 2;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(
                    &self.scratch.d_hyper,
                    pend.tokens_a * hyper_row_bytes,
                ),
                DevicePtr::from_buf(&partner_scratch.d_hyper),
                pend.tokens_b * hyper_row_bytes,
                stream,
            )?;
        }
        Ok(true)
    }
}

#[cfg(test)]
#[path = "prefill_split_tests.rs"]
mod tests;
