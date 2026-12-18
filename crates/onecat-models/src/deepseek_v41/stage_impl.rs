// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 implementation of the model-neutral PP stage and speculation traits.

use std::ffi::c_void;
use std::ops::Range;
use std::path::Path;
use std::sync::Barrier;

use anyhow::Result;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatStream, Session};

use crate::{
    DraftTicket, GraphCaptureDims, PipelineStage, SpecProfile, StageSpeculator, StepInput,
    VerifyWidths,
};

use super::types::{DSPARK_MAX_PP_CONCURRENCY, DSPARK_VERIFY_K};
use super::{DeepseekV41Rank, PdStageKvView};

/// Verify graph batch sizes of the DSpark verify rounds, including the exact non-power-of-two
/// micro-batch sizes of `C=5..6, 9..12`.
const DSPARK_VERIFY_BATCH_BUCKETS: [usize; 8] = [1, 2, 3, 4, 5, 6, 8, 16];

/// End-of-sequence tokens: no round is verified ahead of a sequence that accepted one.
const DSV41_STOP_TOKEN_IDS: [i32; 2] = [1, 128805];

/// `#1690` batch-adaptive draft widths `(min_total_batch, draft_width)`:
/// `B=1: 5, B=2: 5, B=4: 4, B=8: 3, B=16: 2, B=32: 2, B=64: 1` (verify length = 1 + width).
const DSPARK_BATCH_WIDTHS: [(usize, usize); 7] =
    [(1, 5), (2, 5), (4, 4), (8, 3), (16, 2), (32, 2), (64, 1)];

/// `(verify_batch, verify_k)` graphs the adaptive widths replay beyond the full-length ones: the
/// base, promoted and demoted widths of every micro-batch size of `C=1..64`.
const DSPARK_DYNAMIC_VERIFY_SHAPES: [(usize, usize); 26] = [
    (1, 5),
    (1, 4),
    (1, 3),
    (2, 5),
    (2, 4),
    (2, 3),
    (3, 5),
    (3, 4),
    (3, 3),
    (4, 5),
    (4, 4),
    (4, 3),
    (5, 5),
    (5, 4),
    (5, 3),
    (5, 2),
    (6, 5),
    (6, 4),
    (6, 3),
    (6, 2),
    (8, 5),
    (8, 4),
    (8, 3),
    (8, 2),
    (16, 3),
    (16, 2),
];

/// What the PP speculation machine needs to know about the DSpark5 speculator.
pub fn dspark_spec_profile() -> Result<SpecProfile> {
    SpecProfile::new(
        DSPARK_VERIFY_K,
        DSPARK_MAX_PP_CONCURRENCY,
        DSPARK_VERIFY_BATCH_BUCKETS.to_vec(),
        DSV41_STOP_TOKEN_IDS.to_vec(),
        VerifyWidths::BatchBreakpoints {
            widths: DSPARK_BATCH_WIDTHS.to_vec(),
            capture_shapes: DSPARK_DYNAMIC_VERIFY_SHAPES.to_vec(),
        },
    )
}

impl PipelineStage for DeepseekV41Rank {
    fn is_first_stage(&self) -> bool {
        DeepseekV41Rank::is_first_stage(self)
    }

    fn is_last_stage(&self) -> bool {
        DeepseekV41Rank::is_last_stage(self)
    }

    fn stage_layers(&self) -> Range<usize> {
        let (start, end) = self.stage_layer_range();
        start..end
    }

    fn handover_recv_bytes_per_token(&self) -> usize {
        self.pp_recv_bytes_per_token()
    }

    fn handover_recv_nbytes(&self, num_tokens: i32) -> usize {
        self.pp_recv_nbytes(num_tokens)
    }

    fn handover_send_nbytes(&self, num_tokens: i32) -> usize {
        self.pp_send_nbytes(num_tokens)
    }

    fn handover_ingress(&self) -> (DeviceMutPtr, usize) {
        (
            DeviceMutPtr::from_buf(&self.d_pp_recv),
            self.d_pp_recv.len(),
        )
    }

    fn handover_egress(&self) -> (DevicePtr, usize) {
        (DevicePtr::from_buf(&self.d_pp_send), self.d_pp_send.len())
    }

    fn lm_head_max_full_logit_rows(&self) -> usize {
        DeepseekV41Rank::lm_head_max_full_logit_rows(self)
    }

    fn gather_full_logits_range(
        &self,
        comm: Option<&Comm>,
        row_start: usize,
        num_rows: usize,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        DeepseekV41Rank::gather_full_logits_range(self, comm, row_start, num_rows, stream)
    }

    fn pd_stage_kv_view(&self) -> Result<PdStageKvView> {
        Ok(DeepseekV41Rank::pd_stage_kv_view(self))
    }

    // The Engram peer fetch is issued asynchronously and joined in `before_graph_launch`.
    fn prepare_pipelined_graph_replay(
        &mut self,
        sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_graph_replay_async_engram(sess, input, bucket_size, stream)
    }

    fn graph_split_layer(&self) -> Option<usize> {
        self.engram_split_layer_idx()
    }

    fn forward_graph_segment(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        layers: Range<usize>,
        run_ingress: bool,
        run_egress: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_prepared_layer_range(
            sess,
            comm,
            dims,
            None,
            layers.start,
            layers.end,
            run_ingress,
            run_egress,
            None,
            stream,
        )?;
        Ok(())
    }

    // A two-channel stage (PP2 stage 0) uploads its local channel 0 before the head segment so the
    // remote channel 1 can overlap the head's GPU work; `before_graph_launch` then joins the rest.
    fn before_graph_head_launch(&self, stream: OnecatStream) -> Result<()> {
        if self.engram_channel_count() >= 2 {
            self.finish_engram_channel_upload(0, stream)?;
        }
        Ok(())
    }

    fn before_graph_launch(&self, stream: OnecatStream) -> Result<()> {
        self.finish_engram_upload(stream)
    }

    fn copy_kv_blocks(
        &mut self,
        comm: Option<&Comm>,
        src_blocks: &[i32],
        dst_blocks: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        DeepseekV41Rank::copy_kv_blocks(self, comm, src_blocks, dst_blocks, stream)
    }

    fn speculator(&mut self) -> Option<&mut dyn StageSpeculator> {
        Some(self)
    }

    fn speculator_ref(&self) -> Option<&dyn StageSpeculator> {
        Some(self)
    }
}

impl StageSpeculator for DeepseekV41Rank {
    fn has_draft(&self) -> bool {
        self.has_dspark()
    }

    fn spec_profile(&self) -> &SpecProfile {
        &self.spec_profile
    }

    fn verify_max_batch(&self) -> usize {
        self.max_batch_cap()
    }

    fn has_verify_rollback_state(&self) -> bool {
        self.has_c2_states()
    }

    fn set_verify_save_rollback_state(&mut self, enabled: bool) {
        self.set_verify_save_c2(enabled);
    }

    fn snapshot_verify_rollback_by_slot(
        &self,
        state_slots: &[i32],
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.snapshot_verify_c2_by_slot(state_slots, verify_k, stream)
    }

    fn verify_commit_accept(
        &mut self,
        state_slots: &[i32],
        accept_idx: &[i32],
        verify_k: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.commit_verify_accept(state_slots, accept_idx, verify_k, stream)
    }

    fn prepare_verify_replay(
        &mut self,
        sess: &Session,
        input: &StepInput,
        batch_bucket: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_verify_replay_async_engram(sess, input, batch_bucket, verify_k, stream)
    }

    fn prepare_verify_capture(
        &mut self,
        sess: &Session,
        batch_size: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        DeepseekV41Rank::prepare_verify_capture(self, sess, batch_size, verify_k, stream)
    }

    fn end_verify_capture(&mut self) {
        DeepseekV41Rank::end_verify_capture(self);
    }

    fn verify_tokens_buf(&self) -> Option<&DeviceBuffer> {
        DeepseekV41Rank::verify_tokens_buf(self)
    }

    fn materialize_verify_logits_fp16(
        &self,
        sess: &Session,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        DeepseekV41Rank::materialize_verify_logits_fp16(self, sess, num_tokens, stream)
    }

    fn load_draft(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        dir: &Path,
        loader_threads: usize,
    ) -> Result<bool> {
        self.load_dspark(sess, tp_comm, dir, loader_threads)
    }

    fn capture_draft_graphs(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        buckets: &[usize],
        tp_barrier: Option<&Barrier>,
        stream: OnecatStream,
    ) -> Result<Vec<usize>> {
        self.capture_dspark_draft_graphs(sess, tp_comm, buckets, tp_barrier, stream)
    }

    fn draft_set_direct_aux_capture(&mut self, num_tokens: i32) {
        self.dspark_set_direct_aux_capture(num_tokens);
    }

    fn draft_clear_aux_capture(&mut self) {
        self.dspark_clear_aux_capture();
    }

    fn draft_stage_verify_ctx_meta(
        &mut self,
        input: &StepInput,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<usize> {
        self.dspark_stage_verify_ctx_meta(input, verify_k, stream)
    }

    fn draft_prepare_prefill_aux(
        &mut self,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        self.dspark_prepare_prefill_aux(input, stream)
    }

    fn draft_wait_prev_verify_tokens(&self, stream: OnecatStream) -> Result<()> {
        self.dspark_wait_prev_vtoks_d2h(stream)
    }

    fn draft_record_verify_done(&self, stream: OnecatStream) -> Result<()> {
        self.dspark_record_verify_done(stream)
    }

    fn draft_launch_staged_ctx_commit(
        &self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        count: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.dspark_launch_staged_ctx_commit(sess, tp_comm, count, stream)
    }

    fn draft_commit_context(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        state_slots: &[i32],
        positions: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        self.dspark_commit_context_kv(sess, tp_comm, state_slots, positions, stream)
    }

    fn draft_enqueue_greedy(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        vtoks_external: Option<&DeviceBuffer>,
        actual_b: usize,
        verify_k: usize,
        draft_steps: usize,
        staged_ctx_count: usize,
        stream: OnecatStream,
    ) -> Result<Option<DraftTicket>> {
        self.dspark_enqueue_draft_5_gpu_greedy(
            sess,
            tp_comm,
            vtoks_external,
            actual_b,
            verify_k,
            draft_steps,
            staged_ctx_count,
            stream,
        )
    }

    fn draft_enqueue(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        anchor_tokens: &[i32],
        anchor_positions: &[i32],
        state_slots: &[i32],
        draft_steps: usize,
        stream: OnecatStream,
        ev_meta_done: Option<&Event>,
    ) -> Result<Option<DraftTicket>> {
        self.dspark_enqueue_draft_5(
            sess,
            tp_comm,
            anchor_tokens,
            anchor_positions,
            state_slots,
            draft_steps,
            stream,
            ev_meta_done,
        )
    }

    fn draft_block(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        anchor_tokens: &[i32],
        anchor_positions: &[i32],
        state_slots: &[i32],
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        self.dspark_draft_5(
            sess,
            tp_comm,
            anchor_tokens,
            anchor_positions,
            state_slots,
            stream,
        )
    }
}
