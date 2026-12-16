// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Qwen4-MoE micro-batch prefill overlap (PROBE).
//
// Tensor-parallel prefill without peer-to-peer (host-mesh copy path) spends about half of its wall
// time waiting for the per-layer all-reduce. One long prefill chunk is therefore split into two
// consecutive halves A (first rows) and B (last rows). A runs on the main scratch/stream, B on a
// private scratch/session/stream (`Qwen4PrefillLaneRunner`). The layers are issued interleaved,
// `A(i)`, then `B(i)` once `A(i)` is done (KV cache, GDN state and QSA rings of layer `i` are written
// by A before B reads them), so the all-reduce copies of one half overlap the kernels of the other.
// Results are bit-identical to the sequential chunk apart from kernel scheduling order.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatStream, Session, Stream,
};

use crate::blocks::LayerCancelPacer;
use crate::{PrefillLaneRunner, StepInput};

use super::Qwen4MoeRank;
use super::layers::LayerFlow;
use super::prefill_lane::Qwen4PrefillLaneRunner;
use super::shared::Qwen4Shared;
use std::sync::Arc;

/// Rows of the first half are rounded down to this multiple (GDN chunk and cblock alignment).
const SPLIT_ROW_ALIGN: usize = 64;

/// Minimum chunk length (tokens) from `ONECAT_PROBE_PREFILL_SPLIT`; `0` = disabled.
pub(super) fn min_tokens_from_env() -> usize {
    std::env::var("ONECAT_PROBE_PREFILL_SPLIT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0)
}

/// Host-side description of the split chunk prepared by `prepare_step`, consumed by the forward.
struct PendingSplit {
    step_b: StepInput,
    tokens_a: usize,
    tokens_b: usize,
    /// KV length after half A (`seq_len - tokens_b`).
    seq_len_a: i32,
    total_max_kv_len: i32,
    max_blocks_per_seq: i32,
}

pub(super) struct PrefillSplit {
    partner: Qwen4PrefillLaneRunner,
    layer_done_a: Vec<Event>,
    prep_ready: Event,
    b_done: Event,
    d_a_seq_lens: DeviceBuffer,
    d_a_seq_lens_cb: DeviceBuffer,
    d_a_q_start: DeviceBuffer,
    min_tokens: usize,
    pending: Option<PendingSplit>,
    stream_b: Stream,
    // Dropped last: every object above was created from this session.
    sess_b: Session,
}

impl PrefillSplit {
    pub(super) fn new(
        sess: &Session,
        shared: Arc<Qwen4Shared>,
        max_step_tokens: usize,
        min_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let sess_b = Session::new(sess.device_id())?;
        let stream_b = Stream::new(&sess_b, false)?;
        let num_layers = shared.layers.len();
        let partner_tokens = max_step_tokens.div_ceil(2) + SPLIT_ROW_ALIGN;
        let partner =
            Qwen4PrefillLaneRunner::new(&sess_b, shared, partner_tokens, sess_b.compute_stream())?;
        let layer_done_a = (0..num_layers)
            .map(|_| Event::new(&sess_b, false))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Self {
            partner,
            layer_done_a,
            prep_ready: Event::new(&sess_b, false)?,
            b_done: Event::new(&sess_b, false)?,
            d_a_seq_lens: sess.alloc_zeroed(16, stream)?,
            d_a_seq_lens_cb: sess.alloc_zeroed(16, stream)?,
            d_a_q_start: sess.alloc_zeroed(16, stream)?,
            min_tokens,
            pending: None,
            stream_b,
            sess_b,
        })
    }

    /// Splits `input` into the halves `(tokens_a, step_b)` if it is a plain single-sequence prefill.
    fn plan_split(&self, input: &StepInput) -> Option<PendingSplit> {
        let n = input.num_tokens as usize;
        let plain = input.num_seqs == 1
            && !input.is_pure_decode
            && input.max_q_len == input.num_tokens
            && input.vision_inputs.is_empty()
            && input.mrope_positions.is_none()
            && input.lora_adapter_ids.is_empty()
            && input.rope_pos_deltas.is_empty();
        if !plain || n < self.min_tokens {
            return None;
        }
        let tokens_a = (n / 2) / SPLIT_ROW_ALIGN * SPLIT_ROW_ALIGN;
        let tokens_b = n - tokens_a;
        if tokens_a == 0 || tokens_b > self.partner.max_chunk_tokens() {
            return None;
        }
        let seq_len = *input.seq_lens.first()?;
        let step_b = StepInput {
            token_ids: input.token_ids[tokens_a..n].to_vec(),
            positions: input.positions[tokens_a..n].to_vec(),
            slot_mapping: input.slot_mapping[tokens_a..n].to_vec(),
            block_table: input.block_table.clone(),
            max_blocks_per_seq: input.max_blocks_per_seq,
            seq_lens: input.seq_lens.clone(),
            query_start_loc: vec![0, tokens_b as i32],
            state_slots: input.state_slots.clone(),
            reset_state_slots: Vec::new(),
            logit_token_indices: vec![tokens_b as i32 - 1],
            num_seqs: 1,
            num_tokens: tokens_b as i32,
            max_q_len: tokens_b as i32,
            max_kv_len: input.max_kv_len,
            is_pure_decode: false,
            mtp_shifted_tokens: Vec::new(),
            mtp_seq_slots: Vec::new(),
            mtp_produces_output: Vec::new(),
            engram_prefix_seeds: Vec::new(),
            vision_inputs: Vec::new(),
            mrope_positions: None,
            rope_pos_deltas: Vec::new(),
            lora_adapter_ids: Vec::new(),
        };
        Some(PendingSplit {
            step_b,
            tokens_a,
            tokens_b,
            seq_len_a: seq_len - tokens_b as i32,
            total_max_kv_len: input.max_kv_len,
            max_blocks_per_seq: input.max_blocks_per_seq,
        })
    }
}

impl Qwen4MoeRank {
    /// Called at the end of `prepare_step`: arms the micro-batch split for this step or clears it.
    pub(super) fn prepare_prefill_split(&mut self, input: &StepInput) {
        if let Some(split) = self.split.as_mut() {
            split.pending = split.plan_split(input);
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
        let result = self.forward_split_inner(&mut split, sess, comm, cancel, stream);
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
        let sh = &self.shared;
        let num_layers = sh.layers.len();
        let stream_b = split.stream_b.raw();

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
        split.prep_ready.record(stream)?;
        split.stream_b.wait_event(&split.prep_ready)?;
        let ptrs_b = split
            .partner
            .prepare_chunk_inputs(&split.sess_b, &pend.step_b, stream_b)?;

        let view_a = self.exec_view(self.dflash2.is_some() || self.mtp.is_some());
        let view_b = split.partner.exec_view();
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
            &split.sess_b,
            comm,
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

        let mut pacer = LayerCancelPacer::new(cancel, pend.tokens_a as i32 + pend.tokens_b as i32);
        let mut flow_a = LayerFlow::default();
        let mut flow_b = LayerFlow::default();
        let mut aborted = false;
        for i in 0..num_layers {
            if pacer.before_layer(i)? {
                aborted = true;
                break;
            }
            // B's layer `i` only needs A's attention of layer `i` (KV, GDN state, QSA rings), so it
            // runs while A's reductions and MLP of the same layer are still in flight.
            view_a.run_layer(&ctx_a, &mut flow_a, i, &mut || {
                split.layer_done_a[i].record(stream)?;
                split.stream_b.wait_event(&split.layer_done_a[i])?;
                Ok(())
            })?;
            view_b.run_layer(&ctx_b, &mut flow_b, i, &mut || Ok(()))?;
            pacer.after_layer(i, stream)?;
        }
        if !aborted {
            view_a.finish_layer_pass(&ctx_a, &flow_a)?;
            view_b.finish_layer_pass(&ctx_b, &flow_b)?;
        }

        // Join: the main stream continues only after B finished; B's rows become part of the main
        // scratch so LM head / MTP sync see the whole chunk exactly like a single pass.
        split.b_done.record(stream_b)?;
        ops_mem::stream_wait_event(stream, &split.b_done)?;
        if aborted {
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
