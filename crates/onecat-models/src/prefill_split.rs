// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Model-independent micro-batch prefill overlap.
//
// Tensor-parallel prefill over PCIe (host-mesh, no peer-to-peer) spends a large share of its wall
// time in the per-layer all-reduce. One long prefill chunk is therefore split into two consecutive
// halves A (first rows) and B (last rows). A runs on the main scratch/stream, B on a private
// scratch/session/stream. The layers are issued interleaved, `A(i)`, then `B(i)` once `A(i)`'s
// attention is issued (KV cache, recurrent state of layer `i` are written by A before B reads them),
// so the reduction of one half overlaps the kernels of the other.
//
// This module holds everything that does not depend on the model: how a `StepInput` is cut in two,
// the stream/event choreography and the interleaved layer loop. A model supplies the private runner
// for half B, the per-half metadata and the layer step (`run_layer(i, after_attention)`).

use std::ops::Deref;
use std::sync::{Arc, Mutex, PoisonError};

use anyhow::{Context, Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, Event, OnecatStream, Session};

use crate::StepInput;
use crate::blocks::LayerCancelPacer;

/// Rows of the first half are rounded down to this multiple (GDN chunk and cblock alignment).
const SPLIT_ROW_ALIGN: usize = 64;

/// Host-side description of a split chunk, prepared by `prepare_step` and consumed by the forward.
pub(crate) struct SplitPlan {
    /// Step input of half B (own metadata, same sequence).
    pub(crate) step_b: StepInput,
    pub(crate) tokens_a: usize,
    pub(crate) tokens_b: usize,
    /// KV length after half A (`seq_len - tokens_b`).
    pub(crate) seq_len_a: i32,
    /// Maximum KV length of the whole chunk (what half B attends over).
    pub(crate) total_max_kv_len: i32,
    pub(crate) max_blocks_per_seq: i32,
}

/// Communicators whose copy path stages the all-reduces of a split: the main one (half A) and the
/// partner's (half B).
const SPLIT_COPY_PATH_COMMS: usize = 2;

/// Row capacity the partner runner of half B needs for chunks of up to `max_step_tokens` rows.
pub(crate) fn partner_capacity(max_step_tokens: usize) -> usize {
    max_step_tokens.div_ceil(2) + SPLIT_ROW_ALIGN
}

/// VRAM the split takes from the KV pool: the partner's lane (`lane_reserve_bytes`) and the device
/// stage of the copy path of each communicator, which holds `tp_size` copies of its largest
/// all-reduce, a half's rows of `hidden_size` FP16 values.
pub(crate) fn split_reserve_bytes(
    lane_reserve_bytes: usize,
    tp_size: usize,
    max_step_tokens: usize,
    hidden_size: usize,
) -> usize {
    let stage_bytes = SPLIT_COPY_PATH_COMMS
        * tp_size
        * partner_capacity(max_step_tokens)
        * hidden_size
        * std::mem::size_of::<u16>();
    lane_reserve_bytes + stage_bytes
}

/// Rows of half A and half B of a chunk of `n` rows.
pub(crate) fn split_rows(n: usize) -> (usize, usize) {
    let tokens_a = (n / 2) / SPLIT_ROW_ALIGN * SPLIT_ROW_ALIGN;
    (tokens_a, n - tokens_a)
}

/// Cuts `input` into halves if it is a plain single-sequence prefill of at least `min_tokens` rows
/// whose second half fits the partner (`partner_max_tokens`).
pub(crate) fn plan_split(
    input: &StepInput,
    min_tokens: usize,
    partner_max_tokens: usize,
) -> Option<SplitPlan> {
    let n = input.num_tokens as usize;
    let plain = input.num_seqs == 1
        && !input.is_pure_decode
        && input.max_q_len == input.num_tokens
        && input.vision_inputs.is_empty()
        && input.mrope_positions.is_none()
        && input.lora_adapter_ids.is_empty()
        && input.rope_pos_deltas.is_empty();
    if !plain || n < min_tokens {
        return None;
    }
    let (tokens_a, tokens_b) = split_rows(n);
    if tokens_a == 0 || tokens_b > partner_max_tokens {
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
    Some(SplitPlan {
        step_b,
        tokens_a,
        tokens_b,
        seq_len_a: seq_len - tokens_b as i32,
        total_max_kv_len: input.max_kv_len,
        max_blocks_per_seq: input.max_blocks_per_seq,
    })
}

/// `(rows, tokens)` of the pass that saves the state a step is to save after `rows` of its
/// `num_tokens` rows. With a split armed that pass is half B, so both count from half A's end; a save
/// inside half A or at its end disarms the split, and the step runs as one pass.
pub(crate) fn save_rows(pending: &mut Option<SplitPlan>, rows: i32, num_tokens: i32) -> (i32, i32) {
    if let Some(plan) = pending.as_ref() {
        let first = plan.tokens_a as i32;
        if rows > first {
            return (rows - first, plan.tokens_b as i32);
        }
        *pending = None;
    }
    (rows, num_tokens)
}

/// Session and communicator of half B of one rank, created for all ranks together by the engine
/// (`Comm::create_local_p2p` needs every rank's session). Half B reduces through its own
/// communicator, on the copy engines (`Comm::set_copy_path`): the device-side channels of a
/// communicator hold one collective in flight, so two halves sharing one would hang, and the copy
/// path keeps the reduction off the SMs that the other half computes on.
pub struct PrefillPartner {
    // Declared first: the communicator is dropped before the session it was created from.
    comm: Option<Comm>,
    sess: Session,
}

impl PrefillPartner {
    pub fn new(sess: Session, comm: Option<Comm>) -> Result<Self> {
        if let Some(comm) = &comm {
            comm.set_copy_path(true).context(
                "the prefill overlap reduces half B on the all-reduce copy path, which only a \
                 host-mapped group (no peer access) has",
            )?;
        }
        Ok(Self { comm, sess })
    }
}

/// Where a rank worker keeps a partner between runner builds. A runner borrows it as a
/// [`PartnerLease`] that returns it when the runner is dropped, whether the build failed or the
/// rank went to sleep, so a failed wake does not lose the session and communicator.
pub struct PartnerHome<T> {
    slot: Arc<Mutex<Option<T>>>,
}

/// The partner of one runner; hands it back to its [`PartnerHome`] on drop.
pub struct PartnerLease<T> {
    partner: Option<T>,
    slot: Arc<Mutex<Option<T>>>,
}

impl<T> PartnerHome<T> {
    pub fn new(partner: T) -> Self {
        Self {
            slot: Arc::new(Mutex::new(Some(partner))),
        }
    }

    /// Takes the partner out for one runner; fails if a runner still holds it.
    pub fn lease(&self) -> Result<PartnerLease<T>> {
        let partner = self
            .slot
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        match partner {
            Some(partner) => Ok(PartnerLease {
                partner: Some(partner),
                slot: Arc::clone(&self.slot),
            }),
            None => bail!("prefill partner is still leased to a runner"),
        }
    }
}

impl<T> Deref for PartnerLease<T> {
    type Target = T;

    fn deref(&self) -> &T {
        match &self.partner {
            Some(partner) => partner,
            // Only `drop` takes the partner out.
            None => unreachable!("a lease holds its partner until it is dropped"),
        }
    }
}

impl<T> Drop for PartnerLease<T> {
    fn drop(&mut self) {
        *self.slot.lock().unwrap_or_else(PoisonError::into_inner) = self.partner.take();
    }
}

/// The partner as a runner holds it.
pub type PrefillPartnerLease = PartnerLease<PrefillPartner>;
/// The partner as a rank worker keeps it.
pub type PrefillPartnerHome = PartnerHome<PrefillPartner>;

/// Returns the minimum split length if the split can run on this rank, `0` if it was not asked for,
/// and an error if it was asked for but a blocker keeps it from having any effect: a switch that
/// does nothing must not look like it works (and must not take KV cache for a scratch it never uses).
pub(crate) fn resolve_split_min_tokens(
    requested_min_tokens: usize,
    family: &str,
    blockers: &[&str],
) -> Result<usize> {
    if requested_min_tokens == 0 {
        return Ok(0);
    }
    if !blockers.is_empty() {
        bail!(
            "--prefill-overlap-min-tokens {requested_min_tokens} has no effect for {family}: {}",
            blockers.join(", ")
        );
    }
    Ok(requested_min_tokens)
}

/// Runs `step` with the large all-reduces of the main communicator on the copy engines, so the
/// SMs stay free for the other half; the switch sits at the same point of the all-reduce sequence
/// on every rank, and the main communicator is back on the kernels afterwards (one-pass prefill
/// and decode never use the copy path).
pub(crate) fn with_main_copy_path<T>(
    comm: Option<&Comm>,
    step: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if let Some(comm) = comm {
        comm.set_copy_path(true)?;
    }
    then_always(
        step,
        "switching the all-reduces back to the kernels",
        || comm.map_or(Ok(()), |c| Ok(c.set_copy_path(false)?)),
    )
}

/// Runs `step`, then `cleanup` on success and on failure alike. A failed cleanup is reported and
/// never hides the step's own error.
fn then_always<T>(
    step: impl FnOnce() -> Result<T>,
    cleanup_name: &str,
    cleanup: impl FnOnce() -> Result<()>,
) -> Result<T> {
    let result = step();
    match (result, cleanup()) {
        (result, Ok(())) => result,
        (Ok(_), Err(cleanup_err)) => Err(cleanup_err),
        (Err(step_err), Err(cleanup_err)) => {
            Err(step_err.context(format!("{cleanup_name} failed too: {cleanup_err:#}")))
        }
    }
}

/// Events of half B, and the stream it runs on: the compute stream of the partner session, so the
/// copy path of the partner communicator sees one issuing stream for the life of the session (every
/// further stream would take one of its few slots for good). Every runner and buffer of half B is
/// created from the partner session, so a model struct must declare this field after them.
pub(crate) struct SplitSync {
    layer_done_a: Vec<Event>,
    prep_ready: Event,
    b_done: Event,
    stream_b: OnecatStream,
    // Dropped last: every object above was created from this session. The lease hands the partner
    // back to the rank worker.
    partner: PrefillPartnerLease,
}

impl SplitSync {
    pub(crate) fn new(partner: PrefillPartnerLease, num_layers: usize) -> Result<Self> {
        let stream_b = partner.sess.compute_stream();
        let layer_done_a = (0..num_layers)
            .map(|_| Event::new(&partner.sess, false))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Self {
            layer_done_a,
            prep_ready: Event::new(&partner.sess, false)?,
            b_done: Event::new(&partner.sess, false)?,
            stream_b,
            partner,
        })
    }

    #[inline]
    pub(crate) fn sess_b(&self) -> &Session {
        &self.partner.sess
    }

    #[inline]
    pub(crate) fn comm_b(&self) -> Option<&Comm> {
        self.partner.comm.as_ref()
    }

    #[inline]
    pub(crate) fn stream_b(&self) -> OnecatStream {
        self.stream_b
    }

    /// Half B starts behind everything `prepare_step` queued on the main stream (slot zeroing, replays).
    pub(crate) fn fork(&self, stream: OnecatStream) -> Result<()> {
        self.prep_ready.record(stream)?;
        ops_mem::stream_wait_event(self.stream_b, &self.prep_ready)?;
        Ok(())
    }

    /// Issues the layers interleaved: `run_a(i, after_attention)` must call `after_attention` as soon
    /// as the attention of layer `i` is issued, `run_b(i)` runs half B's layer `i`. Returns `false`
    /// when cooperatively aborted via the pacer, at a layer or before the head like a single pass.
    pub(crate) fn run_layers(
        &self,
        num_layers: usize,
        pacer: &mut LayerCancelPacer<'_>,
        stream: OnecatStream,
        mut run_a: impl FnMut(usize, &mut dyn FnMut() -> Result<()>) -> Result<()>,
        mut run_b: impl FnMut(usize) -> Result<()>,
    ) -> Result<bool> {
        for i in 0..num_layers {
            if pacer.before_layer(i)? {
                return Ok(false);
            }
            // B's layer `i` only needs A's attention of layer `i`, so it runs while A's reductions
            // and MLP of the same layer are still in flight.
            run_a(i, &mut || {
                self.layer_done_a[i].record(stream)?;
                ops_mem::stream_wait_event(self.stream_b, &self.layer_done_a[i])?;
                Ok(())
            })?;
            run_b(i)?;
            pacer.after_layer(i, stream)?;
        }
        Ok(!pacer.check_before_head(num_layers))
    }

    /// Runs `issue`, which queues the work of half B, and makes the main stream wait for half B
    /// whether or not it succeeded: an error must not leave half B running behind it.
    pub(crate) fn issue_then_join<T>(
        &self,
        stream: OnecatStream,
        issue: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        then_always(issue, "joining half B", || self.join(stream))
    }

    /// The main stream continues only after half B finished.
    fn join(&self, stream: OnecatStream) -> Result<()> {
        self.b_done.record(self.stream_b)?;
        ops_mem::stream_wait_event(stream, &self.b_done)?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "prefill_split_tests.rs"]
pub(crate) mod tests;
