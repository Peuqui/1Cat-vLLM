// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Model-independent micro-batch prefill overlap.
//
// Tensor-parallel prefill over PCIe (host-mesh, no peer-to-peer) spends a large share of its wall
// time in the per-layer all-reduce. One long prefill chunk is therefore split into two consecutive
// halves A (first rows) and B (last rows). A runs on the main scratch/stream, B on a private
// scratch/session/stream. The halves are issued interleaved, so the reduction of one half overlaps
// the kernels of the other, in one of two sequences:
// - layers (`run_layers`): `A(i)`, then `B(i)` once `A(i)`'s attention is issued (KV cache and
//   recurrent state of layer `i` are written by A before B reads them); the kernels of the halves
//   are otherwise free to run side by side.
// - blocks (`run_blocks`, a block being half a layer): the compute of the two halves strictly
//   alternates, only the reductions overlap the other half's compute.
//
// This module holds everything that does not depend on the model: how a `StepInput` is cut in two,
// the stream/event choreography and the interleaved loops. A model supplies the private runner for
// half B, the per-half metadata and the step (`run_layer(i, after_attention)`, or a block with the
// seam between its compute and its reduction).

use std::ops::Deref;
use std::sync::{Arc, Mutex, PoisonError};

use anyhow::{Context, Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, Event, OnecatStream, Session};
use onecat_plan::{split_head_rows, split_stage_bytes};

use crate::StepInput;
use crate::blocks::LayerCancelPacer;

pub(crate) use onecat_plan::partner_capacity;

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

/// VRAM the split takes from the KV pool: the partner's lane (`lane_reserve_bytes`) and the device
/// stages of the copy path (`split_stage_bytes`).
pub(crate) fn split_reserve_bytes(
    lane_reserve_bytes: usize,
    tp_size: usize,
    max_step_tokens: usize,
    hidden_size: usize,
) -> usize {
    lane_reserve_bytes + split_stage_bytes(tp_size, max_step_tokens, hidden_size)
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

/// Cuts `input` into halves if it is a plain single-sequence prefill of at least `min_tokens` rows
/// whose second half fits the partner (`partner_max_tokens`).
///
/// `embeds_tokens` says whether the runner turns the step's tokens into rows. Only such a runner
/// has images to place, which keeps a step with images whole; a pipeline stage that receives its
/// rows from the stage before finds them in the streams.
pub(crate) fn plan_split(
    input: &StepInput,
    min_tokens: usize,
    partner_max_tokens: usize,
    embeds_tokens: bool,
) -> Option<SplitPlan> {
    let n = input.num_tokens as usize;
    let plain = input.num_seqs == 1
        && !input.is_pure_decode
        && input.max_q_len == input.num_tokens
        && (!embeds_tokens || input.vision_inputs.is_empty())
        && input.mrope_positions.is_none()
        && input.lora_adapter_ids.is_empty()
        && input.rope_pos_deltas.is_empty();
    if !plain || n < min_tokens {
        return None;
    }
    let tokens_a = split_head_rows(n);
    let tokens_b = n - tokens_a;
    if tokens_a == 0 || tokens_b > partner_max_tokens {
        return None;
    }
    let seq_len = *input.seq_lens.first()?;
    // A step of a pipeline stage carries no slot mapping: it has one entry per row or none.
    let slot_mapping = if input.slot_mapping.is_empty() {
        Vec::new()
    } else {
        input.slot_mapping[tokens_a..n].to_vec()
    };
    let step_b = StepInput {
        token_ids: input.token_ids[tokens_a..n].to_vec(),
        positions: input.positions[tokens_a..n].to_vec(),
        slot_mapping,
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
/// on every rank. Afterwards the main communicator is on the path it was on before: back on the
/// kernels, or still on the copy engines where the run routes every all-reduce over them
/// (`comm_copy_path`).
pub(crate) fn with_main_copy_path<T>(
    comm: Option<&Comm>,
    step: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let Some(comm) = comm.filter(|comm| !comm.has_copy_path()) else {
        return step();
    };
    comm.set_copy_path(true)?;
    then_always(
        step,
        "switching the all-reduces back to the kernels",
        || Ok(comm.set_copy_path(false)?),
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

/// One of the two micro-batches of a split.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Half {
    A,
    B,
}

/// The cancel checkpoints of an interleaved loop: one before every index and one before the head.
trait Pacing {
    fn before(&mut self, index: usize) -> Result<bool>;
    fn after(&mut self, index: usize) -> Result<()>;
    fn before_head(&mut self, count: usize) -> bool;
}

/// The pacer of the step on the main stream.
struct StreamPacing<'p, 'c> {
    pacer: &'p mut LayerCancelPacer<'c>,
    stream: OnecatStream,
}

impl Pacing for StreamPacing<'_, '_> {
    fn before(&mut self, index: usize) -> Result<bool> {
        self.pacer.before_layer(index)
    }

    fn after(&mut self, index: usize) -> Result<()> {
        self.pacer.after_layer(index, self.stream)
    }

    fn before_head(&mut self, count: usize) -> bool {
        self.pacer.check_before_head(count)
    }
}

/// Issues `issue(0..count)` between the cancel checkpoints of a single pass. Returns `false` when
/// cooperatively aborted, at an index or before the head.
fn paced_loop(
    count: usize,
    pacing: &mut impl Pacing,
    mut issue: impl FnMut(usize) -> Result<()>,
) -> Result<bool> {
    for index in 0..count {
        if pacing.before(index)? {
            return Ok(false);
        }
        issue(index)?;
        pacing.after(index)?;
    }
    Ok(!pacing.before_head(count))
}

/// The events by which the halves of the block sequence hand the compute to each other.
trait ComputeHandover {
    /// Records the event of `done` on the stream of `done`.
    fn record(&self, done: Half) -> Result<()>;
    /// Makes the stream of `waiting` wait for the event of `done` as last recorded.
    fn wait(&self, waiting: Half, done: Half) -> Result<()>;
}

/// Issues block `block` of `half`. `run` reports the seam between the block's compute and its
/// reduction, exactly once; there the other half's stream is put behind the compute.
fn issue_to_seam(
    handover: &impl ComputeHandover,
    (half, other): (Half, Half),
    block: usize,
    run: &mut impl FnMut(usize, &mut dyn FnMut() -> Result<()>) -> Result<()>,
) -> Result<()> {
    let mut reports = 0;
    run(block, &mut || {
        reports += 1;
        if reports == 1 {
            handover.record(half)?;
            handover.wait(other, half)?;
        }
        Ok(())
    })?;
    if reports != 1 {
        bail!(
            "block {block} of half {half:?} reported the end of its compute {reports} times \
             instead of once"
        );
    }
    Ok(())
}

/// The block sequence of `SplitSync::run_blocks`, apart from the streams.
fn alternate_blocks(
    num_blocks: usize,
    pacing: &mut impl Pacing,
    handover: &impl ComputeHandover,
    mut run_a: impl FnMut(usize, &mut dyn FnMut() -> Result<()>) -> Result<()>,
    mut run_b: impl FnMut(usize, &mut dyn FnMut() -> Result<()>) -> Result<()>,
) -> Result<bool> {
    paced_loop(num_blocks, pacing, |block| {
        issue_to_seam(handover, (Half::A, Half::B), block, &mut run_a)?;
        issue_to_seam(handover, (Half::B, Half::A), block, &mut run_b)
    })
}

/// The handover on the streams of a split.
struct SplitStreams<'a> {
    sync: &'a SplitSync,
    stream_a: OnecatStream,
}

impl SplitStreams<'_> {
    fn stream(&self, half: Half) -> OnecatStream {
        match half {
            Half::A => self.stream_a,
            Half::B => self.sync.stream_b,
        }
    }

    fn event(&self, half: Half) -> &Event {
        match half {
            Half::A => &self.sync.a_computed,
            Half::B => &self.sync.b_computed,
        }
    }
}

impl ComputeHandover for SplitStreams<'_> {
    fn record(&self, done: Half) -> Result<()> {
        Ok(self.event(done).record(self.stream(done))?)
    }

    fn wait(&self, waiting: Half, done: Half) -> Result<()> {
        ops_mem::stream_wait_event(self.stream(waiting), self.event(done))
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
    a_computed: Event,
    b_computed: Event,
    stream_b: OnecatStream,
    // Dropped last: every object above was created from this session. The lease hands the partner
    // back to the rank worker.
    partner: PrefillPartnerLease,
}

impl SplitSync {
    /// `num_layers` is the length of the layer sequence (`run_layers`); a model that runs the block
    /// sequence (`run_blocks`) has none.
    pub(crate) fn new(partner: PrefillPartnerLease, num_layers: usize) -> Result<Self> {
        let stream_b = partner.sess.compute_stream();
        let layer_done_a = (0..num_layers)
            .map(|_| Event::new(&partner.sess, false))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Self {
            layer_done_a,
            prep_ready: Event::new(&partner.sess, false)?,
            b_done: Event::new(&partner.sess, false)?,
            a_computed: Event::new(&partner.sess, false)?,
            b_computed: Event::new(&partner.sess, false)?,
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
        paced_loop(num_layers, &mut StreamPacing { pacer, stream }, |i| {
            // B's layer `i` only needs A's attention of layer `i`, so it runs while A's reductions
            // and MLP of the same layer are still in flight.
            run_a(i, &mut || {
                self.layer_done_a[i].record(stream)?;
                ops_mem::stream_wait_event(self.stream_b, &self.layer_done_a[i])?;
                Ok(())
            })?;
            run_b(i)
        })
    }

    /// Issues the blocks (half layers: attention or feed-forward) of both halves in forced
    /// alternation: B's block `b` waits for the compute of A's block `b`, and A's block `b + 1`
    /// waits for the compute of B's block `b`. `run_a(b, computed)` and `run_b(b, computed)` must
    /// call `computed` exactly once, after the block's compute is issued and before its all-reduce,
    /// so one half's reduction overlaps the other half's compute. Returns `false` when
    /// cooperatively aborted via the pacer, at a block or before the head.
    ///
    /// The order is stricter than that of `run_layers`, and no faster, for models that need it:
    /// halves that share one scratch arena must never compute at the same time, and ranks that
    /// each run the collective kernels of both halves in one fixed order cannot wait for each other
    /// with both of their cards filled.
    pub(crate) fn run_blocks(
        &self,
        num_blocks: usize,
        pacer: &mut LayerCancelPacer<'_>,
        stream: OnecatStream,
        run_a: impl FnMut(usize, &mut dyn FnMut() -> Result<()>) -> Result<()>,
        run_b: impl FnMut(usize, &mut dyn FnMut() -> Result<()>) -> Result<()>,
    ) -> Result<bool> {
        alternate_blocks(
            num_blocks,
            &mut StreamPacing { pacer, stream },
            &SplitStreams {
                sync: self,
                stream_a: stream,
            },
            run_a,
            run_b,
        )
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
#[path = "prefill_split_save_tests.rs"]
mod save_tests;

#[cfg(test)]
#[path = "prefill_split_tests.rs"]
pub(crate) mod tests;
