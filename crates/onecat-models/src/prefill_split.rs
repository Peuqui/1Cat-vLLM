// SPDX-License-Identifier: Apache-2.0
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

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, Event, OnecatStream, Session, Stream};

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

/// Share of the main activation scratch (percent) that the partner scratch of half B reserves.
pub(crate) const SPLIT_SCRATCH_PCT: usize = 60;

/// Row capacity the partner runner of half B needs for chunks of up to `max_step_tokens` rows.
pub(crate) fn partner_capacity(max_step_tokens: usize) -> usize {
    max_step_tokens.div_ceil(2) + SPLIT_ROW_ALIGN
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
    let tokens_a = (n / 2) / SPLIT_ROW_ALIGN * SPLIT_ROW_ALIGN;
    let tokens_b = n - tokens_a;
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

/// Session and communicator of half B of one rank, created for all ranks together by the engine
/// (`Comm::create_local_p2p` needs every rank's session). Half B reduces through its own
/// communicator: the device-side channels of a communicator hold one collective in flight, so two
/// halves sharing one would hang. The engine keeps the partner across sleep/wake
/// (`ModelRunner::release_prefill_partner`).
pub struct PrefillPartner {
    // Declared first: the communicator is dropped before the session it was created from.
    comm: Option<Comm>,
    sess: Session,
}

impl PrefillPartner {
    pub fn new(sess: Session, comm: Option<Comm>) -> Self {
        Self { comm, sess }
    }
}

/// Stream and events of half B. Every runner and buffer of half B is created from the partner
/// session, so a model struct must declare this field after them (fields drop in order).
pub(crate) struct SplitSync {
    layer_done_a: Vec<Event>,
    prep_ready: Event,
    b_done: Event,
    stream_b: Stream,
    // Dropped last: every object above was created from this session.
    partner: PrefillPartner,
}

impl SplitSync {
    pub(crate) fn new(partner: PrefillPartner, num_layers: usize) -> Result<Self> {
        let stream_b = Stream::new(&partner.sess, false)?;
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

    /// Frees the stream and events and hands the session and communicator back.
    pub(crate) fn into_partner(self) -> PrefillPartner {
        let Self {
            layer_done_a,
            prep_ready,
            b_done,
            stream_b,
            partner,
        } = self;
        drop((layer_done_a, prep_ready, b_done, stream_b));
        partner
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
        self.stream_b.raw()
    }

    /// Half B starts behind everything `prepare_step` queued on the main stream (slot zeroing, replays).
    pub(crate) fn fork(&self, stream: OnecatStream) -> Result<()> {
        self.prep_ready.record(stream)?;
        self.stream_b.wait_event(&self.prep_ready)?;
        Ok(())
    }

    /// Issues the layers interleaved: `run_a(i, after_attention)` must call `after_attention` as soon
    /// as the attention of layer `i` is issued, `run_b(i)` runs half B's layer `i`. Returns `false`
    /// when cooperatively aborted via the pacer.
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
                self.stream_b.wait_event(&self.layer_done_a[i])?;
                Ok(())
            })?;
            run_b(i)?;
            pacer.after_layer(i, stream)?;
        }
        Ok(true)
    }

    /// The main stream continues only after half B finished.
    pub(crate) fn join(&self, stream: OnecatStream) -> Result<()> {
        self.b_done.record(self.stream_b.raw())?;
        ops_mem::stream_wait_event(stream, &self.b_done)?;
        Ok(())
    }
}
