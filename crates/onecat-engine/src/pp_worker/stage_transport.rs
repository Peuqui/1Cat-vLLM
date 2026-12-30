// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Model-neutral PP stage handover transport: double-buffered rank-0 transfer rings,
// NCCL send to the next stage and TP broadcast of the received activations.
//
// The message of `n` tokens is a sequence of runs, the model's main run first and its aux lanes
// (`PipelineStage::handover_aux_*`, e.g. drafter taps) after it; run `j` is `n * bytes_per_token_j`
// bytes. Through a ring slot the runs sit back to back; a message too large for the ring goes run by
// run straight between the lane buffers. The sender takes the ring when the whole message fits it
// and every run fits its lane, the receiver by the step's token count. The two agree because every
// lane of a stage holds the same number of tokens (`ensure_equal_lane_tokens`) and the ring holds
// `PP_ASYNC_MAX_TOKENS` of them, or the whole lane if that is less.

use anyhow::{Result, bail, ensure};
use onecat_models::blocks::require_comm;
use onecat_models::{HandoverLane, PP_RING_SLOTS, PipelineStage, handover_ring_slot_bytes};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};

use super::stage_worker::RecvRingInfo;

/// Peer rank of the downstream stage inside the 2-rank link communicator
/// (`create_pp_link_comms`: the sending side is rank 0, the receiving side rank 1).
const PP_LINK_SEND_PEER: i32 = 1;

/// The runs of a message, the main run first, each as `(lane, offset in a packed message, bytes)`
/// for `num_tokens` tokens.
fn message_runs<P: Copy>(
    lanes: &[HandoverLane<P>],
    num_tokens: usize,
) -> impl Iterator<Item = (HandoverLane<P>, usize, usize)> + '_ {
    lanes.iter().scan(0usize, move |offset, lane| {
        let start = *offset;
        let bytes = num_tokens * lane.bytes_per_token;
        *offset += bytes;
        Some((*lane, start, bytes))
    })
}

fn total_bytes_per_token<P>(lanes: &[HandoverLane<P>]) -> usize {
    lanes.iter().map(|lane| lane.bytes_per_token).sum()
}

fn total_capacity<P>(lanes: &[HandoverLane<P>]) -> usize {
    lanes.iter().map(|lane| lane.capacity).sum()
}

/// Checks that every lane of one side holds the same number of tokens. A lane that holds fewer would
/// make the sender send the message run by run while the receiver takes it as one ring message: the
/// NCCL calls no longer pair up and the stages hang.
pub(super) fn ensure_equal_lane_tokens<P>(side: &str, lanes: &[HandoverLane<P>]) -> Result<()> {
    let mut tokens = lanes.iter().map(|lane| {
        ensure!(
            lane.bytes_per_token > 0,
            "PP {side} handover lane has no bytes per token"
        );
        Ok(lane.capacity / lane.bytes_per_token)
    });
    let Some(first) = tokens.next().transpose()? else {
        return Ok(());
    };
    for other in tokens {
        let other = other?;
        ensure!(
            other == first,
            "PP {side} handover lanes hold different token counts ({first} and {other}); every lane \
             of a stage must hold the same number"
        );
    }
    Ok(())
}

/// The lanes a stage receives: the main run (absent on the first stage) and the aux runs.
fn ingress_lanes<R: PipelineStage>(runner: &R) -> Vec<HandoverLane<DeviceMutPtr>> {
    let (buffer, capacity) = runner.handover_ingress();
    let main = (capacity > 0).then(|| HandoverLane {
        bytes_per_token: runner.handover_recv_bytes_per_token(),
        buffer,
        capacity,
    });
    main.into_iter()
        .chain(runner.handover_aux_ingress())
        .collect()
}

/// The lanes a stage sends: the main run (absent on the last stage) and the aux runs.
fn egress_lanes<R: PipelineStage>(runner: &R) -> Vec<HandoverLane<DevicePtr>> {
    let (buffer, capacity) = runner.handover_egress();
    let main = (capacity > 0).then(|| HandoverLane {
        bytes_per_token: runner.handover_send_nbytes(1),
        buffer,
        capacity,
    });
    main.into_iter()
        .chain(runner.handover_aux_egress())
        .collect()
}

/// Moves the packed activations of one PP stage between the model's fixed graph buffers and the
/// neighbouring stages. The model only supplies the byte counts and the two fixed buffers; what is
/// packed into them stays model-specific.
pub(super) struct StageTransport {
    // Declared first so the communicator is destroyed before the buffers it transfers.
    send_comm: Option<Comm>,
    recv_ring: [DeviceBuffer; PP_RING_SLOTS],
    send_ring: [DeviceBuffer; PP_RING_SLOTS],
    ingress: Vec<HandoverLane<DeviceMutPtr>>,
    egress: Vec<HandoverLane<DevicePtr>>,
    rank: usize,
    tp_size: usize,
    pp_stage: usize,
    pp_size: usize,
}

impl StageTransport {
    /// Allocates the rank-0 rings (zeroed on the compute stream) sized from the runner's handover
    /// buffers; every other rank gets empty rings. The send communicator comes later, with
    /// `attach_send_comm`.
    pub(super) fn new<R: PipelineStage>(
        sess: &Session,
        runner: &R,
        rank: usize,
        tp_size: usize,
        pp_stage: usize,
        pp_size: usize,
    ) -> Result<Self> {
        let stream = sess.compute_stream();
        let ingress = ingress_lanes(runner);
        let egress = egress_lanes(runner);
        ensure_equal_lane_tokens("ingress", &ingress)?;
        ensure_equal_lane_tokens("egress", &egress)?;
        let rings_here = rank == 0 && pp_size > 1;
        let alloc_ring = |present: bool,
                          bytes_per_token: usize,
                          capacity: usize|
         -> Result<[DeviceBuffer; PP_RING_SLOTS]> {
            if rings_here && present {
                let slot_bytes = handover_ring_slot_bytes(bytes_per_token, capacity);
                Ok([
                    sess.alloc_zeroed(slot_bytes, stream)?,
                    sess.alloc_zeroed(slot_bytes, stream)?,
                ])
            } else {
                Ok([sess.alloc_buffer(0)?, sess.alloc_buffer(0)?])
            }
        };
        let recv_ring = alloc_ring(
            !ingress.is_empty(),
            total_bytes_per_token(&ingress),
            total_capacity(&ingress),
        )?;
        let send_ring = alloc_ring(
            !egress.is_empty(),
            total_bytes_per_token(&egress),
            total_capacity(&egress),
        )?;
        Ok(Self {
            send_comm: None,
            recv_ring,
            send_ring,
            ingress,
            egress,
            rank,
            tp_size,
            pp_stage,
            pp_size,
        })
    }

    /// Hands the transport the communicator to the next stage once the stage's init succeeded: a
    /// failed init then never owns it, and destroying a link communicator blocks until the peer
    /// stage destroys its end too, which would swallow the init error.
    pub(super) fn attach_send_comm(&mut self, send_comm: Option<Comm>) {
        self.send_comm = send_comm;
    }

    /// Rank-0 receive ring slots, the fixed graph-ingress buffers with their bytes per token, the
    /// per-slot capacity in bytes and the handover bytes per token, for the dedicated IB receiver
    /// thread.
    pub(super) fn recv_ring_info(&self) -> RecvRingInfo {
        let slot_bytes = self.recv_ring[0].len().min(self.recv_ring[1].len());
        (
            [
                DeviceMutPtr::from_buf(&self.recv_ring[0]),
                DeviceMutPtr::from_buf(&self.recv_ring[1]),
            ],
            self.ingress
                .iter()
                .map(|lane| (lane.buffer, lane.bytes_per_token))
                .collect(),
            slot_bytes,
            total_bytes_per_token(&self.ingress),
        )
    }

    /// Bytes of the message of `num_tokens` tokens to the next stage, aux runs included. The receiver
    /// counts the same bytes (`recv_ring_info`): the send gate opens by them, so a count that leaves
    /// out a run makes the receiver wait for a readiness token that is never sent.
    pub(super) fn send_nbytes(&self, num_tokens: i32) -> usize {
        num_tokens.max(0) as usize * total_bytes_per_token(&self.egress)
    }

    /// Copies the received message of rank-0 ring slot `slot` into the fixed graph-ingress
    /// buffers on `stream` (~0.5-2 us HBM D2D per run).
    pub(super) fn stage_recv_slot_to_graph<R: PipelineStage>(
        &self,
        runner: &R,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if runner.is_first_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.rank != 0 {
            return Ok(());
        }
        let ring_buf = &self.recv_ring[slot % PP_RING_SLOTS];
        let ring = DevicePtr::from_buf(ring_buf);
        let total = num_tokens as usize * total_bytes_per_token(&self.ingress);
        if total == 0 {
            return Ok(());
        }
        if total > ring_buf.len() {
            bail!(
                "PP stage {} received {total} bytes, more than a ring slot of {}",
                self.pp_stage,
                ring_buf.len()
            );
        }
        for (lane, offset, bytes) in message_runs(&self.ingress, num_tokens as usize) {
            if bytes > lane.capacity {
                bail!(
                    "PP stage {} received a run of {bytes} bytes for a lane of {}",
                    self.pp_stage,
                    lane.capacity
                );
            }
            ops_mem::memcpy_d2d_async(lane.buffer, ring.byte_add(offset), bytes, stream)?;
        }
        Ok(())
    }

    /// Broadcasts the received graph-ingress buffers from TP rank 0 to the other TP ranks.
    pub(super) fn broadcast_recv_tp<R: PipelineStage>(
        &self,
        runner: &R,
        tp_comm: Option<&Comm>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if runner.is_first_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.tp_size <= 1 {
            return Ok(());
        }
        let tp_comm = require_comm(tp_comm, "PP broadcast_recv_tp")?;
        for (lane, _, bytes) in message_runs(&self.ingress, num_tokens as usize) {
            ops_comm::broadcast(tp_comm, lane.buffer, bytes, 0, stream)?;
        }
        Ok(())
    }

    /// Copies the fixed graph-egress buffers into rank-0 send ring slot `slot` on `stream` so the
    /// compute stream can start the next micro-batch without waiting for the send; `false` when
    /// nothing was staged (the message does not fit the ring, so it goes straight from the lanes).
    pub(super) fn stage_graph_to_send_slot<R: PipelineStage>(
        &self,
        runner: &R,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        if runner.is_last_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.rank != 0 {
            return Ok(false);
        }
        let ring_buf = &self.send_ring[slot % PP_RING_SLOTS];
        let total = self.send_nbytes(num_tokens);
        let fits_lanes = message_runs(&self.egress, num_tokens as usize)
            .all(|(lane, _, bytes)| bytes <= lane.capacity);
        if total == 0 || total > ring_buf.len() || !fits_lanes {
            return Ok(false);
        }
        let ring = DeviceMutPtr::from_buf(ring_buf);
        for (lane, offset, bytes) in message_runs(&self.egress, num_tokens as usize) {
            ops_mem::memcpy_d2d_async(ring.byte_add(offset), lane.buffer, bytes, stream)?;
        }
        Ok(true)
    }

    /// Sends rank-0 send ring slot `slot` to the downstream stage.
    pub(super) fn send_ring_slot<R: PipelineStage>(
        &self,
        runner: &R,
        slot: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if runner.is_last_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.rank != 0 {
            return Ok(());
        }
        let nbytes = self.send_nbytes(num_tokens);
        ops_comm::send(
            self.require_send_comm()?,
            DevicePtr::from_buf(&self.send_ring[slot % PP_RING_SLOTS]),
            nbytes,
            PP_LINK_SEND_PEER,
            stream,
        )
    }

    /// Sends the fixed graph-egress buffers from rank 0 to the downstream stage, run by run.
    pub(super) fn send_graph_egress<R: PipelineStage>(
        &self,
        runner: &R,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if runner.is_last_stage() || self.pp_size <= 1 || num_tokens <= 0 || self.rank != 0 {
            return Ok(());
        }
        for (lane, _, bytes) in message_runs(&self.egress, num_tokens as usize) {
            ops_comm::send(
                self.require_send_comm()?,
                lane.buffer,
                bytes,
                PP_LINK_SEND_PEER,
                stream,
            )?;
        }
        Ok(())
    }

    fn require_send_comm(&self) -> Result<&Comm> {
        self.send_comm.as_ref().ok_or_else(|| {
            anyhow::anyhow!("PP stage {} rank 0 missing pp_send_comm", self.pp_stage)
        })
    }
}
