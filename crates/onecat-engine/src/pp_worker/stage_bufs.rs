// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Buffers and CUDA event state one rank of a PP stage owns.

use anyhow::Result;
use onecat_models::PP_RING_SLOTS;
use onecat_ops::{DeviceBuffer, Event, PinnedBuf, Session};

use super::ib_ring::PpRingSlotTracker;
use super::radix_sync::StageRadixReplica;

pub(super) struct PinnedI32Buf {
    buf: PinnedBuf<i32>,
    pub(super) len: usize,
}

impl PinnedI32Buf {
    pub(super) fn new_zeroed(len: usize) -> Result<Self> {
        let len = len.max(1);
        let buf = PinnedBuf::zeroed(len)?;
        Ok(Self { buf, len })
    }

    #[inline]
    #[allow(dead_code)]
    pub(super) fn as_slice(&self) -> &[i32] {
        self.buf.as_slice()
    }

    #[inline]
    pub(super) fn as_mut_slice(&mut self) -> &mut [i32] {
        self.buf.as_mut_slice()
    }
}

pub(super) struct StageSamplerBufs {
    pub(super) d_out_tokens: DeviceBuffer,
    pub(super) h_out_tokens: PinnedI32Buf,
}

/// Per-rank CUDA event & double-buffered `[2]` ring handoff state:
/// - `pp_recv_stream` (owned by `PpIbRecvWorker`) overlaps IB recv of micro-batch `m+1`
/// - `compute_stream` computes micro-batch `m`
/// - `pp_send_stream` (owned by Rank 0) overlaps IB send of micro-batch `m-1`
/// - Stage 3 overlaps `ctx_commit` on `compute_stream` with `copy_stream` verify-token D2H!
pub(super) struct StageAsyncState {
    pub(super) ev_prep_done: Event,
    pub(super) ev_verify_done: Event,
    pub(super) ev_vtoks_ready: Event,
    pub(super) ev_compute_done: [Event; PP_RING_SLOTS],
    pub(super) ev_send_done: [Event; PP_RING_SLOTS],
    pub(super) ring_tracker: PpRingSlotTracker,
    pub(super) prep_pending: bool,
    /// Lockstep replicated KV/MLA RadixCache metadata updated from piggybacked `PrefixControlDelta`.
    pub(super) radix_replica: StageRadixReplica,
}

pub(super) fn new_stage_async_state(sess: &Session) -> Result<StageAsyncState> {
    Ok(StageAsyncState {
        ev_prep_done: Event::new(sess, false)?,
        ev_verify_done: Event::new(sess, false)?,
        ev_vtoks_ready: Event::new(sess, false)?,
        ev_compute_done: [Event::new(sess, false)?, Event::new(sess, false)?],
        ev_send_done: [Event::new(sess, false)?, Event::new(sess, false)?],
        ring_tracker: PpRingSlotTracker::default(),
        prep_pending: false,
        radix_replica: StageRadixReplica::default(),
    })
}
