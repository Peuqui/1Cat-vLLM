// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Async device-to-host handle of one speculative draft round.

use std::sync::Arc;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, Event, OnecatStream, PinnedBuf, Session};

use super::{SlotClaim, SlotRing};

/// One slot of the draft device-to-host ring: the completion event and the pinned destinations.
pub(crate) struct DraftD2hSlot {
    pub(crate) ev_d2h_done: Event,
    pub(crate) h_buf: PinnedBuf<i32>,
    pub(crate) h_vtoks: PinnedBuf<i32>,
}

/// The destinations of the draft rounds whose drafts are not read yet. Such rounds carry different
/// sequences, so a drafter holds one slot per sequence it can serve.
pub(crate) type DraftD2hRing = SlotRing<DraftD2hSlot>;

impl DraftD2hRing {
    pub(crate) fn alloc(
        sess: &Session,
        slots: usize,
        max_drafts: usize,
        max_vtoks: usize,
    ) -> Result<Arc<Self>> {
        let slots = (0..slots)
            .map(|_| {
                Ok(DraftD2hSlot {
                    ev_d2h_done: Event::new(sess, false)?,
                    h_buf: PinnedBuf::filled(max_drafts, 0i32)?,
                    h_vtoks: PinnedBuf::filled(max_vtoks, 0i32)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self::new(slots))
    }
}

/// Async rank-0 handle returned by a draft enqueue so the final stage's reply thread waits for the
/// `copy_stream` device-to-host copy while rank 0 immediately submits the next micro-batch onto
/// `compute_stream`.
pub struct DraftTicket {
    /// The ring slot the round's copy writes, this ticket's until it is dropped.
    pub(crate) slot: SlotClaim<DraftD2hSlot>,
    pub(crate) actual_b: usize,
    pub(crate) eff_steps: usize,
    /// Draft tokens of a full block; shorter rounds are zero-padded to it per sequence.
    pub(crate) block_size: usize,
    pub(crate) vtoks_len: usize,
}

impl DraftTicket {
    /// Queues non-blocking `copy_stream` D2H of `[actual_b * eff_steps]` draft IDs into a free slot
    /// of `ring` and returns a live `DraftTicket` (zero host `stream_sync`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_draft_d2h(
        ring: &Arc<DraftD2hRing>,
        d_draft_out: &DeviceBuffer,
        ev_compute: &Event,
        ev_prev_d2h: &Event,
        actual_b: usize,
        eff_steps: usize,
        block_size: usize,
        compute_stream: OnecatStream,
        copy_stream: OnecatStream,
    ) -> Result<Self> {
        let slot = ring.claim()?;
        let out_n = actual_b * eff_steps;
        let use_copy = !copy_stream.is_null() && copy_stream != compute_stream;
        let d2h_stream = if use_copy {
            ev_compute.record(compute_stream)?;
            copy_stream
        } else {
            compute_stream
        };
        {
            let mut guard = slot.lock()?;
            if use_copy {
                ops_mem::stream_wait_event(d2h_stream, ev_compute)?;
            }
            if out_n > 0 {
                let copy_n = out_n.min(guard.h_buf.len());
                d_draft_out.copy_to_host_slice(&mut guard.h_buf[..copy_n], d2h_stream)?;
            }
            guard.ev_d2h_done.record(d2h_stream)?;
            ev_prev_d2h.record(d2h_stream)?;
        }
        Ok(Self {
            slot,
            actual_b,
            eff_steps,
            block_size,
            vtoks_len: 0,
        })
    }

    /// Blocks until the queued `copy_stream` copy completes and returns `(vtoks, [actual_b * block_size] drafts)`.
    pub fn finish_with_vtoks(self) -> Result<(Vec<i32>, Vec<i32>)> {
        if self.actual_b == 0 || self.eff_steps == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let guard = self.slot.lock()?;
        guard.ev_d2h_done.sync()?;
        let vtoks = if self.vtoks_len > 0 {
            guard.h_vtoks[..self.vtoks_len].to_vec()
        } else {
            Vec::new()
        };
        let h = &guard.h_buf;
        let block = self.block_size;
        let drafts = if self.eff_steps >= block {
            h[..self.actual_b * block].to_vec()
        } else {
            let mut out = vec![0i32; self.actual_b * block];
            for s in 0..self.actual_b {
                out[s * block..s * block + self.eff_steps]
                    .copy_from_slice(&h[s * self.eff_steps..(s + 1) * self.eff_steps]);
            }
            out
        };
        Ok((vtoks, drafts))
    }

    /// Blocks until the queued `copy_stream` copy completes and returns `[actual_b * block_size]` draft IDs.
    pub fn finish(self) -> Result<Vec<i32>> {
        Ok(self.finish_with_vtoks()?.1)
    }
}
