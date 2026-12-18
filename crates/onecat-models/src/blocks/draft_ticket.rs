// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Async device-to-host handle of one speculative draft round.

use std::sync::{Arc, Mutex};

use anyhow::Result;
use onecat_ops::{Event, PinnedBuf};

use crate::PP_RING_SLOTS;

/// One slot of the draft device-to-host ring: the completion event and the pinned destinations.
pub(crate) struct DraftD2hSlot {
    pub(crate) ev_d2h_done: Event,
    pub(crate) h_buf: PinnedBuf<i32>,
    pub(crate) h_vtoks: PinnedBuf<i32>,
}

pub(crate) struct DraftD2hRing {
    pub(crate) slots: [Mutex<DraftD2hSlot>; PP_RING_SLOTS],
}

/// Async rank-0 handle returned by a draft enqueue so the final stage's reply thread waits for the
/// `copy_stream` device-to-host copy while rank 0 immediately submits the next micro-batch onto
/// `compute_stream`.
pub struct DraftTicket {
    pub(crate) slot: usize,
    pub(crate) actual_b: usize,
    pub(crate) eff_steps: usize,
    /// Draft tokens of a full block; shorter rounds are zero-padded to it per sequence.
    pub(crate) block_size: usize,
    pub(crate) vtoks_len: usize,
    pub(crate) ring: Arc<DraftD2hRing>,
}

impl DraftTicket {
    /// Blocks until the queued `copy_stream` copy completes and returns `(vtoks, [actual_b * block_size] drafts)`.
    pub fn finish_with_vtoks(self) -> Result<(Vec<i32>, Vec<i32>)> {
        if self.actual_b == 0 || self.eff_steps == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let guard = self.ring.slots[self.slot % PP_RING_SLOTS]
            .lock()
            .map_err(|_| anyhow::anyhow!("DraftTicket slot mutex poisoned"))?;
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
