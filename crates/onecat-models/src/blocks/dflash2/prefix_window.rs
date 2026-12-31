// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The part of a sliding-window drafter's KV ring that belongs to a sequence, and its copies in host
// memory next to the target's prefix snapshots.
//
// A prefix hit skips the target forward of the cached tokens, and with it the taps the drafter's KV
// is made of. A snapshot therefore carries the ring of its sequence (`PrefixWindows`), and a ring
// slot knows which of its rows the running sequence owns (`RowSpan`), so that a round never attends
// to what an earlier sequence left in the slot.

use std::sync::{Mutex, MutexGuard};

use anyhow::{Context, Result, anyhow, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, Event, HostMutPtr, HostPtr, OnecatKvCodec, OnecatStream, PinnedBuf,
    Session,
};
use onecat_plan::{DRAFT_WINDOW_HEADER_BYTES, DraftRingLayout};

use super::DFlash2Shared;

/// The positions `[from, end)` a sequence wrote into its ring slot, or got back with a snapshot.
/// Older positions than the ring holds count as well: the drafter's window hides them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RowSpan {
    from: usize,
    end: usize,
}

impl RowSpan {
    /// Positions `[first, end)` were written. Rows that do not continue the span start a new one:
    /// what lies between was never written by this sequence.
    pub fn commit(&mut self, first: usize, end: usize) {
        if first < self.from || first > self.end {
            self.from = first;
        }
        self.end = end;
    }

    /// A round starts at `anchor`: committed rows from there on are those of rejected drafts. Rows
    /// that end before it leave none the round may read.
    pub fn settle(&mut self, anchor: usize) {
        if self.end < anchor {
            self.from = anchor;
        }
        self.from = self.from.min(anchor);
        self.end = anchor;
    }

    /// Logical pages at the start of the page table that a round from `anchor` must not see. 0
    /// when the window hides everything older than the span by itself. The page of the anchor
    /// always stays: the round writes into it. A snapshot covers whole KV blocks, so the span behind a
    /// hit starts on a page and that page holds nothing foreign either.
    pub fn hidden_pages(&self, layout: DraftRingLayout, anchor: usize) -> usize {
        if self.from <= anchor.saturating_sub(layout.window - 1) {
            return 0;
        }
        self.from.div_ceil(layout.page).min(anchor / layout.page)
    }

    fn to_header(self) -> [u8; DRAFT_WINDOW_HEADER_BYTES] {
        let mut header = [0; DRAFT_WINDOW_HEADER_BYTES];
        let (from, end) = header.split_at_mut(DRAFT_WINDOW_HEADER_BYTES / 2);
        from.copy_from_slice(&(self.from as u64).to_le_bytes());
        end.copy_from_slice(&(self.end as u64).to_le_bytes());
        header
    }

    fn from_header(header: &[u8]) -> Result<Self> {
        let (from, end) = header.split_at(DRAFT_WINDOW_HEADER_BYTES / 2);
        Ok(Self {
            from: u64::from_le_bytes(from.try_into()?) as usize,
            end: u64::from_le_bytes(end.try_into()?) as usize,
        })
    }
}

struct SavedWindow {
    rows: RowSpan,
    ring: PinnedBuf<u8>,
    /// The last copy between `ring` and the card; the host touches `ring` only after it.
    copied: Event,
}

/// The rings of the sequences behind the target's prefix snapshots, one host buffer per snapshot
/// slot of the card: the drafter's share of a snapshot takes no VRAM.
pub struct PrefixWindows {
    /// Bytes of one ring slot in one K or V buffer.
    part_bytes: usize,
    ring_bytes: usize,
    windows: Vec<Mutex<SavedWindow>>,
}

impl PrefixWindows {
    pub fn new(
        sess: &Session,
        shared: &DFlash2Shared,
        layout: DraftRingLayout,
        snapshots: usize,
    ) -> Result<Self> {
        // One buffer is `blocks` pages of rows; a quantized codec keeps its scales behind them.
        ensure!(
            shared.kv_codec == OnecatKvCodec::ONECAT_KV_FP16
                && shared.df_kv_bytes.is_multiple_of(layout.blocks()),
            "a drafter KV of {} bytes is no ring of {} FP16 pages",
            shared.df_kv_bytes,
            layout.blocks()
        );
        let part_bytes = shared.df_kv_bytes / layout.blocks() * layout.pages;
        let ring_bytes = part_bytes * (shared.k_caches.len() + shared.v_caches.len());
        let windows = (0..snapshots)
            .map(|_| {
                Ok(Mutex::new(SavedWindow {
                    rows: RowSpan::default(),
                    ring: PinnedBuf::prefaulted(sess.device_id(), ring_bytes)?,
                    copied: Event::new(sess, false)?,
                }))
            })
            .collect::<Result<_>>()
            .context("pinning the drafter windows of the prefix snapshots")?;
        Ok(Self {
            part_bytes,
            ring_bytes,
            windows,
        })
    }

    /// Bytes of one window in the host tier: its span and the ring.
    pub fn host_bytes(&self) -> usize {
        DRAFT_WINDOW_HEADER_BYTES + self.ring_bytes
    }

    fn window(&self, snapshot: usize) -> Result<MutexGuard<'_, SavedWindow>> {
        self.windows
            .get(snapshot)
            .with_context(|| format!("no drafter window for snapshot slot {snapshot}"))?
            .lock()
            .map_err(|_| anyhow!("drafter window {snapshot} poisoned"))
    }

    /// The snapshot is overwritten by one whose window is not saved (yet).
    pub fn forget(&self, snapshot: usize) -> Result<()> {
        self.window(snapshot)?.rows = RowSpan::default();
        Ok(())
    }

    /// Copies ring slot `slot`, which holds `rows`, into the window of `snapshot`.
    pub fn save(
        &self,
        shared: &DFlash2Shared,
        slot: usize,
        rows: RowSpan,
        snapshot: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let mut window = self.window(snapshot)?;
        window.rows = rows;
        let host = window.ring.as_host_mut_ptr();
        for (i, cache) in shared.k_caches.iter().chain(&shared.v_caches).enumerate() {
            ops_mem::memcpy_d2h_host_async(
                host.byte_add(i * self.part_bytes),
                DevicePtr::from_buf_offset(cache, slot * self.part_bytes),
                self.part_bytes,
                stream,
            )?;
        }
        window.copied.record(stream)?;
        Ok(())
    }

    /// Copies the window of `snapshot` into ring slot `slot` and returns the rows it holds.
    pub fn restore(
        &self,
        shared: &DFlash2Shared,
        snapshot: usize,
        slot: usize,
        stream: OnecatStream,
    ) -> Result<RowSpan> {
        let window = self.window(snapshot)?;
        if window.rows == RowSpan::default() {
            return Ok(window.rows);
        }
        let host = window.ring.as_host_ptr();
        for (i, cache) in shared.k_caches.iter().chain(&shared.v_caches).enumerate() {
            ops_mem::memcpy_h2d_host_async(
                DeviceMutPtr::from_buf_offset(cache, slot * self.part_bytes),
                host.byte_add(i * self.part_bytes),
                self.part_bytes,
                stream,
            )?;
        }
        window.copied.record(stream)?;
        Ok(window.rows)
    }

    /// Writes the window of `snapshot` to `dst` (`host_bytes` long). Only the host reads and
    /// writes this part of a snapshot in the host tier, so the call order is the order of the copies.
    /// Waits on the host for the copy from the card into the window if that is still running.
    pub fn demote(&self, snapshot: usize, dst: HostMutPtr) -> Result<()> {
        let window = self.window(snapshot)?;
        dst.copy_from_slice(&window.rows.to_header());
        if window.rows != RowSpan::default() {
            window.copied.sync()?;
            dst.byte_add(DRAFT_WINDOW_HEADER_BYTES)
                .copy_from_slice(&window.ring[..]);
        }
        Ok(())
    }

    /// Reads the window of `snapshot` back from `src`, where `demote` wrote it.
    pub fn promote(&self, src: HostPtr, snapshot: usize) -> Result<()> {
        let mut window = self.window(snapshot)?;
        window.rows = RowSpan::from_header(src.as_slice(DRAFT_WINDOW_HEADER_BYTES))?;
        if window.rows != RowSpan::default() {
            window.copied.sync()?;
            window.ring.copy_from_slice(
                src.byte_add(DRAFT_WINDOW_HEADER_BYTES)
                    .as_slice(self.ring_bytes),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "prefix_window_tests.rs"]
mod tests;
