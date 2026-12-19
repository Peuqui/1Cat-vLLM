// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Draft-only sliding KV. Keep logical positions absolute for RoPE, masking and split-K.
use crate::{MtpRoundInput, StepInput};
use anyhow::{Result, ensure};
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, PinnedBuf, Session};
use onecat_plan::DraftRingLayout;

/// Page layout of the draft ring (`onecat_plan::DraftRingLayout`, shared with the planner).
pub(super) type Layout = DraftRingLayout;

/// Token slots of a prefill chunk: only the last `window` positions of each sequence are written.
fn prefill_slots(
    layout: Layout,
    input: &StepInput,
    pool: &crate::blocks::HybridGdnPool,
    active: usize,
    slots: &mut [i32],
) -> Result<()> {
    slots.fill(-1);
    for i in 0..input.num_seqs as usize {
        let slot = active_slot(input, i, pool, active)?;
        let start = input.query_start_loc[i] as usize;
        let end = input.query_start_loc[i + 1] as usize;
        let len = input.seq_lens[i] as usize;
        ensure!(
            slot < layout.slots && start <= end && end <= slots.len() && len >= end - start,
            "invalid draft prefill range"
        );
        // Never let multiple CTAs race for the same slot in a long chunk.
        let count = (end - start).min(layout.window);
        for (j, x) in slots[end - count..end].iter_mut().enumerate() {
            *x = layout.token(slot, len - count + j);
        }
    }
    Ok(())
}

pub(super) struct Ring {
    pub layout: Layout,
    active: usize,
    parts: [(usize, usize); 2],
    pub table: DeviceBuffer,
    host: PinnedBuf<i32>,
    prefill_device: DeviceBuffer,
    prefill_host: PinnedBuf<i32>,
}
impl Ring {
    pub fn alloc(
        sess: &Session,
        layout: Layout,
        active: usize,
        parts: [(usize, usize); 2],
        entries: usize,
        tokens: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        Ok(Self {
            layout,
            active,
            parts,
            table: sess.alloc_zeroed(entries * 4, stream)?,
            host: PinnedBuf::filled(entries, layout.dummy())?,
            prefill_device: sess.alloc_buffer(tokens * 4)?,
            prefill_host: PinnedBuf::filled(tokens, -1)?,
        })
    }
    pub fn prefill(
        &mut self,
        input: &StepInput,
        pool: &crate::blocks::HybridGdnPool,
        active: usize,
        stream: OnecatStream,
    ) -> Result<DevicePtr> {
        let host = &mut self.prefill_host[..input.num_tokens as usize];
        prefill_slots(self.layout, input, pool, active, host)?;
        self.prefill_device.copy_from_host_slice(host, stream)?;
        Ok(DevicePtr::from_buf(&self.prefill_device))
    }

    pub fn draft(
        &mut self,
        round: Option<&MtpRoundInput>,
        stride: usize,
        k1: usize,
        slots: &mut [i32],
        stream: OnecatStream,
    ) -> Result<()> {
        let l = self.layout;
        for (i, row) in slots.chunks_exact_mut(k1).enumerate() {
            let (lo, hi) = if let Some(r) = round.filter(|r| i < r.num_seqs as usize) {
                let slot = r.mtp_seq_slots[i] as usize;
                let p = r.base_kv_lens[i] as usize;
                ensure!(
                    slot < self.active && p <= i32::MAX as usize && k1 <= l.page,
                    "invalid draft ring row"
                );
                let lo = p.saturating_sub(l.window - 1) / l.page;
                let hi = (p + k1).div_ceil(l.page);
                ensure!(
                    hi <= stride && hi - lo <= l.pages,
                    "draft window exceeds page table"
                );
                for b in lo..hi {
                    self.host[i * stride + b] = l.block(slot, b);
                }
                for (j, x) in row.iter_mut().enumerate() {
                    *x = l.token(slot, p + j);
                }
                (lo, hi)
            } else {
                self.host[i * stride] = l.dummy();
                for (j, x) in row.iter_mut().enumerate() {
                    *x = l.dummy() * l.page as i32 + j as i32;
                }
                (0, 1)
            };
            let start = i * stride + lo;
            onecat_ops::mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from_buf_offset(&self.table, start * 4),
                &self.host[start..i * stride + hi],
                stream,
            )?;
        }
        Ok(())
    }
}

use super::{Qwen4MoeRank, types::Qwen4DFlash2Shared};
use crate::blocks::HybridGdnPool;
use onecat_ops::{HostMutPtr, HostPtr, mem};

fn physical(pool: &HybridGdnPool, slot: i32) -> Result<usize> {
    let phys = pool.translate_slot(slot) as usize;
    ensure!(
        phys < pool.phys_total_slots,
        "unmapped draft checkpoint slot"
    );
    Ok(phys)
}

// Even a request without speculation can seed a later speculative prefix hit.
fn active_slot(input: &StepInput, i: usize, pool: &HybridGdnPool, active: usize) -> Result<usize> {
    let slot = input.mtp_seq_slots.get(i).copied().unwrap_or(-1);
    if slot < 0 {
        return Ok(active + physical(pool, input.state_slots[i])?);
    }
    ensure!((slot as usize) < active, "bad active draft slot");
    Ok(slot as usize)
}

impl Ring {
    fn bytes(&self, s: &Qwen4DFlash2Shared) -> usize {
        self.layout.pages * (self.parts[0].1 + self.parts[1].1) * 2 * s.num_layers
    }
    fn visit(
        &self,
        s: &Qwen4DFlash2Shared,
        mut op: impl FnMut(&DeviceBuffer, usize, usize) -> Result<()>,
    ) -> Result<()> {
        for buf in s.k_caches.iter().chain(&s.v_caches) {
            for (off, width) in self.parts {
                if width > 0 {
                    let bytes = width * self.layout.pages;
                    ensure!(
                        off + bytes * self.layout.slots <= buf.len(),
                        "draft checkpoint layout"
                    );
                    op(buf, off, bytes)?;
                }
            }
        }
        Ok(())
    }

    pub fn sync_prefix(
        &self,
        s: &Qwen4DFlash2Shared,
        pool: &HybridGdnPool,
        input: &StepInput,
        copies: &[(i32, i32)],
        restore: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if restore {
            // No stale bytes from an earlier owner may enter a short disk snapshot.
            for (i, &slot) in input.state_slots.iter().enumerate() {
                if input.reset_state_slots.contains(&slot) {
                    let dst = active_slot(input, i, pool, self.active)?;
                    ensure!(dst < self.layout.slots, "draft reset exceeds ring");
                    self.visit(s, |buf, off, n| {
                        mem::memset_async(
                            DeviceMutPtr::from_buf_offset(buf, off + dst * n),
                            0,
                            n,
                            stream,
                        )
                    })?;
                }
            }
        }
        for &(a, b) in copies {
            let (prefix, seq) = if restore { (a, b) } else { (b, a) };
            let i = input
                .state_slots
                .iter()
                .position(|&v| v == seq)
                .ok_or_else(|| anyhow::anyhow!("missing draft checkpoint row"))?;
            let live = active_slot(input, i, pool, self.active)?;
            let saved = self.active + physical(pool, prefix)?;
            ensure!(
                live < self.layout.slots && saved < self.layout.slots && live != saved,
                "draft prefix slot collision"
            );
            let (src, dst) = if restore {
                (saved, live)
            } else {
                (live, saved)
            };
            self.visit(s, |buf, off, n| {
                mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(buf, off + dst * n),
                    DevicePtr::from_buf_offset(buf, off + src * n),
                    n,
                    stream,
                )
            })?;
        }
        Ok(())
    }
}
impl Qwen4MoeRank {
    pub(super) fn draft_snapshot_bytes(&self) -> usize {
        self.dflash2
            .as_ref()
            .map_or(0, |df| df.ring.as_ref().map_or(0, |r| r.bytes(&df.shared)))
    }
    pub(super) fn draft_host_copy(
        &self,
        slot: usize,
        total: usize,
        dst: Option<HostMutPtr>,
        src: Option<HostPtr>,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(df) = &self.dflash2 else {
            return Ok(());
        };
        let Some(r) = &df.ring else { return Ok(()) };
        let idx = r.active + physical(&self.shared.gdn_pool, slot as i32)?;
        ensure!(idx < r.layout.slots, "draft host slot outside ring");
        let mut host = total - r.bytes(&df.shared);
        r.visit(&df.shared, |buf, off, n| {
            ensure!(host + n <= total, "short draft checkpoint");
            if let Some(d) = dst {
                mem::memcpy_d2h_host_async(
                    d.byte_add(host),
                    DevicePtr::from_buf_offset(buf, off + idx * n),
                    n,
                    stream,
                )?;
            } else if let Some(p) = src {
                mem::memcpy_h2d_host_async(
                    DeviceMutPtr::from_buf_offset(buf, off + idx * n),
                    p.byte_add(host),
                    n,
                    stream,
                )?;
            }
            host += n;
            Ok(())
        })?;
        ensure!(host == total, "incomplete draft checkpoint");
        Ok(())
    }
}
