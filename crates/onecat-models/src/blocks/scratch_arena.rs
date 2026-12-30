// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The one allocation of a stage's scratch, cut into views at the offsets of the
// planner's `ScratchLayout` (`onecat-plan/src/scratch_layout.rs`).

use std::sync::Arc;

use anyhow::Result;
use onecat_ops::{DeviceBuffer, DeviceView, Session};
use onecat_plan::{ScratchLayout, ScratchSlot};

/// A scratch allocation and its layout.
pub struct ScratchArena {
    whole: DeviceView,
}

impl ScratchArena {
    /// Allocates `layout.total()` bytes.
    pub fn alloc(sess: &Session, layout: &ScratchLayout) -> Result<Self> {
        let buffer: DeviceBuffer = sess.alloc_buffer(layout.total())?;
        Ok(Self {
            whole: DeviceView::of(Arc::new(buffer)),
        })
    }

    /// The buffer at `slot`. The views of one allocation overlap where the layout lets phases
    /// share memory; they keep the allocation alive after the arena is dropped.
    pub fn view(&self, slot: ScratchSlot) -> Result<DeviceView> {
        self.whole.sub(slot.offset, slot.bytes)
    }

    /// Bytes of the allocation.
    #[cfg(test)]
    pub fn allocated_bytes(&self) -> usize {
        self.whole.len()
    }

    /// Sets every byte of the allocation to `value` except the range of `keep` (a view of this
    /// arena), to show that nothing reads memory it did not write first.
    #[cfg(test)]
    pub fn fill_except(
        &self,
        keep: &DeviceView,
        value: i32,
        stream: onecat_ops::OnecatStream,
    ) -> Result<()> {
        let keep_start = keep.ptr().as_u64() - self.whole.ptr().as_u64();
        let keep_end = keep_start + keep.len() as u64;
        let fill = |view: DeviceView| {
            onecat_ops::mem::memset_async(view.mut_ptr(), value, view.len(), stream)
        };
        fill(self.whole.sub(0, keep_start as usize)?)?;
        let rest = self.whole.len() - keep_end as usize;
        fill(self.whole.sub(keep_end as usize, rest)?)
    }
}
