// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — The one allocation of a stage's scratch, cut into views at the offsets of the
// planner's `ScratchLayout` (`onecat-plan/src/scratch_layout.rs`).

use std::sync::Arc;

use anyhow::Result;
use onecat_ops::{DeviceBuffer, DeviceView, Session};
use onecat_plan::{PersistentScratch, ScratchLayout, ScratchSlot};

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

    /// An arena for one block on its own (tests, tools): `declare` places the block's buffers,
    /// all persistent, and returns what the block cuts its views from.
    pub fn standalone<S>(
        sess: &Session,
        declare: impl FnOnce(&mut dyn FnMut(&'static str, usize) -> ScratchSlot) -> S,
    ) -> Result<(Self, S)> {
        let mut persistent = PersistentScratch::new();
        let slots = declare(&mut |name, bytes| persistent.place(name, bytes));
        let arena = Self::alloc(sess, &persistent.into_phases().finish())?;
        Ok((arena, slots))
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
        self.whole
            .sub(0, keep_start as usize)?
            .memset(value, stream)?;
        let rest = self.whole.len() - keep_end as usize;
        self.whole
            .sub(keep_end as usize, rest)?
            .memset(value, stream)
    }
}
