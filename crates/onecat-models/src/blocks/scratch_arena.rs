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
}
