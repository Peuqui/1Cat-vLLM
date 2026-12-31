// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The drafter's share of the GLM prefix snapshots: which window belongs to which state slot.

use anyhow::{Context, Result};
use onecat_ops::OnecatStream;

use super::Glm5Runner;
use crate::ModelRunner;
use crate::blocks::dflash2::prefix_window::PrefixWindows;

impl Glm5Runner {
    /// The drafter windows of the prefix snapshots; `None` without a drafter.
    pub(super) fn draft_windows(&self) -> Option<&PrefixWindows> {
        let draft = self.spec.as_ref()?.draft.as_ref()?;
        Some(&draft.windows)
    }

    /// Which snapshot the logical state slot `prefix` is, counted from the first.
    pub(super) fn snapshot_index(&self, prefix: i32) -> Result<usize> {
        usize::try_from(prefix - self.gdn_prefix_slot_start())
            .with_context(|| format!("state slot {prefix} holds no prefix snapshot"))
    }

    /// Copies the drafter's rows with a prefix snapshot, behind the target's own state: `(prefix,
    /// sequence)` before the hit's first context commit, `(sequence, prefix)` after the commit of
    /// the tokens the snapshot covers.
    pub(super) fn sync_draft_windows(
        &mut self,
        copies: &[(i32, i32)],
        restore: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if !self.has_drafter() {
            return Ok(());
        }
        for &(src, dst) in copies {
            let (prefix, sequence) = if restore { (src, dst) } else { (dst, src) };
            let ring_slot = self.ring_slot(sequence)?;
            let snapshot = self.snapshot_index(prefix)?;
            let draft = self.draft_mut()?;
            let shared = draft.engine.shared();
            if restore {
                draft.rows[ring_slot] = draft
                    .windows
                    .restore(&shared, snapshot, ring_slot, stream)?;
            } else {
                let rows = draft.rows[ring_slot];
                draft
                    .windows
                    .save(&shared, ring_slot, rows, snapshot, stream)?;
            }
        }
        Ok(())
    }
}
