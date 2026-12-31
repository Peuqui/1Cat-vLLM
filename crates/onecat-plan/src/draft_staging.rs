// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The KV blocks a speculating pipeline keeps back for the drafts of its sequences.

/// Number of reserved physical staging blocks per sequence slot (multiple of DCP=4 so each slot
/// owns 2 staging blocks per DCP shard for zero-broadcast local copy on 16-token boundary crossings).
pub const STAGING_BLOCKS_PER_SLOT: usize = 8;

/// Sequence slots of a pipeline that serves `sequences` at once, each with its staging blocks.
pub fn draft_staging_slots(sequences: usize) -> usize {
    sequences.max(16) + 2
}

/// Blocks the coordinator takes off the pool for the drafts of `sequences` sequences.
pub(crate) fn draft_staging_blocks(sequences: usize) -> usize {
    draft_staging_slots(sequences) * STAGING_BLOCKS_PER_SLOT
}
