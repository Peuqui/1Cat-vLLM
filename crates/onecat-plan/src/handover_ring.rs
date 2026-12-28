// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The transfer rings of the handover between two pipeline stages: the one size of the engine's
//! rings and of a planner that budgets them.

/// Depth of the double-buffered receive and send rings between the stages.
pub const PP_RING_SLOTS: usize = 2;

/// Largest PP micro-batch (tokens) handed over asynchronously through the transfer rings; larger
/// steps are chunked by the prefill pipe or handed over eagerly through the fixed graph buffers.
pub const PP_ASYNC_MAX_TOKENS: usize = 4096;

/// Bytes of one transfer-ring slot: a full async micro-batch (`PP_ASYNC_MAX_TOKENS` tokens) of
/// `bytes_per_token`, capped by the fixed graph buffer `buffer_capacity` it is copied from or into.
/// Shared by the engine's rings and by models that reserve VRAM for them before sizing their KV pool.
pub fn handover_ring_slot_bytes(bytes_per_token: usize, buffer_capacity: usize) -> usize {
    (PP_ASYNC_MAX_TOKENS * bytes_per_token).min(buffer_capacity)
}
