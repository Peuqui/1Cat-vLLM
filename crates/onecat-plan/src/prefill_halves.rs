// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Sizes of the prefill micro-batch overlap that the planner and the runners share: how a step is
//! cut into its two halves, and what the second half takes besides a family's own scratch.

/// Rows of the first half are rounded down to this multiple (GDN chunk and cblock alignment).
pub const SPLIT_ROW_ALIGN: usize = 64;

/// Communicators whose copy path stages the all-reduces of a split: the main one (half A) and the
/// partner's (half B).
const SPLIT_COPY_PATH_COMMS: usize = 2;

/// Device memory of the session of half B alone, as `onecat_session_create` and the first GEMMs of
/// the session take it on the card: 44 MiB measured on V100 and on Quadro RTX 8000. It holds the
/// 32 MiB of cuBLAS workspace (`kCublasWorkspaceBytes`), the split-K scratch of tiny FP16 GEMMs
/// (128 KiB), the MLA top-k scratch of the compute stream (2.5 MiB) and what the handles and
/// streams of a session allocate themselves.
pub const PARTNER_SESSION_BYTES: usize = 44 << 20;

/// Device memory a stage build with a partner takes besides that session. The driver maps device
/// memory in steps of 2 MiB, and beside a second session the same allocations of the build can take
/// more of them: on the GLM-5.3-Flash pipeline stages of two cards the build took nothing more on
/// stage 1 (V100 and Quadro RTX 8000) and 4 MiB more on stage 2 (Quadro RTX 8000).
pub const PARTNER_BUILD_BYTES: usize = 4 << 20;

/// The all-reduces the copy path takes start at this size (`kCopyPathMinBytes` in
/// `csrc/core/comm/nvlink_copy_allreduce.cu`); smaller ones stay on the SM kernels.
const COPY_PATH_MIN_BYTES: usize = 1 << 20;

/// Whether both halves of every step of `min_tokens` rows or more reduce on the copy engines. In the
/// block sequence they must: an SM kernel that waits for its peer beside a collective kernel of the
/// other half can fill one card while the other half fills the peer's, and neither goes on.
pub fn split_reduces_on_copy_engines(min_tokens: usize, hidden_size: usize) -> bool {
    split_head_rows(min_tokens) * hidden_size * std::mem::size_of::<u16>() >= COPY_PATH_MIN_BYTES
}

/// Rows of half A of a step of `rows`; half B takes the others.
pub fn split_head_rows(rows: usize) -> usize {
    (rows / 2) / SPLIT_ROW_ALIGN * SPLIT_ROW_ALIGN
}

/// Row capacity of one half of steps of up to `max_step_tokens` rows: half B, the longer one.
pub fn partner_capacity(max_step_tokens: usize) -> usize {
    max_step_tokens.div_ceil(2) + SPLIT_ROW_ALIGN
}

/// Device bytes of the copy-path stages of a split: each of the two communicators holds `tp_size`
/// copies of its largest all-reduce, a half's rows of `hidden_size` FP16 values.
pub fn split_stage_bytes(tp_size: usize, max_step_tokens: usize, hidden_size: usize) -> usize {
    SPLIT_COPY_PATH_COMMS
        * tp_size
        * partner_capacity(max_step_tokens)
        * hidden_size
        * std::mem::size_of::<u16>()
}

#[cfg(test)]
#[path = "prefill_halves_tests.rs"]
mod tests;
