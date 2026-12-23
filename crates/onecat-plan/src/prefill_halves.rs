// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Sizes of the prefill micro-batch overlap that the planner and the runners share: how a step is
//! cut into its two halves, and what the second half takes besides a family's own scratch.

/// Rows of the first half are rounded down to this multiple (GDN chunk and cblock alignment).
pub const SPLIT_ROW_ALIGN: usize = 64;

/// Communicators whose copy path stages the all-reduces of a split: the main one (half A) and the
/// partner's (half B).
const SPLIT_COPY_PATH_COMMS: usize = 2;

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
