// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Buffers of a GLM-5.3 (Glm5Next) stage beside its scratch allocation: the LM
// head's on the last stage.

use crate::glm_scratch::GLM_HC_STREAMS;
use crate::glm_tp::GlmTpDims;

/// Scratch of the last stage's LM head for `rows` logit rows, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlmHeadScratchBytes {
    /// The `pre` weights of the stream average, `[rows, 4]` FP32.
    pub quarter: usize,
    /// The streams of the picked rows, `[rows, 4, hidden]` FP32.
    pub picked: usize,
    /// The normalised stream average, `[rows, hidden]` FP16.
    pub normed: usize,
    /// What `UnifiedLmHead` allocates: the last-hidden rows, the FP16 logits of the rank's
    /// vocabulary slice, the local and gathered argmax buffers of every rank and, for a head divided
    /// over several cards, the buffer the full logits of the rows are gathered into.
    pub lm_head: usize,
}

impl GlmHeadScratchBytes {
    pub fn total(&self) -> usize {
        self.quarter + self.picked + self.normed + self.lm_head
    }
}

/// Scratch of one rank of the last stage's head, `tp` its stage and `vocab` the whole vocabulary.
/// The head runtime sizes the full-logit gather buffer for the same `rows`.
pub fn glm_head_scratch_bytes(
    rows: usize,
    hidden: usize,
    vocab: usize,
    tp: &GlmTpDims,
) -> GlmHeadScratchBytes {
    // Local maximum values and ids of the rank, then the same two of every rank of the stage.
    let argmax_buffers = 2 + 2 * tp.width();
    let full_logits = if tp.width() > 1 { rows * vocab * 2 } else { 0 };
    GlmHeadScratchBytes {
        quarter: rows * GLM_HC_STREAMS * 4,
        picked: rows * GLM_HC_STREAMS * hidden * 4,
        normed: rows * hidden * 2,
        lm_head: rows * hidden * 2
            + rows * tp.vocab_local * 2
            + full_logits
            + argmax_buffers * rows * 4,
    }
}

/// Bytes of the aux tap buffer of a stage that holds `slots` taps (its own and the ones the
/// handover brought): `[slots][tokens, hidden]` FP16.
pub fn aux_taps_bytes(slots: usize, tokens: usize, hidden: usize) -> usize {
    slots * tokens * hidden * 2
}
