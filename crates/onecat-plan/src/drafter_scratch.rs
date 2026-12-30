// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! What a DFlash2 drafter writes and reads again inside one context commit or one draft round, and
//! nothing after it. The drafter of a pipeline run works on the stream of the target's layers, after
//! the layers and the head of a step, so on the last stage this memory is a phase of the stage's
//! scratch (`GLM_PHASE_DRAFT`) and costs the KV cache nothing where the layers need more.

use crate::glm_scratch::PlaceFn;
use crate::scratch_layout::{ScratchPhase, ScratchSlot, ScratchSteps};
use crate::spec_drafter::DrafterRankDims;

/// The drafter's context commit and its draft round, after the LM head of the step.
pub const GLM_PHASE_DRAFT: ScratchPhase = ScratchPhase(7);

/// Name of the drafter's workspace in the placement list.
pub(crate) const DRAFT_WORKSPACE_BUFFER: &str = "draft.workspace";

/// The buffers of a commit and a round whose sizes follow from the step, as bytes, slots or views.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrafterStepScratch<T> {
    /// The taps of a step concatenated per row, `[tokens, taps * hidden]` FP16.
    pub ctx_cat: T,
    /// The context projected from them, `[tokens, hidden]` FP16.
    pub ctx_hidden: T,
    /// K and V of one layer: of a step's context, or of the rows of a round. `[tokens, kv_dim]` FP16.
    pub k: T,
    pub v: T,
}

/// Everything the drafter works in: the buffers of a step and its kernels' workspace.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrafterScratch<T> {
    pub step: DrafterStepScratch<T>,
    /// Scratch of the drafter's GEMMs and of its head. As bytes: the least it needs. As slot: the
    /// largest hole of the arena (`glm_scratch_layout::HOLE_BUFFERS`).
    pub workspace: T,
}

pub type DrafterScratchBytes = DrafterScratch<usize>;
pub type DrafterScratchSlots = DrafterScratch<ScratchSlot>;

impl DrafterStepScratch<usize> {
    /// For steps of up to `step_tokens` tokens of a drafter with `taps` taps, on a card that holds
    /// `kv_dim` values of its K (and of its V). The one formula of the engine and of the planner.
    pub fn new(step_tokens: usize, taps: usize, hidden: usize, kv_dim: usize) -> Self {
        Self {
            ctx_cat: step_tokens * taps * hidden * 2,
            ctx_hidden: step_tokens * hidden * 2,
            k: step_tokens * kv_dim * 2,
            v: step_tokens * kv_dim * 2,
        }
    }

    pub fn total(&self) -> usize {
        self.ctx_cat + self.ctx_hidden + self.k + self.v
    }
}

impl<T> DrafterStepScratch<T> {
    pub fn try_map<U, E>(
        &self,
        mut map: impl FnMut(&T) -> Result<U, E>,
    ) -> Result<DrafterStepScratch<U>, E> {
        Ok(DrafterStepScratch {
            ctx_cat: map(&self.ctx_cat)?,
            ctx_hidden: map(&self.ctx_hidden)?,
            k: map(&self.k)?,
            v: map(&self.v)?,
        })
    }
}

impl DrafterScratchBytes {
    /// For steps of up to `step_tokens` tokens and rounds of `round_rows` rows.
    pub fn new(
        step_tokens: usize,
        round_rows: usize,
        taps: usize,
        hidden: usize,
        rank: &DrafterRankDims,
    ) -> Self {
        Self {
            step: DrafterStepScratch::new(step_tokens, taps, hidden, rank.kv_dim),
            workspace: workspace_least_bytes(step_tokens, round_rows, rank),
        }
    }

    pub(crate) fn place(&self, place: &mut PlaceFn) -> DrafterScratchSlots {
        DrafterScratch {
            step: DrafterStepScratch {
                ctx_cat: place("draft.ctx_cat", self.step.ctx_cat, steps::CTX_CAT),
                ctx_hidden: place("draft.ctx_hidden", self.step.ctx_hidden, steps::CTX_HIDDEN),
                k: place("draft.k", self.step.k, steps::KV),
                v: place("draft.v", self.step.v, steps::KV),
            },
            workspace: place(DRAFT_WORKSPACE_BUFFER, self.workspace, steps::WORKSPACE),
        }
    }
}

/// When the buffers are alive, as `glm_scratch_steps.rs` says it for the layers: the steps of a
/// context commit from the taps, then the round (`forward_draft`) as one step.
mod steps {
    use super::ScratchSteps;

    const CONCAT: u8 = 0;
    const TAP_PROJECTION: u8 = 1;
    /// K/V of every layer, projected and written to the drafter's cache.
    const CONTEXT_KV: u8 = 2;
    const ROUND: u8 = 3;

    pub const CTX_CAT: ScratchSteps = ScratchSteps::span(CONCAT, TAP_PROJECTION);
    pub const CTX_HIDDEN: ScratchSteps = ScratchSteps::span(TAP_PROJECTION, CONTEXT_KV);
    pub const KV: ScratchSteps = ScratchSteps::span(CONTEXT_KV, ROUND);
    pub const WORKSPACE: ScratchSteps = ScratchSteps::span(TAP_PROJECTION, ROUND);
}

/// Most rows of a call the tiled dense GEMM serves (`onecat_dense_linear_ex`); a longer one takes
/// no workspace.
const TILED_GEMM_MAX_ROWS: usize = 512;
/// Most slices along K that GEMM cuts a call into: 9 on Turing, 8 on Volta
/// (`select_tiled_splitk`). Each slice leaves an FP32 partial sum per output in the workspace.
const TILED_GEMM_MAX_SLICES: usize = 9;

/// The least workspace with which no GEMM of the drafter is cut into fewer slices than with any
/// larger one: the number of slices sets the order of the sums, and with it the last bits. The
/// calls are K and V of a step's context, and Q, K and V of a round.
fn workspace_least_bytes(step_tokens: usize, round_rows: usize, rank: &DrafterRankDims) -> usize {
    let partials = |rows: usize, outputs: usize| {
        TILED_GEMM_MAX_SLICES * rows.min(TILED_GEMM_MAX_ROWS) * outputs * 4
    };
    partials(step_tokens, 2 * rank.kv_dim).max(partials(round_rows, rank.q_dim + 2 * rank.kv_dim))
}

#[cfg(test)]
#[path = "drafter_scratch_tests.rs"]
mod tests;
