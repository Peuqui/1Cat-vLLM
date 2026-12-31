// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — PP stage helpers for reaching a stage's optional speculator.

use anyhow::{Result, anyhow};
use onecat_models::{PipelineStage, SpecProfile, StageSpeculator};
use onecat_ops::{Comm, DeviceBuffer, OnecatStream, Session};

use super::wire::{
    PpStepWire, STEP_MODE_PREFILL_CTX_ONLY, STEP_MODE_PREFILL_SPEC, STEP_MODE_VERIFY_SPEC,
};

/// Whether the stage has a loaded draft model.
pub(super) fn has_draft<R: PipelineStage>(runner: &R) -> bool {
    runner.speculator_ref().is_some_and(|s| s.has_draft())
}

/// Whether the drafter's context takes the tokens of a step of this mode once it has sampled; a
/// verify step commits its context on its own.
pub(super) fn commits_step_context(mode: u8, profile: &SpecProfile) -> bool {
    match mode {
        STEP_MODE_VERIFY_SPEC => false,
        STEP_MODE_PREFILL_SPEC | STEP_MODE_PREFILL_CTX_ONLY => true,
        _ => profile.context_of_every_step(),
    }
}

/// Feeds the taps of a step to the drafter, whose `(state slots, positions)` are `meta`, and saves
/// the drafter's window with the state snapshots of the step; a step that captured none has no
/// `meta`, and its snapshots get no window.
pub(super) fn commit_step_context<R: PipelineStage>(
    sess: &Session,
    tp_comm: Option<&Comm>,
    runner: &mut R,
    step: &PpStepWire,
    meta: Option<(Vec<i32>, Vec<i32>)>,
    stream: OnecatStream,
) -> Result<()> {
    let Some((slots, positions)) = meta else {
        return Ok(());
    };
    require_speculator(runner)?.draft_commit_context(sess, tp_comm, &slots, &positions, stream)?;
    runner.draft_prefix_sync(&step.input, &step.save_state_copies, false, stream)
}

/// Whether the stage keeps verify rollback state that must be snapshotted.
pub(super) fn has_verify_rollback_state<R: PipelineStage>(runner: &R) -> bool {
    runner
        .speculator_ref()
        .is_some_and(|s| s.has_verify_rollback_state())
}

/// Largest verify query length per sequence; a stage without speculator verifies one token.
pub(super) fn max_verify_k<R: PipelineStage>(runner: &R) -> usize {
    runner
        .speculator_ref()
        .map_or(1, |s| s.spec_profile().verify_k())
}

/// Most sequences one verify graph and one draft round hold; 0 on a stage without speculator.
pub(super) fn max_round_seqs<R: PipelineStage>(runner: &R) -> usize {
    runner
        .speculator_ref()
        .map_or(0, |s| s.spec_profile().max_round_seqs())
}

/// In-graph verify token buffer, when the stage has a speculator whose verify graph fuses the argmax.
pub(super) fn verify_tokens_buf<R: PipelineStage>(runner: &R) -> Option<&DeviceBuffer> {
    runner.speculator_ref().and_then(|s| s.verify_tokens_buf())
}

/// Speculator of a step that only exists with speculation (verify, draft); a missing one is a wiring error.
pub(super) fn require_speculator<R: PipelineStage>(
    runner: &mut R,
) -> Result<&mut dyn StageSpeculator> {
    runner
        .speculator()
        .ok_or_else(|| anyhow!("speculative step scheduled on a PP stage without speculator"))
}

/// Disables target feature capture on stages that have a speculator (no-op otherwise).
pub(super) fn clear_draft_aux_capture<R: PipelineStage>(runner: &mut R) {
    if let Some(spec) = runner.speculator() {
        spec.draft_clear_aux_capture();
    }
}
