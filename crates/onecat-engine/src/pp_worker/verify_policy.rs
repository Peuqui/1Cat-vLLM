// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — The PP coordinator's speculation state: the speculator's profile plus the
// policy that picks each round's verify width.

use anyhow::{Result, bail};
use onecat_models::SpecProfile;

use super::adaptive_verify::{AdaptiveVerifyController, BreakpointWidths};

/// Chooses how many draft tokens the next round verifies, at most the full block.
pub(super) trait VerifyWidthPolicy: Send {
    /// Width of the next round over `batch` sequences that decode together.
    fn width_for_batch(&self, batch: usize) -> usize;

    /// Folds one finished micro-batch of a decode step over `total_batch` sequences, each verified
    /// with a query of `verify_k` tokens, of which `accepted_counts` were committed per sequence.
    /// A policy with fixed widths ignores it.
    fn observe_micro_batch(
        &mut self,
        _total_batch: usize,
        _verify_k: usize,
        _accepted_counts: &[i32],
    ) {
    }
}

/// Every round verifies the same number of drafts.
struct FixedWidth(usize);

impl VerifyWidthPolicy for FixedWidth {
    fn width_for_batch(&self, _batch: usize) -> usize {
        self.0
    }
}

/// The speculator profile a PP cluster runs with. The drafter sits on the final stage while the
/// profile is read from stage 0, so a drafter without a profile there is a wiring error: it would
/// silently run without speculation.
pub(super) fn cluster_spec_profile(
    mtp_steps: usize,
    final_stage_has_draft: bool,
    stage0_profile: Option<&SpecProfile>,
) -> Result<Option<SpecProfile>> {
    if mtp_steps == 0 || !final_stage_has_draft {
        return Ok(None);
    }
    match stage0_profile {
        Some(profile) => Ok(Some(profile.clone())),
        None => bail!("the final PP stage has a drafter but stage 0 has no speculator profile"),
    }
}

/// Draft tokens the scheduler's draft counters and the PP drafts per round are sized for: the
/// speculator's full block, `0` without speculation.
pub(super) fn spec_mtp_steps(profile: Option<&SpecProfile>) -> usize {
    profile.map_or(0, SpecProfile::draft_block)
}

/// Speculation of a PP cluster: what the speculator is and how wide each round verifies.
pub(super) struct SpecRuntime {
    profile: SpecProfile,
    policy: Box<dyn VerifyWidthPolicy>,
}

impl SpecRuntime {
    /// Without `spec_dynamic` (Track A) every round verifies the full draft block; with it the
    /// profile's width rule decides, for a cluster of `pp_size` stages. Looped stages
    /// (`uses_looped_pp`) run the batch breakpoints without adaptation.
    pub(super) fn new(
        profile: SpecProfile,
        pp_size: usize,
        uses_looped_pp: bool,
        spec_dynamic: bool,
    ) -> Self {
        let policy: Box<dyn VerifyWidthPolicy> = if !spec_dynamic {
            Box::new(FixedWidth(profile.draft_block()))
        } else if uses_looped_pp {
            Box::new(BreakpointWidths(profile.clone()))
        } else {
            Box::new(AdaptiveVerifyController::new(profile.clone(), pp_size))
        };
        Self { profile, policy }
    }

    pub(super) fn profile(&self) -> &SpecProfile {
        &self.profile
    }

    /// Verify query length (anchor plus drafts) of the next round over `batch` sequences.
    pub(super) fn verify_k_for(&self, batch: usize) -> usize {
        self.policy
            .width_for_batch(batch)
            .clamp(1, self.profile.draft_block())
            + 1
    }

    /// Folds a finished verify micro-batch of a decode step into the width policy.
    pub(super) fn observe_micro_batch(
        &mut self,
        total_batch: usize,
        verify_k: usize,
        accepted_counts: &[i32],
    ) {
        self.policy
            .observe_micro_batch(total_batch, verify_k, accepted_counts);
    }
}
