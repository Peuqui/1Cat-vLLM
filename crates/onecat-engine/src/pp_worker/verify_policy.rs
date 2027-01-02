// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — The PP coordinator's speculation state: the speculator's profile plus the
// policy that picks each round's verify width.

use anyhow::{Result, anyhow, bail};
use onecat_models::{SpecProfile, VerifyWidths};

use crate::scheduler::{AdaptiveSpecController, ThroughputController, VerifyWidthPolicy};

use super::adaptive_verify::{AdaptiveVerifyController, BreakpointWidths};
use super::coordinator::PpCoordinator;
use super::radix_sync::largest_micro_batch;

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

/// The finished rounds of a verify micro-batch as the width policy sees them: per sequence its id
/// and the tokens it committed, from the raw acceptance counts of the stage. A count outside
/// `1..=verify_k` (a stage that reports no or a longer prefix) is clamped into it.
pub(super) fn finished_rounds(
    seq_ids: &[u64],
    accepted_counts: &[i32],
    verify_k: usize,
) -> Vec<(u64, usize)> {
    seq_ids
        .iter()
        .zip(accepted_counts)
        .map(|(&id, &count)| {
            // `max(1)` makes the count positive, so its magnitude is the count itself.
            let committed = (count.max(1).unsigned_abs() as usize).min(verify_k);
            (id, committed)
        })
        .collect()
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
            Box::new(AdaptiveSpecController::new(profile.draft_block(), false))
        } else {
            match profile.widths() {
                VerifyWidths::BatchBreakpoints { .. } if uses_looped_pp => {
                    Box::new(BreakpointWidths(profile.clone()))
                }
                VerifyWidths::BatchBreakpoints { .. } => {
                    Box::new(AdaptiveVerifyController::new(profile.clone(), pp_size))
                }
                VerifyWidths::PerSequence(params) => Box::new(ThroughputController::new(*params)),
            }
        };
        Self { profile, policy }
    }

    pub(super) fn profile(&self) -> &SpecProfile {
        &self.profile
    }

    /// The policy ids of the sequences in the state slots `slots`. A round over a sequence without
    /// a state slot is a wiring error: it is reported here, before the round changes any state.
    pub(super) fn slot_ids(slots: &[i32]) -> Result<Vec<u64>> {
        slots
            .iter()
            .map(|&slot| {
                u64::try_from(slot).map_err(|_| {
                    anyhow!("speculative round over a sequence without state slot ({slot})")
                })
            })
            .collect()
    }

    /// Verify query length (anchor plus drafts) of the next round over the sequences `ids`.
    pub(super) fn verify_k_for(&self, ids: &[u64]) -> usize {
        self.policy
            .width_for_batch(ids)
            .clamp(1, self.profile.draft_block())
            + 1
    }

    /// Folds a finished verify round: `accepted_tokens` tokens were committed (the target token
    /// plus accepted drafts) out of a verify query of `verify_k`.
    pub(super) fn observe(&mut self, slot: i32, accepted_tokens: usize, verify_k: usize) {
        if let Ok(id) = u64::try_from(slot) {
            self.policy.observe_round(
                id,
                accepted_tokens.saturating_sub(1),
                verify_k.saturating_sub(1),
            );
        }
    }

    /// Folds a finished verify micro-batch of a decode step over `total_batch` sequences:
    /// `rounds` are `(sequence id, accepted tokens)` of its sequences, each out of a verify query
    /// of `verify_k`.
    pub(super) fn observe_micro_batch(
        &mut self,
        total_batch: usize,
        verify_k: usize,
        rounds: &[(u64, usize)],
    ) {
        let accepted_drafts: Vec<(u64, usize)> = rounds
            .iter()
            .map(|&(id, accepted_tokens)| (id, accepted_tokens.saturating_sub(1)))
            .collect();
        self.policy
            .observe_micro_batch(total_batch, verify_k.saturating_sub(1), &accepted_drafts);
    }

    /// A state slot starts a new sequence: its acceptance history no longer applies.
    pub(super) fn reset_slot(&mut self, slot: i32) {
        if let Ok(id) = u64::try_from(slot) {
            self.policy.remove_seq(id);
        }
    }
}

impl PpCoordinator {
    /// Longest verify query per sequence of the cluster's speculator (1 without speculation).
    pub(super) fn spec_verify_k(&self) -> usize {
        self.spec
            .as_ref()
            .map_or(1, |spec| spec.profile().verify_k())
    }

    /// Largest decode batch that speculates (0 without speculation).
    pub(super) fn spec_max_concurrency(&self) -> usize {
        self.spec
            .as_ref()
            .map_or(0, |spec| spec.profile().max_concurrency())
    }

    /// Whether `verifying` sequences of a decode step can speculate: every micro-batch they are cut
    /// into has to fit one verify graph and one draft round of the speculator. The looped drafter
    /// declines a larger round on its own (it returns no drafts), so its steps are left as they are.
    pub(super) fn rounds_fit(&self, verifying: usize) -> bool {
        self.spec.as_ref().is_some_and(|spec| {
            self.uses_looped_pp
                || largest_micro_batch(verifying, self.pp_size) <= spec.profile().max_round_seqs()
        })
    }

    /// Verify query length of the next speculative round over the sequences `seq_ids` (1 without
    /// speculation).
    pub(super) fn resolve_verify_k(&self, seq_ids: &[u64]) -> usize {
        self.spec
            .as_ref()
            .map_or(1, |spec| spec.verify_k_for(seq_ids))
    }

    /// Folds a finished verify round of the sequence in `slot` into the width policy.
    pub(super) fn observe_verify_round(
        &mut self,
        slot: i32,
        accepted_tokens: usize,
        verify_k: usize,
    ) {
        if let Some(spec) = &mut self.spec {
            spec.observe(slot, accepted_tokens, verify_k);
        }
    }

    /// Folds a finished verify micro-batch of a decode step over `total_batch` sequences into the
    /// width policy; `rounds` are `(sequence id, accepted tokens)` per sequence of the micro-batch.
    pub(super) fn observe_verify_micro_batch(
        &mut self,
        total_batch: usize,
        verify_k: usize,
        rounds: &[(u64, usize)],
    ) {
        if let Some(spec) = &mut self.spec {
            spec.observe_micro_batch(total_batch, verify_k, rounds);
        }
    }

    /// A state slot starts a new sequence: drops its drafts, staged blocks and acceptance history.
    pub(super) fn reset_spec_slot(&mut self, slot: i32) {
        self.settle_parked_round(slot, None);
        if slot >= 0 && (slot as usize) < self.spec_slots.len() {
            self.spec_slots[slot as usize].clear();
        }
        if let Some(spec) = &mut self.spec {
            spec.reset_slot(slot);
        }
    }
}
