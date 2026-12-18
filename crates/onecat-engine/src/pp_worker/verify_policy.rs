// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — The PP coordinator's speculation state: the speculator's profile plus the
// policy that picks each round's verify width.

use anyhow::{Result, anyhow, bail};
use onecat_models::{SpecProfile, VerifyWidths};

use crate::scheduler::{AdaptiveSpecController, ThroughputController, VerifyWidthPolicy};

/// Draft width by decode batch size, from the profile's breakpoints (DeepSeek's `#1690` table).
struct BatchWidthTable {
    profile: SpecProfile,
}

impl VerifyWidthPolicy for BatchWidthTable {
    fn max_width(&self) -> usize {
        self.profile.draft_block()
    }

    fn width_for_batch(&self, seq_ids: &[u64]) -> usize {
        self.profile.draft_width(seq_ids.len(), true)
    }

    fn observe_round(&mut self, _seq_id: u64, _accepted_drafts: usize, _verified_drafts: usize) {}

    fn remove_seq(&mut self, _seq_id: u64) {}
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

/// Speculation of a PP cluster: what the speculator is and how wide each round verifies.
pub(super) struct SpecRuntime {
    profile: SpecProfile,
    policy: Box<dyn VerifyWidthPolicy>,
}

impl SpecRuntime {
    /// Without `spec_dynamic` (Track A) every round verifies the full draft block; with it the
    /// profile's width rule decides.
    pub(super) fn new(profile: SpecProfile, spec_dynamic: bool) -> Self {
        let policy: Box<dyn VerifyWidthPolicy> = if !spec_dynamic {
            Box::new(AdaptiveSpecController::new(profile.draft_block(), false))
        } else {
            match profile.widths() {
                VerifyWidths::BatchBreakpoints { .. } => Box::new(BatchWidthTable {
                    profile: profile.clone(),
                }),
                VerifyWidths::PerSequence(params) => Box::new(ThroughputController::new(*params)),
            }
        };
        Self { profile, policy }
    }

    pub(super) fn profile(&self) -> &SpecProfile {
        &self.profile
    }

    /// Verify query length (anchor plus drafts) of the next round over the sequences in the state
    /// slots `slots`. A round over a sequence without a state slot is a wiring error.
    pub(super) fn verify_k_for(&self, slots: &[i32]) -> Result<usize> {
        let ids = slots
            .iter()
            .map(|&slot| {
                u64::try_from(slot).map_err(|_| {
                    anyhow!("speculative round over a sequence without state slot ({slot})")
                })
            })
            .collect::<Result<Vec<u64>>>()?;
        Ok(self
            .policy
            .width_for_batch(&ids)
            .clamp(1, self.profile.draft_block())
            + 1)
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

    /// A state slot starts a new sequence: its acceptance history no longer applies.
    pub(super) fn reset_slot(&mut self, slot: i32) {
        if let Ok(id) = u64::try_from(slot) {
            self.policy.remove_seq(id);
        }
    }
}
