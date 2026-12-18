// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — The seam between a speculative round's verify width and the policy choosing it.

use super::adaptive_spec::AdaptiveSpecController;

/// Chooses how many draft tokens the next round verifies. The drafter always draws its full
/// block; a policy only picks the verified prefix, at most the full block.
pub trait VerifyWidthPolicy: Send {
    /// Width of the next round over the sequences `seq_ids` that decode together.
    fn width_for_batch(&self, seq_ids: &[u64]) -> usize;

    /// Folds one finished round of `seq_id` into the policy: `verified_drafts` drafts were
    /// verified, the first `accepted_drafts` of them accepted (the target token excluded).
    fn observe_round(&mut self, seq_id: u64, accepted_drafts: usize, verified_drafts: usize);

    /// Folds one finished micro-batch of a decode step over `total_batch` sequences: every round
    /// of `accepted_drafts` (`(seq_id, accepted)`) verified `verified_drafts`. Policies that adapt
    /// per sequence keep this default; policies that adapt per batch regime override it.
    fn observe_micro_batch(
        &mut self,
        _total_batch: usize,
        verified_drafts: usize,
        accepted_drafts: &[(u64, usize)],
    ) {
        for &(seq_id, accepted) in accepted_drafts {
            self.observe_round(seq_id, accepted, verified_drafts);
        }
    }

    /// Forgets `seq_id` when it finishes, is cancelled or its state slot is reused.
    fn remove_seq(&mut self, seq_id: u64);
}

/// Track B (`enabled`) adapts the width to per-sequence EMA acceptance; Track A (`!enabled`)
/// always verifies the full block.
impl VerifyWidthPolicy for AdaptiveSpecController {
    fn width_for_batch(&self, seq_ids: &[u64]) -> usize {
        self.active_k_for_batch(seq_ids)
    }

    fn observe_round(&mut self, seq_id: u64, accepted_drafts: usize, verified_drafts: usize) {
        AdaptiveSpecController::observe_round(self, seq_id, accepted_drafts, verified_drafts);
    }

    fn remove_seq(&mut self, seq_id: u64) {
        AdaptiveSpecController::remove_seq(self, seq_id);
    }
}
