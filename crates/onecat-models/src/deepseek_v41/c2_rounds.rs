// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1: which C2 verify history of a state slot holds which round.
//
// The verify writes the partial compressor state of its last token directly into the slot, so
// taking a whole round back needs the state its predecessor committed. That state is still a row of
// the predecessor's history, as long as the next round writes its history elsewhere: every slot has
// two halves of `DSPARK_VERIFY_K` rows, and a round writes the half the last commit did not take
// from. No state is copied for this.

use anyhow::{Result, bail};

use super::types::DSPARK_VERIFY_K;
use crate::VERIFY_REJECTED;

/// Tokens of a verify that stay under `accept_idx`: none for `VERIFY_REJECTED`.
pub(super) fn accepted_len(accept_idx: i32) -> usize {
    usize::try_from(accept_idx - VERIFY_REJECTED).unwrap_or(0)
}

pub(super) struct C2Rounds {
    /// Per state slot: the history row of the state the last commit restored.
    committed: Vec<Option<usize>>,
}

impl C2Rounds {
    pub(super) fn new(slots: usize) -> Self {
        Self {
            committed: vec![None; slots],
        }
    }

    /// History rows of `slots` state slots.
    pub(super) fn rows(slots: usize) -> usize {
        slots * 2 * DSPARK_VERIFY_K
    }

    /// First row of the history the uncommitted verify of `slot` writes.
    pub(super) fn snapshot_row(&self, slot: usize) -> usize {
        let taken = self
            .committed
            .get(slot)
            .copied()
            .flatten()
            .map_or(1, |row| (row / DSPARK_VERIFY_K) % 2);
        (2 * slot + (taken ^ 1)) * DSPARK_VERIFY_K
    }

    /// Commits the last verify of `slot` and returns the row that holds the slot's state now: of
    /// this round for an accept index, of the round before it for `VERIFY_REJECTED`.
    pub(super) fn commit(&mut self, slot: usize, accept_idx: i32) -> Result<usize> {
        let first = self.snapshot_row(slot);
        let Some(committed) = self.committed.get_mut(slot) else {
            bail!("state slot {slot} has no C2 history");
        };
        if accept_idx == VERIFY_REJECTED {
            let Some(row) = *committed else {
                bail!("state slot {slot} rejects a verify without a committed one before it");
            };
            return Ok(row);
        }
        let Ok(index) = usize::try_from(accept_idx) else {
            bail!("state slot {slot}: accept index {accept_idx}");
        };
        let row = first + index;
        *committed = Some(row);
        Ok(row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The history rows as the device holds them: what a round writes, keyed by row.
    fn verify(history: &mut [u32], rounds: &C2Rounds, slot: usize, round: u32) {
        let first = rounds.snapshot_row(slot);
        for (k, row) in history[first..first + DSPARK_VERIFY_K]
            .iter_mut()
            .enumerate()
        {
            *row = round * 100 + k as u32;
        }
    }

    #[test]
    fn a_rejected_round_restores_the_state_its_predecessor_committed() {
        let mut rounds = C2Rounds::new(3);
        let mut history = vec![0u32; C2Rounds::rows(3)];
        for round in 1..=4 {
            verify(&mut history, &rounds, 1, round);
            let row = rounds.commit(1, 2).unwrap();
            assert_eq!(history[row], round * 100 + 2);
            // The next round runs ahead and is rejected.
            verify(&mut history, &rounds, 1, round + 50);
            let row = rounds.commit(1, VERIFY_REJECTED).unwrap();
            assert_eq!(history[row], round * 100 + 2, "state before round {round}");
        }
    }

    #[test]
    fn a_rejected_round_keeps_no_token() {
        assert_eq!(accepted_len(VERIFY_REJECTED), 0);
        assert_eq!(accepted_len(0), 1);
        assert_eq!(accepted_len(5), 6);
    }

    #[test]
    fn a_slot_writes_only_its_own_rows() {
        let mut rounds = C2Rounds::new(2);
        for accept in [0, 5, 3] {
            for slot in 0..2 {
                let first = rounds.snapshot_row(slot);
                assert!(first >= slot * 2 * DSPARK_VERIFY_K);
                assert!(first + DSPARK_VERIFY_K <= (slot + 1) * 2 * DSPARK_VERIFY_K);
                rounds.commit(slot, accept).unwrap();
            }
        }
        assert!(rounds.commit(2, 0).is_err(), "slot outside the pool");
        assert!(C2Rounds::new(1).commit(0, VERIFY_REJECTED).is_err());
    }
}
