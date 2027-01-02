// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The penalty history of the looped last stage across rejected verify rounds.

use super::*;
use crate::pp_worker::stage_sparse_state::{preinit_sparse_state_tls, with_sparse_state};
use onecat_models::VERIFY_REJECTED;

fn penalized(slot: i32) -> Vec<(i32, i32)> {
    with_sparse_state(|guard| {
        let (_, ids, counts) = guard.as_ref().unwrap().hist.build_csr(&[slot]);
        let mut entries: Vec<_> = ids.into_iter().zip(counts).collect();
        entries.sort_unstable();
        entries
    })
}

/// The looped last stage takes a rejected round back before it samples and keeps a
/// committed one.
#[test]
#[ignore = "needs a GPU"]
fn a_rejected_round_leaves_the_looped_history_gpu() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    preinit_sparse_state_tls(&sess, 1, 1024)?;
    let round = |accept_idx: i32| {
        with_sparse_state(|guard| {
            let history = &mut guard.as_mut().unwrap().hist;
            history.seed_slots(&[(0, vec![(7, 1)])]);
            history.record_verify_accepts(&[0], &[2], &[9, 7], 2);
        });
        settle_last_stage_history(&[], &[0], &[accept_idx]);
        penalized(0)
    };
    assert_eq!(round(VERIFY_REJECTED), vec![(7, 1)]);
    assert_eq!(round(1), vec![(7, 2), (9, 1)]);
    settle_last_stage_history(&[PrefixControlDelta::ReleaseSlot { slot: 0 }], &[], &[]);
    assert_eq!(penalized(0), Vec::new());
    Ok(())
}
