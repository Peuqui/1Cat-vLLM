// SPDX-License-Identifier: Apache-2.0
// Which dense Qwen3.5/3.8 configurations can run the prefill micro-batch split: the one predicate that
// decides the KV reserve and the split, with the reason the boot reports for a switch without effect.
// And that the split's reserve leaves the MTP batch and the GDN slots as they are.

use super::super::buffers::{compute_qwen35_kv_blocks_budget, compute_qwen35_logical_gdn_slots};
use super::{SpecSizing, fit_mtp_batch, split_blockers};
use crate::prefill_split::resolve_split_min_tokens;

#[test]
fn the_split_runs_on_tensor_parallel_models_without_dflash2() {
    assert!(split_blockers(2, false).is_empty());
    assert_eq!(
        resolve_split_min_tokens(2048, "Qwen3.5 dense", &split_blockers(2, false)).unwrap(),
        2048
    );
}

#[test]
fn each_blocker_is_named_and_aborts_a_switch_that_is_on() {
    for (blockers, reason) in [
        (split_blockers(1, false), "tensor parallel size is 1"),
        (split_blockers(2, true), "DFlash2 speculation is active"),
    ] {
        assert_eq!(blockers.len(), 1, "{reason}");
        let err = resolve_split_min_tokens(2048, "Qwen3.5 dense", &blockers)
            .unwrap_err()
            .to_string();
        assert!(err.contains(reason), "{err}");
        assert_eq!(
            resolve_split_min_tokens(0, "Qwen3.5 dense", &blockers).unwrap(),
            0
        );
    }
    let both = split_blockers(1, true);
    assert_eq!(both.len(), 2);
}

/// A tight card: each physical GDN slot and the split's reserve take VRAM from a KV pool of
/// `plan_blocks` blocks of 1 MiB; the reserve is one MiB per two rows of the largest step.
fn fit_on_a_tight_card(plan_blocks: usize, switch_on: bool) -> (SpecSizing, usize) {
    const MIB: usize = 1024 * 1024;
    let sizing_for = |mtp_max_batch: usize| {
        let usable_gdn_slots = compute_qwen35_logical_gdn_slots(16, true, mtp_max_batch, 4, 0);
        SpecSizing {
            mtp_max_batch,
            usable_gdn_slots,
            phys_gdn_slots: mtp_max_batch + 4,
            max_step_tokens: 100 * mtp_max_batch,
        }
    };
    let split_reserve = |max_step_tokens: usize| {
        if switch_on {
            max_step_tokens / 2 * MIB
        } else {
            0
        }
    };
    let kv_budget = |sizing: SpecSizing, split_reserve_bytes: usize, _log: bool| {
        let kv_blocks = compute_qwen35_kv_blocks_budget(
            0,
            plan_blocks,
            MIB,
            MIB,
            0,
            false,
            sizing.phys_gdn_slots * 10 * MIB,
            0,
            0,
            0,
            split_reserve_bytes,
        );
        (kv_blocks, 0)
    };
    let (sizing, kv_blocks, _) = fit_mtp_batch(
        sizing_for(16),
        true,
        1000,
        sizing_for,
        split_reserve,
        kv_budget,
    );
    (sizing, kv_blocks)
}

#[test]
fn the_split_reserve_shrinks_only_the_kv_pool_not_the_mtp_batch_or_the_gdn_slots() {
    // Batch 16 fits with the switch off (1500 - 200 blocks). With the reserve of 800 blocks the
    // pool is under the 1000-block target, which must not step the batch down.
    let (off, off_blocks) = fit_on_a_tight_card(1500, false);
    let (on, on_blocks) = fit_on_a_tight_card(1500, true);
    assert_eq!(off.mtp_max_batch, 16);
    assert_eq!(on, off, "batch and GDN slots as with the switch off");
    assert_eq!((off_blocks, on_blocks), (1300, 500));

    // The switch off already steps down to 8; on keeps that and reserves for its step size.
    let (off, off_blocks) = fit_on_a_tight_card(1150, false);
    let (on, on_blocks) = fit_on_a_tight_card(1150, true);
    assert_eq!(off.mtp_max_batch, 8);
    assert_eq!(on, off);
    assert_eq!((off_blocks, on_blocks), (1030, 630));
}
