// SPDX-License-Identifier: Apache-2.0
// Which dense Qwen3.5/3.8 configurations can run the prefill micro-batch split: the one predicate that
// decides the KV reserve and the split, with the reason the boot reports for a switch without effect;
// which chunks it splits, how its halves reduce and what it reserves. And that the split's reserve
// leaves the MTP batch and the GDN slots as they are.

use super::super::buffers::{compute_qwen35_kv_blocks_budget, compute_qwen35_logical_gdn_slots};
use super::super::ops_helpers::PrefillNorm;
use super::{
    SpecSizing, fit_mtp_batch, halves_keep_kernel_class, halves_norm, plan_dense_split,
    split_blockers, split_reserve,
};
use crate::blocks::dense_ops::DENSE_LINEAR_EX_MAX_TOKENS;
use crate::prefill_split::tests::prefill_step;
use crate::prefill_split::{partner_capacity, plan_split, resolve_split_min_tokens};

#[test]
fn the_halves_round_like_a_pass_of_their_own_size() {
    // The one pass takes the fused PUSH RS+Norm+AG kernel: the halves the copy path with its
    // rounding, whatever their own row counts.
    for (tp, rows) in [(2, 4096), (2, 66), (4, 1028)] {
        assert_eq!(
            halves_norm(tp, rows, 5120),
            PrefillNorm::CopyPathRows,
            "tp {tp}, {rows} rows"
        );
    }
    // The one pass all-reduces, then normalises: the halves too.
    for (tp, rows, hidden) in [
        (2, 4097, 5120),
        (2, 64, 5120),
        (4, 1030, 5120),
        (2, 4096, 8200),
        (2, 4096, 5124),
    ] {
        assert_eq!(
            halves_norm(tp, rows, hidden),
            PrefillNorm::AllReduce,
            "tp {tp}, {rows} rows, hidden {hidden}"
        );
    }
}

#[test]
fn the_split_runs_on_tensor_parallel_models_without_dflash2() {
    assert!(split_blockers(2, false, 2048, 2048).is_empty());
    assert_eq!(
        resolve_split_min_tokens(2048, "Qwen3.5 dense", &split_blockers(2, false, 2048, 2048))
            .unwrap(),
        2048
    );
}

#[test]
fn the_split_reserve_counts_the_copy_path_stage_of_both_communicators() {
    let layer_types: Vec<&str> = (0..64)
        .map(|i| {
            if (i + 1) % 4 == 0 {
                "full_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    let cfg = onecat_plan::ModelConfig::from_json_value(&serde_json::json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": 248320,
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "layer_types": layer_types,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128
        }
    }))
    .expect("qwen3.8 27b config");
    // 4096-row chunks on TP2: halves of at most 2112 rows; each of the two communicators stages
    // 2 copies of 2112 x 5120 FP16 values on the card (82.5 MiB in all).
    let lane = onecat_plan::lane::estimate_dense_lane_reserve_bytes(2, &cfg, 2112);
    assert_eq!(split_reserve(2, &cfg, 4096) - lane, 2 * 2 * 2112 * 5120 * 2);
}

#[test]
fn only_chunks_whose_halves_keep_the_gemm_kernel_class_split() {
    let max = DENSE_LINEAR_EX_MAX_TOKENS as usize;
    // Both halves and the chunk on the linear EX kernel.
    assert!(halves_keep_kernel_class(max));
    assert!(halves_keep_kernel_class(128));
    // Chunk on the tiled GEMMs, a half still on the linear EX kernel: one pass.
    assert!(!halves_keep_kernel_class(max + 1));
    // Half A is aligned down to 64 rows: it passes the line only from 2 * (max + 64) rows on.
    assert!(!halves_keep_kernel_class(2 * (max + 64) - 1));
    // Both halves past the line, like the chunk.
    assert!(halves_keep_kernel_class(2 * (max + 64)));
    assert!(halves_keep_kernel_class(2048));
    // Too few rows for an aligned half A.
    assert!(!halves_keep_kernel_class(127));
}

#[test]
fn a_chunk_whose_halves_would_cross_the_kernel_line_runs_in_one_pass() {
    let max = DENSE_LINEAR_EX_MAX_TOKENS as usize;
    let crossing = prefill_step(2 * max, 0);
    assert!(plan_split(&crossing, 128, 4096).is_some());
    assert!(plan_dense_split(&crossing, 128, 4096).is_none());
    for rows in [max, 4096] {
        let step = prefill_step(rows, 0);
        assert!(
            plan_dense_split(&step, 128, partner_capacity(4096)).is_some(),
            "{rows} rows"
        );
    }
}

#[test]
fn a_switch_whose_chunks_never_keep_the_kernel_class_aborts_the_boot() {
    let max = DENSE_LINEAR_EX_MAX_TOKENS as usize;
    // Every chunk from the switch up to the prefill chunk would cross the line.
    let blockers = split_blockers(2, false, max + 1, 2 * max);
    assert_eq!(blockers.len(), 1);
    let err = resolve_split_min_tokens(max + 1, "Qwen3.5 dense", &blockers)
        .unwrap_err()
        .to_string();
    assert!(err.contains("GEMM kernel class"), "{err}");
    // One chunk size in range that keeps it is enough.
    assert!(split_blockers(2, false, 128, 2 * max).is_empty());
    assert!(split_blockers(2, false, max + 1, 2048).is_empty());
}

#[test]
fn each_blocker_is_named_and_aborts_a_switch_that_is_on() {
    for (blockers, reason) in [
        (
            split_blockers(1, false, 2048, 2048),
            "tensor parallel size is 1",
        ),
        (
            split_blockers(2, true, 2048, 2048),
            "DFlash2 speculation is active",
        ),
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
    let both = split_blockers(1, true, 2048, 2048);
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
