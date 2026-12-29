// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Unit tests for the model-neutral speculator profile.

use super::{SpecProfile, VerifyWidths};
use crate::deepseek_v41::dspark_spec_profile;
use onecat_plan::VerifyLengthConfig;

fn breakpoint_profile(verify_k: usize, widths: Vec<(usize, usize)>) -> anyhow::Result<SpecProfile> {
    SpecProfile::new(
        verify_k,
        32,
        vec![1, 2, 4],
        vec![2],
        VerifyWidths::BatchBreakpoints {
            widths,
            capture_shapes: vec![(1, 3)],
        },
    )
}

#[test]
fn wider_block_than_dspark_is_expressible() {
    // verify_k 7 (draft block 6) is what a GLM speculator needs; nothing may assume 5.
    let p = breakpoint_profile(7, vec![(1, 6), (8, 3)]).unwrap();
    assert_eq!((p.verify_k(), p.draft_block()), (7, 6));
    assert_eq!(p.draft_width(1, false), 6);
    assert_eq!(p.draft_width(64, false), 6);
    assert_eq!(p.draft_width(1, true), 6);
    assert_eq!(p.draft_width(7, true), 6);
    assert_eq!(p.draft_width(8, true), 3);
    assert_eq!(p.draft_width(0, true), 6);
    assert_eq!(
        p.capture_shapes(false),
        vec![(1, 7), (2, 7), (4, 7)],
        "fixed width captures the full length per bucket"
    );
    assert_eq!(p.capture_shapes(true), vec![(1, 7), (2, 7), (4, 7), (1, 3)]);
}

#[test]
fn dspark_profile_keeps_the_1690_table() {
    let p = dspark_spec_profile().unwrap();
    assert_eq!(
        (p.verify_k(), p.draft_block(), p.max_concurrency()),
        (6, 5, 64)
    );
    assert_eq!(p.verify_batch_buckets(), [1, 2, 3, 4, 5, 6, 8, 16]);
    let expected = [
        (1, 5),
        (2, 5),
        (3, 5),
        (4, 4),
        (7, 4),
        (8, 3),
        (15, 3),
        (16, 2),
        (31, 2),
        (32, 2),
        (63, 2),
        (64, 1),
        (1000, 1),
    ];
    for (batch, width) in expected {
        assert_eq!(p.draft_width(batch, true), width, "batch {batch}");
        assert_eq!(p.draft_width(batch, false), 5, "batch {batch} fixed");
    }
    assert!(p.is_stop_token(1) && p.is_stop_token(128805));
    assert!(!p.is_stop_token(0) && !p.is_stop_token(2));
}

#[test]
fn dspark_capture_shapes_match_the_old_engine_table() {
    let p = dspark_spec_profile().unwrap();
    let fixed: Vec<(usize, usize)> = [1, 2, 3, 4, 5, 6, 8, 16].iter().map(|&b| (b, 6)).collect();
    assert_eq!(p.capture_shapes(false), fixed);
    let mut dynamic = fixed;
    dynamic.extend([
        (1, 5),
        (1, 4),
        (1, 3),
        (2, 5),
        (2, 4),
        (2, 3),
        (3, 5),
        (3, 4),
        (3, 3),
        (4, 5),
        (4, 4),
        (4, 3),
        (5, 5),
        (5, 4),
        (5, 3),
        (5, 2),
        (6, 5),
        (6, 4),
        (6, 3),
        (6, 2),
        (8, 5),
        (8, 4),
        (8, 3),
        (8, 2),
        (16, 3),
        (16, 2),
    ]);
    assert_eq!(p.capture_shapes(true), dynamic);
}

#[test]
fn invalid_profiles_fail_loudly() {
    assert!(
        breakpoint_profile(1, vec![(1, 1)]).is_err(),
        "verify_k 1 has no draft"
    );
    assert!(
        breakpoint_profile(4, vec![(2, 3)]).is_err(),
        "must start at batch 1"
    );
    assert!(
        breakpoint_profile(4, vec![(1, 3), (1, 2)]).is_err(),
        "must ascend"
    );
    assert!(
        breakpoint_profile(4, vec![(1, 4)]).is_err(),
        "width above the block"
    );
    assert!(breakpoint_profile(4, vec![(1, 0)]).is_err(), "width zero");
    let bad_shape = SpecProfile::new(
        4,
        8,
        vec![1],
        vec![],
        VerifyWidths::BatchBreakpoints {
            widths: vec![(1, 3)],
            capture_shapes: vec![(1, 5)],
        },
    );
    assert!(bad_shape.is_err(), "capture shape beyond verify_k");
    let bad_buckets = SpecProfile::new(
        4,
        8,
        vec![2, 2],
        vec![],
        VerifyWidths::BatchBreakpoints {
            widths: vec![(1, 3)],
            capture_shapes: vec![],
        },
    );
    assert!(bad_buckets.is_err(), "buckets must ascend strictly");
}

#[test]
fn drafts_follow_the_verified_length_of_the_round() {
    let p = breakpoint_profile(7, vec![(1, 6), (8, 3)]).unwrap();
    assert_eq!(p.draft_steps_after(7), 6);
    assert_eq!(p.draft_steps_after(4), 3);
    assert_eq!(p.draft_steps_after(2), 1);
    assert_eq!(p.draft_steps_after(1), 1, "at least one draft");
}

fn per_sequence_profile(verify_k: usize, min_tokens: usize) -> anyhow::Result<SpecProfile> {
    let params = VerifyLengthConfig {
        min_tokens: Some(min_tokens),
        verify_cost_ratio: Some(0.119),
        ..VerifyLengthConfig::default()
    }
    .resolve(6)?;
    SpecProfile::new(
        verify_k,
        32,
        vec![1, 2, 4],
        vec![],
        VerifyWidths::PerSequence(params),
    )
}

#[test]
fn per_sequence_policy_captures_the_graph_shapes_of_n_2_to_7() {
    let p = per_sequence_profile(7, 1).unwrap();
    assert_eq!(
        p.draft_width(1, true),
        6,
        "the width comes from the policy, not the batch size"
    );
    assert_eq!(p.capture_shapes(false), vec![(1, 7), (2, 7), (4, 7)]);
    let dynamic = p.capture_shapes(true);
    assert_eq!(&dynamic[..3], &[(1, 7), (2, 7), (4, 7)]);
    // A lone sequence verifies 1..=5 drafts, i.e. queries of 2..=6 rows, besides the full 7.
    assert_eq!(&dynamic[3..], &[(1, 2), (1, 3), (1, 4), (1, 5), (1, 6)]);
    let narrower = per_sequence_profile(7, 3).unwrap().capture_shapes(true);
    assert_eq!(
        &narrower[3..],
        &[(1, 4), (1, 5), (1, 6)],
        "never below the minimum length"
    );
}

#[test]
fn per_sequence_policy_must_cover_exactly_the_draft_block() {
    assert!(
        per_sequence_profile(6, 1).is_err(),
        "policy of 6 drafts on a block of 5"
    );
    assert!(
        per_sequence_profile(8, 1).is_err(),
        "policy of 6 drafts on a block of 7"
    );
}

#[test]
fn per_sequence_policy_drafts_the_full_block_whatever_the_round_verified() {
    let per_sequence = per_sequence_profile(7, 1).unwrap();
    for verify_k in 2..=7 {
        assert_eq!(
            per_sequence.draft_steps_after(verify_k),
            6,
            "a shorter verify must not shorten the drafts the next, possibly longer, round needs"
        );
    }
    let breakpoints = breakpoint_profile(7, vec![(1, 6), (8, 3)]).unwrap();
    assert_eq!(breakpoints.draft_steps_after(7), 6);
    assert_eq!(breakpoints.draft_steps_after(4), 3);
    assert_eq!(breakpoints.draft_steps_after(2), 1);
    assert_eq!(breakpoints.draft_steps_after(1), 1, "at least one draft");
}
