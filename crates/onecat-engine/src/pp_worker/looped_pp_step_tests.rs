// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Breakpoints, graph order and stop tokens of the looped pipeline step.

use super::*;

#[test]
fn looped_pp_verify_k_ramp_and_tail_breakpoints() {
    let profile = looped_spec_profile().expect("valid profile");
    let verify_k = |batch, dynamic| profile.draft_width(batch, dynamic) + 1;
    let cases: &[(usize, usize)] = &[
        (1, 6),
        (2, 6),
        (3, 6),
        (4, 6),
        (5, 4),
        (6, 4),
        (7, 4),
        (8, 4),
        (9, 4),
        (11, 4),
        (12, 3),
        (15, 3),
        (16, 3),
        (32, 3),
        (64, 2),
    ];
    for &(c, exp_vk) in cases {
        assert_eq!(verify_k(c, true), exp_vk, "C={c}");
        assert_eq!(verify_k(c, false), DSPARK_VERIFY_K, "C={c} fixed");
    }
}

#[test]
fn looped_stages_keep_the_verify_graphs_of_dspark_and_their_own_stop_tokens() {
    let looped = looped_spec_profile().expect("valid profile");
    let dspark = dspark_spec_profile().expect("valid profile");
    for dynamic in [false, true] {
        assert_eq!(
            looped.capture_shapes(dynamic),
            dspark.capture_shapes(dynamic)
        );
    }
    for token in [154820, 154827, 154829] {
        assert!(looped.is_stop_token(token) && !dspark.is_stop_token(token));
    }
    for token in [1, 128805] {
        assert!(dspark.is_stop_token(token) && !looped.is_stop_token(token));
    }
}

#[test]
fn spec_draft_capture_order_prioritizes_small_vb_active_dk() {
    let raw = vec![
        (1, 6),
        (2, 6),
        (4, 6),
        (5, 6),
        (8, 6),
        (8, 4),
        (16, 6),
        (16, 3),
        (1, 5),
        (2, 4),
        (4, 3),
        (6, 4),
        (8, 3),
    ];
    let ordered = order_spec_draft_capture_shapes(&raw);
    let first_high = ordered
        .iter()
        .position(|&(vb, _)| vb > 4)
        .unwrap_or(ordered.len());
    assert_eq!(first_high, 6);
    assert_eq!(&ordered[..5], &[(1, 6), (2, 6), (4, 6), (2, 4), (4, 3)]);
    assert_eq!(ordered[5], (1, 5));
    assert_eq!(ordered[6], (5, 6));
    let pos = |shape: (usize, usize)| ordered.iter().position(|&s| s == shape);
    assert!(matches!((pos((8, 4)), pos((8, 6))), (Some(a), Some(b)) if a < b));
    assert!(matches!((pos((8, 3)), pos((8, 6))), (Some(a), Some(b)) if a < b));
    assert!(matches!((pos((16, 3)), pos((16, 6))), (Some(a), Some(b)) if a < b));
}
