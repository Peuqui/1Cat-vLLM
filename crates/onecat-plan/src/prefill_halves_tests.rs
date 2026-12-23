// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::path::Path;

use super::*;

/// Every step up to the longest one leaves halves that fit the capacity and cover its rows.
#[test]
fn every_step_leaves_halves_within_the_capacity() {
    for max_step in [128, 192, 1000, 1024, 2048, 4096] {
        let capacity = partner_capacity(max_step);
        for rows in 1..=max_step {
            let head = split_head_rows(rows);
            assert!(head.is_multiple_of(SPLIT_ROW_ALIGN), "{rows}: head {head}");
            assert!(head <= rows - head, "{rows}: the head is the shorter half");
            assert!(rows - head <= capacity, "{rows} of {max_step}: {head}");
        }
    }
}

#[test]
fn the_halves_of_the_step_sizes_in_use() {
    assert_eq!(split_head_rows(1024), 512);
    assert_eq!(split_head_rows(2048), 1024);
    // Below two aligned blocks there is no first half.
    assert_eq!(split_head_rows(127), 0);
    assert_eq!(split_head_rows(1023), 448);
    assert_eq!(partner_capacity(1024), 576);
    assert_eq!(partner_capacity(2048), 1088);
}

#[test]
fn the_stages_hold_one_half_per_rank_of_both_communicators() {
    // 2 communicators x 2 ranks x 576 rows x 4096 x 2 B.
    assert_eq!(split_stage_bytes(2, 1024, 4096), 18 << 20);
    assert_eq!(split_stage_bytes(2, 2048, 4096), 34 << 20);
}

/// The library decides where the copy path starts; the planner's size must be the same.
#[test]
fn the_copy_path_starts_where_the_library_says() {
    let source =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../csrc/core/comm/nvlink_copy_allreduce.cu");
    let source = std::fs::read_to_string(source).unwrap();
    assert_eq!(COPY_PATH_MIN_BYTES, 1 << 20);
    assert!(source.contains("constexpr size_t kCopyPathMinBytes = 1u << 20;"));
}

/// 1 MiB is 128 rows of 4096 FP16 values: the shorter half has them from 256 rows of a step on,
/// and then in every longer step.
#[test]
fn both_halves_reduce_on_the_copy_engines_from_the_shortest_step_on() {
    assert!(!split_reduces_on_copy_engines(255, 4096));
    for rows in 256..=2048 {
        assert!(split_reduces_on_copy_engines(rows, 4096), "{rows}");
    }
}
