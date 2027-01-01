// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use super::*;

#[test]
fn the_mx32_layout_takes_1x32_blocks_only_and_fp32_scales_any_grid() {
    use OnecatQuantLayout::{ONECAT_LAYOUT_FP8_BLOCK32, ONECAT_LAYOUT_FP8_MX32};
    assert!(fp8_layout_takes_blocks(ONECAT_LAYOUT_FP8_MX32, 1, 32));
    assert!(!fp8_layout_takes_blocks(ONECAT_LAYOUT_FP8_MX32, 1, 64));
    assert!(!fp8_layout_takes_blocks(ONECAT_LAYOUT_FP8_MX32, 128, 128));
    for (block_n, block_k) in [(1, 32), (32, 32), (128, 128)] {
        assert!(fp8_layout_takes_blocks(
            ONECAT_LAYOUT_FP8_BLOCK32,
            block_n,
            block_k
        ));
    }
}

#[test]
fn the_scale_offset_of_a_row_counts_bytes_for_mx32_and_fp32_scales_otherwise() {
    use OnecatQuantLayout::{ONECAT_LAYOUT_FP8_BLOCK32, ONECAT_LAYOUT_FP8_MX32};
    // Row 1024 of a weight of K 4096: 1024 rows of 128 scale bytes.
    assert_eq!(
        fp8_scale_offset(ONECAT_LAYOUT_FP8_MX32, 1024, 4096, 1, 32),
        1024 * 128
    );
    // The same row with 128 x 128 blocks: 8 rows of 32 FP32 scales.
    assert_eq!(
        fp8_scale_offset(ONECAT_LAYOUT_FP8_BLOCK32, 1024, 4096, 128, 128),
        8 * 32 * 4
    );
}

#[test]
fn a_rebased_weight_moves_every_tensor_it_has() {
    let at = |a: usize| DevicePtr::from_raw(a as *const c_void);
    let moved = |p: DevicePtr| p.byte_add(0x100);
    let wna16 = |has_zero_point| LinearWeight::Wna16 {
        qweight: at(0x1000),
        scales: at(0x2000),
        qzeros: if has_zero_point {
            at(0x3000)
        } else {
            DevicePtr::null()
        },
        bits: 4,
        group_size: 128,
        has_zero_point,
        zeros_are_fp16: false,
        layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32,
        n: 8,
        k: 16,
    };
    for has_zero_point in [false, true] {
        let LinearWeight::Wna16 {
            qweight,
            scales,
            qzeros,
            ..
        } = wna16(has_zero_point).rebased(moved)
        else {
            panic!("another format");
        };
        assert_eq!(qweight.as_ptr() as usize, 0x1100);
        assert_eq!(scales.as_ptr() as usize, 0x2100);
        let zeros = if has_zero_point { 0x3100 } else { 0 };
        assert_eq!(qzeros.as_ptr() as usize, zeros);
    }
}
