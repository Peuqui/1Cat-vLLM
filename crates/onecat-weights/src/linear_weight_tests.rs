// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Unit tests for polymorphic `LinearWeight` resolution & dispatch helpers.

use std::ffi::c_void;

use onecat_ops::{DevicePtr, OnecatQuantLayout};

use super::{LinearWeight, fp8_layout_takes_blocks, fp8_scale_offset};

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

    let int8 = LinearWeight::Int8Qpn8 {
        codes: at(0x4000),
        scales_f16: at(0x5000),
        n: 32,
        k: 128,
    };
    let LinearWeight::Int8Qpn8 {
        codes, scales_f16, ..
    } = int8.rebased(moved)
    else {
        panic!("another format");
    };
    assert_eq!(codes.as_ptr() as usize, 0x4100);
    assert_eq!(scales_f16.as_ptr() as usize, 0x5100);
}

#[test]
fn int8_qpn8_weight_reports_dims_zero_workspace_and_no_fused_silu() {
    let fake_codes = DevicePtr::from_raw(0x2000usize as *const c_void);
    let fake_scales = DevicePtr::from_raw(0x4000usize as *const c_void);
    let w = LinearWeight::Int8Qpn8 {
        codes: fake_codes,
        scales_f16: fake_scales,
        n: 4352,
        k: 6656,
    };
    assert_eq!(w.out_features(), 4352);
    assert_eq!(w.in_features(), 6656);
    assert_eq!(w.prefill_workspace_bytes(), 0);
    assert_eq!(w.nvfp4_fp16_bytes(), None);
}
