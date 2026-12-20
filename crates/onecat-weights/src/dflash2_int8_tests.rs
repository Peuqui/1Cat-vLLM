// SPDX-License-Identifier: Apache-2.0

use super::*;

fn fp16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&v| f32_to_f16(v).to_le_bytes())
        .collect()
}

/// A weight whose values are easy to follow: row `r`, column `c` is `(r + 1) * (c % 7 - 3)`.
fn ramp(total_n: usize, k: usize) -> Vec<f32> {
    (0..total_n)
        .flat_map(|r| (0..k).map(move |c| (r as f32 + 1.0) * ((c % 7) as f32 - 3.0)))
        .collect()
}

/// Reads one code back through the kernel's tile layout (column `c` of `row`).
fn code_at(pack: &M8Pack, total_n: usize, k: usize, row: usize, column: usize) -> i32 {
    let (tile, c) = (row >> 5, row & 31);
    let q_lane = (c & 3) | (((c >> 3) & 3) << 2) | (((c >> 2) & 1) << 4);
    let (kb, tid) = (column / M8_K_BLOCK, column % M8_K_BLOCK);
    let lk = tid & 15;
    let position = (lk & 8) + ((lk & 7) >> 1) + ((lk & 1) << 2);
    let g16 = kb * 8 + (tid >> 4);
    let at = ((tile * (k / 16) + g16) * 32 + q_lane) * 16 + position;
    assert!(at < total_n * k);
    i32::from(pack.codes[at]) - 128
}

fn scale_at(pack: &M8Pack, total_n: usize, row: usize, kb: usize) -> f32 {
    let at = (kb * total_n + row) * 2;
    f16_to_f32(u16::from_le_bytes([pack.scales[at], pack.scales[at + 1]]))
}

#[test]
fn quantised_rows_dequantise_within_half_a_step() {
    let (n, k) = (64, 256);
    let values = ramp(n, k);
    let pack = quantize_m8(&fp16_bytes(&values), n, k).unwrap();
    for row in 0..n {
        for column in 0..k {
            let step = scale_at(&pack, n, row, column / M8_K_BLOCK) / 128.0;
            let restored = code_at(&pack, n, k, row, column) as f32 * step;
            let want = f16_to_f32(f32_to_f16(values[row * k + column]));
            assert!(
                (restored - want).abs() <= step * 0.5 + 1e-3,
                "row {row} column {column}: {restored} against {want}, step {step}"
            );
        }
    }
}

#[test]
fn the_largest_value_of_a_block_takes_the_full_code_range() {
    let (n, k) = (32, 128);
    let mut values = vec![0.0f32; n * k];
    values[5 * k + 17] = -3.0;
    values[5 * k + 40] = 1.5;
    let pack = quantize_m8(&fp16_bytes(&values), n, k).unwrap();
    assert_eq!(code_at(&pack, n, k, 5, 17), -127);
    assert_eq!(
        code_at(&pack, n, k, 5, 40),
        64,
        "1.5 / (3 / 127) = 63.5 rounds to even 64"
    );
    assert_eq!(
        scale_at(&pack, n, 5, 0),
        f16_to_f32(f32_to_f16(3.0 / 127.0 * 128.0))
    );
    // A row of zeros keeps scale 0 and the code of zero.
    assert_eq!(scale_at(&pack, n, 6, 0), 0.0);
    assert_eq!(code_at(&pack, n, k, 6, 3), 0);
}

#[test]
fn every_code_lands_once_in_the_tile_layout() {
    let (n, k) = (64, 256);
    let pack = quantize_m8(&fp16_bytes(&ramp(n, k)), n, k).unwrap();
    // Distinct (row, column) places hold distinct bytes of the buffer: poison-fill check.
    let mut seen = vec![false; n * k];
    for row in 0..n {
        for column in 0..k {
            let (tile, c) = (row >> 5, row & 31);
            let q_lane = (c & 3) | (((c >> 3) & 3) << 2) | (((c >> 2) & 1) << 4);
            let (kb, tid) = (column / M8_K_BLOCK, column % M8_K_BLOCK);
            let lk = tid & 15;
            let position = (lk & 8) + ((lk & 7) >> 1) + ((lk & 1) << 2);
            let at = ((tile * (k / 16) + kb * 8 + (tid >> 4)) * 32 + q_lane) * 16 + position;
            assert!(!seen[at], "place {at} used twice");
            seen[at] = true;
        }
    }
    assert!(seen.iter().all(|&s| s));
    assert_eq!(pack.codes.len(), n * k);
    assert_eq!(pack.scales.len(), n * k / M8_K_BLOCK * 2);
}

#[test]
fn concatenated_sources_quantise_like_their_rows_back_to_back() {
    let (k, first, second) = (128, 32, 64);
    let a = ramp(first, k);
    let b: Vec<f32> = ramp(second, k).iter().map(|v| v * 0.37).collect();
    let joined: Vec<f32> = a.iter().chain(&b).copied().collect();
    let whole = quantize_m8(&fp16_bytes(&joined), first + second, k).unwrap();
    let again = quantize_m8(&fp16_bytes(&joined), first + second, k).unwrap();
    assert!(whole.codes == again.codes && whole.scales == again.scales);
    assert_eq!(
        code_at(&whole, first + second, k, first, 0),
        code_at(
            &quantize_m8(&fp16_bytes(&b), second, k).unwrap(),
            second,
            k,
            0,
            0
        )
    );
}

#[test]
fn shapes_without_a_copy_are_refused() {
    assert!(m8_packable(32, 128));
    assert!(!m8_packable(48, 128), "N must be whole tiles");
    assert!(!m8_packable(32, 192), "K must be whole scale blocks");
    assert!(!m8_packable(0, 128));
    assert!(quantize_m8(&fp16_bytes(&ramp(32, 128)), 32, 64).is_err());
    assert!(quantize_m8(&[0u8; 10], 32, 128).is_err());
}

#[test]
fn the_dispatch_rule_is_the_one_the_engine_follows() {
    for rows in 1..=M8_MAX_ROWS {
        assert!(uses_m8(rows));
        for tensor in [
            DraftTensor::Q,
            DraftTensor::O,
            DraftTensor::AttnConv,
            DraftTensor::MlpConv,
            DraftTensor::GateUp,
            DraftTensor::Down,
        ] {
            assert!(!needs_fp16(tensor, rows), "{tensor:?} at {rows} rows");
        }
    }
    assert!(!uses_m8(M8_MAX_ROWS + 1) && !uses_m8(0));
    assert!(needs_fp16(DraftTensor::GateUp, M8_MAX_ROWS + 1));
    assert!(needs_fp16(DraftTensor::GateUp, UNBOUNDED_DRAFT_ROWS));
    for tensor in [DraftTensor::Fc, DraftTensor::K, DraftTensor::V] {
        assert!(
            needs_fp16(tensor, 1),
            "{tensor:?} serves the context in chunks of any size"
        );
    }
}

#[test]
fn the_meta_round_trips_and_refuses_a_malformed_tensor() {
    let meta = M8Meta {
        max_draft_rows: 7,
        o_scaled: true,
    };
    assert_eq!(M8Meta::decode(&meta.encode()).unwrap(), meta);
    let unbounded = M8Meta {
        max_draft_rows: UNBOUNDED_DRAFT_ROWS,
        o_scaled: false,
    };
    assert_eq!(M8Meta::decode(&unbounded.encode()).unwrap(), unbounded);
    assert!(M8Meta::decode(&[7]).is_err());
    assert!(M8Meta::decode(&[0, 1]).is_err());
}
