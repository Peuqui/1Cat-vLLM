// SPDX-License-Identifier: Apache-2.0
// Round trips and rejections of the six-bit scale planes; the real-pack test is `#[ignore]`d and
// needs `GLM_PACKS_DIR`.

use onecat_plan::test_env;

use super::*;
use crate::onecw_writer::OnecwFile;

/// Deterministic xorshift so the tests need no random-number crate.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Rows whose span is exactly `span` (base at `first`, one group at the top, one at the base).
fn rows_with_span(rng: &mut Rng, experts: usize, rows: usize, groups: usize, span: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(experts * rows * groups);
    for _ in 0..experts * rows {
        let base = (rng.next() % (0x7F - u64::from(span))) as u8;
        let mut row: Vec<u8> = (0..groups)
            .map(|_| base + (rng.next() % (u64::from(span) + 1)) as u8)
            .collect();
        row[0] = base;
        row[groups - 1] = base + span;
        out.extend(row);
    }
    out
}

#[test]
fn round_trip_is_bit_exact_at_the_span_limits() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for span in [0u8, 1, 15, 16, 31, 32, 47, 63] {
        let scales = rows_with_span(&mut rng, 3, 5, 8, span);
        let planes = encode_scale_planes(&scales, 3, 5, 8).unwrap();
        assert_eq!(
            decode_scale_planes(&planes, 3, 5, 8).unwrap(),
            scales,
            "span {span}"
        );
    }
}

#[test]
fn round_trip_is_bit_exact_for_random_rows() {
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    for groups in [4usize, 8, 128, 256] {
        let mut scales = Vec::new();
        for _ in 0..4 * 7 {
            let span = (rng.next() % 64) as u8;
            scales.extend(rows_with_span(&mut rng, 1, 1, groups, span));
        }
        let planes = encode_scale_planes(&scales, 4, 7, groups).unwrap();
        assert_eq!(
            decode_scale_planes(&planes, 4, 7, groups).unwrap(),
            scales,
            "G {groups}"
        );
    }
}

#[test]
fn bit_positions_follow_the_documented_layout() {
    // Row 0: base 0x10, deltas 0, 1, 32, 63 -> nibbles 0, 1, 0, 15 and high bits 0, 0, 2, 3.
    let planes =
        encode_scale_planes(&[0x10, 0x11, 0x30, 0x4F, 0x10, 0x10, 0x10, 0x10], 1, 2, 4).unwrap();
    assert_eq!(planes[..2], [0x10, 0x10]);
    assert_eq!(planes[2..6], [0x10, 0xF0, 0x00, 0x00]);
    assert_eq!(planes[6..], [0b1110_0000, 0x00]);
}

#[test]
fn size_is_rows_times_one_plus_three_quarters_groups() {
    assert_eq!(plane_bytes_per_expert(4096, 256).unwrap(), 790_528);
    assert_eq!(plane_bytes_per_expert(4096, 128).unwrap(), 397_312);
    let planes = encode_scale_planes(&[0x38; 2 * 6 * 8], 2, 6, 8).unwrap();
    assert_eq!(planes.len(), 2 * 6 * (1 + 3 * 8 / 4));
}

#[test]
fn span_of_64_is_rejected_with_expert_and_row() {
    let mut scales = vec![0x30u8; 2 * 3 * 4];
    scales[(3 + 2) * 4 + 1] = 0x30 + 64; // expert 1, row 2
    let err = encode_scale_planes(&scales, 2, 3, 4)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("expert 1 row 2") && err.contains("span 64"),
        "{err}"
    );
}

#[test]
fn bytes_from_0x7f_on_are_rejected() {
    for bad in [0x7Fu8, 0x80, 0xFF] {
        let mut scales = vec![0x7Eu8; 2 * 2 * 4];
        scales[4 + 3] = bad; // expert 0, row 1
        let err = encode_scale_planes(&scales, 2, 2, 4)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("expert 0 row 1") && err.contains("0x7f"),
            "{bad:#x}: {err}"
        );
    }
}

#[test]
fn shapes_and_lengths_are_checked() {
    assert!(plane_bytes_per_expert(4, 6).is_err());
    assert!(encode_scale_planes(&[0u8; 12], 1, 2, 6).is_err());
    assert!(encode_scale_planes(&[0u8; 7], 1, 2, 4).is_err());
    assert!(decode_scale_planes(&[0u8; 7], 1, 2, 4).is_err());
}

/// Layer 43 `w2` of the finished stage-4 pack (`GLM_PACKS_DIR/stage4/rank0.1cw`, read-only) holds the widest row span of all 84 GLM-5.3 expert scale tensors (56); it survives
/// the round trip byte for byte.
#[test]
#[ignore = "needs GLM_PACKS_DIR: the finished GLM-5.3 PP5 packs (stage4/rank0.1cw)"]
fn real_pack_widest_scales_round_trip() {
    let packs = test_env::require_path("GLM_PACKS_DIR").unwrap();
    let file = OnecwFile::open(&std::path::Path::new(&packs).join("stage4/rank0.1cw")).unwrap();
    let name = "layers.43.mlp.experts.w2.weight_scale";
    let shape: Vec<usize> = file
        .tensor(name)
        .unwrap_or_else(|| panic!("missing '{name}'"))
        .shape
        .iter()
        .map(|&d| usize::try_from(d).unwrap())
        .collect();
    let [experts, rows, groups] = shape[..] else {
        panic!("{name} has shape {shape:?}, expected [E, N, G]");
    };
    let scales = file.read_tensor_bytes(name).unwrap().unwrap();
    let widest = scales
        .chunks_exact(groups)
        .map(|r| r.iter().max().unwrap() - r.iter().min().unwrap())
        .max()
        .unwrap();
    eprintln!("{name}: {experts} x {rows} x {groups}, widest row span {widest}");
    assert!(widest == 56, "unexpected widest span {widest}");
    let planes = encode_scale_planes(&scales, experts, rows, groups).unwrap();
    assert_eq!(
        planes.len(),
        experts * plane_bytes_per_expert(rows, groups).unwrap()
    );
    assert!(decode_scale_planes(&planes, experts, rows, groups).unwrap() == scales);
}
