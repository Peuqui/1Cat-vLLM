// SPDX-License-Identifier: Apache-2.0
// Round trips and rejections of the six-bit scale planes; the real-pack test is `#[ignore]`d and
// needs `GLM_PACKS_DIR` and `GLM_CHECKPOINT_DIR`.

use onecat_plan::fixtures::glm_config;
use onecat_plan::{GLM_EXPERT_SCALES, glm_expert_scale_shape, test_env};

use super::*;
use crate::format::OnecwTensorMeta;
use crate::loader::LoadedTensor;
use crate::nvfp4_layout::{expert_scale_tag, expert_scales_of};
use crate::onecw_writer::OnecwFile;
use crate::pack_qwen4::pack_qwen4_moe::read_nvfp4_block_scales;
use crate::st_reader::RawSafetensorsStore;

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

/// `OnecwTensorMeta` the way the loader's tensor table holds it.
fn loaded_tensor(meta: &OnecwTensorMeta) -> LoadedTensor {
    LoadedTensor {
        name: meta.name.clone(),
        offset: meta.offset,
        nbytes: meta.nbytes,
        dtype: meta.parse_dtype().unwrap(),
        ggml_type: meta.parse_ggml_type(),
        layout: meta.parse_layout().unwrap(),
        shape: meta.shape.clone(),
        replicated: meta.replicated,
        global_scale: meta.global_scale,
        quant_group_size: 0,
    }
}

/// FP8 block scales `[experts][rows][groups]` of the routed experts of `layer` as the checkpoint
/// holds them (per expert, `gate_proj` rows before `up_proj` rows for `w13`).
fn checkpoint_scales(
    store: &RawSafetensorsStore,
    layer: usize,
    name: &str,
    experts: usize,
) -> Vec<u8> {
    let parts: &[&str] = if name == "w13" {
        &["gate_proj", "up_proj"]
    } else {
        &["down_proj"]
    };
    let mut out = Vec::new();
    for expert in 0..experts {
        for part in parts {
            let prefix = format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{part}");
            let codes = store.meta(&format!("{prefix}.weight")).unwrap();
            out.extend(
                read_nvfp4_block_scales(store, &prefix, &codes.shape)
                    .unwrap()
                    .0,
            );
        }
    }
    out
}

/// The expert scales of the finished PP5 packs (`GLM_PACKS_DIR`, read-only) are six-bit planes the
/// loader accepts by tag and size, and decoding them gives exactly the scales of the checkpoint for
/// every expert of the layer (layer 43 of stage 4 holds the widest row span of all, 56; layer 3 of
/// stage 0 the narrow ones); encoding them again gives the pack bytes.
#[test]
#[ignore = "needs GLM_PACKS_DIR, GLM_CHECKPOINT_DIR: the finished six-bit GLM-5.3 PP5 packs (stage<N>/rank0.1cw) and the checkpoint they were made from"]
fn real_pack_planes_are_the_checkpoint_scales_and_the_loader_accepts_them() {
    let packs = test_env::require_path("GLM_PACKS_DIR").unwrap();
    let store =
        RawSafetensorsStore::open(&test_env::require_path("GLM_CHECKPOINT_DIR").unwrap()).unwrap();
    let cfg = glm_config().unwrap();
    let mut widest = 0;
    for (stage, layer) in [(4, 43), (0, 3)] {
        let file = OnecwFile::open(&packs.join(format!("stage{stage}/rank0.1cw"))).unwrap();
        for name in ["w13", "w2"] {
            let tensor = format!("layers.{layer}.mlp.experts.{name}.weight_scale");
            let meta = file
                .tensor(&tensor)
                .unwrap_or_else(|| panic!("missing '{tensor}'"));
            let (experts, rows, groups) = glm_expert_scale_shape(&cfg, name).unwrap();
            assert_eq!(
                expert_scales_of(
                    &loaded_tensor(meta),
                    experts,
                    rows as i32,
                    (groups * 16) as i32
                )
                .unwrap(),
                GLM_EXPERT_SCALES,
                "{tensor}: the loader reads another scale format"
            );
            let (dtype, shape) =
                expert_scale_tag(GLM_EXPERT_SCALES, experts, rows, groups).unwrap();
            assert_eq!(
                (meta.dtype.as_str(), &meta.shape),
                (dtype, &shape),
                "{tensor}"
            );

            let planes = file.read_tensor_bytes(&tensor).unwrap().unwrap();
            let decoded = decode_scale_planes(&planes, experts, rows, groups).unwrap();
            assert!(
                encode_scale_planes(&decoded, experts, rows, groups).unwrap() == planes,
                "{tensor}: encoding the decoded scales gives other bytes"
            );
            assert!(
                decoded == checkpoint_scales(&store, layer, name, experts),
                "{tensor}: the planes decode to other scales than the checkpoint holds"
            );
            let span = decoded
                .chunks_exact(groups)
                .map(|r| r.iter().max().unwrap() - r.iter().min().unwrap())
                .max()
                .unwrap();
            eprintln!("{tensor}: {experts} x {rows} x {groups}, widest row span {span}");
            widest = widest.max(span);
        }
    }
    assert_eq!(widest, 56, "the widest row span of the real scales");
}
