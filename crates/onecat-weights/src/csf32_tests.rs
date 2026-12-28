// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Round trips through the test writer (`csf32_encode.rs`), a vector written out from the format,
// and the refusals. The tests against the real checkpoint are `#[ignore]`d and need
// `CSF32_GOLDEN_DIR` (and `GLM_CHECKPOINT_DIR`).

use onecat_plan::test_env;

use super::encode::{Encoded, encode};
use super::*;
use crate::st_reader::RawSafetensorsStore;

/// A matrix whose rows sit at different levels, up to the top of the byte range, with a value
/// outside the code window every 41 scales.
fn scales_with_exceptions(rows: usize, cols: usize, shift: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let level = (shift + 37 * r) % 251;
        for c in 0..cols {
            let at = r * cols + c;
            let step = if at % 41 == 40 {
                16 + at % 97
            } else {
                (5 * r + 3 * c + at / 7) % 16
            };
            out.push((level + step).min(255) as u8);
        }
    }
    out
}

#[test]
fn round_trip_covers_tiles_pages_and_odd_columns() {
    // 4096x256 spans several pages (32 tiles = 128 block rows x 2 pairs at 4 rows x 2 pairs/tile);
    // 160 rows x 7 cols has a partial tile row and a single-column last pair.
    for (rows, cols, shift) in [
        (4096, 256, 1),
        (160, 7, 100),
        (32, 1, 245),
        (96, 128, 4),
        (2048, 3, 50),
    ] {
        let scale = scales_with_exceptions(rows, cols, shift);
        let enc = encode(&scale, rows, cols);
        assert_eq!(
            decode_csf32(&enc.parts(), rows, cols).unwrap(),
            scale,
            "{rows}x{cols}"
        );
    }
}

/// A `64 x 3` matrix of four blocks written byte by byte from the format: two block rows, a column
/// pair and a single column, one tile. The stream holds the tile's first column pair's block rows
/// first: (rows 0..32, columns 0..2), (rows 32..64, columns 0..2), (rows 0..32, column 2),
/// (rows 32..64, column 2). Fields are row-major in a block, the low nibble first.
#[test]
fn a_fixed_vector_of_four_blocks_decodes_to_its_matrix() {
    const ROWS: usize = 64;
    let bases: Vec<u8> = (0..ROWS).map(|r| if r < 32 { 10 } else { 100 }).collect();
    let mut codes = [
        vec![0x11u8; 32],
        vec![0x22; 32],
        vec![0x33; 16],
        vec![0x44; 16],
    ];
    // Rows 0 and 1 of the first block: offsets 1, 2 and 5, 6 in columns 0, 1.
    codes[0][0] = 0x21;
    codes[0][1] = 0x65;
    // Rows 0 and 1 of the third block: offsets 7 and 8 in column 2.
    codes[2][0] = 0x87;
    let enc = Encoded {
        bases,
        codes: codes.concat(),
        page_bases: vec![0; 4],
        // Records before each block and behind the last: 0, 0, 1, 2, 2.
        offsets: vec![0, 0, 0, 0, 1, 0, 2, 0, 2, 0],
        // Second block: 250 at its row 5, column 1. Third block: 0 at its row 31, column 0.
        exceptions: vec![2 * 5 + 1, 250, 2 * 31, 0],
    };
    let mut want = Vec::with_capacity(ROWS * 3);
    for row in 0..ROWS {
        want.extend(if row < 32 {
            [11, 11, 13]
        } else {
            [102, 102, 104]
        });
    }
    want[..3].copy_from_slice(&[11, 12, 17]);
    want[3..6].copy_from_slice(&[15, 16, 18]);
    want[(32 + 5) * 3 + 1] = 250;
    want[31 * 3 + 2] = 0;
    assert_eq!(decode_csf32(&enc.parts(), ROWS, 3).unwrap(), want);
}

/// A matrix of several pages with exceptions on each, and its parts.
fn paged() -> (usize, usize, Encoded) {
    let (rows, cols) = (4096, 256);
    let enc = encode(&scales_with_exceptions(rows, cols, 1), rows, cols);
    (rows, cols, enc)
}

fn refusal(enc: &Encoded, rows: usize, cols: usize) -> String {
    decode_csf32(&enc.parts(), rows, cols)
        .unwrap_err()
        .to_string()
}

fn page_base(enc: &Encoded, page: usize) -> u32 {
    u32::from_le_bytes(enc.page_bases[4 * page..4 * page + 4].try_into().unwrap())
}

fn set_page_base(enc: &mut Encoded, page: usize, value: u32) {
    enc.page_bases[4 * page..4 * page + 4].copy_from_slice(&value.to_le_bytes());
}

#[test]
fn round_trip_has_exceptions_and_several_pages() {
    let (_, _, enc) = paged();
    assert!(enc.page_bases.len() / 4 > 1);
    assert!(page_base(&enc, 1) > 0);
}

#[test]
fn rejects_parts_that_disagree_with_the_geometry() {
    let (rows, cols) = (64, 16);
    let mut enc = encode(&scales_with_exceptions(rows, cols, 7), rows, cols);
    assert!(decode_csf32(&enc.parts(), 32, cols).is_err());
    enc.bases[0] = MAX_BASE + 1;
    assert!(decode_csf32(&enc.parts(), rows, cols).is_err());
}

#[test]
fn rejects_exception_index_that_skips_records() {
    let (rows, cols, mut enc) = paged();
    enc.exceptions.truncate(enc.exceptions.len() - 2);
    assert!(decode_csf32(&enc.parts(), rows, cols).is_err());
}

#[test]
fn rejects_an_odd_page_base() {
    let (rows, cols, mut enc) = paged();
    let odd = page_base(&enc, 1) + 1;
    set_page_base(&mut enc, 1, odd);
    let err = refusal(&enc, rows, cols);
    assert!(err.contains("page base of page 1"), "{err}");
}

/// Offsets that start at 1 with a page base two lower address the same records.
#[test]
fn rejects_a_page_whose_first_offset_is_not_zero() {
    let (rows, cols, mut enc) = paged();
    let layout = Layout::new(rows, cols);
    let lower = page_base(&enc, 1) - 2;
    set_page_base(&mut enc, 1, lower);
    // Entry `b + page` of every block of page 1, and the closing one behind them.
    let first = layout.block_page.iter().position(|&p| p == 1).unwrap() + 1;
    let end = layout.block_page.iter().rposition(|&p| p == 1).unwrap() + 3;
    for entry in first..end {
        let value = u16::from_le_bytes([enc.offsets[2 * entry], enc.offsets[2 * entry + 1]]) + 1;
        enc.offsets[2 * entry..2 * entry + 2].copy_from_slice(&value.to_le_bytes());
    }
    let err = refusal(&enc, rows, cols);
    // The page base is refused first; with it restored the offset is.
    assert!(err.contains("page base of page 1"), "{err}");
    set_page_base(&mut enc, 1, lower + 2);
    let err = refusal(&enc, rows, cols);
    assert!(err.contains("first offset of page 1 is 1"), "{err}");
}

#[test]
fn rejects_exceptions_that_do_not_rise_within_their_block() {
    let (rows, cols) = (32, 2);
    let mut scale = vec![10u8; rows * cols];
    scale[3] = 200;
    scale[8] = 201;
    let enc = encode(&scale, rows, cols);
    let records = enc.exceptions.clone();
    assert_eq!(records.len(), 4);
    // The same two records, swapped, and the first one twice.
    for bad in [
        [&records[2..], &records[..2]].concat(),
        [&records[..2], &records[..2]].concat(),
    ] {
        let enc = Encoded {
            exceptions: bad,
            ..encode(&scale, rows, cols)
        };
        let err = refusal(&enc, rows, cols);
        assert!(err.contains("not in rising order"), "{err}");
    }
}

#[test]
fn rejects_a_matrix_that_overflows() {
    let enc = encode(&[0; 64], 32, 2);
    let err = refusal(&enc, usize::MAX - 31, 2);
    assert!(err.contains("overflows"), "{err}");
}

#[test]
fn rejects_row_count_not_multiple_of_32() {
    let parts = Csf32Parts {
        bases: &[],
        codes: &[],
        page_bases: &[],
        offsets: &[],
        exceptions: &[],
    };
    assert!(decode_csf32(&parts, 33, 16).is_err());
}

/// Real checkpoint tensors decoded by a reference decoder (`CSF32_GOLDEN_DIR` holds, per tensor,
/// `<tag>_<rows>x<cols>.{bases,codes,page_bases,offsets,exceptions,out}`).
#[test]
#[ignore = "needs CSF32_GOLDEN_DIR: real checkpoint tensors decoded by a reference decoder"]
fn decodes_real_checkpoint_tensors_like_the_reference() {
    let dir = test_env::require_path("CSF32_GOLDEN_DIR").unwrap();
    let mut checked = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "out") {
            continue;
        }
        let tag = path.file_stem().unwrap().to_str().unwrap().to_string();
        let (rows, cols) = tag.rsplit_once('_').unwrap().1.split_once('x').unwrap();
        let (rows, cols): (usize, usize) = (rows.parse().unwrap(), cols.parse().unwrap());
        let read = |part: &str| std::fs::read(path.with_extension(part)).unwrap();
        let (bases, codes, page_bases, offsets, exceptions) = (
            read("bases"),
            read("codes"),
            read("page_bases"),
            read("offsets"),
            read("exceptions"),
        );
        let parts = Csf32Parts {
            bases: &bases,
            codes: &codes,
            page_bases: &page_bases,
            offsets: &offsets,
            exceptions: &exceptions,
        };
        assert_eq!(
            decode_csf32(&parts, rows, cols).unwrap(),
            read("out"),
            "{tag}"
        );
        checked += 1;
    }
    assert!(checked > 0, "no golden tensors found");
}

/// The MoE packer's scale reader on the real GLM checkpoint (`GLM_CHECKPOINT_DIR`) reproduces the
/// reference decode of expert 0, layer 3 (`CSF32_GOLDEN_DIR`).
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, CSF32_GOLDEN_DIR: the GLM checkpoint and the reference decode of its scales"]
fn moe_packer_reads_csf_scales_of_the_real_checkpoint() {
    let checkpoint = test_env::require_path("GLM_CHECKPOINT_DIR").unwrap();
    let golden = test_env::require_path("CSF32_GOLDEN_DIR").unwrap();
    use crate::pack_qwen4::pack_qwen4_moe::{
        Qwen4MoeSourceFmt, detect_moe_source_fmt, read_nvfp4_block_scales,
    };
    let store = RawSafetensorsStore::open(std::path::Path::new(&checkpoint)).unwrap();
    let mlp = "model.language_model.layers.3.mlp";
    assert_eq!(
        detect_moe_source_fmt(&store, mlp),
        Qwen4MoeSourceFmt::PerExpertNvfp4Modelopt
    );
    for (proj, tag) in [
        ("gate_proj", "l3_e0_gate_proj_2048x256"),
        ("down_proj", "l3_e0_down_proj_4096x128"),
    ] {
        let prefix = format!("{mlp}.experts.0.{proj}");
        let code_shape = store
            .meta(&format!("{prefix}.weight"))
            .unwrap()
            .shape
            .clone();
        let (scales, shape) = read_nvfp4_block_scales(&store, &prefix, &code_shape).unwrap();
        let expected =
            std::fs::read(std::path::Path::new(&golden).join(format!("{tag}.out"))).unwrap();
        assert_eq!(scales, expected, "{tag}");
        assert_eq!(shape.iter().product::<usize>(), expected.len());
    }
}

/// A safetensors file of raw tensors, each `(name, dtype, shape, bytes)`.
fn write_safetensors(path: &std::path::Path, tensors: &[(String, &str, Vec<usize>, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]
            }),
        );
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&header);
    file.extend_from_slice(&data);
    std::fs::write(path, file).unwrap();
}

#[test]
fn the_moe_packer_takes_compressed_block_scales_for_plain_ones() {
    use crate::pack_qwen4::pack_qwen4_moe::{
        Qwen4MoeSourceFmt, detect_moe_source_fmt, read_nvfp4_block_scales,
    };
    let (rows, cols) = (32, 6);
    let scale = scales_with_exceptions(rows, cols, 7);
    let parts = encode(&scale, rows, cols);
    let gate = "mlp.experts.0.gate_proj";
    let part = |name: &str, dtype, width: usize, bytes: &[u8]| {
        (
            format!("{gate}.weight_scale.csf32_{name}"),
            dtype,
            vec![bytes.len() / width],
            bytes.to_vec(),
        )
    };
    let dir = std::env::temp_dir().join(format!("onecat_csf32_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    write_safetensors(
        &dir.join("model.safetensors"),
        &[
            (
                format!("{gate}.weight"),
                "U8",
                vec![rows, cols * 8],
                vec![0; rows * cols * 8],
            ),
            (
                format!("{gate}.weight_scale_2"),
                "F32",
                vec![1],
                1.0f32.to_le_bytes().to_vec(),
            ),
            part("bases", "U8", 1, &parts.bases),
            part("codes", "U8", 1, &parts.codes),
            part("page_bases", "U32", 4, &parts.page_bases),
            part("offsets", "U16", 2, &parts.offsets),
            part("exceptions", "U16", 2, &parts.exceptions),
        ],
    );
    let store = RawSafetensorsStore::open(&dir).unwrap();
    assert_eq!(
        detect_moe_source_fmt(&store, "mlp"),
        Qwen4MoeSourceFmt::PerExpertNvfp4Modelopt
    );
    let (read, shape) = read_nvfp4_block_scales(&store, gate, &[rows, cols * 8]).unwrap();
    assert_eq!((read, shape), (scale, vec![rows, cols]));
    let err = read_nvfp4_block_scales(&store, gate, &[rows])
        .unwrap_err()
        .to_string();
    assert!(err.contains("are not 2-D"), "{err}");
    std::fs::remove_dir_all(&dir).unwrap();
}
