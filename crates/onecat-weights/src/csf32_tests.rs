// SPDX-License-Identifier: Apache-2.0
// Round trip against a port of the reference encoder (`csf32_scales.py::encode_csf32`). The tests
// against the real checkpoint are `#[ignore]`d and need `CSF32_GOLDEN_DIR` (and `GLM_CHECKPOINT_DIR`).

use onecat_plan::test_env;

use super::*;
use crate::st_reader::RawSafetensorsStore;

struct Encoded {
    bases: Vec<u8>,
    codes: Vec<u8>,
    page_bases: Vec<u8>,
    offsets: Vec<u8>,
    exceptions: Vec<u8>,
}

impl Encoded {
    fn parts(&self) -> Csf32Parts<'_> {
        Csf32Parts {
            bases: &self.bases,
            codes: &self.codes,
            page_bases: &self.page_bases,
            offsets: &self.offsets,
            exceptions: &self.exceptions,
        }
    }
}

/// A row's base starts its most covering 16-wide window, the lowest on a tie.
fn row_base(row: &[u8]) -> u8 {
    let mut hist = [0usize; 256];
    for &v in row {
        hist[usize::from(v)] += 1;
    }
    let cover = |start: usize| hist[start..(start + 16).min(256)].iter().sum::<usize>();
    let mut best = 0usize;
    for start in 0..=usize::from(MAX_BASE) {
        if cover(start) > cover(best) {
            best = start;
        }
    }
    best as u8
}

fn encode(scale: &[u8], rows: usize, cols: usize) -> Encoded {
    let layout = Layout::new(rows, cols).unwrap();
    let bases: Vec<u8> = scale.chunks(cols).map(row_base).collect();
    let mut codes = vec![0u8; (rows * cols).div_ceil(2)];
    let mut page_bases = vec![0u32; layout.num_pages()];
    let mut offsets = vec![0u16; layout.num_blocks() + layout.num_pages()];
    let mut exceptions: Vec<u16> = Vec::new();
    let (mut entry, mut origin, mut previous_page) = (0usize, 0usize, usize::MAX);
    for b in 0..layout.num_blocks() {
        let page = layout.block_page[b];
        if page != previous_page {
            if previous_page != usize::MAX {
                entry += 1;
            }
            origin = exceptions.len();
            page_bases[page] = 2 * origin as u32;
            offsets[entry] = 0;
            previous_page = page;
        }
        let (row0, col0) = (layout.block_row[b] * BLOCK_ROWS, layout.block_pair[b] * 2);
        let width = layout.block_width[b];
        let mut field = layout.field_start[b];
        for r in 0..BLOCK_ROWS {
            let base = bases[row0 + r];
            for c in 0..width {
                let value = scale[(row0 + r) * cols + col0 + c];
                let offset = if base <= value && usize::from(value) < usize::from(base) + 16 {
                    value - base
                } else {
                    exceptions.push(u16::from(value) << 8 | (2 * r + c) as u16);
                    0
                };
                codes[field / 2] |= offset << (4 * (field % 2));
                field += 1;
            }
        }
        entry += 1;
        offsets[entry] = (exceptions.len() - origin) as u16;
    }
    Encoded {
        bases,
        codes,
        page_bases: page_bases.iter().flat_map(|v| v.to_le_bytes()).collect(),
        offsets: offsets.iter().flat_map(|v| v.to_le_bytes()).collect(),
        exceptions: exceptions.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

/// Deterministic scales: a per-row level with small jitter and rare far outliers (the exceptions).
fn synthetic_scales(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize
    };
    let mut out = vec![0u8; rows * cols];
    for r in 0..rows {
        let level = 40 + next() % 150;
        for c in 0..cols {
            out[r * cols + c] = if next() % 53 == 0 {
                (next() % 256) as u8
            } else {
                (level + next() % 16) as u8
            };
        }
    }
    out
}

#[test]
fn round_trip_covers_tiles_pages_and_odd_columns() {
    // 4096x256 spans several pages (32 tiles = 128 block rows x 2 pairs at 4 rows x 2 pairs/tile);
    // 160 rows x 7 cols has a partial tile row and a single-column last pair.
    for (rows, cols, seed) in [
        (4096, 256, 1),
        (160, 7, 2),
        (32, 1, 3),
        (96, 128, 4),
        (2048, 3, 5),
    ] {
        let scale = synthetic_scales(rows, cols, seed);
        let enc = encode(&scale, rows, cols);
        assert_eq!(
            decode_csf32(&enc.parts(), rows, cols).unwrap(),
            scale,
            "{rows}x{cols}"
        );
    }
}

#[test]
fn round_trip_has_exceptions_and_several_pages() {
    let (rows, cols) = (4096, 256);
    let enc = encode(&synthetic_scales(rows, cols, 1), rows, cols);
    assert!(!enc.exceptions.is_empty());
    assert!(enc.page_bases.len() / 4 > 1);
}

#[test]
fn rejects_parts_that_disagree_with_the_geometry() {
    let (rows, cols) = (64, 16);
    let mut enc = encode(&synthetic_scales(rows, cols, 7), rows, cols);
    assert!(decode_csf32(&enc.parts(), 32, cols).is_err());
    enc.bases[0] = MAX_BASE + 1;
    assert!(decode_csf32(&enc.parts(), rows, cols).is_err());
}

#[test]
fn rejects_exception_index_that_skips_records() {
    let (rows, cols) = (4096, 256);
    let mut enc = encode(&synthetic_scales(rows, cols, 1), rows, cols);
    enc.exceptions.truncate(enc.exceptions.len() - 2);
    assert!(decode_csf32(&enc.parts(), rows, cols).is_err());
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

/// Real checkpoint tensors decoded by the Python reference (`CSF32_GOLDEN_DIR` holds, per tensor,
/// `<tag>_<rows>x<cols>.{bases,codes,page_bases,offsets,exceptions,out}`).
#[test]
#[ignore = "needs CSF32_GOLDEN_DIR: real checkpoint tensors decoded by the Python reference"]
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
