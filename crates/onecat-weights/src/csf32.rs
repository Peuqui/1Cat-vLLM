// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — ModelOpt `csf_32x2_v1` NVFP4 block scales: lossless decode.
//
// A scale matrix of R rows by C groups (C = K / 16) is stored as five tensors: `bases` (u8 [R]),
// `codes` (u8 [R*C/2], four-bit offsets), `page_bases` (u32 [P]), `offsets` (u16 [B+P]) and
// `exceptions` (u16 records). A block is 32 rows by one column pair, a tile 4 block rows by 2 column
// pairs, a page 32 tiles. Blocks are streamed tile by tile (tiles row-major); inside a tile the first
// column pair's block rows come first. A scale byte is its row's base plus its offset unless an
// exception record (`value << 8 | 2 * row + column` within the block) replaces it. Each block owns the
// records `offsets[e]..offsets[e + 1]` counted from its page's origin `page_bases[page] / 2`; every
// page adds one terminal offset.
//
// Reference: local-inference-lab `docs/csf-scale-blocks.md` as implemented by TensorFold (Apache-2.0),
// https://github.com/ashhart/TensorFold/blob/main/zig/src/core/nvfp4_csf32.zig

use anyhow::{Result, ensure};

use crate::st_reader::RawSafetensorsStore;

const BLOCK_ROWS: usize = 32;
const TILE_BLOCK_ROWS: usize = 4;
const TILE_PAIRS: usize = 2;
const PAGE_TILES: usize = 32;
const MAX_BASE: u8 = 240;

/// The five stored parts of one scale matrix, as raw little-endian safetensors bytes.
pub(crate) struct Csf32Parts<'a> {
    pub bases: &'a [u8],
    pub codes: &'a [u8],
    pub page_bases: &'a [u8],
    pub offsets: &'a [u8],
    pub exceptions: &'a [u8],
}

/// Stream order of a scale matrix's blocks, indexed by the block's position in the stream.
struct Layout {
    block_row: Vec<usize>,
    block_pair: Vec<usize>,
    block_width: Vec<usize>,
    block_page: Vec<usize>,
    field_start: Vec<usize>,
}

impl Layout {
    fn new(rows: usize, cols: usize) -> Result<Self> {
        ensure!(
            rows > 0 && rows.is_multiple_of(BLOCK_ROWS) && cols > 0,
            "csf_32x2_v1 needs rows % 32 == 0 and cols > 0, got {rows}x{cols}"
        );
        let block_rows = rows / BLOCK_ROWS;
        let pairs = cols.div_ceil(2);
        let mut layout = Self {
            block_row: Vec::new(),
            block_pair: Vec::new(),
            block_width: Vec::new(),
            block_page: Vec::new(),
            field_start: Vec::new(),
        };
        let mut tile = 0usize;
        let mut field = 0usize;
        for tile_row in (0..block_rows).step_by(TILE_BLOCK_ROWS) {
            let height = TILE_BLOCK_ROWS.min(block_rows - tile_row);
            for tile_pair in (0..pairs).step_by(TILE_PAIRS) {
                let width = TILE_PAIRS.min(pairs - tile_pair);
                for at in 0..height * width {
                    let pair = tile_pair + at / height;
                    let block_width = 2.min(cols - 2 * pair);
                    layout.block_row.push(tile_row + at % height);
                    layout.block_pair.push(pair);
                    layout.block_width.push(block_width);
                    layout.block_page.push(tile / PAGE_TILES);
                    layout.field_start.push(field);
                    field += BLOCK_ROWS * block_width;
                }
                tile += 1;
            }
        }
        Ok(layout)
    }

    fn num_blocks(&self) -> usize {
        self.block_row.len()
    }

    fn num_pages(&self) -> usize {
        self.block_page.last().map_or(0, |p| p + 1)
    }
}

fn le_u16s(bytes: &[u8]) -> Vec<usize> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| usize::from(u16::from_le_bytes([b[0], b[1]])))
        .collect()
}

fn le_u32s(bytes: &[u8]) -> Vec<usize> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
        .collect()
}

/// Reads the five parts stored under `{scale_key}.csf32_{bases,codes,page_bases,offsets,exceptions}`
/// and decodes the scale matrix `[rows, cols]`.
pub(crate) fn read_csf32_scales(
    store: &RawSafetensorsStore,
    scale_key: &str,
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>> {
    let part = |name: &str| store.read_tensor(&format!("{scale_key}.csf32_{name}"));
    let (bases, codes, page_bases, offsets, exceptions) = (
        part("bases")?,
        part("codes")?,
        part("page_bases")?,
        part("offsets")?,
        part("exceptions")?,
    );
    decode_csf32(
        &Csf32Parts {
            bases: &bases,
            codes: &codes,
            page_bases: &page_bases,
            offsets: &offsets,
            exceptions: &exceptions,
        },
        rows,
        cols,
    )
}

/// Scale bytes `[rows, cols]` (row-major, FP8-E4M3 bit patterns) of one matrix. Fails when the parts
/// disagree with the geometry or with each other.
pub(crate) fn decode_csf32(parts: &Csf32Parts<'_>, rows: usize, cols: usize) -> Result<Vec<u8>> {
    let layout = Layout::new(rows, cols)?;
    let (blocks, pages) = (layout.num_blocks(), layout.num_pages());
    ensure!(
        parts.bases.len() == rows
            && parts.codes.len() == rows * cols / 2
            && parts.page_bases.len() == pages * 4
            && parts.offsets.len() == (blocks + pages) * 2
            && parts.exceptions.len().is_multiple_of(2),
        "csf_32x2_v1 parts disagree with a {rows}x{cols} matrix"
    );
    ensure!(
        parts.bases.iter().all(|&b| b <= MAX_BASE),
        "csf_32x2_v1 row base above {MAX_BASE}"
    );
    let page_bases = le_u32s(parts.page_bases);
    let offsets = le_u16s(parts.offsets);
    let records = le_u16s(parts.exceptions);

    let mut out = vec![0u8; rows * cols];
    for b in 0..blocks {
        let (row0, col0) = (layout.block_row[b] * BLOCK_ROWS, layout.block_pair[b] * 2);
        let (width, field0) = (layout.block_width[b], layout.field_start[b]);
        for r in 0..BLOCK_ROWS {
            for c in 0..width {
                let field = field0 + r * width + c;
                let nibble = (parts.codes[field / 2] >> (4 * (field % 2))) & 0xF;
                out[(row0 + r) * cols + col0 + c] = parts.bases[row0 + r] + nibble;
            }
        }
    }

    let mut next_record = 0usize;
    for b in 0..blocks {
        let page = layout.block_page[b];
        let entry = b + page;
        let (low, high) = (offsets[entry], offsets[entry + 1]);
        ensure!(low <= high, "csf_32x2_v1 block prefixes decrease");
        ensure!(
            page_bases[page] / 2 + low == next_record,
            "csf_32x2_v1 exception index does not cover the records in order"
        );
        ensure!(
            next_record + (high - low) <= records.len(),
            "csf_32x2_v1 exception index runs past the records"
        );
        for &record in &records[next_record..next_record + (high - low)] {
            let at = record & 0xFF;
            let (row, col) = (at / 2, at % 2);
            ensure!(
                row < BLOCK_ROWS && col < layout.block_width[b],
                "csf_32x2_v1 exception outside its block"
            );
            out[(layout.block_row[b] * BLOCK_ROWS + row) * cols + layout.block_pair[b] * 2 + col] =
                (record >> 8) as u8;
        }
        next_record += high - low;
    }
    ensure!(
        next_record == records.len(),
        "csf_32x2_v1 exception index does not cover the records in order"
    );
    Ok(out)
}

#[cfg(test)]
#[path = "csf32_tests.rs"]
mod tests;
