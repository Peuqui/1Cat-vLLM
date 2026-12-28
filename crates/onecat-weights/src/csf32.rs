// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// NVFP4 block scales in the `csf_32x2_v1` form of ModelOpt checkpoints: the reader.
//
// The form stores the FP8 scale matrix (R rows by C = K / 16 columns) as five tensors:
//   bases       u8  [R]        one byte per row, at most 240
//   codes       u8  [R*C/2]    a four-bit number per scale, the low nibble first
//   exceptions  u16 [records]  `value << 8 | 2 * row + column`, the position within a block
//   offsets     u16 [B + P]    record counts from the page's start, one more per page to close it
//   page_bases  u32 [P]        twice the number of records before the page
// A scale is its row's base plus its code, unless an exception replaces it. The B blocks of 32 rows
// by two columns (one for the last column of an odd C) are stored tile by tile: a tile is 4 block
// rows by 2 column pairs, tiles run row by row, and inside a tile the first column pair comes
// first. A page is 32 tiles. The exceptions of a block are listed by rising position.
//
// Reference: local-inference-lab `docs/csf-scale-blocks.md` as implemented by TensorFold (Apache-2.0),
// https://github.com/ashhart/TensorFold/blob/main/zig/src/core/nvfp4_csf32.zig

use anyhow::{Result, bail, ensure};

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
    /// `rows` is a multiple of 32 and `cols` is positive.
    fn new(rows: usize, cols: usize) -> Self {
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
        layout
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
    ensure!(
        rows > 0 && rows.is_multiple_of(BLOCK_ROWS) && cols > 0,
        "csf_32x2_v1 needs rows % 32 == 0 and cols > 0, got {rows}x{cols}"
    );
    let Some(scales) = rows.checked_mul(cols) else {
        bail!("csf_32x2_v1 matrix {rows}x{cols} overflows the address space");
    };
    // The lengths of the two dense parts bound the matrix before anything is sized by it.
    ensure!(
        parts.bases.len() == rows && parts.codes.len() == scales / 2,
        "csf_32x2_v1 parts disagree with a {rows}x{cols} matrix"
    );
    let layout = Layout::new(rows, cols);
    let (blocks, pages) = (layout.num_blocks(), layout.num_pages());
    ensure!(
        parts.page_bases.len() == pages * 4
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

    let mut out = vec![0u8; scales];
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
        // Within a page a block starts where the one before it ends, so the page's start is the
        // one place the index can skip or repeat records.
        if b == 0 || layout.block_page[b - 1] != page {
            ensure!(
                page_bases[page] == 2 * next_record,
                "csf_32x2_v1 page base of page {page} is not twice the records before it"
            );
            ensure!(
                low == 0,
                "csf_32x2_v1 first offset of page {page} is {low}, not 0"
            );
        }
        ensure!(low <= high, "csf_32x2_v1 block prefixes decrease");
        ensure!(
            next_record + (high - low) <= records.len(),
            "csf_32x2_v1 exception index runs past the records"
        );
        let mut previous = None;
        for &record in &records[next_record..next_record + (high - low)] {
            let at = record & 0xFF;
            ensure!(
                previous.replace(at).is_none_or(|before| before < at),
                "csf_32x2_v1 exceptions of a block are not in rising order"
            );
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
        "csf_32x2_v1 exception index does not cover all records"
    );
    Ok(out)
}

#[cfg(test)]
#[path = "csf32_encode.rs"]
pub(crate) mod encode;

#[cfg(test)]
#[path = "csf32_tests.rs"]
mod tests;
