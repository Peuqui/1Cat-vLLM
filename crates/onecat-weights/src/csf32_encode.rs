// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Test writer of `csf_32x2_v1` data, after the format description in `csf32.rs`. It takes the
// simplest valid choice: the base of a row is its smallest scale (no more than the format allows),
// and every scale a code cannot reach from there becomes an exception.

use super::{BLOCK_ROWS, Csf32Parts, Layout, MAX_BASE};

/// The five parts of one scale matrix, as the checkpoint stores them.
pub(crate) struct Encoded {
    pub bases: Vec<u8>,
    pub codes: Vec<u8>,
    pub page_bases: Vec<u8>,
    pub offsets: Vec<u8>,
    pub exceptions: Vec<u8>,
}

impl Encoded {
    pub(super) fn parts(&self) -> Csf32Parts<'_> {
        Csf32Parts {
            bases: &self.bases,
            codes: &self.codes,
            page_bases: &self.page_bases,
            offsets: &self.offsets,
            exceptions: &self.exceptions,
        }
    }
}

/// Encodes the scale matrix `[rows, cols]` (row-major); `rows` is a multiple of 32.
pub(crate) fn encode(scale: &[u8], rows: usize, cols: usize) -> Encoded {
    let layout = Layout::new(rows, cols);
    let bases: Vec<u8> = scale
        .chunks(cols)
        .map(|row| row.iter().fold(MAX_BASE, |low, &value| low.min(value)))
        .collect();
    // One four-bit code per scale, in stream order.
    let mut fields = vec![0u8; rows * cols];
    let mut records: Vec<u16> = Vec::new();
    let mut offsets: Vec<u16> = Vec::new();
    let mut page_bases: Vec<u32> = Vec::new();
    let mut page_start = 0;
    for b in 0..layout.num_blocks() {
        if page_bases.len() == layout.block_page[b] {
            if b > 0 {
                offsets.push((records.len() - page_start) as u16);
            }
            page_start = records.len();
            page_bases.push(2 * page_start as u32);
        }
        offsets.push((records.len() - page_start) as u16);
        let width = layout.block_width[b];
        for r in 0..BLOCK_ROWS {
            let row = layout.block_row[b] * BLOCK_ROWS + r;
            for c in 0..width {
                let value = scale[row * cols + layout.block_pair[b] * 2 + c];
                match value.checked_sub(bases[row]).filter(|&code| code < 16) {
                    Some(code) => fields[layout.field_start[b] + r * width + c] = code,
                    None => records.push(u16::from(value) << 8 | (2 * r + c) as u16),
                }
            }
        }
    }
    offsets.push((records.len() - page_start) as u16);
    Encoded {
        bases,
        codes: fields.chunks(2).map(|two| two[0] | two[1] << 4).collect(),
        page_bases: page_bases.iter().flat_map(|v| v.to_le_bytes()).collect(),
        offsets: offsets.iter().flat_map(|v| v.to_le_bytes()).collect(),
        exceptions: records.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}
