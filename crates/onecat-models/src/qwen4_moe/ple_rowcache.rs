// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Safe `onecat-models` helpers for decoding PLE rows fetched through `HostRowCache`.

use anyhow::Result;
use onecat_ops::HostRowCache;

use super::decode_ple_rows_serial;
use super::ple_prefetch::PleRowDecoder;

/// Fetches `row_offs` in 512-row batches from `rc` and decodes them contiguously into `dst`.
pub(super) fn decode_rows_via_rowcache(
    rc: &HostRowCache,
    row_offs: &[usize],
    row_dim: usize,
    decoder: &PleRowDecoder,
    dst: &mut [u16],
) -> Result<()> {
    let rb = decoder.row_bytes;
    let chunk = row_offs.len().min(512);
    let mut raw = vec![0u8; chunk * rb];
    let seq: Vec<usize> = (0..chunk).map(|i| i * rb).collect();
    let mut i = 0;
    while i < row_offs.len() {
        let end = (i + 512).min(row_offs.len());
        let cnt = end - i;
        rc.fetch_rows_into(&row_offs[i..end], rb, &mut raw[..cnt * rb])?;
        decode_ple_rows_serial(
            &raw[..cnt * rb],
            &seq[..cnt],
            row_dim,
            decoder,
            &mut dst[i * row_dim..end * row_dim],
        )?;
        i = end;
    }
    Ok(())
}

/// Fetches `actual_b * rows_per_seq` rows in one batch from `rc` and scatters decoded
/// embeddings into `h_buf` at stride `seq_stride_emb` starting at `seq_offset_emb`.
#[allow(clippy::too_many_arguments)]
pub(super) fn decode_strided_via_rowcache(
    rc: &HostRowCache,
    row_offs: &[usize],
    actual_b: usize,
    rows_per_seq: usize,
    row_dim: usize,
    seq_stride_tokens: usize,
    seq_offset_tokens: usize,
    decoder: &PleRowDecoder,
    h_buf: &mut [u16],
) -> Result<()> {
    let rb = decoder.row_bytes;
    let emb_dim = 16 * row_dim;
    let total_rows = actual_b * rows_per_seq;
    let mut staged = vec![0u8; total_rows * rb];
    rc.fetch_rows_into(&row_offs[..total_rows], rb, &mut staged)?;
    let seq: Vec<usize> = (0..rows_per_seq).map(|i| i * rb).collect();
    for s in 0..actual_b {
        let src = &staged[s * rows_per_seq * rb..(s + 1) * rows_per_seq * rb];
        let dst_start = (s * seq_stride_tokens + seq_offset_tokens) * emb_dim;
        let dst_len = rows_per_seq * row_dim;
        decode_ple_rows_serial(
            src,
            &seq,
            row_dim,
            decoder,
            &mut h_buf[dst_start..dst_start + dst_len],
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fill_split_verify_anchors_via_rowcache(
    rc: &HostRowCache,
    table: &super::types::PleTable,
    anchor_tokens: &[i32],
    state_slots: &[i32],
    ctx_at: impl Fn(i32) -> [i64; 2],
    actual_b: usize,
    k1: usize,
    anchor_ctx: &mut [[i64; 2]],
    h_buf: &mut [u16],
) -> Result<()> {
    let mut offs = [0usize; 64 * 16];
    for s in 0..actual_b {
        let ctx = ctx_at(state_slots[s]);
        let cur = anchor_tokens[s] as i64;
        table.compute_token_row_offs(cur, ctx[1], ctx[0], &mut offs[s * 16..(s + 1) * 16]);
        anchor_ctx[s] = [ctx[1], cur];
    }
    decode_strided_via_rowcache(
        rc,
        &offs,
        actual_b,
        16,
        table.row_dim,
        k1,
        0,
        &table.decoder,
        h_buf,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn decode_split_verify_drafts(
    table: &super::types::PleTable,
    row_offs: &[usize],
    actual_b: usize,
    k: usize,
    k1: usize,
    h_buf: &mut [u16],
) -> Result<()> {
    let row_dim = table.row_dim;
    let emb_dim = 16 * row_dim;
    if let Some(rc) = &table.rowcache {
        return decode_strided_via_rowcache(
            rc,
            row_offs,
            actual_b,
            k * 16,
            row_dim,
            k1,
            1,
            &table.decoder,
            h_buf,
        );
    }
    for s in 0..actual_b {
        decode_ple_rows_serial(
            table.mmap.as_slice(),
            &row_offs[s * k * 16..(s + 1) * k * 16],
            row_dim,
            &table.decoder,
            &mut h_buf[(s * k1 + 1) * emb_dim..(s + 1) * k1 * emb_dim],
        )?;
    }
    Ok(())
}
