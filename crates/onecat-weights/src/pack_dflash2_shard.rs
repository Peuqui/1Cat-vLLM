// SPDX-License-Identifier: Apache-2.0
// Tensor-parallel shards of the FP16 DFlash2 projections, shared by the DFlash2 and DMTP packers.

use std::borrow::Cow;

use anyhow::{Result, bail};

use super::{OnecwTensorSink, emit_rank};
use crate::pack_qwen4_aux::split_cols_tp;

#[derive(Clone, Copy)]
pub(super) enum Shard2d {
    Axis0,
    Axis1,
    Kv(usize, usize),
}

/// One rank's FP16 rows of a projection.
pub(super) struct RankShard<'a> {
    pub data: Cow<'a, [u8]>,
    pub rows: usize,
    pub cols: usize,
}

/// Splits a 2-D FP16 tensor for `tp` ranks (one entry per rank, in rank order).
pub(super) fn shard_2d<'a>(
    dst: &str,
    fp16: &'a [u8],
    sh: &[usize],
    mode: Shard2d,
    tp: usize,
) -> Result<Vec<RankShard<'a>>> {
    if sh.len() != 2 {
        bail!("expected 2D tensor for '{dst}', got shape {sh:?}");
    }
    let (rows, cols, rb) = (sh[0], sh[1], sh[1] * 2);
    let split_rows = || -> Result<Vec<RankShard<'a>>> {
        if !rows.is_multiple_of(tp) {
            bail!("'{dst}' rows {rows} not divisible by tp_size {tp}");
        }
        let (lr, sb) = (rows / tp, (rows / tp) * rb);
        Ok((0..tp)
            .map(|r| RankShard {
                data: Cow::Borrowed(&fp16[r * sb..(r + 1) * sb]),
                rows: lr,
                cols,
            })
            .collect())
    };
    match mode {
        Shard2d::Axis0 => split_rows(),
        Shard2d::Axis1 => Ok(split_cols_tp(fp16, rows, cols, 2, tp)?
            .into_iter()
            .map(|data| RankShard {
                data: Cow::Owned(data),
                rows,
                cols: cols / tp,
            })
            .collect()),
        Shard2d::Kv(kvh, _) if kvh >= tp && kvh.is_multiple_of(tp) => split_rows(),
        Shard2d::Kv(kvh, hd) if tp.is_multiple_of(kvh.max(1)) => {
            let (reps, hb) = (tp / kvh.max(1), hd * rb);
            Ok((0..tp)
                .map(|r| {
                    let h = r / reps;
                    RankShard {
                        data: Cow::Borrowed(&fp16[h * hb..(h + 1) * hb]),
                        rows: hd,
                        cols,
                    }
                })
                .collect())
        }
        Shard2d::Kv(kvh, _) => bail!("incompatible KV heads {kvh} for tp_size {tp} in '{dst}'"),
    }
}

/// Per rank, the rank's gate rows followed by its up rows (one fused `gate_up` projection).
pub(super) fn fuse_gate_up(
    dst: &str,
    gate: &[u8],
    gs: &[usize],
    up: &[u8],
    us: &[usize],
    tp: usize,
) -> Result<Vec<RankShard<'static>>> {
    if gs.len() != 2 || us != gs || !gs[0].is_multiple_of(tp) {
        bail!("'{dst}' gate/up shape mismatch or indivisible by tp={tp}: gate={gs:?}, up={us:?}");
    }
    let (lr, cols) = (gs[0] / tp, gs[1]);
    let hb = lr * cols * 2;
    Ok((0..tp)
        .map(|r| {
            let mut fused = Vec::with_capacity(2 * hb);
            fused.extend_from_slice(&gate[r * hb..(r + 1) * hb]);
            fused.extend_from_slice(&up[r * hb..(r + 1) * hb]);
            RankShard {
                data: Cow::Owned(fused),
                rows: 2 * lr,
                cols,
            }
        })
        .collect())
}

/// Writes every rank's shard as the FP16 tensor `dst`.
pub(super) fn emit_shards<W: OnecwTensorSink>(
    ws: &mut [W],
    dst: &str,
    shards: &[RankShard<'_>],
) -> Result<()> {
    for (w, shard) in ws.iter_mut().zip(shards) {
        emit_rank(w, dst, &shard.data, shard.rows, shard.cols)?;
    }
    Ok(())
}

pub(super) fn emit_2d<W: OnecwTensorSink>(
    ws: &mut [W],
    dst: &str,
    fp16: &[u8],
    sh: &[usize],
    mode: Shard2d,
    tp: usize,
) -> Result<()> {
    emit_shards(ws, dst, &shard_2d(dst, fp16, sh, mode, tp)?)
}

pub(super) fn emit_fused_gu_2d<W: OnecwTensorSink>(
    ws: &mut [W],
    dst: &str,
    gate: &[u8],
    gs: &[usize],
    up: &[u8],
    us: &[usize],
    tp: usize,
) -> Result<()> {
    emit_shards(ws, dst, &fuse_gate_up(dst, gate, gs, up, us, tp)?)
}
