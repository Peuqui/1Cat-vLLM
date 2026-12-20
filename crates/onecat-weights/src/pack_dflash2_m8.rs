// SPDX-License-Identifier: Apache-2.0
// The sharded phase of the DFlash2 packer: FP16 projections per rank and their INT8 copies
// (`dflash2_int8`), and the helpers that write an INT8 copy.

use anyhow::{Result, bail};

use super::pack_dflash2_shard::{RankShard, Shard2d, emit_2d, emit_shards, fuse_gate_up, shard_2d};
use super::{DFlash2Reader, OnecwTensorSink, emit_rep_raw};
use crate::dflash2_int8::{
    DraftTensor, M8_META_TENSOR, M8Meta, m8_names, m8_packable, needs_fp16, quantize_m8,
};

/// Whether the FP16 tensor of `tensor` is written: when its rows need it, or when it has no INT8 copy.
pub(super) fn keeps_fp16(tensor: DraftTensor, max_rows: usize, has_int8: bool) -> bool {
    needs_fp16(tensor, max_rows) || !has_int8
}

pub(super) fn emit_m8_meta<W: OnecwTensorSink>(ws: &mut [W], max_rows: usize) -> Result<()> {
    let meta = M8Meta {
        max_draft_rows: max_rows,
        o_scaled: true,
    }
    .encode();
    let bytes: Vec<u8> = meta.iter().flat_map(|v| v.to_le_bytes()).collect();
    emit_rep_raw(ws, M8_META_TENSOR, &bytes, "int32", vec![meta.len() as i64])
}

/// Writes the INT8 copy of a replicated projection (`n` rows of `k` FP16 values) to every writer;
/// `false` when the shape has none.
pub(super) fn emit_m8_replicated<W: OnecwTensorSink>(
    ws: &mut [W],
    prefix: &str,
    fp16: &[u8],
    n: usize,
    k: usize,
) -> Result<bool> {
    if !m8_packable(n, k) {
        return Ok(false);
    }
    let pack = quantize_m8(fp16, n, k)?;
    let (codes, scales) = m8_names(prefix);
    emit_rep_raw(ws, &codes, &pack.codes, "uint8", vec![n as i64, k as i64])?;
    emit_rep_raw(
        ws,
        &scales,
        &pack.scales,
        "fp16",
        vec![(k / 128) as i64, n as i64],
    )?;
    Ok(true)
}

/// Writes the INT8 copy of one rank's projection; `false` when the shape has none.
fn emit_m8_rank<W: OnecwTensorSink>(
    w: &mut W,
    prefix: &str,
    fp16: &[u8],
    n: usize,
    k: usize,
) -> Result<bool> {
    if !m8_packable(n, k) {
        return Ok(false);
    }
    let pack = quantize_m8(fp16, n, k)?;
    let (codes, scales) = m8_names(prefix);
    w.add_row_major(
        &codes,
        Some(&pack.codes),
        "uint8",
        vec![n as i64, k as i64],
        pack.codes.len() as u64,
        false,
    )?;
    w.add_row_major(
        &scales,
        Some(&pack.scales),
        "fp16",
        vec![(k / 128) as i64, n as i64],
        pack.scales.len() as u64,
        false,
    )?;
    Ok(true)
}

/// Rows of the given shards of one rank, back to back.
fn joined(shards: &[&RankShard<'_>]) -> Result<(Vec<u8>, usize, usize)> {
    let cols = shards[0].cols;
    if shards.iter().any(|s| s.cols != cols) {
        bail!("INT8 copy of projections with different K");
    }
    let rows = shards.iter().map(|s| s.rows).sum();
    let data = shards.iter().flat_map(|s| s.data.iter().copied()).collect();
    Ok((data, rows, cols))
}

impl DFlash2Reader {
    fn read_layer(&self, layer: usize, st: &str, gg: &str) -> Result<(Vec<u8>, Vec<usize>)> {
        self.read_fp16(
            &format!("layers.{layer}.{st}"),
            &format!("blk.{layer}.{gg}"),
        )
    }

    /// The sharded tensors: per layer `q/k/v/o`, the fused `gate_up` and `down` projections as FP16
    /// where [`keeps_fp16`] says so, with their INT8 copies, then the selector codebooks.
    /// `max_rows` is the most draft rows the pack serves (`dflash2_int8::needs_fp16`).
    pub(super) fn emit_sharded<W: OnecwTensorSink>(
        &self,
        ws: &mut [W],
        tp: usize,
        max_rows: usize,
    ) -> Result<()> {
        let kv = Shard2d::Kv(self.spec.num_key_value_heads, self.spec.head_dim);
        let mut ctx_kv: Vec<Vec<u8>> = vec![Vec::new(); tp];
        for d in 0..self.spec.num_layers {
            let p = format!("dflash2.layers.{d}");
            let (qr, qs) = self.read_layer(d, "self_attn.q_proj.weight", "attn_q.weight")?;
            let (kr, ks) = self.read_layer(d, "self_attn.k_proj.weight", "attn_k.weight")?;
            let (vr, vs) = self.read_layer(d, "self_attn.v_proj.weight", "attn_v.weight")?;
            let (or, os) = self.read_layer(d, "self_attn.o_proj.weight", "attn_output.weight")?;
            let (dr, ds) = self.read_layer(d, "mlp.down_proj.weight", "ffn_down.weight")?;
            let name = |rel: &str| format!("{p}.{rel}");
            let q = shard_2d(
                &name("self_attn.q_proj.weight"),
                &qr,
                &qs,
                Shard2d::Axis0,
                tp,
            )?;
            let k = shard_2d(&name("self_attn.k_proj.weight"), &kr, &ks, kv, tp)?;
            let v = shard_2d(&name("self_attn.v_proj.weight"), &vr, &vs, kv, tp)?;
            let o = shard_2d(
                &name("self_attn.o_proj.weight"),
                &or,
                &os,
                Shard2d::Axis1,
                tp,
            )?;
            let down = shard_2d(&name("mlp.down_proj.weight"), &dr, &ds, Shard2d::Axis1, tp)?;
            let (g, gs) = self.read_fp16(
                &format!("layers.{d}.mlp.gate_proj.weight"),
                &format!("blk.{d}.ffn_gate.weight"),
            )?;
            let (u, us) = self.read_fp16(
                &format!("layers.{d}.mlp.up_proj.weight"),
                &format!("blk.{d}.ffn_up.weight"),
            )?;
            let gate_up = fuse_gate_up(
                &format!("{p}.mlp.gate_up_proj.weight"),
                &g,
                &gs,
                &u,
                &us,
                tp,
            )?;

            let mut has_qkv = vec![false; tp];
            let mut has_o = vec![false; tp];
            let mut has_gate_up = vec![false; tp];
            let mut has_down = vec![false; tp];
            for (r, w) in ws.iter_mut().enumerate() {
                let (qkv, n, cols) = joined(&[&q[r], &k[r], &v[r]])?;
                has_qkv[r] = emit_m8_rank(w, &format!("{p}.m8.qkv"), &qkv, n, cols)?;
                let (kvc, n, cols) = joined(&[&k[r], &v[r]])?;
                emit_m8_rank(w, &format!("{p}.m8.kv_ctx"), &kvc, n, cols)?;
                ctx_kv[r].extend_from_slice(&kvc);
                has_o[r] = emit_m8_rank(w, &format!("{p}.m8.o"), &o[r].data, o[r].rows, o[r].cols)?;
                has_gate_up[r] = emit_m8_rank(
                    w,
                    &format!("{p}.m8.gate_up"),
                    &gate_up[r].data,
                    gate_up[r].rows,
                    gate_up[r].cols,
                )?;
                has_down[r] = emit_m8_rank(
                    w,
                    &format!("{p}.m8.down"),
                    &down[r].data,
                    down[r].rows,
                    down[r].cols,
                )?;
            }
            let all = |flags: &[bool]| flags.iter().all(|&f| f);
            if keeps_fp16(DraftTensor::Q, max_rows, all(&has_qkv)) {
                emit_shards(ws, &format!("{p}.self_attn.q_proj.weight"), &q)?;
            }
            emit_shards(ws, &format!("{p}.self_attn.k_proj.weight"), &k)?;
            emit_shards(ws, &format!("{p}.self_attn.v_proj.weight"), &v)?;
            if keeps_fp16(DraftTensor::O, max_rows, all(&has_o)) {
                emit_shards(ws, &format!("{p}.self_attn.o_proj.weight"), &o)?;
            }
            if keeps_fp16(DraftTensor::Down, max_rows, all(&has_down)) {
                emit_shards(ws, &format!("{p}.mlp.down_proj.weight"), &down)?;
            }
            if keeps_fp16(DraftTensor::GateUp, max_rows, all(&has_gate_up)) {
                emit_shards(ws, &format!("{p}.mlp.gate_up_proj.weight"), &gate_up)?;
            }
        }
        // The fused all-layer context projection exists for `head_dim == 128` (`SharedDFlash2Engine::init`).
        if self.spec.head_dim == 128 {
            for (w, kv) in ws.iter_mut().zip(&ctx_kv) {
                let rows = kv.len() / (self.spec.hidden_size * 2);
                emit_m8_rank(w, "dflash2.m8.all_ctx_kv", kv, rows, self.spec.hidden_size)?;
            }
        }
        for (st, gg) in [
            (
                "candidate_selector.predecessor_codebook",
                "selector_predecessor.weight",
            ),
            (
                "candidate_selector.successor_codebook",
                "selector_successor.weight",
            ),
        ] {
            if self.has_pair(st, gg) {
                let (raw, sh) = self.read_fp16(st, gg)?;
                emit_2d(ws, &format!("dflash2.{st}"), &raw, &sh, Shard2d::Axis0, tp)?;
            }
        }
        Ok(())
    }
}
