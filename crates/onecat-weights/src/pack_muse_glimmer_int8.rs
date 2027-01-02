// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Pure-Rust CPU Signed-INT8 QPN8 quantizer & packer for Muse-Glimmer 1.5.
//
// Matches `int8_qpn8_quant_pack_concat_kernel` in `csrc/sm70/kernels/gemm/fp8_qpn8_gemm.cu`
// bit-for-bit:
//   - Per-row K=128 symmetric INT8 quantization (`[-127, 127]` stored biased `+128` as `u8`)
//   - FP16 group scales stored as `[K / 128, N]` row-major, pre-multiplied by `128.0` (matching
//     the Volta HMMA884 QPN8 dequant factor `1/128`)
//   - QPN8 32-row x 16-col tile + lane + `pk` byte swizzle for direct SM70 Tensor Core consumption

use anyhow::{Result, bail};

use crate::gguf_dequant::{bf16_to_f32, f16_to_f32, f32_to_f16};
use crate::hf_linear::{LinearFmt, RankCtx, ShardMode, detect_linear_fmt, slice_2d_for_rank};
use crate::onecw_writer::OnecwWriter;
use crate::pack_muse_glimmer::MuseGlimmerPackMeta;
use crate::source::{SourceDtype, WeightSource};

/// Validates upfront (before creating output files) that a Muse-Glimmer checkpoint's sharded
/// linear dimensions satisfy SM70 INT8-QPN8 alignment (`N % 32 == 0`, `K % 128 == 0`, plus
/// 32-aligned 4-way split QKVG widths).
pub(super) fn validate_muse_glimmer_int8_dims(m: &MuseGlimmerPackMeta, tp: usize) -> Result<()> {
    if m.is_nvfp4 {
        bail!("--int8-qpn8 requires dense (BF16/FP16/F32) Muse-Glimmer weights; source is NVFP4");
    }
    let inter_local = m.intermediate_size / tp;
    let q_local = (m.num_attention_heads / tp) * m.head_dim;
    let kv_local = (m.num_key_value_heads / tp).max(1) * m.head_dim;
    if m.hidden_size == 0 || !m.hidden_size.is_multiple_of(128) {
        bail!(
            "--int8-qpn8 requires hidden_size % 128 == 0 (got {})",
            m.hidden_size
        );
    }
    if inter_local == 0 || !inter_local.is_multiple_of(128) {
        bail!(
            "--int8-qpn8 requires intermediate_size/tp % 128 == 0 (got {}/{} = {})",
            m.intermediate_size,
            tp,
            inter_local
        );
    }
    if q_local == 0 || !q_local.is_multiple_of(128) {
        bail!(
            "--int8-qpn8 requires local Q width (num_attention_heads/tp * head_dim) % 128 == 0 (got {})",
            q_local
        );
    }
    if kv_local == 0 || !kv_local.is_multiple_of(32) {
        bail!(
            "--int8-qpn8 requires local KV width % 32 == 0 (got {})",
            kv_local
        );
    }
    Ok(())
}

/// Quantizes and QPN8-packs one or more row-concatenated dense matrices (`BF16`, `FP16`, or `F32`)
/// of shared column width `k` into `(codes, scales_f16, total_n)`.
///
/// Output layouts:
/// - `codes`: `total_n * k` bytes in SM70 QPN8 tiled/swizzled layout (`dtype="int8"`,
///   `layout="int8_qpn8"`, logical shape `[total_n, k]`)
/// - `scales_f16`: `(k / 128) * total_n * 2` bytes (`dtype="fp16"`, `layout="row_major"`,
///   shape `[k / 128, total_n]`)
pub(crate) fn quant_pack_int8_qpn8_parts(
    parts: &[(&[u8], usize, SourceDtype)],
    k: usize,
) -> Result<(Vec<u8>, Vec<u8>, usize)> {
    if k == 0 || !k.is_multiple_of(128) {
        bail!("INT8-QPN8 requires K > 0 and K % 128 == 0, got K={k}");
    }
    let total_n: usize = parts.iter().map(|&(_, rows, _)| rows).sum();
    if total_n == 0 || !total_n.is_multiple_of(32) {
        bail!("INT8-QPN8 requires N > 0 and N % 32 == 0, got N={total_n}");
    }

    let num_kb = k / 128;
    let groups_k16 = k >> 4;
    let mut dst_codes = vec![0u8; total_n * k];
    let mut dst_scales = vec![0u8; num_kb * total_n * 2];

    let mut g_row = 0usize;
    for &(raw, rows, dtype) in parts {
        let elem_bytes = match dtype {
            SourceDtype::F16 | SourceDtype::Bf16 => 2usize,
            SourceDtype::F32 => 4usize,
            other => bail!("INT8-QPN8 packing supports BF16/FP16/F32 inputs, got {other:?}"),
        };
        let expected = rows * k * elem_bytes;
        if raw.len() != expected {
            bail!(
                "INT8-QPN8 input byte length {} != expected {} ([{rows}, {k}], {dtype:?})",
                raw.len(),
                expected
            );
        }
        let row_bytes = k * elem_bytes;
        for local_row in 0..rows {
            let row_slice = &raw[local_row * row_bytes..(local_row + 1) * row_bytes];
            let tile = g_row >> 5;
            let c = g_row & 31;
            let q_lane = (c & 3) | (((c >> 3) & 3) << 2) | (((c >> 2) & 1) << 4);

            for kb in 0..num_kb {
                let mut vals = [0.0f32; 128];
                let mut gmax = 0.0f32;
                let base_elem = kb * 128;
                match dtype {
                    SourceDtype::Bf16 => {
                        for (tid, slot) in vals.iter_mut().enumerate() {
                            let off = (base_elem + tid) * 2;
                            let bits = u16::from_le_bytes([row_slice[off], row_slice[off + 1]]);
                            let v = bf16_to_f32(bits);
                            *slot = v;
                            if v.is_finite() {
                                gmax = gmax.max(v.abs());
                            }
                        }
                    }
                    SourceDtype::F16 => {
                        for (tid, slot) in vals.iter_mut().enumerate() {
                            let off = (base_elem + tid) * 2;
                            let bits = u16::from_le_bytes([row_slice[off], row_slice[off + 1]]);
                            let v = f16_to_f32(bits);
                            *slot = v;
                            if v.is_finite() {
                                gmax = gmax.max(v.abs());
                            }
                        }
                    }
                    SourceDtype::F32 => {
                        for (tid, slot) in vals.iter_mut().enumerate() {
                            let off = (base_elem + tid) * 4;
                            let v = f32::from_le_bytes([
                                row_slice[off],
                                row_slice[off + 1],
                                row_slice[off + 2],
                                row_slice[off + 3],
                            ]);
                            *slot = v;
                            if v.is_finite() {
                                gmax = gmax.max(v.abs());
                            }
                        }
                    }
                    _ => unreachable!(),
                }

                let scale = gmax / 127.0f32;
                let inv_scale = if scale > 0.0 { 1.0f32 / scale } else { 0.0f32 };
                let sc128 = if scale.is_finite() {
                    (scale * 128.0f32).clamp(-65504.0f32, 65504.0f32)
                } else {
                    0.0f32
                };
                let sc_off = (kb * total_n + g_row) * 2;
                dst_scales[sc_off..sc_off + 2].copy_from_slice(&f32_to_f16(sc128).to_le_bytes());

                let mut s_q = [0u8; 128];
                for (tid, &v) in vals.iter().enumerate() {
                    let scaled = if v.is_finite() { v * inv_scale } else { 0.0f32 };
                    let qi = scaled.round_ties_even().clamp(-127.0f32, 127.0f32) as i32;
                    let grp_in_kb = tid >> 4;
                    let lk = tid & 15;
                    let pk = (lk & 8) + ((lk & 7) >> 1) + ((lk & 1) << 2);
                    s_q[grp_in_kb * 16 + pk] = (qi + 128) as u8;
                }

                for sub in 0..8 {
                    let g16 = kb * 8 + sub;
                    let dst_off = ((tile * groups_k16 + g16) * 32 + q_lane) * 16;
                    dst_codes[dst_off..dst_off + 16].copy_from_slice(&s_q[sub * 16..sub * 16 + 16]);
                }
            }
            g_row += 1;
        }
    }

    Ok((dst_codes, dst_scales, total_n))
}

fn emit_int8_qpn8_pair(
    writer: &mut OnecwWriter,
    dst_prefix: &str,
    codes: &[u8],
    scales_f16: &[u8],
    n: usize,
    k: usize,
) -> Result<()> {
    writer.add_tensor(
        format!("{dst_prefix}.weight"),
        Some(codes),
        "int8",
        "int8_qpn8",
        vec![n as i64, k as i64],
        codes.len() as u64,
        false,
        1.0,
        false,
    )?;
    writer.add_tensor(
        format!("{dst_prefix}.weight_scale"),
        Some(scales_f16),
        "fp16",
        "row_major",
        vec![(k / 128) as i64, n as i64],
        scales_f16.len() as u64,
        false,
        1.0,
        false,
    )
}

/// Emits a single or multi-part row-concatenated dense linear projection as INT8-QPN8.
pub(super) fn emit_int8_qpn8_concat(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    parts: &[(&str, ShardMode, Option<usize>)],
    dst_prefix: &str,
    ctx: RankCtx,
) -> Result<()> {
    let mut owned = Vec::with_capacity(parts.len());
    let mut k_cols = 0usize;
    for &(pfx, mode, kv) in parts {
        let fmt = detect_linear_fmt(src, pfx)?;
        if fmt != LinearFmt::Dense {
            bail!("INT8-QPN8 packing requires dense source weights for '{pfx}', got {fmt:?}");
        }
        let key = format!("{pfx}.weight");
        let (raw, sh, dt) = slice_2d_for_rank(src, &key, mode, ctx, kv)?;
        if k_cols == 0 {
            k_cols = sh[1];
        } else if k_cols != sh[1] {
            bail!(
                "INT8-QPN8 concat K mismatch for '{dst_prefix}': expected {k_cols}, got {} on '{pfx}'",
                sh[1]
            );
        }
        owned.push((raw, sh[0], dt));
    }
    let part_refs: Vec<(&[u8], usize, SourceDtype)> = owned
        .iter()
        .map(|(raw, rows, dt)| (raw.as_slice(), *rows, *dt))
        .collect();
    let (codes, scales, total_n) = quant_pack_int8_qpn8_parts(&part_refs, k_cols)?;
    emit_int8_qpn8_pair(writer, dst_prefix, &codes, &scales, total_n, k_cols)
}

/// Emits all four dense projections of one Muse-Glimmer layer as INT8-QPN8.
pub(super) fn emit_int8_qpn8_layer(
    writer: &mut OnecwWriter,
    src: &dyn WeightSource,
    lp: &str,
    cp: &str,
    gate_src: &str,
    kvh: Option<usize>,
    ctx: RankCtx,
) -> Result<()> {
    let (q_s, k_s, v_s) = (
        format!("{lp}.self_attn.q_proj"),
        format!("{lp}.self_attn.k_proj"),
        format!("{lp}.self_attn.v_proj"),
    );
    emit_int8_qpn8_concat(
        writer,
        src,
        &[
            (q_s.as_str(), ShardMode::Col, None),
            (gate_src, ShardMode::Col, None),
            (k_s.as_str(), ShardMode::KvCol, kvh),
            (v_s.as_str(), ShardMode::KvCol, kvh),
        ],
        &format!("{cp}.self_attn.qkvg_proj"),
        ctx,
    )?;
    let o_s = format!("{lp}.self_attn.o_proj");
    emit_int8_qpn8_concat(
        writer,
        src,
        &[(o_s.as_str(), ShardMode::Row, None)],
        &format!("{cp}.self_attn.o_proj"),
        ctx,
    )?;
    let (g_s, u_s) = (format!("{lp}.mlp.gate_proj"), format!("{lp}.mlp.up_proj"));
    emit_int8_qpn8_concat(
        writer,
        src,
        &[
            (g_s.as_str(), ShardMode::Col, None),
            (u_s.as_str(), ShardMode::Col, None),
        ],
        &format!("{cp}.mlp.gate_up_proj"),
        ctx,
    )?;
    let d_s = format!("{lp}.mlp.down_proj");
    emit_int8_qpn8_concat(
        writer,
        src,
        &[(d_s.as_str(), ShardMode::Row, None)],
        &format!("{cp}.mlp.down_proj"),
        ctx,
    )
}

#[cfg(test)]
pub(crate) fn dequant_int8_qpn8_to_f32(
    codes: &[u8],
    scales_f16: &[u8],
    n: usize,
    k: usize,
) -> Result<Vec<f32>> {
    if n == 0 || !n.is_multiple_of(32) || k == 0 || !k.is_multiple_of(128) {
        bail!("invalid INT8-QPN8 shape ({n}, {k})");
    }
    let num_kb = k / 128;
    let groups_k16 = k >> 4;
    if codes.len() != n * k || scales_f16.len() != num_kb * n * 2 {
        bail!("INT8-QPN8 buffer size mismatch for ({n}, {k})");
    }
    let mut out = vec![0.0f32; n * k];
    for g_row in 0..n {
        let tile = g_row >> 5;
        let c = g_row & 31;
        let q_lane = (c & 3) | (((c >> 3) & 3) << 2) | (((c >> 2) & 1) << 4);
        for kb in 0..num_kb {
            let sc_off = (kb * n + g_row) * 2;
            let sc_bits = u16::from_le_bytes([scales_f16[sc_off], scales_f16[sc_off + 1]]);
            let scale = f16_to_f32(sc_bits) / 128.0f32;
            for sub in 0..8 {
                let g16 = kb * 8 + sub;
                let src_off = ((tile * groups_k16 + g16) * 32 + q_lane) * 16;
                let chunk = &codes[src_off..src_off + 16];
                for lk in 0..16 {
                    let pk = (lk & 8) + ((lk & 7) >> 1) + ((lk & 1) << 2);
                    let qi = chunk[pk] as i32 - 128;
                    out[g_row * k + kb * 128 + sub * 16 + lk] = (qi as f32) * scale;
                }
            }
        }
    }
    Ok(out)
}
