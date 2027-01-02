// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The linear projections of the DFlash2 drafter: their INT8 (QPN8) copies and the GEMMs that go
// through the copy or the stored weight.

use std::ptr;

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatGemmFp16Desc, OnecatGemmFp16HmmaDesc, OnecatGemmInt8Qpn8Desc,
    OnecatStream, Session,
};
use onecat_weights::LinearWeight;

use super::{DFlash2LayerWeights, PackedM8Weight};

/// Rows up to which the INT8 (QPN8) GEMM serves a projection of any width.
const QPN8_ROWS: i32 = 40;
/// Rows up to which it serves a projection with a side of at least `QPN8_WIDE_SIDE`.
const QPN8_WIDE_ROWS: i32 = 128;
const QPN8_WIDE_SIDE: i32 = 4096;

/// Whether a GEMM of `rows` rows goes through the INT8 (QPN8) copy of a projection when the copy
/// exists. `wide_side` is what the caller counts as the width: the larger of outputs and inputs
/// for the draft rows, the outputs alone for the per-layer context K/V.
pub(super) fn qpn8_serves(rows: i32, wide_side: i32) -> bool {
    rows <= QPN8_ROWS || (rows <= QPN8_WIDE_ROWS && wide_side >= QPN8_WIDE_SIDE)
}

impl PackedM8Weight {
    /// Whether a GEMM of `rows` draft rows goes through this copy: past the rows it serves for
    /// every shape, one wide dimension of the projection (outputs or inputs) is enough.
    pub(super) fn serves(&self, rows: i32) -> bool {
        rows > 0 && qpn8_serves(rows, self.n.max(self.k))
    }
}

/// `c = alpha * a * W^T` for `m` rows through the INT8 copy `pw` of `W`.
fn gemm_m8(
    pw: &PackedM8Weight,
    a: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    alpha: f32,
    stream: OnecatStream,
) -> Result<()> {
    let outs = [c];
    let ns = [pw.n];
    ops_linear::gemm_int8_qpn8_sm70(
        &OnecatGemmInt8Qpn8Desc {
            a: a.as_ptr(),
            codes: pw.codes.as_ptr(),
            scales_f16: pw.scales_f16.as_ptr(),
            outputs: DeviceMutPtr::slice_as_raw_ptrs(&outs),
            n_list: ns.as_ptr(),
            num_outs: ns.len() as i32,
            ba_weight: ptr::null(),
            b_out: ptr::null_mut(),
            a_out: ptr::null_mut(),
            ba_n: 0,
            m,
            k: pw.k,
            alpha,
        },
        stream,
    )
}

pub(super) fn pack_all_ctx_kv_qpn8(
    sess: &Session,
    layers: &[DFlash2LayerWeights],
    df_kv_dim: usize,
    df_hidden: i32,
    stream: OnecatStream,
) -> Result<Option<PackedM8Weight>> {
    let mut kv_ptrs = Vec::with_capacity(layers.len() * 2);
    for l in layers {
        if let (
            LinearWeight::Fp16 {
                weight: kw,
                n: kn,
                k: kk,
            },
            LinearWeight::Fp16 {
                weight: vw,
                n: vn,
                k: vk,
            },
        ) = (&l.k_proj, &l.v_proj)
            && *kn as usize == df_kv_dim
            && *vn as usize == df_kv_dim
            && *kk == df_hidden
            && *vk == df_hidden
        {
            kv_ptrs.push(*kw);
            kv_ptrs.push(*vw);
        } else {
            return Ok(None);
        }
    }
    let total_n = (kv_ptrs.len() * df_kv_dim) as i32;
    let chunk_bytes = df_kv_dim * (df_hidden as usize) * 2;
    let tmp = sess.alloc_buffer(kv_ptrs.len() * chunk_bytes)?;
    for (idx, p) in kv_ptrs.iter().enumerate() {
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf_offset(&tmp, idx * chunk_bytes),
            *p,
            chunk_bytes,
            stream,
        )?;
    }
    let packed = pack_m8_concat(
        sess,
        &[(DevicePtr::from_buf(&tmp), total_n)],
        df_hidden,
        stream,
    )?;
    ops_mem::stream_sync(stream)?;
    Ok(packed)
}

pub fn pack_m8_concat(
    sess: &Session,
    slices: &[(DevicePtr, i32)],
    k: i32,
    stream: OnecatStream,
) -> Result<Option<PackedM8Weight>> {
    if slices.is_empty() || slices.len() > 5 || k <= 0 || (k % 128) != 0 {
        return Ok(None);
    }
    let total_n: i32 = slices.iter().map(|&(_, n)| n).sum();
    if total_n <= 0 || (total_n % 32) != 0 {
        return Ok(None);
    }
    let count = slices.len();
    let mut srcs = [DevicePtr::null(); 5];
    let mut ns = [0i32; 5];
    for (i, &(p, n)) in slices.iter().enumerate() {
        srcs[i] = p;
        ns[i] = n;
    }
    let codes = sess.alloc_buffer((total_n as usize) * (k as usize))?;
    let scales_f16 = sess.alloc_buffer(((k / 128) as usize) * (total_n as usize) * 2)?;
    ops_linear::int8_qpn8_quant_pack_fp16(
        &srcs[..count],
        &ns[..count],
        DeviceMutPtr::from_buf(&codes),
        DeviceMutPtr::from_buf(&scales_f16),
        k,
        stream,
    )?;
    Ok(Some(PackedM8Weight {
        codes,
        scales_f16,
        n: total_n,
        k,
    }))
}

pub fn pack_m8_single(
    sess: &Session,
    w: &LinearWeight,
    stream: OnecatStream,
) -> Result<Option<PackedM8Weight>> {
    if let LinearWeight::Fp16 { weight, n, k } = *w {
        pack_m8_concat(sess, &[(weight, n)], k, stream)
    } else {
        Ok(None)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn linear_forward_m8_or_fast(
    w: &LinearWeight,
    packed: Option<&PackedM8Weight>,
    sess: &Session,
    a: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    alpha: f32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    if let Some(pw) = packed
        && pw.serves(m)
    {
        return gemm_m8(pw, a, c, m, alpha, stream);
    }
    linear_forward_fast(w, sess, a, c, m, alpha, ws_ptr, ws_bytes, stream)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(in crate::blocks) fn linear_forward_fast(
    w: &LinearWeight,
    sess: &Session,
    a: DevicePtr,
    c: DeviceMutPtr,
    m: i32,
    alpha: f32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    if let LinearWeight::Fp16 { weight, n, k } = *w {
        if m > 0 && m <= 8 && (n % 8) == 0 && (k % 64) == 0 {
            ops_linear::gemm_fp16_hmma_sm70(
                sess,
                &OnecatGemmFp16HmmaDesc {
                    a: a.as_ptr(),
                    b: weight.as_ptr(),
                    c: c.as_mut_ptr(),
                    workspace: ws_ptr.as_mut_ptr(),
                    workspace_bytes: ws_bytes,
                    m,
                    n,
                    k,
                    alpha,
                },
                stream,
            )?;
            return Ok(());
        }
        if alpha != 1.0 {
            let desc = OnecatGemmFp16Desc {
                a: a.as_ptr(),
                b: weight.as_ptr(),
                bias: ptr::null(),
                c: c.as_mut_ptr(),
                m,
                n,
                k,
                alpha,
                beta: 0.0,
                out_fp32: false,
                accumulate_fp32: true,
                row_invariant: false,
            };
            ops_linear::gemm_fp16(sess, &desc, stream)?;
            return Ok(());
        }
    }
    w.forward(
        sess,
        a.as_ptr(),
        c.as_mut_ptr(),
        m,
        ws_ptr.as_mut_ptr(),
        ws_bytes,
        stream,
    )
}

#[cfg(test)]
mod tests {
    use super::qpn8_serves;

    #[test]
    fn qpn8_serves_forty_rows_of_any_width_and_128_of_a_wide_projection() {
        for wide_side in [32, 4095, 4096, 12288] {
            for rows in 1..=40 {
                assert!(qpn8_serves(rows, wide_side), "{rows} x {wide_side}");
            }
            for rows in 41..=128 {
                assert_eq!(
                    qpn8_serves(rows, wide_side),
                    wide_side >= 4096,
                    "{rows} x {wide_side}"
                );
            }
            assert!(!qpn8_serves(129, wide_side), "129 x {wide_side}");
        }
    }
}
