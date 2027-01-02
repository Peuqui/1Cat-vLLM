// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Signed-INT8 QPN8 linear resolution & chunked SM70 HMMA884 dispatch
// (safe Rust, zero `unsafe`).

use std::ffi::c_void;
use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmInt8Qpn8Desc, OnecatStream};

use crate::loader::WeightArena;

use super::LinearWeight;

/// Maximum rows per `onecat_gemm_int8_qpn8_sm70` launch so long prefills stay on the SMEM-staged
/// Volta HMMA884 Tensor Core path (`M <= 512`) instead of falling back to the 64-row loop.
pub(crate) const INT8_QPN8_MAX_CHUNK_M: i32 = 512;

/// Resolves an INT8-QPN8 linear weight (`{prefix}.weight` + `{prefix}.weight_scale`) from `arena`.
pub(super) fn resolve_int8_qpn8(
    arena: &WeightArena,
    prefix: &str,
    w_ptr: *const c_void,
    n: i32,
    k: i32,
) -> Result<LinearWeight> {
    if n <= 0 || k <= 0 || n % 32 != 0 || k % 128 != 0 {
        bail!("INT8-QPN8 weight '{prefix}.weight' requires N%32==0 and K%128==0, got ({n}, {k})");
    }
    let scale_name = format!("{prefix}.weight_scale");
    let (s_meta, s_ptr) = arena.get(&scale_name)?;
    if s_meta.dtype != OnecatDtype::ONECAT_DTYPE_FP16 {
        bail!(
            "INT8-QPN8 scale '{scale_name}' expected FP16 dtype, got {:?}",
            s_meta.dtype
        );
    }
    let expected_shape = [i64::from(k / 128), i64::from(n)];
    if s_meta.shape.as_slice() != expected_shape {
        bail!(
            "INT8-QPN8 scale '{scale_name}' expected shape {expected_shape:?}, got {:?}",
            s_meta.shape
        );
    }
    Ok(LinearWeight::Int8Qpn8 {
        codes: DevicePtr::from_raw(w_ptr),
        scales_f16: DevicePtr::from_raw(s_ptr),
        n,
        k,
    })
}

/// Computes `(m_off, chunk_m)` ranges for `total_m` in chunks of at most `INT8_QPN8_MAX_CHUNK_M`.
#[inline]
pub(super) fn chunk_m_ranges(total_m: i32) -> impl Iterator<Item = (i32, i32)> {
    let mut off = 0i32;
    std::iter::from_fn(move || {
        if off >= total_m {
            return None;
        }
        let chunk = (total_m - off).min(INT8_QPN8_MAX_CHUNK_M);
        let cur = (off, chunk);
        off += chunk;
        Some(cur)
    })
}

/// Bound INT8-QPN8 weight buffers and logical dimensions `(n, k)`.
#[derive(Clone, Copy)]
pub(super) struct Int8Qpn8View {
    pub(super) codes: DevicePtr,
    pub(super) scales_f16: DevicePtr,
    pub(super) n: i32,
    pub(super) k: i32,
}

/// Launches single- or multi-output (`1..=5`) INT8-QPN8 GEMM on SM70 with `<= 512`-row chunking.
/// Returns `Ok(false)` if multi-output slice widths are not 32-aligned so caller can fall back.
pub(super) fn forward_int8_qpn8_multi(
    w: Int8Qpn8View,
    input: DevicePtr,
    outputs: &[(DeviceMutPtr, i32)],
    m: i32,
    stream: OnecatStream,
) -> Result<bool> {
    let Int8Qpn8View {
        codes,
        scales_f16,
        n,
        k,
    } = w;
    let num_outs = outputs.len();
    if num_outs == 0 || num_outs > 5 {
        return Ok(false);
    }
    let mut sum_n = 0i32;
    for &(out_ptr, out_n) in outputs {
        if out_ptr.is_null() || out_n <= 0 {
            return Ok(false);
        }
        if num_outs > 1 && out_n % 32 != 0 {
            return Ok(false);
        }
        sum_n = sum_n.saturating_add(out_n);
    }
    if sum_n != n {
        bail!("INT8-QPN8 output widths sum to {sum_n}, expected weight N={n}");
    }
    if m <= 0 {
        return Ok(true);
    }

    let mut n_list = [0i32; 5];
    for (i, &(_, out_n)) in outputs.iter().enumerate() {
        n_list[i] = out_n;
    }

    for (m_off, chunk_m) in chunk_m_ranges(m) {
        let a_chunk = input.byte_add((m_off as usize) * (k as usize) * 2);
        let mut out_ptrs = [ptr::null_mut(); 5];
        for (i, &(out_ptr, out_n)) in outputs.iter().enumerate() {
            out_ptrs[i] = out_ptr
                .byte_add((m_off as usize) * (out_n as usize) * 2)
                .as_mut_ptr();
        }
        ops_linear::gemm_int8_qpn8_sm70(
            &OnecatGemmInt8Qpn8Desc {
                a: a_chunk.as_ptr(),
                codes: codes.as_ptr(),
                scales_f16: scales_f16.as_ptr(),
                outputs: out_ptrs.as_ptr(),
                n_list: n_list.as_ptr(),
                num_outs: num_outs as i32,
                m: chunk_m,
                k,
                alpha: 1.0,
                ..Default::default()
            },
            stream,
        )?;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_m_ranges_caps_each_launch_at_512_rows() {
        assert_eq!(chunk_m_ranges(0).collect::<Vec<_>>(), vec![]);
        assert_eq!(chunk_m_ranges(1).collect::<Vec<_>>(), vec![(0, 1)]);
        assert_eq!(chunk_m_ranges(512).collect::<Vec<_>>(), vec![(0, 512)]);
        assert_eq!(
            chunk_m_ranges(1025).collect::<Vec<_>>(),
            vec![(0, 512), (512, 512), (1024, 1)]
        );
        assert_eq!(
            chunk_m_ranges(2048).collect::<Vec<_>>(),
            vec![(0, 512), (512, 512), (1024, 512), (1536, 512)]
        );
    }

    #[test]
    fn forward_int8_qpn8_multi_rejects_null_output_pointer_before_launch() {
        let view = Int8Qpn8View {
            codes: DevicePtr::from_raw(0x1000usize as *const c_void),
            scales_f16: DevicePtr::from_raw(0x2000usize as *const c_void),
            n: 32,
            k: 128,
        };
        let input = DevicePtr::from_raw(0x3000usize as *const c_void);
        let ran = forward_int8_qpn8_multi(
            view,
            input,
            &[(DeviceMutPtr::null(), 32)],
            1,
            OnecatStream::null(),
        )
        .unwrap();
        assert!(!ran);
    }
}
