// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Parallel pread, page-cache hints, and GPU in-arena QPN2 / AWQ_QPN repacking.

use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;

use anyhow::{Context, Result, bail};
use onecat_ops::linear::{self as ops_linear, Wna16RepackArgs};
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatError, OnecatMoeNvfp4PrepackDesc,
    OnecatQuantLayout, OnecatStatus, Session, stream_sync,
};
use tracing::{debug, warn};

use crate::format::OnecwTensorMeta;
use crate::loader::LoadedTensor;
use crate::nvfp4_layout::nvfp4_prepack_layout;

#[inline]
fn is_unsupported(err: &anyhow::Error) -> bool {
    matches!(
        err.downcast_ref::<OnecatError>(),
        Some(OnecatError::Abi {
            status: OnecatStatus::ONECAT_ERR_UNSUPPORTED,
            ..
        })
    )
}

/// Multi-threaded pread of `[file_offset .. file_offset + total_len)` into `host_ptr`.
pub(crate) fn pread_parallel(
    file: &File,
    host_ptr: *mut u8,
    file_offset: u64,
    total_len: usize,
    n_threads: usize,
) -> Result<()> {
    // Only spin up sub-threads if chunk is >= 512 KiB and n_threads > 1.
    let min_slice = 256 * 1024;
    let effective_threads = n_threads.min((total_len / min_slice).max(1));
    if effective_threads <= 1 {
        let dst = unsafe { std::slice::from_raw_parts_mut(host_ptr, total_len) };
        file.read_exact_at(dst, file_offset)
            .with_context(|| format!("pread failed at offset {file_offset} len {total_len}"))?;
        return Ok(());
    }

    let base_addr = host_ptr as usize;
    let stride = total_len.div_ceil(effective_threads);

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(effective_threads);
        for tid in 0..effective_threads {
            let start = tid * stride;
            if start >= total_len {
                break;
            }
            let len = (total_len - start).min(stride);
            let f_off = file_offset + start as u64;
            let ptr_addr = base_addr + start;
            handles.push(scope.spawn(move || -> Result<()> {
                let slice = unsafe { std::slice::from_raw_parts_mut(ptr_addr as *mut u8, len) };
                file.read_exact_at(slice, f_off)
                    .with_context(|| format!("pread failed at offset {f_off} len {len}"))?;
                Ok(())
            }));
        }
        for h in handles {
            match h.join() {
                Ok(res) => res?,
                Err(_) => bail!("pread worker thread panicked"),
            }
        }
        Ok(())
    })
}

pub(crate) fn should_evict_page_cache() -> bool {
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:")
                    && let Some(kb_str) = rest.split_whitespace().next()
                    && let Ok(kb) = kb_str.parse::<u64>()
                {
                    // Only evict page cache on hosts with < 32 GiB RAM.
                    return kb < 32 * 1024 * 1024;
                }
            }
        }
        false
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

pub(crate) fn advise_sequential(file: &File, offset: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        unsafe {
            let _ = libc::posix_fadvise(
                file.as_raw_fd(),
                offset as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_SEQUENTIAL,
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, offset, len);
    }
}

pub(crate) fn advise_dontneed(file: &File, offset: u64, len: u64) {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        unsafe {
            let _ = libc::posix_fadvise(
                file.as_raw_fd(),
                offset as libc::off_t,
                len as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (file, offset, len);
    }
}

/// Repacks every eligible `ONECAT_LAYOUT_NVFP4_RAW` `(weight_packed, weight_scale)` pair
/// with `n % 32 == 0 && k % 16 == 0` into `ONECAT_LAYOUT_NVFP4_QPN2` in-place inside
/// the VRAM Weight Arena using a single temporary staging buffer.
pub(crate) fn repack_nvfp4_in_arena(
    sess: &Session,
    arena: &DeviceBuffer,
    ordered_metas: &[OnecwTensorMeta],
    tensors: &mut HashMap<String, LoadedTensor>,
    strict_plan: bool,
) -> Result<usize> {
    struct RepackItem {
        codes_name: String,
        scales_name: String,
        codes_offset: usize,
        codes_nbytes: usize,
        scales_offset: usize,
        scales_nbytes: usize,
        n: i32,
        k: i32,
    }

    let mut items = Vec::new();
    let mut max_codes = 0usize;
    let mut max_scales = 0usize;

    for tm in ordered_metas {
        if !tm.name.ends_with(".weight_packed") {
            continue;
        }
        let Some(lt) = tensors.get(&tm.name) else {
            continue;
        };
        if lt.layout != OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW || lt.shape.len() != 2 {
            continue;
        }
        let n = lt.shape[0] as i32;
        let k = (lt.shape[1] * 2) as i32;
        if n <= 0 || k <= 0 || n % 32 != 0 || k % 16 != 0 {
            debug!(
                name = %tm.name,
                n,
                k,
                "keeping NVFP4_RAW for non-32-aligned projection"
            );
            continue;
        }
        let scales_name = tm.name.replace(".weight_packed", ".weight_scale");
        let Some(sc) = tensors.get(&scales_name) else {
            continue;
        };
        let codes_nbytes = lt.nbytes as usize;
        let scales_nbytes = sc.nbytes as usize;
        max_codes = max_codes.max(codes_nbytes);
        max_scales = max_scales.max(scales_nbytes);
        items.push(RepackItem {
            codes_name: tm.name.clone(),
            scales_name,
            codes_offset: lt.offset as usize,
            codes_nbytes,
            scales_offset: sc.offset as usize,
            scales_nbytes,
            n,
            k,
        });
    }

    if items.is_empty() {
        return Ok(0);
    }

    let stage_codes = sess.alloc_buffer(max_codes)?;
    let stage_scales = sess.alloc_buffer(max_scales)?;
    let stream = sess.compute_stream();

    let mut repacked = 0usize;
    for item in &items {
        let raw_codes = DeviceMutPtr::from_buf_offset(arena, item.codes_offset);
        let raw_scales = DeviceMutPtr::from_buf_offset(arena, item.scales_offset);
        match ops_linear::repack_nvfp4_to_qpn2(
            sess,
            raw_codes.as_const(),
            raw_scales.as_const(),
            DeviceMutPtr::from_buf(&stage_codes),
            DeviceMutPtr::from_buf(&stage_scales),
            (item.n, item.k),
            stream,
        ) {
            Ok(()) => {
                ops_mem::memcpy_d2d_async(
                    raw_codes,
                    DevicePtr::from_buf(&stage_codes),
                    item.codes_nbytes,
                    stream,
                )?;
                ops_mem::memcpy_d2d_async(
                    raw_scales,
                    DevicePtr::from_buf(&stage_scales),
                    item.scales_nbytes,
                    stream,
                )?;
                if let Some(t) = tensors.get_mut(&item.codes_name) {
                    t.layout = OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2;
                }
                if let Some(t) = tensors.get_mut(&item.scales_name) {
                    t.layout = OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2;
                }
                repacked += 1;
            }
            Err(e) if !strict_plan && is_unsupported(&e) => {
                warn!(
                    name = %item.codes_name,
                    "onecat_repack_nvfp4_to_qpn2 returned UNSUPPORTED; keeping NVFP4_RAW"
                );
                break;
            }
            Err(e) => return Err(e),
        }
    }

    stream_sync(stream)?;
    Ok(repacked)
}

/// Infers `quant_group_size` for every WNA16 `*.qweight` tensor from its companion `*.scales`
/// shape.
pub(crate) fn infer_wna16_group_sizes(
    ordered_metas: &[OnecwTensorMeta],
    tensors: &mut HashMap<String, LoadedTensor>,
) {
    for tm in ordered_metas {
        let Some(prefix) = tm.name.strip_suffix(".qweight") else {
            continue;
        };
        let Some(lt) = tensors.get(&tm.name) else {
            continue;
        };
        if !matches!(
            lt.dtype,
            OnecatDtype::ONECAT_DTYPE_INT4_AWQ
                | OnecatDtype::ONECAT_DTYPE_INT4_GPTQ
                | OnecatDtype::ONECAT_DTYPE_W8A16
        ) || lt.shape.len() != 2
        {
            continue;
        }
        let k = lt.shape[1];
        if k <= 0 {
            continue;
        }
        let scales_name = format!("{prefix}.scales");
        let Some(sc) = tensors.get(&scales_name) else {
            continue;
        };
        let num_groups = if sc.shape.len() == 2 {
            if sc.layout == OnecatQuantLayout::ONECAT_LAYOUT_AWQ_QPN {
                sc.shape[0]
            } else {
                sc.shape[1]
            }
        } else if sc.shape.len() == 1 {
            1
        } else {
            0
        };
        if num_groups > 0
            && k % num_groups == 0
            && let Some(t) = tensors.get_mut(&tm.name)
        {
            t.quant_group_size = (k / num_groups) as i32;
        }
    }
}

/// Repacks every eligible `ONECAT_LAYOUT_ROW_MAJOR` WNA16 (`qweight`, `scales`, optional `qzeros`)
/// tuple with `k % 8 == 0 && eff_group % 8 == 0` into `ONECAT_LAYOUT_AWQ_QPN` in-place inside
/// the VRAM Weight Arena using temporary staging buffers.
pub(crate) fn repack_wna16_in_arena(
    sess: &Session,
    arena: &DeviceBuffer,
    ordered_metas: &[OnecwTensorMeta],
    tensors: &mut HashMap<String, LoadedTensor>,
    strict_plan: bool,
) -> Result<usize> {
    struct Wna16RepackItem {
        qw_name: String,
        sc_name: String,
        qz_name: Option<String>,
        qw_offset: usize,
        qw_nbytes: usize,
        sc_offset: usize,
        sc_nbytes: usize,
        qz_offset: usize,
        qz_nbytes: usize,
        n: i32,
        k: i32,
        bits: i32,
        group_size: i32,
        has_zero_point: bool,
        zeros_are_fp16: bool,
    }

    let mut items = Vec::new();
    let mut max_qw = 0usize;
    let mut max_sc = 0usize;
    let mut max_qz = 0usize;
    for tm in ordered_metas {
        let Some(prefix) = tm.name.strip_suffix(".qweight") else {
            continue;
        };
        let Some(lt) = tensors.get(&tm.name) else {
            continue;
        };
        let bits = match lt.dtype {
            OnecatDtype::ONECAT_DTYPE_INT4_AWQ | OnecatDtype::ONECAT_DTYPE_INT4_GPTQ => 4,
            OnecatDtype::ONECAT_DTYPE_W8A16 => 8,
            _ => continue,
        };
        if lt.layout != OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR || lt.shape.len() != 2 {
            continue;
        }
        let n = lt.shape[0] as i32;
        let k = lt.shape[1] as i32;
        let group_size = if lt.quant_group_size <= 0 {
            k
        } else {
            lt.quant_group_size
        };
        if n <= 0
            || k <= 0
            || k % 8 != 0
            || group_size <= 0
            || k % group_size != 0
            || group_size % 8 != 0
        {
            debug!(
                name = %tm.name,
                n,
                k,
                group_size,
                "keeping ROW_MAJOR for unaligned WNA16 projection"
            );
            continue;
        }
        let sc_name = format!("{prefix}.scales");
        let Some(sc) = tensors.get(&sc_name) else {
            continue;
        };
        let qz_key = format!("{prefix}.qzeros");
        let (qz_name, qz_offset, qz_nbytes, has_zero_point, zeros_are_fp16) =
            match tensors.get(&qz_key) {
                Some(qz) => (
                    Some(qz_key),
                    qz.offset as usize,
                    qz.nbytes as usize,
                    true,
                    qz.dtype == OnecatDtype::ONECAT_DTYPE_FP16,
                ),
                None => (None, 0, 0, false, false),
            };
        max_qw = max_qw.max(lt.nbytes as usize);
        max_sc = max_sc.max(sc.nbytes as usize);
        max_qz = max_qz.max(qz_nbytes);
        items.push(Wna16RepackItem {
            qw_name: tm.name.clone(),
            sc_name,
            qz_name,
            qw_offset: lt.offset as usize,
            qw_nbytes: lt.nbytes as usize,
            sc_offset: sc.offset as usize,
            sc_nbytes: sc.nbytes as usize,
            qz_offset,
            qz_nbytes,
            n,
            k,
            bits,
            group_size,
            has_zero_point,
            zeros_are_fp16,
        });
    }
    if items.is_empty() {
        return Ok(0);
    }

    let stage_qw = sess.alloc_buffer(max_qw)?;
    let stage_sc = sess.alloc_buffer(max_sc)?;
    let stage_qz = sess.alloc_buffer(max_qz)?;
    let stream = sess.compute_stream();
    let mut repacked = 0usize;
    for item in &items {
        let raw_qw = DeviceMutPtr::from_buf_offset(arena, item.qw_offset);
        let raw_sc = DeviceMutPtr::from_buf_offset(arena, item.sc_offset);
        let (raw_qz, dst_qz) = if item.has_zero_point {
            (
                DeviceMutPtr::from_buf_offset(arena, item.qz_offset),
                DeviceMutPtr::from_buf(&stage_qz),
            )
        } else {
            (DeviceMutPtr::null(), DeviceMutPtr::null())
        };
        let args = Wna16RepackArgs {
            src_qweight: raw_qw.as_const(),
            src_scales: raw_sc.as_const(),
            src_qzeros: raw_qz.as_const(),
            dst_qweight: DeviceMutPtr::from_buf(&stage_qw),
            dst_scales: DeviceMutPtr::from_buf(&stage_sc),
            dst_qzeros: dst_qz,
            n: item.n,
            k: item.k,
            bits: item.bits,
            group_size: item.group_size,
            has_zero_point: item.has_zero_point,
            zeros_are_fp16: item.zeros_are_fp16,
        };
        match ops_linear::repack_wna16_to_qpn(sess, &args, stream) {
            Ok(()) => {
                ops_mem::memcpy_d2d_async(
                    raw_qw,
                    DevicePtr::from_buf(&stage_qw),
                    item.qw_nbytes,
                    stream,
                )?;
                ops_mem::memcpy_d2d_async(
                    raw_sc,
                    DevicePtr::from_buf(&stage_sc),
                    item.sc_nbytes,
                    stream,
                )?;
                if item.has_zero_point {
                    ops_mem::memcpy_d2d_async(
                        raw_qz,
                        DevicePtr::from_buf(&stage_qz),
                        item.qz_nbytes,
                        stream,
                    )?;
                }
                if let Some(t) = tensors.get_mut(&item.qw_name) {
                    t.layout = OnecatQuantLayout::ONECAT_LAYOUT_AWQ_QPN;
                }
                if let Some(t) = tensors.get_mut(&item.sc_name) {
                    t.layout = OnecatQuantLayout::ONECAT_LAYOUT_AWQ_QPN;
                    if t.shape.len() == 2 {
                        t.shape.swap(0, 1);
                    }
                }
                if let Some(ref qz_name) = item.qz_name
                    && let Some(t) = tensors.get_mut(qz_name)
                {
                    t.layout = OnecatQuantLayout::ONECAT_LAYOUT_AWQ_QPN;
                    if t.shape.len() == 2 {
                        t.shape.swap(0, 1);
                    }
                }
                repacked += 1;
            }
            Err(e) if !strict_plan && is_unsupported(&e) => {
                warn!(
                    name = %item.qw_name,
                    "onecat_repack_wna16_to_qpn returned UNSUPPORTED; keeping ROW_MAJOR"
                );
                break;
            }
            Err(e) => return Err(e),
        }
    }
    stream_sync(stream)?;
    Ok(repacked)
}

/// Repacks every 3D `ONECAT_LAYOUT_NVFP4_QPN2` expert tensor pair (MoE `.1cw` files
/// store the Volta layout) into the layout of the card of `sess`, in place through one
/// staging buffer. Volta cards keep QPN2, so nothing happens there.
pub(crate) fn repack_nvfp4_experts_for_card(
    sess: &Session,
    arena: &DeviceBuffer,
    ordered_metas: &[OnecwTensorMeta],
    tensors: &mut HashMap<String, LoadedTensor>,
) -> Result<usize> {
    repack_nvfp4_experts(sess, arena, ordered_metas, tensors, || {
        nvfp4_prepack_layout(sess)
    })
}

/// `target_layout` is asked only when the file holds QPN2 experts at all, so a card outside
/// the SM70 family still loads every model without NVFP4 experts.
fn repack_nvfp4_experts(
    sess: &Session,
    arena: &DeviceBuffer,
    ordered_metas: &[OnecwTensorMeta],
    tensors: &mut HashMap<String, LoadedTensor>,
    target_layout: impl FnOnce() -> Result<OnecatQuantLayout>,
) -> Result<usize> {
    struct Item {
        codes_name: String,
        scales_name: String,
        codes_offset: usize,
        scales_offset: usize,
        experts: i32,
        n: i32,
        k: i32,
    }
    let mut items = Vec::new();
    for tm in ordered_metas {
        if !tm.name.ends_with(".weight_packed") {
            continue;
        }
        let Some(lt) = tensors.get(&tm.name) else {
            continue;
        };
        if lt.layout != OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2 || lt.shape.len() != 3 {
            continue;
        }
        let scales_name = tm.name.replace(".weight_packed", ".weight_scale");
        let Some(sc) = tensors.get(&scales_name) else {
            bail!("NVFP4 experts '{}' have no '{scales_name}'", tm.name);
        };
        items.push(Item {
            codes_name: tm.name.clone(),
            scales_name,
            codes_offset: lt.offset as usize,
            scales_offset: sc.offset as usize,
            experts: lt.shape[0] as i32,
            n: lt.shape[1] as i32,
            k: (lt.shape[2] * 2) as i32,
        });
    }
    if items.is_empty() {
        return Ok(0);
    }
    let target = target_layout()?;
    if target == OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2 {
        return Ok(0);
    }

    // Both layouts are expert-major and contiguous, so one expert at a time converts in a
    // staging buffer of one expert (N*K/2 code bytes, N*K/16 scale bytes) instead of a whole tensor.
    let max_expert_elems = items.iter().map(|i| (i.n as usize) * (i.k as usize)).max();
    let stage_codes = sess.alloc_buffer(max_expert_elems.unwrap_or(0) / 2)?;
    let stage_scales = sess.alloc_buffer(max_expert_elems.unwrap_or(0) / 16)?;
    let stream = sess.compute_stream();
    for item in &items {
        let expert_codes = (item.n as usize) * (item.k as usize) / 2;
        let expert_scales = (item.n as usize) * (item.k as usize) / 16;
        for expert in 0..item.experts as usize {
            let codes =
                DeviceMutPtr::from_buf_offset(arena, item.codes_offset + expert * expert_codes);
            let scales =
                DeviceMutPtr::from_buf_offset(arena, item.scales_offset + expert * expert_scales);
            ops_moe::moe_nvfp4_qpn_prepack(
                &OnecatMoeNvfp4PrepackDesc {
                    raw_codes: codes.as_const().as_ptr(),
                    raw_scales: scales.as_const().as_ptr(),
                    dst_qcodes: DeviceMutPtr::from_buf(&stage_codes).as_mut_ptr(),
                    dst_qscales: DeviceMutPtr::from_buf(&stage_scales).as_mut_ptr(),
                    num_experts: 1,
                    n_rows: item.n,
                    k_cols: item.k,
                    vec4_interleaved: false,
                    is_w13: false,
                    layout: target,
                    source_layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
                },
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                codes,
                DevicePtr::from_buf(&stage_codes),
                expert_codes,
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                scales,
                DevicePtr::from_buf(&stage_scales),
                expert_scales,
                stream,
            )?;
        }
        for name in [&item.codes_name, &item.scales_name] {
            if let Some(t) = tensors.get_mut(name) {
                t.layout = target;
            }
        }
    }
    stream_sync(stream)?;
    Ok(items.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The in-arena conversion of QPN2 experts must give the bytes of a direct RAW -> FRAG75
    /// prepack. Runs on a Turing device 0 only (a Volta card keeps QPN2).
    #[test]
    fn expert_repack_equals_raw_prepack_on_turing() -> Result<()> {
        let sess = Session::new(0)?;
        if nvfp4_prepack_layout(&sess)? != OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_FRAG75 {
            return Ok(());
        }
        let (experts, n, k) = (3usize, 64usize, 96usize);
        let (code_bytes, scale_bytes) = (experts * n * k / 2, experts * n * k / 16);
        let pseudo = |len: usize, seed: u32| -> Vec<u8> {
            let mut state = seed;
            (0..len)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (state >> 24) as u8
                })
                .collect()
        };
        let stream = sess.compute_stream();
        let upload = |bytes: &[u8]| -> Result<DeviceBuffer> {
            let buf = sess.alloc_buffer(bytes.len())?;
            ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&buf), bytes, stream)?;
            Ok(buf)
        };
        let raw_codes = upload(&pseudo(code_bytes, 1))?;
        let raw_scales = upload(&pseudo(scale_bytes, 2))?;
        let prepack = |layout, dst_c: &DeviceBuffer, dst_s: &DeviceBuffer| {
            ops_moe::moe_nvfp4_qpn_prepack(
                &OnecatMoeNvfp4PrepackDesc {
                    raw_codes: DevicePtr::from_buf(&raw_codes).as_ptr(),
                    raw_scales: DevicePtr::from_buf(&raw_scales).as_ptr(),
                    dst_qcodes: DeviceMutPtr::from_buf(dst_c).as_mut_ptr(),
                    dst_qscales: DeviceMutPtr::from_buf(dst_s).as_mut_ptr(),
                    num_experts: experts as i32,
                    n_rows: n as i32,
                    k_cols: k as i32,
                    vec4_interleaved: false,
                    is_w13: false,
                    layout,
                    source_layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW,
                },
                stream,
            )
        };

        // Arena holding the QPN2 pair (scales at a 256-byte aligned offset).
        let scales_offset = code_bytes.div_ceil(256) * 256;
        let arena = sess.alloc_buffer(scales_offset + scale_bytes)?;
        let qpn_codes = sess.alloc_buffer(code_bytes)?;
        let qpn_scales = sess.alloc_buffer(scale_bytes)?;
        prepack(
            OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
            &qpn_codes,
            &qpn_scales,
        )?;
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(&arena),
            DevicePtr::from_buf(&qpn_codes),
            code_bytes,
            stream,
        )?;
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf_offset(&arena, scales_offset),
            DevicePtr::from_buf(&qpn_scales),
            scale_bytes,
            stream,
        )?;
        let want_codes = sess.alloc_buffer(code_bytes)?;
        let want_scales = sess.alloc_buffer(scale_bytes)?;
        prepack(
            OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_FRAG75,
            &want_codes,
            &want_scales,
        )?;

        let shape = vec![experts as i64, n as i64, (k / 2) as i64];
        let metas: Vec<OnecwTensorMeta> = [
            ("l.w13.weight_packed", 0, code_bytes),
            ("l.w13.weight_scale", scales_offset, scale_bytes),
        ]
        .into_iter()
        .map(|(name, offset, nbytes)| OnecwTensorMeta {
            name: name.to_string(),
            offset: offset as u64,
            nbytes: nbytes as u64,
            dtype: "u8".to_string(),
            layout: "nvfp4_qpn2".to_string(),
            shape: shape.clone(),
            replicated: false,
            fnv64: 0,
            global_scale: 1.0,
        })
        .collect();
        let mut tensors: HashMap<String, LoadedTensor> = metas
            .iter()
            .map(|m| {
                let loaded = LoadedTensor {
                    name: m.name.clone(),
                    offset: m.offset,
                    nbytes: m.nbytes,
                    dtype: OnecatDtype::ONECAT_DTYPE_UINT8,
                    ggml_type: None,
                    layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
                    shape: m.shape.clone(),
                    replicated: false,
                    global_scale: 1.0,
                    quant_group_size: 0,
                };
                (m.name.clone(), loaded)
            })
            .collect();

        assert_eq!(
            repack_nvfp4_experts_for_card(&sess, &arena, &metas, &mut tensors)?,
            1
        );
        let download = |ptr: DevicePtr, len: usize| -> Result<Vec<u8>> {
            let mut host = vec![0u8; len];
            ops_mem::memcpy_d2h_slice_async(&mut host, ptr, stream)?;
            stream_sync(stream)?;
            Ok(host)
        };
        assert_eq!(
            download(DevicePtr::from_buf(&arena), code_bytes)?,
            download(DevicePtr::from_buf(&want_codes), code_bytes)?
        );
        assert_eq!(
            download(
                DevicePtr::from_buf_offset(&arena, scales_offset),
                scale_bytes
            )?,
            download(DevicePtr::from_buf(&want_scales), scale_bytes)?
        );
        assert!(
            tensors
                .values()
                .all(|t| t.layout == OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_FRAG75)
        );
        Ok(())
    }
}

#[cfg(test)]
mod lazy_target_tests {
    use super::*;

    /// A file without QPN2 experts must not ask for the NVFP4 layout: on a card outside the
    /// SM70 family that question is an error and would fail every load.
    #[test]
    fn no_qpn2_experts_never_ask_for_the_target_layout() -> Result<()> {
        let sess = Session::new(0)?;
        let arena = sess.alloc_buffer(256)?;
        let mut tensors = HashMap::new();
        let n = repack_nvfp4_experts(&sess, &arena, &[], &mut tensors, || {
            bail!("target layout asked although the file holds no QPN2 experts")
        })?;
        assert_eq!(n, 0);
        Ok(())
    }
}
