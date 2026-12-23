// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! In-arena conversion of the 3D NVFP4 expert tensors into the layout of the loading card.

use super::*;

/// Repacks every 3D `ONECAT_LAYOUT_NVFP4_QPN2` expert tensor pair (MoE `.1cw` files
/// store the Volta layout) into `target_layout`, in place through one staging buffer;
/// a QPN2 target (Volta and Ampere cards) changes nothing. `target_layout` is asked only when the
/// file holds QPN2 experts at all, so a card without NVFP4 MoE kernels still loads every
/// model without NVFP4 experts.
pub(super) fn repack_nvfp4_experts(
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
        // The QPN2 conversion reads the FP8 raster; six-bit planes come only as RAW (GLM).
        require_expert_scales(sc, QPN2_EXPERT_SCALES)?;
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
    // staging buffer of one expert instead of a whole tensor.
    let max_expert_elems = items.iter().map(|i| (i.n as usize) * (i.k as usize)).max();
    let stage = Nvfp4ExpertStage::new(sess, max_expert_elems.unwrap_or(0))?;
    let stream = sess.compute_stream();
    let target = Nvfp4ExpertTarget {
        layout: target,
        vec4_interleaved: false,
    };
    for item in &items {
        stage.convert_in_place(
            DeviceMutPtr::from_buf_offset(arena, item.codes_offset),
            DeviceMutPtr::from_buf_offset(arena, item.scales_offset),
            Nvfp4ExpertShape {
                experts: item.experts as usize,
                n_rows: item.n,
                k_cols: item.k,
                is_w13: false,
                scales: QPN2_EXPERT_SCALES,
            },
            OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
            target,
            stream,
        )?;
        for name in [&item.codes_name, &item.scales_name] {
            if let Some(t) = tensors.get_mut(name) {
                t.layout = target.layout;
            }
        }
    }
    stream_sync(stream)?;
    Ok(items.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use onecat_ops::OnecatMoeNvfp4PrepackDesc;
    use onecat_ops::moe as ops_moe;

    /// The in-arena conversion of QPN2 experts must give the bytes of a direct RAW -> FRAG75
    /// prepack. Runs on a Turing device 0 only (a Volta card keeps QPN2).
    #[test]
    #[ignore = "needs a GPU"]
    fn expert_repack_equals_raw_prepack_on_turing_gpu() -> Result<()> {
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
                    scale_format: onecat_ops::ONECAT_NVFP4_SCALES_FP8,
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
                    dtype: if m.name.ends_with(".weight_scale") {
                        OnecatDtype::ONECAT_DTYPE_FP8_E4M3
                    } else {
                        OnecatDtype::ONECAT_DTYPE_UINT8
                    },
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
            repack_nvfp4_in_arena(&sess, &arena, &metas, &mut tensors, true)?,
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

    /// A file without QPN2 experts must not ask for the NVFP4 layout: on a card without NVFP4
    /// MoE kernels that question is an error and would fail every load.
    #[test]
    #[ignore = "needs a GPU"]
    fn no_qpn2_experts_never_ask_for_the_target_layout_gpu() -> Result<()> {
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
