// SPDX-License-Identifier: Apache-2.0
//! Weight layout of prepacked NVFP4 MoE experts, chosen per card.
//!
//! The SM70 backend library serves two architectures with different tensor-core
//! instructions, so the prepack at load time packs the weights for the card that
//! will read them (never for device 0): Volta reads QPN2 / VEC4, Turing reads the
//! mma fragment order `FRAG75`. A pipeline-parallel group of V100 and RTX cards
//! therefore prepacks each stage with the layout of its own card.

use anyhow::{Result, bail, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, ONECAT_NVFP4_SCALES_FP8, ONECAT_NVFP4_SCALES_S6_PLANES,
    OnecatMoeNvfp4PrepackDesc, OnecatQuantLayout, OnecatStream, Session, device_query,
};
use onecat_plan::backend::ArchBackend;

use crate::scale_planes::plane_bytes_per_expert;

/// Prepacked layout read by the NVFP4 MoE kernels of `arch`.
pub fn nvfp4_prepack_layout_for(arch: Option<ArchBackend>) -> Result<OnecatQuantLayout> {
    match arch {
        Some(ArchBackend::Sm70) => Ok(OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2),
        Some(ArchBackend::Sm75) => Ok(OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_FRAG75),
        other => bail!("NVFP4 MoE prepack: no kernels for architecture {other:?}"),
    }
}

/// Prepacked layout for the card of `sess`.
pub fn nvfp4_prepack_layout(sess: &Session) -> Result<OnecatQuantLayout> {
    let info = device_query(sess.device_id())?;
    nvfp4_prepack_layout_for(ArchBackend::from_compute_capability(
        info.sm_major,
        info.sm_minor,
    ))
}

/// True for the layouts produced by the prepack (every layout except `RAW`).
pub fn is_nvfp4_prepacked(layout: OnecatQuantLayout) -> bool {
    matches!(
        layout,
        OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2 | OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_FRAG75
    )
}

/// Layout the NVFP4 MoE kernels of one card read: `layout`, and for Volta (`QPN2`) the VEC4
/// interleave of the skinny kernels. The one place that decides the VEC4 rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Nvfp4ExpertTarget {
    pub layout: OnecatQuantLayout,
    pub vec4_interleaved: bool,
}

impl Nvfp4ExpertTarget {
    /// Target of the card of `sess`: VEC4 on Volta, the fragment order on Turing.
    pub fn for_card(sess: &Session) -> Result<Self> {
        let layout = nvfp4_prepack_layout(sess)?;
        Ok(Self {
            layout,
            vec4_interleaved: layout == OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
        })
    }
}

/// Format of the block scales of an expert tensor (`scale_format` of the kernel descriptors).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Nvfp4Scales {
    /// FP8 e4m3 raster, one byte per 16 weights.
    Fp8,
    /// Six-bit planes (`scale_planes.rs` as RAW input, the card order as output).
    S6Planes,
}

impl Nvfp4Scales {
    fn ffi(self) -> i32 {
        match self {
            Self::Fp8 => ONECAT_NVFP4_SCALES_FP8,
            Self::S6Planes => ONECAT_NVFP4_SCALES_S6_PLANES,
        }
    }

    /// Scale bytes of one expert; the same before and after the repack.
    pub fn bytes_per_expert(self, n_rows: i32, k_cols: i32) -> Result<usize> {
        let (rows, groups) = rows_and_groups(n_rows, k_cols)?;
        match self {
            Self::Fp8 => Ok(rows * groups),
            Self::S6Planes => plane_bytes_per_expert(rows, groups),
        }
    }
}

/// `[experts, n_rows, k_cols]` expert tensor pair: `n_rows * k_cols / 2` code bytes and
/// `scales.bytes_per_expert()` scale bytes per expert.
#[derive(Debug, Clone, Copy)]
pub struct Nvfp4ExpertShape {
    pub experts: usize,
    pub n_rows: i32,
    pub k_cols: i32,
    /// The `[gate; up]` tensor of an MoE layer (VEC4 interleaves its halves).
    pub is_w13: bool,
    pub scales: Nvfp4Scales,
}

/// Rows and 16-weight scale groups per row of an `n_rows x k_cols` expert tensor.
fn rows_and_groups(n_rows: i32, k_cols: i32) -> Result<(usize, usize)> {
    ensure!(
        n_rows > 0 && k_cols > 0 && k_cols % 16 == 0,
        "NVFP4 expert tensor {n_rows} x {k_cols}: rows must be positive and k_cols a positive multiple of 16"
    );
    Ok((usize::try_from(n_rows)?, usize::try_from(k_cols / 16)?))
}

impl Nvfp4ExpertShape {
    fn expert_elems(&self) -> Result<usize> {
        let (rows, groups) = rows_and_groups(self.n_rows, self.k_cols)?;
        Ok(rows * groups * 16)
    }
}

/// Converts NVFP4 experts to the layout of a card in place, one expert at a time through a
/// staging buffer of one expert: the weights need no second copy in the VRAM.
pub struct Nvfp4ExpertStage {
    codes: DeviceBuffer,
    scales: DeviceBuffer,
}

impl Nvfp4ExpertStage {
    /// Stage for experts of at most `max_expert_elems` weights (`n_rows * k_cols`).
    pub fn new(sess: &Session, max_expert_elems: usize) -> Result<Self> {
        Ok(Self {
            codes: sess.alloc_buffer(max_expert_elems / 2)?,
            scales: sess.alloc_buffer(max_expert_elems / 16)?,
        })
    }

    /// Rewrites the experts at `codes` / `scales` from `source_layout` to `target` (queued on
    /// `stream`; the stage must outlive the stream's work).
    pub fn convert_in_place(
        &self,
        codes: DeviceMutPtr,
        scales: DeviceMutPtr,
        shape: Nvfp4ExpertShape,
        source_layout: OnecatQuantLayout,
        target: Nvfp4ExpertTarget,
        stream: OnecatStream,
    ) -> Result<()> {
        let code_bytes = shape.expert_elems()? / 2;
        let scale_bytes = shape.scales.bytes_per_expert(shape.n_rows, shape.k_cols)?;
        for expert in 0..shape.experts {
            let expert_codes = codes.byte_add(expert * code_bytes);
            let expert_scales = scales.byte_add(expert * scale_bytes);
            ops_moe::moe_nvfp4_qpn_prepack(
                &OnecatMoeNvfp4PrepackDesc {
                    raw_codes: expert_codes.as_const().as_ptr(),
                    raw_scales: expert_scales.as_const().as_ptr(),
                    dst_qcodes: DeviceMutPtr::from_buf(&self.codes).as_mut_ptr(),
                    dst_qscales: DeviceMutPtr::from_buf(&self.scales).as_mut_ptr(),
                    num_experts: 1,
                    n_rows: shape.n_rows,
                    k_cols: shape.k_cols,
                    vec4_interleaved: target.vec4_interleaved,
                    is_w13: shape.is_w13,
                    layout: target.layout,
                    source_layout,
                    scale_format: shape.scales.ffi(),
                },
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                expert_codes,
                DevicePtr::from_buf(&self.codes),
                code_bytes,
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                expert_scales,
                DevicePtr::from_buf(&self.scales),
                scale_bytes,
                stream,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_bytes_per_expert_reject_shapes_the_kernels_cannot_read() {
        assert_eq!(Nvfp4Scales::Fp8.bytes_per_expert(64, 256).unwrap(), 64 * 16);
        assert!(Nvfp4Scales::Fp8.bytes_per_expert(-32, 256).is_err());
        assert!(Nvfp4Scales::Fp8.bytes_per_expert(64, 250).is_err());
        assert!(Nvfp4Scales::S6Planes.bytes_per_expert(64, 0).is_err());
        let shape = Nvfp4ExpertShape {
            experts: 1,
            n_rows: 64,
            k_cols: 250,
            is_w13: false,
            scales: Nvfp4Scales::Fp8,
        };
        assert!(shape.expert_elems().is_err());
    }

    #[test]
    fn prepack_layout_follows_the_card_architecture() {
        assert_eq!(
            nvfp4_prepack_layout_for(ArchBackend::from_compute_capability(7, 0)).unwrap(),
            OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2
        );
        assert_eq!(
            nvfp4_prepack_layout_for(ArchBackend::from_compute_capability(7, 5)).unwrap(),
            OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_FRAG75
        );
        assert!(nvfp4_prepack_layout_for(ArchBackend::from_compute_capability(8, 0)).is_err());
        assert!(nvfp4_prepack_layout_for(None).is_err());
        assert!(is_nvfp4_prepacked(
            OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_FRAG75
        ));
        assert!(is_nvfp4_prepacked(
            OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2
        ));
        assert!(!is_nvfp4_prepacked(
            OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW
        ));
    }
}
