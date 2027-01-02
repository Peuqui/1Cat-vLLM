// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Aligned-canvas image preprocessing: round-up `smart_resize` under a pixel budget, then either
// stretch onto the canvas or keep the aspect ratio and zero-pad right/bottom. This is the geometry
// of the GLM image processor; Qwen-style rounding and bilinear stretching stay in `preprocess`.
//
// The canvas geometry is ported from vLLM's GLM-5.3-Flash processor
// (`vllm/transformers_utils/processors/glm5next.py`, 1Cat-vLLM v1.6.1), Copyright contributors to
// the vLLM project, Apache-2.0; the ported portions stay under Apache-2.0 (see NOTICE).

use std::borrow::Cow;

use anyhow::{Context, Result, bail};

use crate::arch::ResizeMode;
use crate::load::VisionModelMetadata;
use crate::pil_resample::torch_bicubic_rgb;
use crate::preprocess::RgbImage;
use crate::preprocess_decode::validate_pixel_count;

/// Geometry parameters of the aligned-canvas processor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PadResizeConfig {
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub patch_expand_factor: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub mode: ResizeMode,
}

impl PadResizeConfig {
    pub fn from_metadata(meta: &VisionModelMetadata) -> Self {
        Self {
            patch_size: meta.patch_size,
            temporal_patch_size: meta.temporal_patch_size,
            merge_size: meta.merge_size,
            patch_expand_factor: meta.patch_expand_factor,
            min_pixels: meta.min_pixels,
            max_pixels: meta.max_pixels,
            mode: meta.resize_mode,
        }
    }

    fn alignment_factor(&self) -> Result<usize> {
        self.patch_size
            .checked_mul(self.merge_size)
            .and_then(|f| f.checked_mul(self.patch_expand_factor))
            .filter(|&f| f > 0)
            .context("patch_size, merge_size and patch_expand_factor must be positive")
    }
}

/// Canvas, content placement and token grid of one image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PadResizePlan {
    pub canvas_h: usize,
    pub canvas_w: usize,
    pub content_h: usize,
    pub content_w: usize,
    pub merged_h: usize,
    pub merged_w: usize,
}

impl PadResizePlan {
    #[inline]
    pub fn num_merged_tokens(self) -> usize {
        self.merged_h * self.merged_w
    }
}

/// Largest proportional canvas whose upward-aligned size fits `max_pixels` (binary search on the
/// unaligned content height, as the reference does).
fn fit_aligned_size_within_budget(
    t: usize,
    h: usize,
    w: usize,
    factor: usize,
    max_pixels: usize,
) -> Result<(usize, usize)> {
    if max_pixels < t * factor * factor {
        bail!(
            "max_pixels={max_pixels} is too small: at least {} pixels are required for one aligned patch",
            t * factor * factor
        );
    }
    let (mut low, mut high) = (1usize, h);
    let (mut best_h, mut best_w) = (factor, factor);
    while low <= high {
        let content_h = (low + high) / 2;
        let content_w = (w * content_h / h).max(1);
        let aligned_h = content_h.div_ceil(factor) * factor;
        let aligned_w = content_w.div_ceil(factor) * factor;
        if t * aligned_h * aligned_w <= max_pixels {
            best_h = aligned_h;
            best_w = aligned_w;
            low = content_h + 1;
        } else {
            high = content_h - 1;
        }
    }
    Ok((best_h, best_w))
}

/// Aligned canvas size for an `h` x `w` image under `cfg`'s pixel budget.
fn smart_resize_aligned(h: usize, w: usize, cfg: &PadResizeConfig) -> Result<(usize, usize)> {
    let factor = cfg.alignment_factor()?;
    let t = cfg.temporal_patch_size;
    if h == 0 || w == 0 || t == 0 {
        bail!("image dimensions and temporal_patch_size must be positive (got {w}x{h}, t={t})");
    }
    if cfg.min_pixels == 0 || cfg.min_pixels > cfg.max_pixels {
        bail!(
            "invalid pixel bounds [{}, {}]: need 0 < min_pixels <= max_pixels",
            cfg.min_pixels,
            cfg.max_pixels
        );
    }
    let mut h_bar = h.div_ceil(factor) * factor;
    let mut w_bar = w.div_ceil(factor) * factor;
    let area = t as u128 * h_bar as u128 * w_bar as u128;
    if area > cfg.max_pixels as u128 {
        (h_bar, w_bar) = fit_aligned_size_within_budget(t, h, w, factor, cfg.max_pixels)?;
    } else if area < cfg.min_pixels as u128 {
        let beta = (cfg.min_pixels as f64 / (t as u128 * h as u128 * w as u128) as f64).sqrt();
        h_bar = ((h as f64 * beta).ceil() as usize).max(1).div_ceil(factor) * factor;
        w_bar = ((w as f64 * beta).ceil() as usize).max(1).div_ceil(factor) * factor;
        if t as u128 * h_bar as u128 * w_bar as u128 > cfg.max_pixels as u128 {
            (h_bar, w_bar) = fit_aligned_size_within_budget(t, h, w, factor, cfg.max_pixels)?;
        }
    }
    Ok((h_bar, w_bar))
}

/// Content size inside the canvas: shrink to fit, enlarge only when `allow_upscale`.
fn pad_content_size(
    h: usize,
    w: usize,
    canvas_h: usize,
    canvas_w: usize,
    allow_upscale: bool,
) -> (usize, usize) {
    let mut scale = (canvas_h as f64 / h as f64).min(canvas_w as f64 / w as f64);
    if !allow_upscale {
        scale = scale.min(1.0);
    }
    let fit =
        |size: usize, canvas: usize| ((size as f64 * scale).floor() as usize).clamp(1, canvas);
    (fit(h, canvas_h), fit(w, canvas_w))
}

/// Plans canvas, content placement and token grid for an `h` x `w` image.
pub fn plan_pad_resize(h: usize, w: usize, cfg: &PadResizeConfig) -> Result<PadResizePlan> {
    let (canvas_h, canvas_w) = smart_resize_aligned(h, w, cfg)?;
    validate_pixel_count(canvas_w, canvas_h)?;
    let (content_h, content_w) = match cfg.mode {
        ResizeMode::Stretch => (canvas_h, canvas_w),
        ResizeMode::Pad => {
            let below_min = (cfg.temporal_patch_size as u128) * (h as u128) * (w as u128)
                < cfg.min_pixels as u128;
            pad_content_size(h, w, canvas_h, canvas_w, below_min)
        }
    };
    let merged_unit = cfg.patch_size * cfg.merge_size;
    Ok(PadResizePlan {
        canvas_h,
        canvas_w,
        content_h,
        content_w,
        merged_h: canvas_h / merged_unit,
        merged_w: canvas_w / merged_unit,
    })
}

/// Renders the canvas of `plan`: bicubic resize to the content size (when it differs), placed at
/// the top-left, zero pixels elsewhere.
pub fn render_pad_canvas(src: &RgbImage, plan: &PadResizePlan) -> Result<RgbImage> {
    let content = if (plan.content_h, plan.content_w) == (src.height, src.width) {
        Cow::Borrowed(src)
    } else {
        let (w, h) = (plan.content_w, plan.content_h);
        let data = torch_bicubic_rgb(&src.data, src.width, src.height, w, h);
        Cow::Owned(RgbImage::new(w, h, data)?)
    };
    if (content.height, content.width) == (plan.canvas_h, plan.canvas_w) {
        return Ok(content.into_owned());
    }
    let canvas_row = plan.canvas_w * 3;
    let content_row = content.width * 3;
    let mut data = vec![0u8; plan.canvas_h * canvas_row];
    for (y, row) in content.data.chunks_exact(content_row).enumerate() {
        data[y * canvas_row..y * canvas_row + content_row].copy_from_slice(row);
    }
    RgbImage::new(plan.canvas_w, plan.canvas_h, data)
}

#[cfg(test)]
#[path = "preprocess_pad_tests.rs"]
mod tests;
