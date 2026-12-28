// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Merges a request's pixel bounds into the served model's vision metadata.

use anyhow::{Context, Result, bail};
use onecat_vision::{MAX_IMAGE_PIXELS, VisionArch, VisionModelMetadata};

use super::VisionPixelBounds;

/// Maximum client-supplied `max_pixels` ceiling (16M pixels = 4096x4096) unless model default exceeds it.
pub(super) const MAX_CLIENT_PIXELS_CEILING: usize = 16_777_216;

impl VisionPixelBounds {
    pub fn apply_to(self, meta: &VisionModelMetadata) -> Result<VisionModelMetadata> {
        let mut out = *meta;
        let factor = out
            .patch_size
            .checked_mul(out.merge_size)
            .context("factor overflow")?;
        let floor_px = factor.checked_mul(factor).context("floor_px overflow")?;
        let ceil_px = meta
            .max_pixels
            .max(MAX_CLIENT_PIXELS_CEILING)
            .min(MAX_IMAGE_PIXELS as usize);
        if let (Some(lo), Some(hi)) = (self.min_pixels, self.max_pixels)
            && lo > hi
        {
            bail!("min_pixels ({lo}) must be <= max_pixels ({hi})");
        }
        if let Some(lo) = self.min_pixels
            && lo < floor_px
        {
            bail!("min_pixels ({lo}) must be >= {floor_px} (patch_size * merge_size)^2");
        }
        // The DeepSeek tower plans its grid from the checkpoint alone: other bounds would lay out
        // another number of tokens than it encodes.
        if meta.arch == VisionArch::DeepSeekVl {
            return Ok(out);
        }
        // A request counts the pixels of one picture, GLM's budget counts them once per temporal
        // frame; a request narrows the checkpoint's bounds and never widens them.
        let within_checkpoint = meta.arch == VisionArch::GlmVl;
        let bound = |px: usize| {
            if within_checkpoint {
                px.saturating_mul(meta.temporal_patch_size)
                    .clamp(meta.min_pixels, meta.max_pixels)
            } else {
                px.min(ceil_px)
            }
        };
        if let Some(lo) = self.min_pixels {
            out.min_pixels = bound(lo);
        }
        if let Some(hi) = self.max_pixels {
            out.max_pixels = bound(hi);
        }
        if out.min_pixels > out.max_pixels {
            bail!(
                "min_pixels ({}) must be <= max_pixels ({})",
                out.min_pixels,
                out.max_pixels
            );
        }
        Ok(out)
    }
}
