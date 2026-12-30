// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Test helpers: the INT8 rows of the latent MLA cache as the attention reads them.

use std::ops::Range;

use anyhow::Result;

use onecat_ops::{DevicePtr, Session};
use onecat_weights::f32_to_f16;

use super::Glm5MlaCache;
use super::test_support::{download, f16_to_f32};

/// The scale the attention multiplies a code with: `dequant_i8x8_fast` rounds it to FP16 while it
/// is within 1e-4 to 32768.
fn kernel_scale(scale: f32) -> f32 {
    if (1e-4..=32768.0).contains(&scale) {
        f16_to_f32(f32_to_f16(scale))
    } else {
        scale
    }
}

/// One cached value as the attention reads it: the code times the scale, rounded to FP16.
fn dequantised(code: f32, scale: f32) -> f32 {
    f16_to_f32(f32_to_f16(code * kernel_scale(scale)))
}

/// The rows the INT8 cache holds for `row` (FP16 values as f32), read back as the attention
/// reads them: per 64 values one scale `amax / 127` (1 for an all-zero group), codes rounded to
/// nearest even, dequantised to FP16. The host mirror of `attn_paged_latent_write_int8` and of
/// `dequant_i8x8_fast`.
pub(super) fn int8_group64_roundtrip(row: &[f32]) -> Vec<f32> {
    row.chunks(onecat_plan::GLM_KV_SCALE_GROUP)
        .flat_map(|group| {
            let amax = group.iter().fold(0f32, |m, v| m.max(v.abs()));
            let (scale, inv_scale) = if amax > 1e-8 {
                (amax * (1.0 / 127.0), 127.0 / amax)
            } else {
                (1.0, 0.0)
            };
            group
                .iter()
                .map(move |v| {
                    let code = (v * inv_scale).round_ties_even().clamp(-127.0, 127.0);
                    dequantised(code, scale)
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// The latent rows of positions `positions` of one sequence as the device cache holds them
/// (dequantised the way the attention reads them): the device's own rows, not a host rounding of
/// the reference. `block_table` maps a position's block of `block_size` rows to its cache block.
pub(super) fn cached_latent_rows(
    sess: &Session,
    cache: &Glm5MlaCache,
    block_table: &[i32],
    block_size: usize,
    positions: Range<usize>,
) -> Result<Vec<Vec<f32>>> {
    let width = onecat_plan::GLM_KV_SCALE_GROUP;
    let total_rows = cache.num_blocks as usize * block_size;
    let latent_width = cache.latent.len() / total_rows;
    let codes: Vec<i8> = download(sess, DevicePtr::from_buf(&cache.latent), cache.latent.len())?;
    let scales: Vec<f32> = download(
        sess,
        DevicePtr::from_buf(&cache.latent_scales),
        cache.latent_scales.len() / 4,
    )?;
    let groups = latent_width / width;
    Ok(positions
        .map(|position| {
            let row =
                block_table[position / block_size] as usize * block_size + position % block_size;
            (0..latent_width)
                .map(|i| {
                    dequantised(
                        f32::from(codes[row * latent_width + i]),
                        scales[row * groups + i / width],
                    )
                })
                .collect()
        })
        .collect())
}
