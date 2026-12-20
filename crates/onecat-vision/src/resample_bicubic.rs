// SPDX-License-Identifier: Apache-2.0
// Antialiased bicubic RGB resampling with the fixed-point rounding of the reference image
// processors (torchvision `resize(..., BICUBIC, antialias=True)` on uint8 tensors).

use anyhow::{Context, Result, bail};

use crate::preprocess::RgbImage;
use crate::preprocess_decode::validate_pixel_count;

/// Keys' cubic convolution coefficient; the reference uses -0.5 for antialiased bicubic.
const CUBIC_A: f64 = -0.5;
/// Half-width of the bicubic kernel in source pixels at scale 1.
const CUBIC_SUPPORT: f64 = 2.0;
/// Integer weights must fit i16 even at the largest tap: the precision grows until twice the
/// largest weight reaches this bound (same rule as the reference).
const WEIGHT_LIMIT: i64 = 1 << 15;
const MAX_WEIGHT_PRECISION: u32 = 22;

fn cubic_filter(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((CUBIC_A + 2.0) * x - (CUBIC_A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((CUBIC_A * x - 5.0 * CUBIC_A) * x + 8.0 * CUBIC_A) * x - 4.0 * CUBIC_A
    } else {
        0.0
    }
}

/// Per-output-index taps of one axis: first source index, tap count, fixed-point weights.
struct AxisTaps {
    first: Vec<usize>,
    count: Vec<usize>,
    weights: Vec<i64>,
    stride: usize,
    precision: u32,
}

impl AxisTaps {
    fn new(in_size: usize, out_size: usize) -> Self {
        let scale = in_size as f64 / out_size as f64;
        let support = if scale >= 1.0 {
            CUBIC_SUPPORT * scale
        } else {
            CUBIC_SUPPORT
        };
        let inv_scale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
        let stride = support.ceil() as usize * 2 + 1;

        let mut first = Vec::with_capacity(out_size);
        let mut count = Vec::with_capacity(out_size);
        let mut float_weights = vec![0.0f64; out_size * stride];
        let mut max_weight = 0.0f64;
        for i in 0..out_size {
            let center = scale * (i as f64 + 0.5);
            let lo = ((center - support + 0.5) as i64).max(0) as usize;
            let hi = (((center + support + 0.5) as i64).max(0) as usize).min(in_size);
            let taps = hi.saturating_sub(lo).min(stride);
            let row = &mut float_weights[i * stride..(i + 1) * stride];
            let mut total = 0.0;
            for (j, w) in row.iter_mut().enumerate().take(taps) {
                *w = cubic_filter(((j + lo) as f64 - center + 0.5) * inv_scale);
                total += *w;
            }
            if total != 0.0 {
                for w in row.iter_mut().take(taps) {
                    *w /= total;
                    max_weight = max_weight.max(*w);
                }
            }
            first.push(lo);
            count.push(taps);
        }

        let mut precision = 0;
        while precision < MAX_WEIGHT_PRECISION
            && ((0.5 + max_weight * f64::from(1u32 << (precision + 1))) as i64) < WEIGHT_LIMIT
        {
            precision += 1;
        }
        let one = f64::from(1u32 << precision);
        let weights = float_weights
            .iter()
            .map(|&w| {
                if w < 0.0 {
                    (-0.5 + w * one) as i64
                } else {
                    (0.5 + w * one) as i64
                }
            })
            .collect();
        Self {
            first,
            count,
            weights,
            stride,
            precision,
        }
    }

    /// One output sample: rounded fixed-point sum over the taps, clamped to u8.
    #[inline]
    fn blend(&self, out_index: usize, mut sample: impl FnMut(usize) -> u8) -> u8 {
        let taps = &self.weights[out_index * self.stride..][..self.count[out_index]];
        let mut acc = 1i64 << (self.precision - 1);
        for (j, &w) in taps.iter().enumerate() {
            acc += i64::from(sample(self.first[out_index] + j)) * w;
        }
        (acc >> self.precision).clamp(0, 255) as u8
    }
}

/// Resamples `src` to `dst_h` x `dst_w`: horizontal pass first, then vertical, each rounded back
/// to u8 like the reference; an axis whose size is unchanged is skipped (its weights would be the
/// identity).
pub fn resize_rgb_bicubic_aa(src: &RgbImage, dst_h: usize, dst_w: usize) -> Result<RgbImage> {
    if dst_h == 0 || dst_w == 0 {
        bail!("bicubic resize target must be non-zero (got {dst_w}x{dst_h})");
    }
    validate_pixel_count(dst_w, dst_h)?;
    let (src_h, src_w) = (src.height, src.width);

    let mut data = src.data.clone();
    if dst_w != src_w {
        let taps = AxisTaps::new(src_w, dst_w);
        let mut out = vec![0u8; src_h * dst_w * 3];
        for y in 0..src_h {
            let src_row = &src.data[y * src_w * 3..(y + 1) * src_w * 3];
            let dst_row = &mut out[y * dst_w * 3..(y + 1) * dst_w * 3];
            for x in 0..dst_w {
                for c in 0..3 {
                    dst_row[x * 3 + c] = taps.blend(x, |sx| src_row[sx * 3 + c]);
                }
            }
        }
        data = out;
    }
    if dst_h != src_h {
        let taps = AxisTaps::new(src_h, dst_h);
        let row_len = dst_w * 3;
        let mut out = vec![0u8; dst_h * row_len];
        for y in 0..dst_h {
            let dst_row = &mut out[y * row_len..(y + 1) * row_len];
            for (i, px) in dst_row.iter_mut().enumerate() {
                *px = taps.blend(y, |sy| data[sy * row_len + i]);
            }
        }
        data = out;
    }
    RgbImage::new(dst_w, dst_h, data).context("bicubic resize produced an inconsistent image")
}
