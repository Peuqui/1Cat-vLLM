// SPDX-License-Identifier: Apache-2.0
// Shared helpers of the GLM-5.3-Flash GPU tests: number formats, arena readback, an FP8 CPU
// reference linear, deterministic activations and the stage pack.

use std::path::Path;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatStream, Session};
use onecat_plan::ModelConfig;
use onecat_weights::{Glm5PackOptions, WeightArena, f32_to_f16, pack_glm5_stage};
use rayon::prelude::*;

use super::{Glm5KdaSpec, Glm5KdaState};
use crate::blocks::{HybridGdnPool, Nvfp4ExpertsPrepack};

/// Runs `bind` (a `resolve` of layers) with the expert prepack of `sess`'s card and waits for it.
/// The arena it binds is rewritten in place: read CPU references from a second, unbound arena.
pub(super) fn bind_prepacked<T>(
    sess: &Session,
    cfg: &ModelConfig,
    bind: impl FnOnce(&mut Nvfp4ExpertsPrepack, OnecatStream) -> Result<T>,
) -> Result<T> {
    let stream = sess.compute_stream();
    let mut prepack = Nvfp4ExpertsPrepack::new(
        sess,
        cfg.hidden_size as i32,
        cfg.moe_intermediate_size as i32,
    )?;
    let started = std::time::Instant::now();
    let bound = bind(&mut prepack, stream)?;
    let layers = prepack.finish(stream)?;
    eprintln!(
        "expert prepack: {layers} MoE layer(s) in {:.3} s",
        started.elapsed().as_secs_f64()
    );
    Ok(bound)
}

pub(super) fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1f);
    let man = f32::from(bits & 0x3ff);
    match exp {
        0 => sign * man * 2f32.powi(-24),
        31 => sign * f32::INFINITY,
        _ => sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
}

pub(super) fn e4m3_to_f32(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((byte >> 3) & 0xf);
    let man = f32::from(byte & 7);
    if exp == 0 {
        sign * man / 8.0 * 2f32.powi(-6)
    } else {
        sign * (1.0 + man / 8.0) * 2f32.powi(exp - 7)
    }
}

pub(super) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub(super) fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

/// MXFP8 scales: E8M0 exponent bytes `e` are exactly `2^(e - 127)`, `0` is the subnormal
/// `2^-127` and `255` is NaN (bit-identical to the kernel's `e8m0_to_f32`).
pub(super) fn e8m0_to_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .iter()
        .map(|&e| match e {
            0 => f32::from_bits(1 << 22),
            255 => f32::NAN,
            e => f32::from_bits(u32::from(e) << 23),
        })
        .collect()
}

pub(super) fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// FP16 tensor bytes as f32 values.
pub(super) fn f16s(bytes: &[u8]) -> Vec<f32> {
    u16s(bytes).into_iter().map(f16_to_f32).collect()
}

/// Reads tensors of a loaded arena back to the host.
pub(super) struct Gpu<'a> {
    pub(super) sess: &'a Session,
    pub(super) arena: &'a WeightArena,
}

impl Gpu<'_> {
    pub(super) fn copy_out(&self, src: DevicePtr, len: usize) -> Result<Vec<u8>> {
        let mut out = vec![0u8; len];
        ops_mem::memcpy_d2h_slice_async(&mut out, src, self.sess.compute_stream())?;
        ops_mem::stream_sync(self.sess.compute_stream())?;
        Ok(out)
    }

    /// `len` bytes of arena tensor `name`, starting at `offset`.
    pub(super) fn tensor(&self, name: &str, offset: usize, len: usize) -> Result<Vec<u8>> {
        let (_, ptr) = self.arena.get(name)?;
        self.copy_out(DevicePtr::from_raw(ptr).byte_add(offset), len)
    }

    pub(super) fn whole(&self, name: &str) -> Result<Vec<u8>> {
        let (meta, _) = self.arena.get(name)?;
        self.tensor(name, 0, meta.nbytes as usize)
    }
}

/// FP8 linear `[n, k]` with block-128 (FP32) or MXFP8 (`[n, k/32]`, E8M0 bytes) scales, dequantised
/// row by row. The block shape follows from the scale shape, like the loader derives it.
pub(super) struct Fp8Linear {
    codes: Vec<u8>,
    scales: Vec<f32>,
    pub(super) n: usize,
    pub(super) k: usize,
    block_n: usize,
    block_k: usize,
}

impl Fp8Linear {
    pub(super) fn load(gpu: &Gpu, prefix: &str) -> Result<Self> {
        let (meta, _) = gpu.arena.get(&format!("{prefix}.weight"))?;
        let (scale_meta, _) = gpu.arena.get(&format!("{prefix}.weight_scale_inv"))?;
        let (n, k) = (meta.shape[0] as usize, meta.shape[1] as usize);
        let (scale_rows, scale_cols) = (scale_meta.shape[0] as usize, scale_meta.shape[1] as usize);
        Ok(Self {
            codes: gpu.whole(&format!("{prefix}.weight"))?,
            scales: if scale_meta.dtype == OnecatDtype::ONECAT_DTYPE_UINT8 {
                e8m0_to_f32s(&gpu.whole(&format!("{prefix}.weight_scale_inv"))?)
            } else {
                f32s(&gpu.whole(&format!("{prefix}.weight_scale_inv"))?)
            },
            n,
            k,
            block_n: n / scale_rows,
            block_k: k / scale_cols,
        })
    }

    pub(super) fn apply(&self, x: &[f32]) -> Vec<f32> {
        let blocks_k = self.k / self.block_k;
        (0..self.n)
            .into_par_iter()
            .map(|row| {
                let scale_row = &self.scales[(row / self.block_n) * blocks_k..][..blocks_k];
                let codes = &self.codes[row * self.k..][..self.k];
                codes
                    .iter()
                    .zip(x)
                    .enumerate()
                    .map(|(col, (&c, &xv))| e4m3_to_f32(c) * scale_row[col / self.block_k] * xv)
                    .sum()
            })
            .collect()
    }
}

/// Deterministic FP16 activations of magnitude ~0.1 to 2, like normalised hidden states.
pub(super) fn activations(tokens: usize, hidden: usize) -> Vec<u16> {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    (0..tokens * hidden)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let sign = ((state >> 63) as u16) << 15;
            let exp = 11 + ((state >> 20) % 6) as u16;
            sign | (exp << 10) | ((state >> 40) & 0x3ff) as u16
        })
        .collect()
}

/// Packs `layer_split` stage `stage` of `checkpoint` into `pack_dir` unless a pack is already there.
pub(super) fn ensure_pack(
    checkpoint: &Path,
    pack_dir: &Path,
    layer_split: &str,
    stage: usize,
) -> Result<()> {
    if pack_dir.join("rank0.1cw").is_file() {
        return Ok(());
    }
    let opts = Glm5PackOptions {
        pp_size: layer_split.split(',').count(),
        pp_stage: stage,
        layer_split: Some(layer_split.to_string()),
        ..Glm5PackOptions::default()
    };
    pack_glm5_stage(checkpoint, pack_dir, &opts)?;
    Ok(())
}

/// The pool of one KDA layer with `usable_slots` sequence slots and the state viewing it; the pool
/// must outlive the state.
pub(super) fn kda_state(
    sess: &Session,
    spec: &Glm5KdaSpec,
    usable_slots: usize,
    stream: onecat_ops::OnecatStream,
) -> Result<(HybridGdnPool, Glm5KdaState)> {
    let pool = HybridGdnPool::alloc(sess, &spec.pool_config(1, usable_slots, 0), stream)?;
    let state = Glm5KdaState::from_pool_layer(spec, &pool.layers[0], pool.phys_total_slots)?;
    Ok((pool, state))
}

pub(super) fn upload<T: Copy>(sess: &Session, host: &[T]) -> Result<DeviceBuffer> {
    let buf = sess.alloc_buffer(std::mem::size_of_val(host))?;
    ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&buf), host, sess.compute_stream())?;
    Ok(buf)
}

/// `silu(min(gate, limit)) * clamp(up, -limit, limit)`, the SwiGLU of the checkpoint.
pub(super) fn swiglu(gate: f32, up: f32, limit: f32) -> f32 {
    silu(gate.min(limit)) * up.clamp(-limit, limit)
}

pub(super) fn mid_activation(gate_up: &[f32], limit: f32) -> Vec<f32> {
    let inter = gate_up.len() / 2;
    (0..inter)
        .map(|i| swiglu(gate_up[i], gate_up[inter + i], limit))
        .collect()
}

/// Deterministic pseudo-random numbers for test inputs.
pub(super) struct Lcg(pub(super) u64);

impl Lcg {
    pub(super) fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    /// Uniform in `[-0.5, 0.5)`.
    pub(super) fn unit(&mut self) -> f32 {
        (self.next() % 1_000_000) as f32 / 1_000_000.0 - 0.5
    }
}

pub(super) fn random_f16(rng: &mut Lcg, count: usize) -> Vec<u16> {
    (0..count).map(|_| f32_to_f16(rng.unit())).collect()
}

pub(super) fn halves(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|&b| f16_to_f32(b)).collect()
}

pub(super) fn rel_rms(got: &[f32], want: &[f32]) -> f32 {
    let err: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let norm: f32 = want.iter().map(|b| b * b).sum();
    (err / norm).sqrt()
}

/// Reads `len` elements of a device buffer back to the host.
pub(super) fn download<T: Copy + Default>(
    sess: &Session,
    buf: impl Into<DevicePtr>,
    len: usize,
) -> Result<Vec<T>> {
    let mut host = vec![T::default(); len];
    ops_mem::memcpy_d2h_slice_async(&mut host, buf.into(), sess.compute_stream())?;
    ops_mem::stream_sync(sess.compute_stream())?;
    Ok(host)
}

#[test]
fn e8m0_scales_match_the_kernel_at_the_edges() {
    let v = e8m0_to_f32s(&[0, 1, 127, 254, 255]);
    assert_eq!(v[0], 2f32.powi(-127));
    assert_eq!(v[1], 2f32.powi(-126));
    assert_eq!(v[2], 1.0);
    assert_eq!(v[3], 2f32.powi(127));
    assert!(v[4].is_nan());
}

/// The rows the INT8 cache holds for `row` (FP16 values as f32), read back as the attention
/// reads them: per 64 values one scale `amax / 127` (1 for an all-zero group), codes rounded to
/// nearest even, dequantised to FP16. The host mirror of `attn_paged_latent_write_int8` and of
/// `dequant_i8x8_fast`, which multiplies the code by the scale rounded to FP16 while the scale is
/// within 1e-4 to 32768.
pub(super) fn int8_group64_roundtrip(row: &[f32]) -> Vec<f32> {
    row.chunks(onecat_plan::GLM_KV_SCALE_GROUP)
        .flat_map(|group| {
            let amax = group.iter().fold(0f32, |m, v| m.max(v.abs()));
            let (scale, inv_scale) = if amax > 1e-8 {
                (amax * (1.0 / 127.0), 127.0 / amax)
            } else {
                (1.0, 0.0)
            };
            let fast = (1e-4..=32768.0).contains(&scale);
            let scale = if fast {
                f16_to_f32(onecat_weights::f32_to_f16(scale))
            } else {
                scale
            };
            group
                .iter()
                .map(move |v| {
                    let code = (v * inv_scale).round_ties_even().clamp(-127.0, 127.0);
                    f16_to_f32(onecat_weights::f32_to_f16(code * scale))
                })
                .collect::<Vec<_>>()
        })
        .collect()
}
