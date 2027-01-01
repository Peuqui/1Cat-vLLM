// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of the GLM vision tower: a small tower with the GLM structure (per-head q/k RMSNorm,
// clamped SwiGLU MLP, gated merger with LayerNorm and exact GELU, NVFP4 MLP and merger layers) is
// compared with an FP32 host reference that uses the same (dequantized) weights, and the chunked
// run is compared with the unchunked one bit for bit. Two comparisons with a deliberately wrong
// run (no q/k norm, no clamp) show that the reference can tell them apart.
//
//   cargo test -p onecat-vision --locked -- --ignored --test-threads=1 glm_tower

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatQuantLayout, OnecatStream, Session};
use onecat_weights::pack_ops::{dequant_nvfp4_to_fp16, f32_to_fp8_e4m3};
use onecat_weights::{LinearWeight, f16_to_f32, f32_to_f16};

use crate::preprocess::{RgbImage, prepare_vision_batch};
use crate::tower::VisionTower;
use crate::tower_types::{
    VISION_ROWS_PER_CHUNK, VisionBlockWeights, VisionGatedMerger, VisionLayerNormWeights,
    VisionLinear, VisionMlpWeights, VisionProjector, VisionQkNormWeights, VisionTowerConfig,
    VisionTowerWeights,
};
use crate::workspace::{EncodeTarget, VisionWorkspace};

const HIDDEN: usize = 128;
const HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const INTER: usize = 256;
/// The merger's SwiGLU is wider than the block MLP, as in GLM, so the shared MLP buffers must
/// take the larger width.
const WIDE: usize = 320;
pub(crate) const TEXT: usize = 96;
const LAYERS: usize = 2;
const MERGE: usize = 2;
/// Small enough that the clamp is active for a visible share of the values.
const LIMIT: f32 = 0.5;
const NORM_EPS: f32 = 1e-5;
/// Up to this many rows a quantized layer runs its direct kernel; above it the layer dequantizes
/// its weight and multiplies in cuBLAS, which rounds differently.
const DIRECT_KERNEL_ROWS: usize = 16;
/// Row chunks of the chunked run. The blocks run their 160 patches in chunks of 27 rows and one of
/// 25; the merger, whose chunk is `27 * INTER / WIDE` = 21 merge groups, runs its 40 in chunks of
/// 21 and 19. Every chunk is above `DIRECT_KERNEL_ROWS`, as the whole batch is, so both runs use
/// the same kernels and the comparison sees the chunking alone (`run` asserts it).
const SMALL_CHUNK: usize = 27;
/// Relative L2 distance from the FP32 reference. The small tower measures 1.5e-3 on a V100; the
/// real 24-block tower is 1.4e-2 to 7.3e-2 from its reference (`vision_reference_tests`), so this
/// is far tighter than that and a wrong stage shows up clearly (the negative controls require four
/// times as much).
const TOLERANCE: f64 = 5e-3;

fn lcg(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    (*state >> 8) as f32 / (1u32 << 24) as f32
}

fn signed(state: &mut u32) -> f32 {
    lcg(state) * 2.0 - 1.0
}

/// A linear layer as the tower sees it and as the reference sees it.
struct Layer {
    linear: VisionLinear,
    n: usize,
    k: usize,
    /// FP32 view of the (dequantized) FP16 weight, `[n, k]`.
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
}

pub(crate) struct Device<'a> {
    pub(crate) sess: &'a Session,
    pub(crate) stream: OnecatStream,
    pub(crate) keep: Vec<DeviceBuffer>,
}

impl Device<'_> {
    fn upload<T: Copy>(&mut self, host: &[T]) -> Result<DevicePtr> {
        let buf = self.sess.alloc_buffer(std::mem::size_of_val(host))?;
        ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&buf), host, self.stream)?;
        let ptr = DevicePtr::from_buf(&buf);
        self.keep.push(buf);
        Ok(ptr)
    }

    fn halves(&mut self, values: &[f32]) -> Result<DevicePtr> {
        let bits: Vec<u16> = values.iter().map(|&v| f32_to_f16(v)).collect();
        self.upload(&bits)
    }

    fn fp16_layer(&mut self, seed: u32, n: usize, k: usize, with_bias: bool) -> Result<Layer> {
        let mut state = seed;
        let amplitude = 1.7 / (k as f32).sqrt();
        let weight: Vec<f32> = (0..n * k)
            .map(|_| f16_to_f32(f32_to_f16(signed(&mut state) * amplitude)))
            .collect();
        let bias = with_bias.then(|| self.bias(&mut state, n));
        let d_weight = self.halves(&weight)?;
        let d_bias = bias.as_ref().map(|b| self.halves(b)).transpose()?;
        Ok(Layer {
            linear: VisionLinear::fp16(d_weight, d_bias, n as i32, k as i32),
            n,
            k,
            weight,
            bias,
        })
    }

    fn nvfp4_layer(&mut self, seed: u32, n: usize, k: usize, with_bias: bool) -> Result<Layer> {
        let mut state = seed;
        let codes: Vec<u8> = (0..n * k / 2)
            .map(|_| (lcg(&mut state) * 256.0) as u8)
            .collect();
        // Block scales from 0.25 to 2.0 in E4M3; the mean code magnitude times that scale is
        // about 3, so this global scale gives weights of about 1 / sqrt(k).
        let scales: Vec<u8> = (0..n * k / 16)
            .map(|_| f32_to_fp8_e4m3(0.25 + (lcg(&mut state) * 8.0).floor() * 0.25))
            .collect();
        let global_scale = 0.3 / (k as f32).sqrt();
        let dequantized = dequant_nvfp4_to_fp16(&codes, &scales, n, k, global_scale)?;
        let weight: Vec<f32> = dequantized
            .chunks_exact(2)
            .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect();
        let bias = with_bias.then(|| self.bias(&mut state, n));
        let d_codes = self.upload(&codes)?;
        let d_scales = self.upload(&scales)?;
        let d_bias = bias.as_ref().map(|b| self.halves(b)).transpose()?;
        Ok(Layer {
            linear: VisionLinear {
                weight: LinearWeight::Nvfp4 {
                    codes: d_codes,
                    scales: d_scales,
                    global_scale,
                    layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW,
                    n: n as i32,
                    k: k as i32,
                },
                bias: d_bias,
            },
            n,
            k,
            weight,
            bias,
        })
    }

    fn bias(&self, state: &mut u32, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| f16_to_f32(f32_to_f16(signed(state) * 0.1)))
            .collect()
    }

    /// A norm weight around 1 (gamma) or 0 (beta).
    fn norm_vector(&mut self, seed: u32, n: usize, around: f32) -> Result<(DevicePtr, Vec<f32>)> {
        let mut state = seed;
        let values: Vec<f32> = (0..n)
            .map(|_| f16_to_f32(f32_to_f16(around + signed(&mut state) * 0.2)))
            .collect();
        Ok((self.halves(&values)?, values))
    }
}

struct HostBlock {
    norm1: Vec<f32>,
    qkv: Layer,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    out_proj: Layer,
    norm2: Vec<f32>,
    gate: Layer,
    up: Layer,
    down: Layer,
}

struct HostMerger {
    downsample: Layer,
    proj: Layer,
    gamma: Vec<f32>,
    beta: Vec<f32>,
    gate: Layer,
    up: Layer,
    down: Layer,
}

/// The tower's weights on the device plus the host view of the same values.
pub(crate) struct MiniTower {
    patch_embed: Layer,
    blocks: Vec<HostBlock>,
    post_norm: Vec<f32>,
    merger: HostMerger,
    device_blocks: Vec<VisionBlockWeights>,
    d_post_norm: DevicePtr,
    device_merger: VisionGatedMerger,
}

pub(crate) fn config(rows_per_chunk: usize) -> VisionTowerConfig {
    VisionTowerConfig {
        hidden_size: HIDDEN,
        intermediate_size: INTER,
        num_layers: LAYERS,
        num_heads: HEADS,
        head_dim: HEAD_DIM,
        patch_size: 14,
        temporal_patch_size: 2,
        merge_size: MERGE,
        projector_hidden_size: WIDE,
        text_hidden_size: TEXT,
        layer_norm_eps: NORM_EPS,
        rope_theta: 10000.0,
        neox_rope: true,
        merge_grouped_patches: true,
        dst_channel_first_patches: true,
        image_mean: [0.48145466, 0.4578275, 0.40821073],
        image_std: [0.26862954, 0.261_302_6, 0.275_777_1],
        min_pixels: 28 * 28,
        max_pixels: 4096 * 28 * 28,
        rows_per_chunk,
    }
}

impl MiniTower {
    pub(crate) fn build(
        dev: &mut Device,
        cfg: &VisionTowerConfig,
        options: &Options,
    ) -> Result<Self> {
        let patch_embed = dev.fp16_layer(1, HIDDEN, cfg.patch_dim(), true)?;
        let mut blocks = Vec::new();
        let mut device_blocks = Vec::new();
        for i in 0..LAYERS as u32 {
            let seed = 100 * (i + 1);
            let (d_norm1, norm1) = dev.norm_vector(seed, HIDDEN, 1.0)?;
            let (d_norm2, norm2) = dev.norm_vector(seed + 1, HIDDEN, 1.0)?;
            let (d_q_norm, q_norm) = dev.norm_vector(seed + 2, HEAD_DIM, 1.0)?;
            let (d_k_norm, k_norm) = dev.norm_vector(seed + 3, HEAD_DIM, 1.0)?;
            let qkv = dev.fp16_layer(seed + 4, 3 * HIDDEN, HIDDEN, true)?;
            let out_proj = dev.fp16_layer(seed + 5, HIDDEN, HIDDEN, true)?;
            let gate = dev.nvfp4_layer(seed + 6, INTER, HIDDEN, true)?;
            let up = dev.nvfp4_layer(seed + 7, INTER, HIDDEN, true)?;
            let down = dev.nvfp4_layer(seed + 8, HIDDEN, INTER, true)?;
            device_blocks.push(VisionBlockWeights {
                norm1: VisionLayerNormWeights {
                    gamma: d_norm1,
                    beta: None,
                },
                qkv: qkv.linear,
                qk_norm: (!options.drop_qk_norm).then_some(VisionQkNormWeights {
                    q: d_q_norm,
                    k: d_k_norm,
                    eps: NORM_EPS,
                }),
                out_proj: out_proj.linear,
                norm2: VisionLayerNormWeights {
                    gamma: d_norm2,
                    beta: None,
                },
                mlp: VisionMlpWeights::SwiGlu {
                    gate_proj: gate.linear,
                    up_proj: up.linear,
                    down_proj: down.linear,
                    limit: options.limit,
                },
            });
            blocks.push(HostBlock {
                norm1,
                qkv,
                q_norm,
                k_norm,
                out_proj,
                norm2,
                gate,
                up,
                down,
            });
        }
        let (d_post_norm, post_norm) = dev.norm_vector(900, HIDDEN, 1.0)?;
        let downsample = dev.fp16_layer(901, TEXT, cfg.merged_dim(), true)?;
        let proj = dev.nvfp4_layer(902, TEXT, TEXT, false)?;
        let (d_gamma, gamma) = dev.norm_vector(903, TEXT, 1.0)?;
        let (d_beta, beta) = dev.norm_vector(904, TEXT, 0.0)?;
        let gate = dev.nvfp4_layer(905, WIDE, TEXT, false)?;
        let up = dev.nvfp4_layer(906, WIDE, TEXT, false)?;
        let down = dev.nvfp4_layer(907, TEXT, WIDE, false)?;
        let device_merger = VisionGatedMerger {
            downsample: downsample.linear,
            proj: proj.linear,
            norm: VisionLayerNormWeights {
                gamma: d_gamma,
                beta: Some(d_beta),
            },
            norm_eps: NORM_EPS,
            gate_proj: gate.linear,
            up_proj: up.linear,
            down_proj: down.linear,
            limit: options.limit,
        };
        Ok(Self {
            patch_embed,
            blocks,
            post_norm,
            merger: HostMerger {
                downsample,
                proj,
                gamma,
                beta,
                gate,
                up,
                down,
            },
            device_blocks,
            d_post_norm,
            device_merger,
        })
    }

    pub(crate) fn weights(&self) -> VisionTowerWeights {
        VisionTowerWeights {
            patch_embed: self.patch_embed.linear,
            pos_embed: None,
            blocks: self.device_blocks.clone(),
            post_norm: Some(VisionLayerNormWeights {
                gamma: self.d_post_norm,
                beta: None,
            }),
            projector: VisionProjector::GatedMerger(Box::new(self.device_merger)),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// FP32 host reference
// ---------------------------------------------------------------------------------------------

fn linear(x: &[f32], rows: usize, layer: &Layer) -> Vec<f32> {
    let (n, k) = (layer.n, layer.k);
    let mut out = vec![0f32; rows * n];
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        for c in 0..n {
            let w = &layer.weight[c * k..(c + 1) * k];
            let dot: f64 = xr.iter().zip(w).map(|(a, b)| f64::from(a * b)).sum();
            out[r * n + c] = (dot + layer.bias.as_ref().map_or(0.0, |b| f64::from(b[c]))) as f32;
        }
    }
    out
}

fn rms_norm_rows(x: &[f32], width: usize, gamma: &[f32], eps: f32) -> Vec<f32> {
    x.chunks_exact(width)
        .flat_map(|row| {
            let mean_square = row.iter().map(|v| f64::from(v * v)).sum::<f64>() / width as f64;
            let scale = 1.0 / (mean_square + f64::from(eps)).sqrt();
            row.iter()
                .zip(gamma)
                .map(move |(v, g)| (f64::from(*v) * scale) as f32 * g)
        })
        .collect()
}

fn layer_norm_rows(x: &[f32], width: usize, gamma: &[f32], beta: &[f32], eps: f32) -> Vec<f32> {
    x.chunks_exact(width)
        .flat_map(|row| {
            let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / width as f64;
            let var = row
                .iter()
                .map(|&v| (f64::from(v) - mean).powi(2))
                .sum::<f64>()
                / width as f64;
            let scale = 1.0 / (var + f64::from(eps)).sqrt();
            row.iter()
                .zip(gamma.iter().zip(beta))
                .map(move |(v, (g, b))| ((f64::from(*v) - mean) * scale) as f32 * g + b)
        })
        .collect()
}

fn erf(x: f64) -> f64 {
    // Chebyshev fit of erfc (Numerical Recipes `erfcc`), fractional error below 1.2e-7: far
    // under the FP16 rounding of the kernel's output.
    let t = 1.0 / (1.0 + 0.5 * x.abs());
    let poly = -x * x - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    let y = 1.0 - t * poly.exp();
    if x >= 0.0 { y } else { -y }
}

fn gelu_exact(x: f32) -> f32 {
    let x = f64::from(x);
    (0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))) as f32
}

fn swiglu(gate: &[f32], up: &[f32], limit: f32) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| {
            let (g, u) = if limit > 0.0 {
                (g.min(limit), u.clamp(-limit, limit))
            } else {
                (g, u)
            };
            g / (1.0 + (-g).exp()) * u
        })
        .collect()
}

fn rope_neox(x: &mut [f32], cos: &[f32], sin: &[f32], tokens: usize) {
    let half = HEAD_DIM / 2;
    for t in 0..tokens {
        for h in 0..HEADS {
            let base = (t * HEADS + h) * HEAD_DIM;
            for i in 0..half {
                let (c, s) = (cos[t * half + i], sin[t * half + i]);
                let (x0, x1) = (x[base + i], x[base + i + half]);
                x[base + i] = x0 * c - x1 * s;
                x[base + i + half] = x1 * c + x0 * s;
            }
        }
    }
}

/// Bidirectional attention per image over `[tokens, HEADS * HEAD_DIM]` q, k, v.
fn attention(q: &[f32], k: &[f32], v: &[f32], cu_seqlens: &[i32]) -> Vec<f32> {
    let tokens = *cu_seqlens.last().unwrap() as usize;
    let scale = 1.0 / (HEAD_DIM as f64).sqrt();
    let mut out = vec![0f32; tokens * HIDDEN];
    for window in cu_seqlens.windows(2) {
        let (lo, hi) = (window[0] as usize, window[1] as usize);
        for h in 0..HEADS {
            for i in lo..hi {
                let qi = &q[(i * HEADS + h) * HEAD_DIM..][..HEAD_DIM];
                let scores: Vec<f64> = (lo..hi)
                    .map(|j| {
                        let kj = &k[(j * HEADS + h) * HEAD_DIM..][..HEAD_DIM];
                        qi.iter()
                            .zip(kj)
                            .map(|(a, b)| f64::from(a * b))
                            .sum::<f64>()
                            * scale
                    })
                    .collect();
                let max = scores.iter().cloned().fold(f64::MIN, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let total: f64 = weights.iter().sum();
                for d in 0..HEAD_DIM {
                    let acc: f64 = (lo..hi)
                        .map(|j| weights[j - lo] * f64::from(v[(j * HEADS + h) * HEAD_DIM + d]))
                        .sum();
                    out[i * HIDDEN + h * HEAD_DIM + d] = (acc / total) as f32;
                }
            }
        }
    }
    out
}

fn reference(
    tower: &MiniTower,
    patches: &[f32],
    rope: (&[f32], &[f32]),
    cu_seqlens: &[i32],
    layers: usize,
) -> Vec<f32> {
    let tokens = *cu_seqlens.last().unwrap() as usize;
    let mut hidden = linear(patches, tokens, &tower.patch_embed);
    for blk in &tower.blocks[..layers] {
        let normed = rms_norm_rows(&hidden, HIDDEN, &blk.norm1, NORM_EPS);
        let qkv = linear(&normed, tokens, &blk.qkv);
        let part = |index: usize| -> Vec<f32> {
            (0..tokens)
                .flat_map(|t| qkv[t * 3 * HIDDEN + index * HIDDEN..][..HIDDEN].to_vec())
                .collect()
        };
        let mut q = rms_norm_rows(&part(0), HEAD_DIM, &blk.q_norm, NORM_EPS);
        let mut k = rms_norm_rows(&part(1), HEAD_DIM, &blk.k_norm, NORM_EPS);
        let v = part(2);
        rope_neox(&mut q, rope.0, rope.1, tokens);
        rope_neox(&mut k, rope.0, rope.1, tokens);
        let context = attention(&q, &k, &v, cu_seqlens);
        let projected = linear(&context, tokens, &blk.out_proj);
        for (h, p) in hidden.iter_mut().zip(&projected) {
            *h += p;
        }
        let normed = rms_norm_rows(&hidden, HIDDEN, &blk.norm2, NORM_EPS);
        let activated = swiglu(
            &linear(&normed, tokens, &blk.gate),
            &linear(&normed, tokens, &blk.up),
            LIMIT,
        );
        let mlp = linear(&activated, tokens, &blk.down);
        for (h, m) in hidden.iter_mut().zip(&mlp) {
            *h += m;
        }
    }
    let normed = rms_norm_rows(&hidden, HIDDEN, &tower.post_norm, NORM_EPS);
    // Merge groups of four consecutive patches: [patch0 | patch1 | patch2 | patch3].
    let merged_rows = tokens / (MERGE * MERGE);
    let merged: Vec<f32> = normed[..merged_rows * MERGE * MERGE * HIDDEN].to_vec();
    let m = &tower.merger;
    let down = linear(&merged, merged_rows, &m.downsample);
    let projected = linear(&down, merged_rows, &m.proj);
    let normalized: Vec<f32> = layer_norm_rows(&projected, TEXT, &m.gamma, &m.beta, NORM_EPS)
        .into_iter()
        .map(gelu_exact)
        .collect();
    let activated = swiglu(
        &linear(&normalized, merged_rows, &m.gate),
        &linear(&normalized, merged_rows, &m.up),
        LIMIT,
    );
    linear(&activated, merged_rows, &m.down)
}

// ---------------------------------------------------------------------------------------------
// Runs
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub(crate) struct Options {
    rows_per_chunk: usize,
    /// The block MLP and the merger clamp with this limit (`0.0` = no clamp).
    limit: f32,
    drop_qk_norm: bool,
}

impl Options {
    pub(crate) fn right(rows_per_chunk: usize) -> Self {
        Self {
            rows_per_chunk,
            limit: LIMIT,
            drop_qk_norm: false,
        }
    }
}

struct Outcome {
    embeds: Vec<u16>,
    expected: Vec<f32>,
    one_layer_expected: Vec<f32>,
    one_layer_embeds: Vec<u16>,
}

pub(crate) fn images() -> Vec<RgbImage> {
    // Grids 12 x 8 and 8 x 8: 160 patches, 40 merge groups.
    let mut state = 4242u32;
    [(168usize, 112usize), (112, 112)]
        .into_iter()
        .map(|(w, h)| {
            let data = (0..w * h * 3)
                .map(|_| (lcg(&mut state) * 256.0) as u8)
                .collect();
            RgbImage::new(w, h, data).unwrap()
        })
        .collect()
}

pub(crate) fn download(buf: DevicePtr, count: usize, stream: OnecatStream) -> Result<Vec<u16>> {
    let mut host = vec![0u16; count];
    ops_mem::memcpy_d2h_slice_async(&mut host, buf, stream)?;
    ops_mem::stream_sync(stream)?;
    Ok(host)
}

fn run(options: Options) -> Result<Outcome> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    let cfg = config(options.rows_per_chunk);
    let mut dev = Device {
        sess: &sess,
        stream,
        keep: Vec::new(),
    };
    let mini = MiniTower::build(&mut dev, &cfg, &options)?;
    let batch = prepare_vision_batch(&images(), &cfg.preprocess_config())?;
    assert_eq!((batch.total_patches, batch.total_merged_tokens), (160, 40));
    // A chunk at or below `DIRECT_KERNEL_ROWS` would compare two kernels, not two chunkings.
    let merger_chunk = cfg.workspace_dims(&mini.weights()).merger_rows_per_chunk();
    for (part, total, chunk) in [
        ("block", batch.total_patches, cfg.rows_per_chunk),
        ("merger", batch.total_merged_tokens, merger_chunk),
    ] {
        let last = total % chunk;
        let smallest = if last == 0 { chunk.min(total) } else { last };
        assert!(
            smallest > DIRECT_KERNEL_ROWS,
            "a {part} chunk of {smallest} rows takes the direct kernel of a quantized layer"
        );
    }

    let run_layers = |layers: usize, weights: VisionTowerWeights| -> Result<(Vec<u16>, Vec<f32>)> {
        let mut cfg = cfg.clone();
        cfg.num_layers = layers;
        let tower = VisionTower::new(cfg.clone(), weights)?;
        let mut ws = VisionWorkspace::empty(&sess)?;
        let embeds = tower.encode_prepared(
            &sess,
            None,
            &mut ws,
            &batch,
            EncodeTarget::EncodeBuffer,
            stream,
        )?;
        let got = download(embeds, batch.total_merged_tokens * TEXT, stream)?;
        // The patch vectors the tower fed its patch embedding with.
        let patches = download(
            DevicePtr::from(&ws.bufs.patches_fp16),
            batch.total_patches * cfg.patch_dim(),
            stream,
        )?;
        let patches: Vec<f32> = patches.into_iter().map(f16_to_f32).collect();
        let want = reference(
            &mini,
            &patches,
            (&batch.rope_cos, &batch.rope_sin),
            &batch.cu_seqlens,
            layers,
        );
        Ok((got, want))
    };
    let mut weights = mini.weights();
    let (embeds, expected) = run_layers(LAYERS, weights.clone())?;
    weights.blocks.truncate(1);
    let (one_layer_embeds, one_layer_expected) = run_layers(1, weights)?;
    Ok(Outcome {
        embeds,
        expected,
        one_layer_expected,
        one_layer_embeds,
    })
}

fn relative_l2(got: &[u16], want: &[f32]) -> f64 {
    let (mut diff, mut norm) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        let d = f64::from(f16_to_f32(*g)) - f64::from(*w);
        diff += d * d;
        norm += f64::from(*w) * f64::from(*w);
    }
    (diff / norm).sqrt()
}

#[test]
#[ignore = "needs a GPU"]
fn glm_tower_matches_fp32_reference_gpu() -> Result<()> {
    let outcome = run(Options::right(VISION_ROWS_PER_CHUNK))?;
    let end = relative_l2(&outcome.embeds, &outcome.expected);
    let one_layer = relative_l2(&outcome.one_layer_embeds, &outcome.one_layer_expected);
    eprintln!(
        "relative L2 against the FP32 reference: {LAYERS} layers {end:.3e}, 1 layer {one_layer:.3e}"
    );
    assert!(end <= TOLERANCE, "end to end {end}");
    assert!(one_layer <= TOLERANCE, "one layer {one_layer}");
    Ok(())
}

/// The rows of a run in chunks against those of a run of the whole batch: the same bits on Volta.
/// The FP16 GEMM of the core library gives a row the same bits at every row count there only; on
/// other cards it takes cuBLASLt's algorithm for the row count of the call
/// (`fp16_cublaslt_gemm.cu`), which rounds some values differently.
#[test]
#[ignore = "needs a GPU"]
fn glm_tower_chunked_run_equals_unchunked_run_gpu() -> Result<()> {
    let whole = run(Options::right(VISION_ROWS_PER_CHUNK))?;
    let chunked = run(Options::right(SMALL_CHUNK))?;
    let differing = whole
        .embeds
        .iter()
        .zip(&chunked.embeds)
        .filter(|(a, b)| a != b)
        .count();
    let reference: Vec<f32> = whole.embeds.iter().map(|&bits| f16_to_f32(bits)).collect();
    let apart = relative_l2(&chunked.embeds, &reference);
    eprintln!(
        "{differing} of {} outputs differ, relative L2 {apart:e}",
        whole.embeds.len()
    );
    let exact = relative_l2(&whole.embeds, &whole.expected);
    let exact_chunked = relative_l2(&chunked.embeds, &chunked.expected);
    eprintln!("from the FP32 reference: whole {exact:e}, chunked {exact_chunked:e}");
    let card = onecat_ops::device_query(0)?;
    if (card.sm_major, card.sm_minor) == (7, 0) {
        assert_eq!(differing, 0);
    } else {
        // Chunking moves the rows less than FP16 keeps them from the exact ones.
        assert!(exact_chunked <= TOLERANCE, "chunked run: {exact_chunked:e}");
        assert!(
            apart <= exact,
            "not rounding alone: {apart:e}, exact rows {exact:e}"
        );
    }
    Ok(())
}

/// An encode into the rows the step scatters gives the rows of an encode into its own buffer, bit
/// for bit, and a workspace that owns its buffers then holds no encode buffer: the rows exist
/// once, where the scatter reads them.
#[test]
#[ignore = "needs a GPU"]
fn glm_tower_encodes_into_the_step_rows_without_a_second_buffer_gpu() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    let cfg = config(VISION_ROWS_PER_CHUNK);
    let mut dev = Device {
        sess: &sess,
        stream,
        keep: Vec::new(),
    };
    let mini = MiniTower::build(&mut dev, &cfg, &Options::right(VISION_ROWS_PER_CHUNK))?;
    let batch = prepare_vision_batch(&images(), &cfg.preprocess_config())?;
    let tower = VisionTower::new(cfg.clone(), mini.weights())?;
    let count = batch.total_merged_tokens * TEXT;

    let mut own_buffer = VisionWorkspace::empty(&sess)?;
    let want = download(
        tower.encode_prepared(
            &sess,
            None,
            &mut own_buffer,
            &batch,
            EncodeTarget::EncodeBuffer,
            stream,
        )?,
        count,
        stream,
    )?;
    assert_eq!(own_buffer.bufs.step_embeds.len(), 0);

    let mut ws = VisionWorkspace::empty(&sess)?;
    let target = tower.encode_target(&ws, &batch);
    assert_eq!(target, EncodeTarget::StepRows);
    let rows = tower.encode_prepared(&sess, None, &mut ws, &batch, target, stream)?;
    assert_eq!(rows, ws.step_embeds_ptr());
    assert_eq!(download(rows, count, stream)?, want);
    // A workspace of its own pads its rows for the ranks of a split tower, as the encode buffer does.
    assert_eq!(
        ws.bufs.step_embeds.len(),
        own_buffer.bufs.vision_embeds.len()
    );
    assert_eq!(ws.bufs.vision_embeds.len(), 0, "a second buffer of rows");
    Ok(())
}

#[test]
#[ignore = "needs a GPU"]
fn glm_tower_comparison_sees_a_missing_qk_norm_gpu() -> Result<()> {
    let wrong = run(Options {
        drop_qk_norm: true,
        ..Options::right(VISION_ROWS_PER_CHUNK)
    })?;
    let end = relative_l2(&wrong.embeds, &wrong.expected);
    eprintln!("tower without q/k norm against the reference: {end:.3e}");
    assert!(end > 4.0 * TOLERANCE, "not visible: {end}");
    Ok(())
}

#[test]
#[ignore = "needs a GPU"]
fn glm_tower_comparison_sees_a_missing_clamp_gpu() -> Result<()> {
    let wrong = run(Options {
        limit: 0.0,
        ..Options::right(VISION_ROWS_PER_CHUNK)
    })?;
    let end = relative_l2(&wrong.embeds, &wrong.expected);
    eprintln!("tower without the clamp against the reference: {end:.3e}");
    assert!(end > 4.0 * TOLERANCE, "not visible: {end}");
    Ok(())
}
