// SPDX-License-Identifier: Apache-2.0
// GPU test of the GLM-5.3-Flash MoE block against an independent CPU reference.
//
// Set `GLM_CHECKPOINT_DIR` (the HF checkpoint, for `config.json`) and `GLM5_TEST_PACK_DIR` (a
// directory that holds, or receives, the `3,1,41` stage-1 pack with layer 3); `GLM5_TEST_GPU`
// picks the device (default 0). Skipped when `GLM_CHECKPOINT_DIR` is unset.

use std::path::{Path, PathBuf};

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, Session};
use onecat_plan::ModelConfig;
use onecat_weights::{Glm5PackOptions, LoadOptions, WeightArena, pack_glm5_stage};
use rayon::prelude::*;

use super::{Glm5MoeLayer, Glm5MoeScratch, Glm5MoeSpec};

const LAYER: usize = 3;
const SPLIT: &str = "3,1,41";
/// Block edge of the FP8 shared-expert scales.
const FP8_BLOCK: usize = 128;
/// Values per NVFP4 block scale.
const FP4_BLOCK: usize = 16;

// ---------------------------------------------------------------------------------------------
// Number formats
// ---------------------------------------------------------------------------------------------

fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((bits >> 10) & 0x1f);
    let man = f32::from(bits & 0x3ff);
    match exp {
        0 => sign * man * 2f32.powi(-24),
        31 => sign * f32::INFINITY,
        _ => sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
    }
}

fn e4m3_to_f32(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((byte >> 3) & 0xf);
    let man = f32::from(byte & 7);
    if exp == 0 {
        sign * man / 8.0 * 2f32.powi(-6)
    } else {
        sign * (1.0 + man / 8.0) * 2f32.powi(exp - 7)
    }
}

fn e2m1_to_f32(nibble: u8) -> f32 {
    const MAGNITUDE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let value = MAGNITUDE[usize::from(nibble & 7)];
    if nibble & 8 != 0 { -value } else { value }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `silu(min(gate, limit)) * clamp(up, -limit, limit)`, the SwiGLU of the checkpoint.
fn swiglu(gate: f32, up: f32, limit: f32) -> f32 {
    silu(gate.min(limit)) * up.clamp(-limit, limit)
}

fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

// ---------------------------------------------------------------------------------------------
// Device access
// ---------------------------------------------------------------------------------------------

struct Gpu<'a> {
    sess: &'a Session,
    arena: &'a WeightArena,
}

impl Gpu<'_> {
    fn copy_out(&self, src: DevicePtr, len: usize) -> Result<Vec<u8>> {
        let mut out = vec![0u8; len];
        ops_mem::memcpy_d2h_slice_async(&mut out, src, self.sess.compute_stream())?;
        ops_mem::stream_sync(self.sess.compute_stream())?;
        Ok(out)
    }

    /// `len` bytes of arena tensor `name`, starting at `offset`.
    fn tensor(&self, name: &str, offset: usize, len: usize) -> Result<Vec<u8>> {
        let (_, ptr) = self.arena.get(name)?;
        self.copy_out(DevicePtr::from_raw(ptr).byte_add(offset), len)
    }

    fn whole(&self, name: &str) -> Result<Vec<u8>> {
        let (meta, _) = self.arena.get(name)?;
        self.tensor(name, 0, meta.nbytes as usize)
    }
}

// ---------------------------------------------------------------------------------------------
// CPU reference
// ---------------------------------------------------------------------------------------------

/// FP8 block-128 linear `[n, k]`, dequantised row by row.
struct Fp8Linear {
    codes: Vec<u8>,
    scales: Vec<f32>,
    n: usize,
    k: usize,
}

impl Fp8Linear {
    fn load(gpu: &Gpu, prefix: &str) -> Result<Self> {
        let (meta, _) = gpu.arena.get(&format!("{prefix}.weight"))?;
        let (n, k) = (meta.shape[0] as usize, meta.shape[1] as usize);
        Ok(Self {
            codes: gpu.whole(&format!("{prefix}.weight"))?,
            scales: f32s(&gpu.whole(&format!("{prefix}.weight_scale_inv"))?),
            n,
            k,
        })
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let blocks_k = self.k / FP8_BLOCK;
        (0..self.n)
            .into_par_iter()
            .map(|row| {
                let scale_row = &self.scales[(row / FP8_BLOCK) * blocks_k..][..blocks_k];
                let codes = &self.codes[row * self.k..][..self.k];
                codes
                    .iter()
                    .zip(x)
                    .enumerate()
                    .map(|(col, (&c, &xv))| e4m3_to_f32(c) * scale_row[col / FP8_BLOCK] * xv)
                    .sum()
            })
            .collect()
    }
}

/// One routed expert, dequantised to f32 (`w13` is `[2 * inter, hidden]`, `w2` is `[hidden, inter]`).
struct Expert {
    w13: Vec<f32>,
    w2: Vec<f32>,
}

struct Nvfp4Experts<'a> {
    gpu: &'a Gpu<'a>,
    prefix: String,
    hidden: usize,
    inter: usize,
    w13_gscales: Vec<f32>,
    w2_gscales: Vec<f32>,
    w13_global: f32,
    w2_global: f32,
}

impl<'a> Nvfp4Experts<'a> {
    fn load(gpu: &'a Gpu<'a>, prefix: &str, hidden: usize, inter: usize) -> Result<Self> {
        let global = |name: &str| -> Result<f32> {
            let g = gpu.arena.get(name)?.0.global_scale;
            Ok(if g != 0.0 { g } else { 1.0 })
        };
        Ok(Self {
            gpu,
            prefix: prefix.to_string(),
            hidden,
            inter,
            w13_gscales: f32s(&gpu.whole(&format!("{prefix}.w13.weight_scale_2"))?),
            w2_gscales: f32s(&gpu.whole(&format!("{prefix}.w2.weight_scale_2"))?),
            w13_global: global(&format!("{prefix}.w13.weight_packed"))?,
            w2_global: global(&format!("{prefix}.w2.weight_packed"))?,
        })
    }

    /// `rows x cols` matrix of expert `e` from `{prefix}.{part}.weight_packed` / `.weight_scale`.
    fn matrix(
        &self,
        part: &str,
        e: usize,
        rows: usize,
        cols: usize,
        gscale: f32,
    ) -> Result<Vec<f32>> {
        let codes_len = rows * cols / 2;
        let scales_len = rows * cols / FP4_BLOCK;
        let codes = self.gpu.tensor(
            &format!("{}.{part}.weight_packed", self.prefix),
            e * codes_len,
            codes_len,
        )?;
        let scales = self.gpu.tensor(
            &format!("{}.{part}.weight_scale", self.prefix),
            e * scales_len,
            scales_len,
        )?;
        let mut out = vec![0f32; rows * cols];
        out.par_chunks_mut(cols).enumerate().for_each(|(row, dst)| {
            for (col, value) in dst.iter_mut().enumerate() {
                let byte = codes[row * cols / 2 + col / 2];
                let nibble = if col % 2 == 0 { byte & 0xf } else { byte >> 4 };
                let block = scales[row * cols / FP4_BLOCK + col / FP4_BLOCK];
                *value = e2m1_to_f32(nibble) * e4m3_to_f32(block) * gscale;
            }
        });
        Ok(out)
    }

    fn expert(&self, e: usize) -> Result<Expert> {
        Ok(Expert {
            w13: self.matrix(
                "w13",
                e,
                2 * self.inter,
                self.hidden,
                self.w13_gscales[e] * self.w13_global,
            )?,
            w2: self.matrix(
                "w2",
                e,
                self.hidden,
                self.inter,
                self.w2_gscales[e] * self.w2_global,
            )?,
        })
    }
}

fn dot_rows(matrix: &[f32], cols: usize, x: &[f32]) -> Vec<f32> {
    matrix
        .par_chunks(cols)
        .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

fn mid_activation(gate_up: &[f32], limit: f32) -> Vec<f32> {
    let inter = gate_up.len() / 2;
    (0..inter)
        .map(|i| swiglu(gate_up[i], gate_up[inter + i], limit))
        .collect()
}

/// Top-k experts of one token by `sigmoid(logit) + bias`; weights are the unbiased sigmoid scores,
/// renormalised and scaled.
fn route(logits: &[f32], bias: &[f32], spec: &Glm5MoeSpec) -> Vec<(usize, f32)> {
    let scores: Vec<f32> = logits.iter().map(|l| 1.0 / (1.0 + (-l).exp())).collect();
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| (scores[b] + bias[b]).total_cmp(&(scores[a] + bias[a])));
    order.truncate(spec.top_k as usize);
    let sum: f32 = order.iter().map(|&e| scores[e]).sum();
    order
        .into_iter()
        .map(|e| (e, scores[e] / sum * spec.routed_scaling_factor))
        .collect()
}

struct Reference {
    router: Vec<f32>,
    bias: Vec<f32>,
    shared_gate_up: Fp8Linear,
    shared_down: Fp8Linear,
}

impl Reference {
    fn load(gpu: &Gpu, mlp: &str) -> Result<Self> {
        Ok(Self {
            router: u16s(&gpu.whole(&format!("{mlp}.gate.weight"))?)
                .into_iter()
                .map(f16_to_f32)
                .collect(),
            bias: f32s(&gpu.whole(&format!("{mlp}.gate.e_score_correction_bias"))?),
            shared_gate_up: Fp8Linear::load(gpu, &format!("{mlp}.shared_experts.gate_up_proj"))?,
            shared_down: Fp8Linear::load(gpu, &format!("{mlp}.shared_experts.down_proj"))?,
        })
    }

    fn routing(&self, x: &[f32], spec: &Glm5MoeSpec) -> Vec<(usize, f32)> {
        let logits = dot_rows(&self.router, x.len(), x);
        route(&logits, &self.bias, spec)
    }

    fn shared(&self, x: &[f32], limit: f32) -> Vec<f32> {
        let mid = mid_activation(&self.shared_gate_up.apply(x), limit);
        self.shared_down.apply(&mid)
    }
}

// ---------------------------------------------------------------------------------------------
// Test
// ---------------------------------------------------------------------------------------------

/// Deterministic FP16 activations of magnitude ~0.1 to 2, like normalised hidden states.
fn activations(tokens: usize, hidden: usize) -> Vec<u16> {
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

fn ensure_pack(checkpoint: &Path, pack_dir: &Path) -> Result<()> {
    if pack_dir.join("rank0.1cw").is_file() {
        return Ok(());
    }
    let opts = Glm5PackOptions {
        pp_size: SPLIT.split(',').count(),
        pp_stage: 1,
        layer_split: Some(SPLIT.to_string()),
        ..Glm5PackOptions::default()
    };
    pack_glm5_stage(checkpoint, pack_dir, &opts)?;
    Ok(())
}

fn upload(sess: &Session, host: &[u16]) -> Result<DeviceBuffer> {
    let buf = sess.alloc_buffer(host.len() * 2)?;
    ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&buf), host, sess.compute_stream())?;
    Ok(buf)
}

#[test]
fn moe_layer_matches_the_cpu_reference() -> Result<()> {
    let Some(checkpoint) = std::env::var_os("GLM_CHECKPOINT_DIR").map(PathBuf::from) else {
        return Ok(());
    };
    let pack_dir = PathBuf::from(
        std::env::var_os("GLM5_TEST_PACK_DIR").expect("GLM5_TEST_PACK_DIR must be set"),
    );
    ensure_pack(&checkpoint, &pack_dir)?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5MoeSpec::from_model_config(&cfg);
    assert_eq!(
        (
            spec.num_experts,
            spec.top_k,
            spec.shared_inter,
            spec.hidden_size
        ),
        (288, 8, 2048, 4096)
    );
    assert_eq!((spec.routed_scaling_factor, spec.swiglu_limit), (2.5, 10.0));

    let device = std::env::var("GLM5_TEST_GPU").map_or(0, |v| v.parse().expect("GLM5_TEST_GPU"));
    let sess = Session::new(device)?;
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    let load = LoadOptions {
        strict_plan: false,
        ..LoadOptions::default()
    };
    let arena = WeightArena::load_rank(&sess, None, &pack_dir, 0, 1, &load)?;
    let gpu = Gpu {
        sess: &sess,
        arena: &arena,
    };

    let layer = Glm5MoeLayer::resolve(&arena, &spec, LAYER)?;
    let max_tokens = 24;
    let scratch = Glm5MoeScratch::new(&sess, &spec, max_tokens)?;
    let mlp = format!("layers.{LAYER}.mlp");
    let reference = Reference::load(&gpu, &mlp)?;
    let experts = Nvfp4Experts::load(
        &gpu,
        &format!("{mlp}.experts"),
        spec.hidden_size as usize,
        cfg.moe_intermediate_size,
    )?;
    let hidden = spec.hidden_size as usize;

    // 1 and 6 tokens take the decode kernels, 24 the grouped prefill path.
    for tokens in [1usize, 6, 24] {
        let host_x = activations(tokens, hidden);
        let x_buf = upload(&sess, &host_x)?;
        let out_buf = sess.alloc_buffer(tokens * hidden * 2)?;
        layer.forward(
            &sess,
            &scratch,
            DevicePtr::from_buf(&x_buf),
            DeviceMutPtr::from_buf(&out_buf),
            tokens as i32,
            stream,
        )?;
        ops_mem::stream_sync(stream)?;
        let gpu_out: Vec<f32> =
            u16s(&gpu.copy_out(DevicePtr::from_buf(&out_buf), tokens * hidden * 2)?)
                .into_iter()
                .map(f16_to_f32)
                .collect();
        let gpu_ids = gpu.copy_out(DevicePtr::from_buf(&scratch.expert_ids), tokens * 8 * 4)?;
        let gpu_ids: Vec<i32> = gpu_ids
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();

        let x: Vec<Vec<f32>> = host_x
            .chunks(hidden)
            .map(|row| row.iter().map(|&b| f16_to_f32(b)).collect())
            .collect();
        let routing: Vec<Vec<(usize, f32)>> =
            x.iter().map(|row| reference.routing(row, &spec)).collect();
        let mut expected: Vec<Vec<f32>> = x
            .iter()
            .map(|row| reference.shared(row, spec.swiglu_limit))
            .collect();

        let mut wanted: Vec<usize> = routing.iter().flatten().map(|&(e, _)| e).collect();
        wanted.sort_unstable();
        wanted.dedup();
        for e in wanted {
            let expert = experts.expert(e)?;
            for (t, picks) in routing.iter().enumerate() {
                let Some(&(_, weight)) = picks.iter().find(|&&(pe, _)| pe == e) else {
                    continue;
                };
                let mid = mid_activation(&dot_rows(&expert.w13, hidden, &x[t]), spec.swiglu_limit);
                let down = dot_rows(&expert.w2, cfg.moe_intermediate_size, &mid);
                for (acc, v) in expected[t].iter_mut().zip(down) {
                    *acc += weight * v;
                }
            }
        }

        // Routing: the same expert set per token (order inside a token is not defined).
        for (t, picks) in routing.iter().enumerate() {
            let mut want: Vec<i32> = picks.iter().map(|&(e, _)| e as i32).collect();
            let mut got = gpu_ids[t * 8..(t + 1) * 8].to_vec();
            want.sort_unstable();
            got.sort_unstable();
            assert_eq!(
                got, want,
                "token {t} of {tokens}: router picked other experts"
            );
        }

        let expected: Vec<f32> = expected.into_iter().flatten().collect();
        let rms = (expected.iter().map(|v| v * v).sum::<f32>() / expected.len() as f32).sqrt();
        let err = (gpu_out
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / expected.len() as f32)
            .sqrt();
        let max_err = gpu_out
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!(
            "tokens {tokens}: reference rms {rms:.4}, error rms {err:.5} (rel {:.5}), max {max_err:.4}",
            err / rms
        );
        assert!(rms > 1e-3, "reference output is degenerate");
        assert!(
            err / rms < 2e-2,
            "relative rms error {} too large",
            err / rms
        );
    }
    Ok(())
}
