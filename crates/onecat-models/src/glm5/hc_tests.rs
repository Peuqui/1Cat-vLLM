// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU test of the GLM-5.3-Flash mHC blocks against an independent CPU reference.
//
// Set `GLM_CHECKPOINT_DIR` and `GLM5_TEST_KDA_PACK_DIR` like the KDA test; `GLM5_TEST_GPU` picks
// the device (default 0). The test is `#[ignore]`d: it needs the checkpoint.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr};
use onecat_plan::{ModelConfig, test_env};
use onecat_weights::{LoadOptions, WeightArena};

use super::test_support::{
    Gpu, activations, checkpoint, ensure_pack, f16_to_f32, f16s, f32s, load_reference_rank,
    rel_rms, rms_norm, session, sigmoid, upload,
};
use super::{Glm5HcScratch, Glm5HcSpec, Glm5HyperConn};

const LAYER: usize = 0;
const SPLIT: &str = "1,1,43";
const STREAMS: usize = 4;

/// `hc_{attn,ffn}` of one block in f32.
struct HyperConn {
    fn_weight: Vec<f32>,
    base: Vec<f32>,
    scale: Vec<f32>,
}

/// Mixes of one token: `pre [4]`, `post [4]`, `comb [4][4]`.
struct Mixes {
    pre: Vec<f32>,
    post: Vec<f32>,
    comb: [[f32; STREAMS]; STREAMS],
}

impl HyperConn {
    fn load(gpu: &Gpu, prefix: &str) -> Result<Self> {
        Ok(Self {
            fn_weight: f16s(&gpu.whole(&format!("{prefix}_fn"))?),
            base: f32s(&gpu.whole(&format!("{prefix}_base"))?),
            scale: f32s(&gpu.whole(&format!("{prefix}_scale"))?),
        })
    }

    fn mixes(&self, streams: &[Vec<f32>], spec: &Glm5HcSpec) -> Mixes {
        let flat: Vec<f32> = streams.iter().flatten().copied().collect();
        let rstd = 1.0
            / (flat.iter().map(|v| v * v).sum::<f32>() / flat.len() as f32 + spec.rms_eps).sqrt();
        let raw: Vec<f32> = self
            .fn_weight
            .chunks(flat.len())
            .map(|row| row.iter().zip(&flat).map(|(a, b)| a * b).sum::<f32>() * rstd)
            .collect();
        let pre = (0..4)
            .map(|i| sigmoid(raw[i] * self.scale[0] + self.base[i]) + spec.hc_eps)
            .collect();
        let post = (0..4)
            .map(|i| 2.0 * sigmoid(raw[4 + i] * self.scale[1] + self.base[4 + i]))
            .collect();
        let mut comb = [[0f32; STREAMS]; STREAMS];
        for (i, row) in comb.iter_mut().enumerate() {
            let logits: Vec<f32> = (0..4)
                .map(|j| raw[8 + i * 4 + j] * self.scale[2] + self.base[8 + i * 4 + j])
                .collect();
            let max = logits.iter().copied().fold(f32::MIN, f32::max);
            let exps: Vec<f32> = logits.iter().map(|l| (l - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (j, v) in row.iter_mut().enumerate() {
                *v = exps[j] / sum + spec.hc_eps;
            }
        }
        sinkhorn(&mut comb, spec.hc_eps, spec.sinkhorn_iters);
        Mixes { pre, post, comb }
    }

    fn collapse(&self, streams: &[Vec<f32>], mixes: &Mixes, norm: &[f32], eps: f32) -> Vec<f32> {
        let hidden = streams[0].len();
        let sum: Vec<f32> = (0..hidden)
            .map(|d| streams.iter().zip(&mixes.pre).map(|(s, p)| s[d] * p).sum())
            .collect();
        rms_norm(&sum, norm, eps)
    }
}

/// Column normalisation, then `iters - 1` times row and column normalisation (as the device kernel).
fn sinkhorn(comb: &mut [[f32; STREAMS]; STREAMS], eps: f32, iters: i32) {
    let by_column = |comb: &mut [[f32; STREAMS]; STREAMS]| {
        for j in 0..STREAMS {
            let sum = comb.iter().map(|row| row[j]).sum::<f32>() + eps;
            comb.iter_mut().for_each(|row| row[j] /= sum);
        }
    };
    let by_row = |comb: &mut [[f32; STREAMS]; STREAMS]| {
        for row in comb.iter_mut() {
            let sum: f32 = row.iter().sum::<f32>() + eps;
            row.iter_mut().for_each(|v| *v /= sum);
        }
    };
    by_column(comb);
    for _ in 1..iters {
        by_row(comb);
        by_column(comb);
    }
}

/// `h_j = post_j * block_out + Σ_i comb_ij * h_i`.
fn expand(streams: &[Vec<f32>], mixes: &Mixes, block_out: &[f32]) -> Vec<Vec<f32>> {
    (0..STREAMS)
        .map(|j| {
            (0..block_out.len())
                .map(|d| {
                    mixes.post[j] * block_out[d]
                        + (0..STREAMS)
                            .map(|i| mixes.comb[i][j] * streams[i][d])
                            .sum::<f32>()
                })
                .collect()
        })
        .collect()
}

/// Four different streams, so that a wrong `comb` orientation shows: collapse and expand against
/// the reference, with the weights of layer 0.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_KDA_PACK_DIR: the GLM-5.3-Flash checkpoint and its stage 0 pack (1,1,43, made on demand)"]
fn mhc_collapse_and_expand_match_the_cpu_reference() -> Result<()> {
    let checkpoint = checkpoint()?;
    let pack_dir = test_env::require_path("GLM5_TEST_KDA_PACK_DIR")?;
    ensure_pack(&checkpoint, &pack_dir, SPLIT, 0)?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5HcSpec::from_model_config(&cfg);
    let hidden = spec.hidden_size as usize;
    // 1 and 5 tokens take the projection kernel of the card, 130 the tensor-core path of the
    // prefill (from 128 tokens on).
    let max_tokens = 130usize;

    let sess = session()?;
    let stream = sess.compute_stream();
    let load = LoadOptions {
        strict_plan: false,
        ..LoadOptions::default()
    };
    let arena = WeightArena::load_rank(&sess, None, &pack_dir, 0, 1, &load)?;
    let reference_arena = load_reference_rank(&sess, None, &pack_dir, 0, 1)?;
    let gpu = Gpu {
        sess: &sess,
        arena: &reference_arena,
    };
    let prefix = format!("layers.{LAYER}");
    let reference = HyperConn::load(&gpu, &format!("{prefix}.hc_attn"))?;
    let norm = f16s(&gpu.whole(&format!("{prefix}.input_layernorm.weight"))?);
    let hc = Glm5HyperConn::resolve(&arena, &spec, &format!("{prefix}.hc_attn"))?;
    let norm_device =
        DevicePtr::from_raw(arena.get(&format!("{prefix}.input_layernorm.weight"))?.1);

    let scratch = Glm5HcScratch::new(&sess, max_tokens as i32)?;
    for tokens in [1usize, 5, max_tokens] {
        let host_streams: Vec<f32> = activations(tokens * STREAMS, hidden)
            .into_iter()
            .map(f16_to_f32)
            .collect();
        let host_block: Vec<u16> = activations(tokens, hidden).into_iter().rev().collect();
        let streams_buf = sess.alloc_buffer(tokens * STREAMS * hidden * 4)?;
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&streams_buf),
            &host_streams,
            stream,
        )?;
        let block_buf = upload(&sess, &host_block)?;
        let collapsed = sess.alloc_buffer(tokens * hidden * 2)?;
        hc.collapse(
            &scratch,
            DevicePtr::from_buf(&streams_buf),
            norm_device,
            DeviceMutPtr::from_buf(&collapsed),
            tokens as i32,
            stream,
        )?;
        scratch.expand(
            &spec,
            DevicePtr::from_buf(&block_buf),
            DeviceMutPtr::from_buf(&streams_buf),
            tokens as i32,
            stream,
        )?;
        ops_mem::stream_sync(stream)?;
        let gpu_collapsed =
            f16s(&gpu.copy_out(DevicePtr::from_buf(&collapsed), tokens * hidden * 2)?);
        let gpu_streams = f32s(&gpu.copy_out(
            DevicePtr::from_buf(&streams_buf),
            tokens * STREAMS * hidden * 4,
        )?);

        let (mut want_collapsed, mut want_streams) = (Vec::new(), Vec::new());
        for t in 0..tokens {
            let streams: Vec<Vec<f32>> = (0..STREAMS)
                .map(|s| host_streams[(t * STREAMS + s) * hidden..][..hidden].to_vec())
                .collect();
            let mixes = reference.mixes(&streams, &spec);
            want_collapsed.extend(reference.collapse(&streams, &mixes, &norm, spec.rms_eps));
            let block: Vec<f32> = host_block[t * hidden..][..hidden]
                .iter()
                .map(|&b| f16_to_f32(b))
                .collect();
            want_streams.extend(expand(&streams, &mixes, &block).into_iter().flatten());
        }
        for (name, got, want) in [
            ("collapse", &gpu_collapsed, &want_collapsed),
            ("expand", &gpu_streams, &want_streams),
        ] {
            let rms = (want.iter().map(|v| v * v).sum::<f32>() / want.len() as f32).sqrt();
            let rel = rel_rms(got, want);
            eprintln!(
                "mhc {name}, {tokens} tokens: reference rms {rms:.4}, relative error {rel:.6}"
            );
            assert!(rel < 2e-3, "{name}: relative rms error {rel} too large");
        }
    }

    let too_long = upload(&sess, &activations(max_tokens + 1, hidden))?;
    let streams = sess.alloc_buffer((max_tokens + 1) * STREAMS * hidden * 4)?;
    let err = scratch
        .expand(
            &spec,
            DevicePtr::from_buf(&too_long),
            DeviceMutPtr::from_buf(&streams),
            max_tokens as i32 + 1,
            stream,
        )
        .err()
        .map(|e| e.to_string())
        .unwrap_or_default();
    assert!(
        err.contains("exceed the mHC scratch"),
        "a step longer than the scratch must be refused: '{err}'"
    );
    Ok(())
}
