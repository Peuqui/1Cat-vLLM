// SPDX-License-Identifier: Apache-2.0
// GPU test of a whole GLM-5.3-Flash KDA layer (mHC collapse → KDA → expand → mHC collapse → dense
// MLP → expand) against an independent CPU reference. Layer 0 of the `1,1,43` stage-0 pack.
//
// Set `GLM_CHECKPOINT_DIR` and `GLM5_TEST_KDA_PACK_DIR` like the KDA test; `GLM5_TEST_GPU` picks
// the device (default 0). Skipped when `GLM_CHECKPOINT_DIR` is unset. One sequence runs through
// three steps (7 tokens, 1 token, 2 tokens) so the KDA state is carried across calls.

use std::path::PathBuf;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, Session};
use onecat_plan::{GlmStageLayers, ModelConfig, glm_indexer_owned};
use onecat_weights::{LoadOptions, WeightArena};

use super::kda_tests::{Reference as KdaReference, SequenceState};
use super::test_support::{
    Fp8Linear, Gpu, activations, bind_prepacked, ensure_pack, f16_to_f32, f16s, f32s, kda_state,
    mid_activation, upload,
};
use super::{
    Glm5Batch, Glm5HcScratch, Glm5HyperConn, Glm5Layer, Glm5LayerScratch, Glm5LayerSpec,
    Glm5LayerState,
};

const LAYER: usize = 0;
const SPLIT: &str = "1,1,43";
pub(super) const STREAMS: usize = 4;
const STEPS: [usize; 3] = [7, 1, 2];
const SLOT: i32 = 1;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let rstd = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt();
    x.iter().zip(weight).map(|(v, w)| v * rstd * w).collect()
}

/// `hc_{attn,ffn}` of one block in f32.
pub(super) struct HyperConn {
    fn_weight: Vec<f32>,
    base: Vec<f32>,
    scale: Vec<f32>,
}

/// Mixes of one token: `pre [4]`, `post [4]`, `comb [4][4]`.
pub(super) struct Mixes {
    pre: Vec<f32>,
    post: Vec<f32>,
    comb: [[f32; STREAMS]; STREAMS],
}

impl HyperConn {
    pub(super) fn load(gpu: &Gpu, prefix: &str) -> Result<Self> {
        Ok(Self {
            fn_weight: f16s(&gpu.whole(&format!("{prefix}_fn"))?),
            base: f32s(&gpu.whole(&format!("{prefix}_base"))?),
            scale: f32s(&gpu.whole(&format!("{prefix}_scale"))?),
        })
    }

    pub(super) fn mixes(&self, streams: &[Vec<f32>], spec: &super::Glm5HcSpec) -> Mixes {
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

    pub(super) fn collapse(
        &self,
        streams: &[Vec<f32>],
        mixes: &Mixes,
        norm: &[f32],
        eps: f32,
    ) -> Vec<f32> {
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
pub(super) fn expand(streams: &[Vec<f32>], mixes: &Mixes, block_out: &[f32]) -> Vec<Vec<f32>> {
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

struct DenseMlp {
    gate_up: Fp8Linear,
    down: Fp8Linear,
}

pub(super) fn f16_round(x: f32) -> f32 {
    // Block boundaries are FP16 on the device; mirror that so the reference sees the same inputs.
    f16_to_f32(f32_to_f16(x))
}

fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let man = bits & 0x007f_ffff;
    if exp >= 31 {
        return sign | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = (man | 0x0080_0000) >> (1 - exp);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    let rounded = ((exp as u32) << 10) + ((man + 0x1000) >> 13);
    sign | rounded as u16
}

#[test]
fn kda_layer_with_mhc_and_dense_mlp_matches_the_cpu_reference() -> Result<()> {
    let Some(checkpoint) = std::env::var_os("GLM_CHECKPOINT_DIR").map(PathBuf::from) else {
        return Ok(());
    };
    let pack_dir = PathBuf::from(
        std::env::var_os("GLM5_TEST_KDA_PACK_DIR").expect("GLM5_TEST_KDA_PACK_DIR must be set"),
    );
    ensure_pack(&checkpoint, &pack_dir, SPLIT, 0)?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg);
    let hidden = spec.hc.hidden_size as usize;
    assert_eq!((spec.hc.hc_eps, spec.hc.sinkhorn_iters), (1e-6, 20));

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

    let layer = bind_prepacked(&sess, &cfg, |prepack, stream| {
        Glm5Layer::resolve(&arena, &cfg, &spec, LAYER, prepack, stream)
    })?;
    let prefix = format!("layers.{LAYER}");
    let attention = KdaReference::load(&gpu, &spec.kda, &format!("{prefix}.self_attn"))?;
    let hc_attn = HyperConn::load(&gpu, &format!("{prefix}.hc_attn"))?;
    let hc_ffn = HyperConn::load(&gpu, &format!("{prefix}.hc_ffn"))?;
    let input_norm = f16s(&gpu.whole(&format!("{prefix}.input_layernorm.weight"))?);
    let post_norm = f16s(&gpu.whole(&format!("{prefix}.post_attention_layernorm.weight"))?);
    let mlp = DenseMlp {
        gate_up: Fp8Linear::load(&gpu, &format!("{prefix}.mlp.gate_up_proj"))?,
        down: Fp8Linear::load(&gpu, &format!("{prefix}.mlp.down_proj"))?,
    };

    let max_tokens = *STEPS.iter().max().unwrap_or(&1) as i32;
    let scratch = Glm5LayerScratch::new(
        &sess,
        &spec,
        max_tokens,
        64,
        &GlmStageLayers::from_model_config(&cfg, LAYER, 1, false),
        glm_indexer_owned(1, 64, 16),
    )?;
    let (_pool, kda_state) = kda_state(&sess, &spec.kda, 3, stream)?;
    let state = Glm5LayerState::Kda(kda_state);
    let slots = upload(&sess, &[SLOT])?;
    let total: usize = STEPS.iter().sum();
    let embeddings = activations(total, hidden);
    let hc_scratch = Glm5HcScratch::new(&sess, max_tokens)?;
    let mut sequence = SequenceState::new(&spec.kda);
    let mut consumed = 0usize;

    for (step, &tokens) in STEPS.iter().enumerate() {
        let host = &embeddings[consumed * hidden..(consumed + tokens) * hidden];
        let embedding = upload(&sess, host)?;
        let streams_buf = sess.alloc_buffer(tokens * STREAMS * hidden * 4)?;
        hc_scratch.init_streams(
            &spec.hc,
            DevicePtr::from_buf(&embedding),
            DeviceMutPtr::from_buf(&streams_buf),
            tokens as i32,
            stream,
        )?;
        let offsets = upload(&sess, &[0, tokens as i32])?;
        let sequences = upload(&sess, &vec![0i32; tokens])?;
        let positions = upload(
            &sess,
            &(consumed as i32..(consumed + tokens) as i32).collect::<Vec<_>>(),
        )?;
        layer.forward(
            &sess,
            &scratch,
            &state,
            &Glm5Batch {
                block_table: DevicePtr::from_buf(&slots),
                state_slots: DevicePtr::from_buf(&slots),
                query_start_loc: DevicePtr::from_buf(&offsets),
                token_to_seq: DevicePtr::from_buf(&sequences),
                positions: DevicePtr::from_buf(&positions),
                num_seqs: 1,
                num_tokens: tokens as i32,
                max_blocks_per_seq: 1,
                kda_replay: None,
            },
            DeviceMutPtr::from_buf(&streams_buf),
            stream,
        )?;
        ops_mem::stream_sync(stream)?;
        let gpu_out = f32s(&gpu.copy_out(
            DevicePtr::from_buf(&streams_buf),
            tokens * STREAMS * hidden * 4,
        )?);

        let mut expected = Vec::with_capacity(tokens * STREAMS * hidden);
        for row in host.chunks(hidden) {
            let embed: Vec<f32> = row.iter().map(|&b| f16_to_f32(b)).collect();
            let mut streams = vec![embed; STREAMS];

            let mixes = hc_attn.mixes(&streams, &spec.hc);
            let block_in: Vec<f32> = hc_attn
                .collapse(&streams, &mixes, &input_norm, spec.hc.rms_eps)
                .into_iter()
                .map(f16_round)
                .collect();
            let block_out: Vec<f32> = attention
                .token(&block_in, &mut sequence)
                .into_iter()
                .map(f16_round)
                .collect();
            streams = expand(&streams, &mixes, &block_out);

            let mixes = hc_ffn.mixes(&streams, &spec.hc);
            let block_in: Vec<f32> = hc_ffn
                .collapse(&streams, &mixes, &post_norm, spec.hc.rms_eps)
                .into_iter()
                .map(f16_round)
                .collect();
            let mid: Vec<f32> = mid_activation(&mlp.gate_up.apply(&block_in), spec.swiglu_limit)
                .into_iter()
                .map(f16_round)
                .collect();
            let block_out: Vec<f32> = mlp.down.apply(&mid).into_iter().map(f16_round).collect();
            streams = expand(&streams, &mixes, &block_out);
            expected.extend(streams.into_iter().flatten());
        }
        consumed += tokens;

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
            "step {step} ({tokens} tokens): reference rms {rms:.4}, error rms {err:.5} (rel {:.5}), max {max_err:.4}",
            err / rms
        );
        assert!(rms > 1e-3, "reference output is degenerate");
        // The blocks add only ~1e-3 to streams of rms ~1.4, so a relative bound would let a broken
        // block pass; the absolute bound is a tenth of a block's own contribution.
        assert!(err < 1e-4, "step {step}: error rms {err} too large");
    }
    Ok(())
}

/// mHC alone with four different streams (the layer test starts from four equal ones, which hides
/// a wrong `comb` orientation): collapse and expand against the reference.
#[test]
fn mhc_collapse_and_expand_match_the_cpu_reference() -> Result<()> {
    let Some(checkpoint) = std::env::var_os("GLM_CHECKPOINT_DIR").map(PathBuf::from) else {
        return Ok(());
    };
    let pack_dir = PathBuf::from(
        std::env::var_os("GLM5_TEST_KDA_PACK_DIR").expect("GLM5_TEST_KDA_PACK_DIR must be set"),
    );
    ensure_pack(&checkpoint, &pack_dir, SPLIT, 0)?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg);
    let hidden = spec.hc.hidden_size as usize;
    let tokens = 5usize;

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
    let prefix = format!("layers.{LAYER}");
    let reference = HyperConn::load(&gpu, &format!("{prefix}.hc_attn"))?;
    let norm = f16s(&gpu.whole(&format!("{prefix}.input_layernorm.weight"))?);
    let hc = Glm5HyperConn::resolve(&arena, &spec.hc, &format!("{prefix}.hc_attn"))?;
    let norm_device =
        DevicePtr::from_raw(arena.get(&format!("{prefix}.input_layernorm.weight"))?.1);

    let scratch = Glm5HcScratch::new(&sess, tokens as i32)?;
    let host_streams: Vec<f32> = activations(tokens * STREAMS, hidden)
        .into_iter()
        .map(f16_to_f32)
        .collect();
    let host_block: Vec<u16> = activations(tokens, hidden).into_iter().rev().collect();
    let streams_buf = sess.alloc_buffer(tokens * STREAMS * hidden * 4)?;
    ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&streams_buf), &host_streams, stream)?;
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
        &spec.hc,
        DevicePtr::from_buf(&block_buf),
        DeviceMutPtr::from_buf(&streams_buf),
        tokens as i32,
        stream,
    )?;
    ops_mem::stream_sync(stream)?;
    let gpu_collapsed = f16s(&gpu.copy_out(DevicePtr::from_buf(&collapsed), tokens * hidden * 2)?);
    let gpu_streams = f32s(&gpu.copy_out(
        DevicePtr::from_buf(&streams_buf),
        tokens * STREAMS * hidden * 4,
    )?);

    let (mut want_collapsed, mut want_streams) = (Vec::new(), Vec::new());
    for t in 0..tokens {
        let streams: Vec<Vec<f32>> = (0..STREAMS)
            .map(|s| host_streams[(t * STREAMS + s) * hidden..][..hidden].to_vec())
            .collect();
        let mixes = reference.mixes(&streams, &spec.hc);
        want_collapsed.extend(reference.collapse(&streams, &mixes, &norm, spec.hc.rms_eps));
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
        let err = (got
            .iter()
            .zip(want)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / want.len() as f32)
            .sqrt();
        eprintln!(
            "mhc {name}: reference rms {rms:.4}, error rms {err:.6} (rel {:.6})",
            err / rms
        );
        assert!(
            err / rms < 2e-3,
            "{name}: relative rms error {} too large",
            err / rms
        );
    }
    Ok(())
}
