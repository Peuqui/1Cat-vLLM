// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU test of the GLM-5.3-Flash MoE block against an independent CPU reference.
//
// Set `GLM_CHECKPOINT_DIR` (the HF checkpoint, for `config.json`) and `GLM5_TEST_PACK_DIR` (a
// directory that holds, or receives, the `3,1,41` stage-1 pack with layer 3); `GLM5_TEST_GPU`
// picks the device (default 0). The test is `#[ignore]`d: it needs the checkpoint.

use std::path::Path;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatDtype, OnecatQuantLayout};
use onecat_plan::GLM_EXPERT_SCALES;
use onecat_plan::{GlmTpDims, ModelConfig, test_env};
use onecat_weights::scale_planes::decode_scale_planes;
use onecat_weights::{LoadOptions, WeightArena};
use rayon::prelude::*;

use super::test_support::{
    Fp8Linear, Gpu, activations, bind_prepacked_for, checkpoint, e4m3_to_f32, ensure_pack,
    f16_to_f32, f32s, load_reference_rank, mid_activation, rel_rms, session, tp_pack, u16s, upload,
};
use super::{Glm5Exec, Glm5MoeLayer, Glm5MoeScratch, Glm5MoeSpec, Glm5Workspace};

const LAYER: usize = 3;
const SPLIT: &str = "3,1,41";
/// Values per NVFP4 block scale.
const FP4_BLOCK: usize = 16;

// ---------------------------------------------------------------------------------------------
// Number formats
// ---------------------------------------------------------------------------------------------

fn e2m1_to_f32(nibble: u8) -> f32 {
    const MAGNITUDE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let value = MAGNITUDE[usize::from(nibble & 7)];
    if nibble & 8 != 0 { -value } else { value }
}

// ---------------------------------------------------------------------------------------------
// CPU reference
// ---------------------------------------------------------------------------------------------

/// One routed expert, dequantised to f32 (`w13` is `[2 * inter, hidden]`, `w2` is `[hidden, inter]`).
struct Expert {
    w13: Vec<f32>,
    w2: Vec<f32>,
}

pub(super) struct Nvfp4Experts<'a> {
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
    pub(super) fn load(
        gpu: &'a Gpu<'a>,
        prefix: &str,
        hidden: usize,
        inter: usize,
    ) -> Result<Self> {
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
        let scale_name = format!("{}.{part}.weight_scale", self.prefix);
        let codes = self.gpu.tensor(
            &format!("{}.{part}.weight_packed", self.prefix),
            e * codes_len,
            codes_len,
        )?;
        // The GLM packer writes six-bit planes, which the manifest tags as raw bytes.
        let (scale_meta, _) = self.gpu.arena.get(&scale_name)?;
        anyhow::ensure!(
            scale_meta.dtype == OnecatDtype::ONECAT_DTYPE_UINT8,
            "'{scale_name}' is not stored as {GLM_EXPERT_SCALES:?} planes"
        );
        let groups = cols / FP4_BLOCK;
        let per_expert = GLM_EXPERT_SCALES.bytes_per_expert(rows, groups)?;
        let stored = self.gpu.tensor(&scale_name, e * per_expert, per_expert)?;
        let scales = decode_scale_planes(&stored, 1, rows, groups)?;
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

pub(super) struct Reference {
    router: Vec<f32>,
    bias: Vec<f32>,
    shared_gate_up: Fp8Linear,
    shared_down: Fp8Linear,
}

impl Reference {
    pub(super) fn load(gpu: &Gpu, mlp: &str) -> Result<Self> {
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

/// Per token: the picked experts and their weights.
pub(super) type Routing = Vec<Vec<(usize, f32)>>;

/// Gate and up values beyond the SwiGLU clamp, in the shared expert and in the routed ones.
#[derive(Debug, Default)]
pub(super) struct Clamped {
    shared: usize,
    experts: usize,
}

/// Values of `gate_up` the clamp changes: gates above `limit`, ups outside `[-limit, limit]`.
fn beyond(gate_up: &[f32], limit: f32) -> usize {
    let (gates, ups) = gate_up.split_at(gate_up.len() / 2);
    gates.iter().filter(|&&g| g > limit).count() + ups.iter().filter(|u| u.abs() > limit).count()
}

/// Routing and block output (shared experts plus the routed ones) of each token in f32.
pub(super) fn reference_block(
    reference: &Reference,
    experts: &Nvfp4Experts,
    x: &[Vec<f32>],
    spec: &Glm5MoeSpec,
    moe_inter: usize,
) -> Result<(Routing, Vec<Vec<f32>>, Clamped)> {
    let hidden = spec.hidden_size as usize;
    let routing: Routing = x.iter().map(|row| reference.routing(row, spec)).collect();
    let mut clamped = Clamped::default();
    let mut expected: Vec<Vec<f32>> = x
        .iter()
        .map(|row| {
            clamped.shared += beyond(&reference.shared_gate_up.apply(row), spec.swiglu_limit);
            reference.shared(row, spec.swiglu_limit)
        })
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
            let projected = dot_rows(&expert.w13, hidden, &x[t]);
            clamped.experts += beyond(&projected, spec.swiglu_limit);
            let mid = mid_activation(&projected, spec.swiglu_limit);
            let down = dot_rows(&expert.w2, moe_inter, &mid);
            for (acc, v) in expected[t].iter_mut().zip(down) {
                *acc += weight * v;
            }
        }
    }
    Ok((routing, expected, clamped))
}

/// Rows the CPU reference computes: all of a short call, else every 29th row, the two around 512
/// and the last one.
fn reference_rows(tokens: usize) -> Vec<usize> {
    if tokens <= 24 {
        return (0..tokens).collect();
    }
    let edges = [511, 512, tokens - 1].map(|t| t.min(tokens - 1));
    let mut rows: Vec<usize> = (0..tokens).step_by(29).chain(edges).collect();
    rows.sort_unstable();
    rows.dedup();
    rows
}

// ---------------------------------------------------------------------------------------------
// Test
// ---------------------------------------------------------------------------------------------

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and its stage 1 pack (3,1,41, made on demand)"]
fn moe_layer_matches_the_cpu_reference() -> Result<()> {
    let checkpoint = checkpoint()?;
    let pack_dir = test_env::require_path("GLM5_TEST_PACK_DIR")?;
    ensure_pack(&checkpoint, &pack_dir, SPLIT, 1)?;
    check_moe_rank_against_reference(&checkpoint, &pack_dir, 1, 0)
}

/// One rank of a stage of two cards runs the MoE block alone (no collective): its output is the
/// partial sum of its half of every expert and of the shared expert, and the CPU reference of that
/// rank's slices must match it. The experts of this rank have the width 1024, on the card named by
/// `GLM5_TEST_GPU`: run it on a V100 and on an RTX 8000.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the GLM-5.3-Flash checkpoint and the width-two stage 1 pack (3,1,41, made on demand)"]
fn moe_rank_of_two_cards_matches_the_cpu_reference() -> Result<()> {
    let checkpoint = checkpoint()?;
    let pack_dir = tp_pack(&checkpoint, SPLIT, 1, 2)?;
    for rank in 0..2 {
        check_moe_rank_against_reference(&checkpoint, &pack_dir, 2, rank)?;
    }
    Ok(())
}

/// The block of rank `rank` of a stage of `width` cards, whose pack is in `pack_dir`, against the
/// reference computed from that rank's slices; `width` 1 is the whole block.
fn check_moe_rank_against_reference(
    checkpoint: &Path,
    pack_dir: &Path,
    width: usize,
    rank: usize,
) -> Result<()> {
    let cfg = ModelConfig::from_model_dir(checkpoint)?;
    let tp = GlmTpDims::new(&cfg, width)?;
    let spec = Glm5MoeSpec::from_model_config(&cfg, &tp);
    assert_eq!(
        (
            spec.num_experts,
            spec.top_k,
            spec.shared_inter,
            spec.moe_inter,
            spec.hidden_size
        ),
        (288, 8, (2048 / width) as i32, (2048 / width) as i32, 4096)
    );
    assert_eq!((spec.routed_scaling_factor, spec.swiglu_limit), (2.5, 10.0));

    let sess = session()?;
    let stream = sess.compute_stream();
    let load = LoadOptions {
        strict_plan: false,
        ..LoadOptions::default()
    };
    let arena = WeightArena::load_rank(&sess, None, pack_dir, rank, width, &load)?;
    // The reference reads the RAW experts; `arena` is rewritten in place by `resolve`.
    let reference_arena = load_reference_rank(&sess, None, pack_dir, rank, width)?;
    let gpu = Gpu {
        sess: &sess,
        arena: &reference_arena,
    };

    let layer = bind_prepacked_for(
        &sess,
        spec.hidden_size,
        spec.moe_inter,
        |prepack, stream| Glm5MoeLayer::resolve(&arena, &spec, LAYER, prepack, stream),
    )?;
    // The routed experts of GLM are not read by the RAW fallback kernel any more.
    assert_eq!(
        layer.expert_layout(),
        Some(OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2),
        "experts are not prepacked"
    );
    // Above the single-pass route of every backend library, which ends at 512 tokens at the most:
    // the prefill kernels.
    let prefill_tokens = 520usize;
    let max_tokens = prefill_tokens as i32;
    let scratch = Glm5MoeScratch::new(&sess, &spec, max_tokens)?;
    let workspace = Glm5Workspace::new(&sess)?;
    let mlp = format!("layers.{LAYER}.mlp");
    let reference = Reference::load(&gpu, &mlp)?;
    let experts = Nvfp4Experts::load(
        &gpu,
        &format!("{mlp}.experts"),
        spec.hidden_size as usize,
        spec.moe_inter as usize,
    )?;
    let hidden = spec.hidden_size as usize;

    // 1, 6 and 24 tokens take the skinny kernels, `prefill_tokens` the prefill kernels. The last
    // call scales the inputs up so that the SwiGLU clamp takes effect.
    for (tokens, shift) in [(1usize, 0u16), (6, 0), (24, 0), (prefill_tokens, 0), (6, 5)] {
        let host_x: Vec<u16> = activations(tokens, hidden)
            .into_iter()
            .map(|bits| bits + (shift << 10))
            .collect();
        let x_buf = upload(&sess, &host_x)?;
        let out_buf = sess.alloc_buffer(tokens * hidden * 2)?;
        layer.forward(
            &Glm5Exec {
                sess: &sess,
                workspace: &workspace,
                stream,
            },
            &scratch,
            DevicePtr::from_buf(&x_buf),
            DeviceMutPtr::from_buf(&out_buf),
            tokens as i32,
        )?;
        ops_mem::stream_sync(stream)?;
        let gpu_out: Vec<f32> =
            u16s(&gpu.copy_out(DevicePtr::from_buf(&out_buf), tokens * hidden * 2)?)
                .into_iter()
                .map(f16_to_f32)
                .collect();
        let gpu_ids = gpu.copy_out(scratch.expert_ids.ptr(), tokens * 8 * 4)?;
        let gpu_ids: Vec<i32> = gpu_ids
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();

        let rows = reference_rows(tokens);
        let x: Vec<Vec<f32>> = rows
            .iter()
            .map(|&t| {
                host_x[t * hidden..(t + 1) * hidden]
                    .iter()
                    .map(|&b| f16_to_f32(b))
                    .collect()
            })
            .collect();
        let (routing, expected, clamped) =
            reference_block(&reference, &experts, &x, &spec, spec.moe_inter as usize)?;

        // Routing: the same expert set per token (order inside a token is not defined).
        for (&t, picks) in rows.iter().zip(&routing) {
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
        let gpu_out: Vec<f32> = rows
            .iter()
            .flat_map(|&t| gpu_out[t * hidden..(t + 1) * hidden].iter().copied())
            .collect();
        let rms = (expected.iter().map(|v| v * v).sum::<f32>() / expected.len() as f32).sqrt();
        let rel = rel_rms(&gpu_out, &expected);
        let max_err = gpu_out
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!(
            "width {width} rank {rank}, tokens {tokens}: reference rms {rms:.4}, relative error {rel:.5}, max {max_err:.4}"
        );
        if shift > 0 {
            eprintln!("clamped values: {clamped:?}");
            assert!(
                clamped.shared > 0 && clamped.experts > 0,
                "the clamp has no effect on these inputs"
            );
        }
        assert!(rms > 1e-3, "reference output is degenerate");
        assert!(rel < 2e-2, "relative rms error {rel} too large");
    }
    Ok(())
}
