// SPDX-License-Identifier: Apache-2.0
// GPU test of the GLM-5.3-Flash sparse-MLA block (layer 3, real weights) against an independent
// CPU reference.
//
// Set `GLM_CHECKPOINT_DIR` (the HF checkpoint, for `config.json`) and `GLM5_TEST_PACK_DIR` (a
// directory that holds, or receives, the `3,1,41` stage-1 pack with MLA layer 3); `GLM5_TEST_GPU`
// picks the device (default 0). Skipped when `GLM_CHECKPOINT_DIR` is unset.
//
// Two sequences run through three steps (prefill of 20 and 3 tokens, one decode token each, then
// 3 and 2 tokens again) over a latent cache of shuffled physical blocks, so the cache carries
// rows across calls. The top-k lists name every visible position (the context stays below
// `index_topk`), in scrambled order and padded with -1.

use std::path::PathBuf;

use anyhow::Result;
use onecat_ops::{DeviceMutPtr, DevicePtr, Session};
use onecat_plan::ModelConfig;
use onecat_weights::{LoadOptions, WeightArena, f32_to_f16};
use rayon::prelude::*;

use super::kda_tests::upload_i32;
use super::test_support::{Fp8Linear, Gpu, activations, ensure_pack, f16_to_f32, f16s, upload};
use super::{
    Glm5Exec, Glm5MlaBatch, Glm5MlaCache, Glm5MlaLayer, Glm5MlaScratch, Glm5MlaSpec, Glm5Workspace,
};

const LAYER: usize = 3;
const SPLIT: &str = "3,1,41";
const BLOCK_SIZE: i32 = 16;
const MAX_BLOCKS: i32 = 4;
const TOPK: usize = 32;
/// Physical blocks of sequence A then B: shuffled and disjoint.
const BLOCK_TABLE: [i32; 8] = [3, 1, 6, 0, 2, 5, 4, 7];

fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let scale = (mean + eps).sqrt().recip();
    x.iter().zip(weight).map(|(v, w)| v * scale * w).collect()
}

/// What the device holds after FP16 rounding.
fn round_f16(values: Vec<f32>) -> Vec<f32> {
    values
        .into_iter()
        .map(|v| f16_to_f32(f32_to_f16(v)))
        .collect()
}

/// Weights of the layer in f32, applied row by row.
struct Reference {
    spec: Glm5MlaSpec,
    q_a: Fp8Linear,
    q_b: Fp8Linear,
    kv_a: Fp8Linear,
    o_proj: Fp8Linear,
    q_a_norm: Vec<f32>,
    kv_a_norm: Vec<f32>,
    /// `[heads, nope, latent]`.
    uk: Vec<f32>,
    /// `[heads, latent, v]`.
    uv: Vec<f32>,
}

impl Reference {
    fn load(gpu: &Gpu, spec: &Glm5MlaSpec) -> Result<Self> {
        let attn = format!("layers.{LAYER}.self_attn");
        let fp8 = |name: &str| Fp8Linear::load(gpu, &format!("{attn}.{name}"));
        let dense =
            |name: &str| -> Result<Vec<f32>> { Ok(f16s(&gpu.whole(&format!("{attn}.{name}"))?)) };
        Ok(Self {
            spec: *spec,
            q_a: fp8("q_a_proj")?,
            q_b: fp8("q_b_proj")?,
            kv_a: fp8("kv_a_proj_with_mqa")?,
            o_proj: fp8("o_proj")?,
            q_a_norm: dense("q_a_layernorm.weight")?,
            kv_a_norm: dense("kv_a_layernorm.weight")?,
            uk: dense("kv_b_proj_uk.weight")?,
            uv: dense("kv_b_proj_uv.weight")?,
        })
    }

    /// The cached row of a token: `rms_norm(kv_a_proj(x))`, rounded like the FP16 cache.
    fn latent_row(&self, x: &[f32]) -> Vec<f32> {
        round_f16(rms_norm(
            &self.kv_a.apply(x),
            &self.kv_a_norm,
            self.spec.rms_eps,
        ))
    }

    /// Block output of one token over the latent rows it sees (its own included).
    fn forward(&self, x: &[f32], rows: &[Vec<f32>]) -> Vec<f32> {
        let spec = &self.spec;
        let (heads, nope, latent, v) = (
            spec.num_heads as usize,
            spec.nope as usize,
            spec.latent as usize,
            spec.v_head_dim as usize,
        );
        let q_a = round_f16(rms_norm(&self.q_a.apply(x), &self.q_a_norm, spec.rms_eps));
        let q = round_f16(self.q_b.apply(&q_a));
        let heads_out: Vec<Vec<f32>> = (0..heads)
            .into_par_iter()
            .map(|h| {
                let uk = &self.uk[h * nope * latent..][..nope * latent];
                let mut q_latent = vec![0f32; latent];
                for (n, &qn) in q[h * nope..][..nope].iter().enumerate() {
                    for (d, &w) in q_latent.iter_mut().zip(&uk[n * latent..][..latent]) {
                        *d += qn * w;
                    }
                }
                let q_latent = round_f16(q_latent);
                let scores: Vec<f32> = rows
                    .iter()
                    .map(|row| {
                        q_latent.iter().zip(row).map(|(a, b)| a * b).sum::<f32>()
                            * spec.softmax_scale()
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
                let norm: f32 = weights.iter().sum();
                let mut o_latent = vec![0f32; latent];
                for (row, w) in rows.iter().zip(&weights) {
                    for (d, r) in o_latent.iter_mut().zip(row) {
                        *d += w / norm * r;
                    }
                }
                let o_latent = round_f16(o_latent);
                let uv = &self.uv[h * latent * v..][..latent * v];
                let mut out = vec![0f32; v];
                for (l, &ol) in o_latent.iter().enumerate() {
                    for (d, &w) in out.iter_mut().zip(&uv[l * v..][..v]) {
                        *d += ol * w;
                    }
                }
                round_f16(out)
            })
            .collect();
        self.o_proj.apply(&heads_out.concat())
    }
}

/// Visible positions `0..=pos` in scrambled order, padded with -1 to `TOPK`.
fn topk_list(pos: usize) -> Vec<i32> {
    let mut list: Vec<i32> = (0..=pos as i32).collect();
    let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ pos as u64;
    for i in (1..list.len()).rev() {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        list.swap(i, ((state >> 33) as usize) % (i + 1));
    }
    list.resize(TOPK, -1);
    list
}

fn rel_rms(got: &[f32], want: &[f32]) -> f32 {
    let err: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let norm: f32 = want.iter().map(|b| b * b).sum();
    (err / norm).sqrt()
}

#[test]
fn mla_layer_matches_the_cpu_reference() -> Result<()> {
    let Some(checkpoint) = std::env::var_os("GLM_CHECKPOINT_DIR").map(PathBuf::from) else {
        return Ok(());
    };
    let pack_dir = PathBuf::from(
        std::env::var_os("GLM5_TEST_PACK_DIR").expect("GLM5_TEST_PACK_DIR must be set"),
    );
    ensure_pack(&checkpoint, &pack_dir, SPLIT, 1)?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5MlaSpec::from_model_config(&cfg);
    assert_eq!(
        (
            spec.hidden_size,
            spec.num_heads,
            spec.q_lora_rank,
            spec.latent,
            spec.nope,
            spec.v_head_dim
        ),
        (4096, 64, 1536, 512, 256, 256)
    );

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
    let layer = Glm5MlaLayer::resolve(&arena, &spec, LAYER)?;
    let reference = Reference::load(&gpu, &spec)?;
    let max_tokens = 23;
    let scratch = Glm5MlaScratch::new(&sess, &spec, max_tokens)?;
    let workspace = Glm5Workspace::new(&sess)?;
    let cache = Glm5MlaCache::new(&sess, &spec, BLOCK_SIZE, BLOCK_TABLE.len() as i32, stream)?;
    let hidden = spec.hidden_size as usize;
    let block_table = upload_i32(&sess, &BLOCK_TABLE)?;

    // (sequence, token counts per step); sequence B starts after A's rows.
    const STEPS: [[usize; 2]; 3] = [[20, 3], [1, 1], [3, 2]];
    let total: [usize; 2] = [0, 1].map(|s| STEPS.iter().map(|step| step[s]).sum());
    let all = activations(total[0] + total[1], hidden);
    let mut consumed = [0usize; 2];
    let mut latent_rows: [Vec<Vec<f32>>; 2] = [Vec::new(), Vec::new()];

    for (step, counts) in STEPS.iter().enumerate() {
        let (mut host_x, mut sequences, mut positions, mut topk) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (sequence, &count) in counts.iter().enumerate() {
            let base = if sequence == 0 { 0 } else { total[0] };
            for i in 0..count {
                let pos = consumed[sequence] + i;
                host_x.extend_from_slice(&all[(base + pos) * hidden..][..hidden]);
                sequences.push(sequence as i32);
                positions.push(pos as i32);
                topk.extend(topk_list(pos));
            }
        }
        let tokens = sequences.len();
        let x_buf = upload(&sess, &host_x)?;
        let batch = Glm5MlaBatch {
            block_table: DevicePtr::from_buf(&block_table),
            token_to_seq: DevicePtr::from_buf(&upload_i32(&sess, &sequences)?),
            positions: DevicePtr::from_buf(&upload_i32(&sess, &positions)?),
            topk_indices: DevicePtr::from_buf(&upload_i32(&sess, &topk)?),
            num_tokens: tokens as i32,
            max_blocks_per_seq: MAX_BLOCKS,
            topk: TOPK as i32,
        };
        let out_buf = sess.alloc_buffer(tokens * hidden * 2)?;
        let exec = Glm5Exec {
            sess: &sess,
            workspace: &workspace,
            stream,
        };
        layer.forward(
            &exec,
            &scratch,
            &cache,
            &batch,
            DevicePtr::from_buf(&x_buf),
            DeviceMutPtr::from_buf(&out_buf),
        )?;
        let got = f16s(&gpu.copy_out(DevicePtr::from_buf(&out_buf), tokens * hidden * 2)?);

        // The reference sees the rows of this step before it attends, like the device.
        let x_f32: Vec<f32> = host_x.iter().map(|&b| f16_to_f32(b)).collect();
        for (t, (&sequence, &pos)) in sequences.iter().zip(&positions).enumerate() {
            debug_assert_eq!(latent_rows[sequence as usize].len(), pos as usize);
            latent_rows[sequence as usize]
                .push(reference.latent_row(&x_f32[t * hidden..][..hidden]));
        }
        let mut worst = 0f32;
        for (t, (&sequence, &pos)) in sequences.iter().zip(&positions).enumerate() {
            let rows = &latent_rows[sequence as usize][..=pos as usize];
            let want = reference.forward(&x_f32[t * hidden..][..hidden], rows);
            worst = worst.max(rel_rms(&got[t * hidden..][..hidden], &want));
        }
        println!("MLA step {step} ({tokens} tokens): worst relative RMS error {worst:.2e}");
        assert!(worst < 3e-3, "step {step}: relative RMS error {worst}");
        for (sequence, &count) in counts.iter().enumerate() {
            consumed[sequence] += count;
        }
    }
    Ok(())
}
