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
// rows across calls. The context stays below `index_topk`, so the indexer selects every visible
// position and the reference attends to the whole context.

use std::path::PathBuf;

use anyhow::Result;
use onecat_ops::{DeviceMutPtr, DevicePtr, Session};
use onecat_plan::{ModelConfig, glm_indexer_owned};
use onecat_weights::{LoadOptions, WeightArena, f32_to_f16};
use rayon::prelude::*;

use super::test_support::{
    Fp8Linear, Gpu, activations, ensure_pack, f16_to_f32, f16s, int8_group64_roundtrip, rel_rms,
    upload,
};
use super::{
    Glm5Exec, Glm5MlaBatch, Glm5MlaCache, Glm5MlaLayer, Glm5MlaScratch, Glm5MlaSpec, Glm5Workspace,
};

const LAYER: usize = 3;
const SPLIT: &str = "3,1,41";
const BLOCK_SIZE: i32 = 16;
const MAX_BLOCKS: i32 = 4;
/// Indexer ring slot of each sequence (not the sequence numbers).
const STATE_SLOTS: [i32; 2] = [1, 0];
const RING: i32 = 16;
const MAX_CONTEXT: i32 = 64;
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
pub(super) struct Reference {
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
    pub(super) fn load(gpu: &Gpu, spec: &Glm5MlaSpec) -> Result<Self> {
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
    pub(super) fn latent_row(&self, x: &[f32]) -> Vec<f32> {
        round_f16(rms_norm(
            &self.kv_a.apply(x),
            &self.kv_a_norm,
            self.spec.rms_eps,
        ))
    }

    /// The attention query of one token in latent space, `[heads, latent]`, rounded like the
    /// device's FP16 `q_latent`.
    pub(super) fn q_latent(&self, x: &[f32]) -> Vec<f32> {
        let spec = &self.spec;
        let (nope, latent) = (spec.nope as usize, spec.latent as usize);
        let q_a = round_f16(rms_norm(&self.q_a.apply(x), &self.q_a_norm, spec.rms_eps));
        let q = round_f16(self.q_b.apply(&q_a));
        (0..spec.num_heads as usize)
            .into_par_iter()
            .flat_map_iter(|h| {
                let uk = &self.uk[h * nope * latent..][..nope * latent];
                let mut q_latent = vec![0f32; latent];
                for (n, &qn) in q[h * nope..][..nope].iter().enumerate() {
                    for (d, &w) in q_latent.iter_mut().zip(&uk[n * latent..][..latent]) {
                        *d += qn * w;
                    }
                }
                round_f16(q_latent)
            })
            .collect()
    }

    /// Block output of one token over the latent rows it sees (its own included).
    pub(super) fn forward(&self, x: &[f32], rows: &[Vec<f32>]) -> Vec<f32> {
        let spec = &self.spec;
        let (heads, latent, v) = (
            spec.num_heads as usize,
            spec.latent as usize,
            spec.v_head_dim as usize,
        );
        let q_latent_all = self.q_latent(x);
        let heads_out: Vec<Vec<f32>> = (0..heads)
            .into_par_iter()
            .map(|h| {
                let q_latent = &q_latent_all[h * latent..][..latent];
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

/// The stage-1 pack with MLA layer 3, its spec, and a session on `GLM5_TEST_GPU` (default 0).
pub(super) struct LayerEnv {
    pub(super) spec: Glm5MlaSpec,
    pub(super) sess: Session,
    pub(super) arena: WeightArena,
}

impl LayerEnv {
    /// `None` when `GLM_CHECKPOINT_DIR` is unset (the test is skipped).
    pub(super) fn load() -> Result<Option<Self>> {
        let Some(checkpoint) = std::env::var_os("GLM_CHECKPOINT_DIR").map(PathBuf::from) else {
            return Ok(None);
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
        let device =
            std::env::var("GLM5_TEST_GPU").map_or(0, |v| v.parse().expect("GLM5_TEST_GPU"));
        let sess = Session::new(device)?;
        sess.bind_thread()?;
        let load = LoadOptions {
            strict_plan: false,
            ..LoadOptions::default()
        };
        let arena = WeightArena::load_rank(&sess, None, &pack_dir, 0, 1, &load)?;
        Ok(Some(Self { spec, sess, arena }))
    }

    pub(super) fn gpu(&self) -> Gpu<'_> {
        Gpu {
            sess: &self.sess,
            arena: &self.arena,
        }
    }
}

#[test]
fn mla_layer_matches_the_cpu_reference() -> Result<()> {
    let Some(env) = LayerEnv::load()? else {
        return Ok(());
    };
    let LayerEnv { spec, sess, arena } = env;
    let stream = sess.compute_stream();
    let gpu = Gpu {
        sess: &sess,
        arena: &arena,
    };
    let layer = Glm5MlaLayer::resolve(&arena, &spec, LAYER)?;
    let reference = Reference::load(&gpu, &spec)?;
    let max_tokens = 23;
    let scratch = Glm5MlaScratch::new(
        &sess,
        &spec,
        max_tokens,
        MAX_CONTEXT,
        glm_indexer_owned(STATE_SLOTS.len(), MAX_CONTEXT as usize, BLOCK_SIZE as usize),
    )?;
    let workspace = Glm5Workspace::new(&sess)?;
    let cache = Glm5MlaCache::new(
        &sess,
        &spec,
        BLOCK_SIZE,
        BLOCK_TABLE.len() as i32,
        STATE_SLOTS.len() as i32,
        RING,
        stream,
    )?;
    let hidden = spec.hidden_size as usize;
    let block_table = upload(&sess, &BLOCK_TABLE)?;
    let state_slots = upload(&sess, &STATE_SLOTS)?;

    // (sequence, token counts per step); sequence B starts after A's rows.
    const STEPS: [[usize; 2]; 3] = [[20, 3], [1, 1], [3, 2]];
    let total: [usize; 2] = [0, 1].map(|s| STEPS.iter().map(|step| step[s]).sum());
    let all = activations(total[0] + total[1], hidden);
    let mut consumed = [0usize; 2];
    let mut cached_rows: [Vec<Vec<f32>>; 2] = [Vec::new(), Vec::new()];
    let mut exact_rows: [Vec<Vec<f32>>; 2] = [Vec::new(), Vec::new()];
    let latent = spec.latent as usize;

    for (step, counts) in STEPS.iter().enumerate() {
        let (mut host_x, mut sequences, mut positions) = (Vec::new(), Vec::new(), Vec::new());
        for (sequence, &count) in counts.iter().enumerate() {
            let base = if sequence == 0 { 0 } else { total[0] };
            for i in 0..count {
                let pos = consumed[sequence] + i;
                host_x.extend_from_slice(&all[(base + pos) * hidden..][..hidden]);
                sequences.push(sequence as i32);
                positions.push(pos as i32);
            }
        }
        let tokens = sequences.len();
        let x_buf = upload(&sess, &host_x)?;
        // The uploads must outlive the asynchronous kernels (a temporary would free them under them).
        let d_token_to_seq = upload(&sess, &sequences)?;
        let d_positions = upload(&sess, &positions)?;
        let batch = Glm5MlaBatch {
            block_table: DevicePtr::from_buf(&block_table),
            state_slots: DevicePtr::from_buf(&state_slots),
            token_to_seq: DevicePtr::from_buf(&d_token_to_seq),
            positions: DevicePtr::from_buf(&d_positions),
            num_seqs: STATE_SLOTS.len() as i32,
            num_tokens: tokens as i32,
            max_blocks_per_seq: MAX_BLOCKS,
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

        // The reference sees the rows of this step before it attends, like the device. The INT8
        // cache holds the quantised rows of the device's own `kv_c`: a code flips where an FP16
        // ulp of the projection crosses a rounding boundary, so quantising the reference's
        // independently rounded rows would measure that flip noise, not the cache and the kernel.
        // The projection itself is checked against the reference row before quantisation.
        let x_f32: Vec<f32> = host_x.iter().map(|&b| f16_to_f32(b)).collect();
        let device_rows = f16s(&gpu.copy_out(scratch.kv_c.ptr(), tokens * latent * 2)?);
        let mut projection = 0f32;
        for (t, (&sequence, &pos)) in sequences.iter().zip(&positions).enumerate() {
            debug_assert_eq!(cached_rows[sequence as usize].len(), pos as usize);
            let exact = reference.latent_row(&x_f32[t * hidden..][..hidden]);
            projection = projection.max(rel_rms(&device_rows[t * latent..][..latent], &exact));
            cached_rows[sequence as usize]
                .push(int8_group64_roundtrip(&device_rows[t * latent..][..latent]));
            exact_rows[sequence as usize].push(exact);
        }
        let (mut worst, mut quantisation) = (0f32, 0f32);
        for (t, (&sequence, &pos)) in sequences.iter().zip(&positions).enumerate() {
            let x = &x_f32[t * hidden..][..hidden];
            let want = reference.forward(x, &cached_rows[sequence as usize][..=pos as usize]);
            worst = worst.max(rel_rms(&got[t * hidden..][..hidden], &want));
            let unquantised = reference.forward(x, &exact_rows[sequence as usize][..=pos as usize]);
            quantisation = quantisation.max(rel_rms(&got[t * hidden..][..hidden], &unquantised));
        }
        println!(
            "MLA step {step} ({tokens} tokens): worst relative RMS error {worst:.2e} against the \
             INT8 rows, {quantisation:.2e} against the unquantised rows, projection {projection:.2e}"
        );
        assert!(
            projection < 2e-3,
            "step {step}: latent row error {projection}"
        );
        assert!(worst < 3e-3, "step {step}: relative RMS error {worst}");
        assert!(
            quantisation < 1.5e-2,
            "step {step}: INT8 cache error {quantisation}"
        );
        for (sequence, &count) in counts.iter().enumerate() {
            consumed[sequence] += count;
        }
    }
    Ok(())
}
