// SPDX-License-Identifier: Apache-2.0
// GPU test of the GLM-5.3-Flash KDA block against an independent CPU reference.
//
// Set `GLM_CHECKPOINT_DIR` (the HF checkpoint, for `config.json`) and `GLM5_TEST_KDA_PACK_DIR` (a
// directory that holds, or receives, the `1,1,43` stage-0 pack with KDA layer 0); `GLM5_TEST_GPU`
// picks the device (default 0). Skipped when `GLM_CHECKPOINT_DIR` is unset.
//
// Two sequences run through several steps, so the convolution history and the delta-rule state are
// carried across calls, and the slots are not the first ones. `kda_layer_matches_the_cpu_reference`
// stays below 64 tokens per sequence (the recurrent kernel); `kda_layer_chunked_prefill_matches_the_cpu_reference`
// mixes steps of both kernels, and pins which kernel each step takes.

use std::path::PathBuf;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, Session};
use onecat_plan::ModelConfig;
use onecat_weights::{LoadOptions, WeightArena};
use rayon::prelude::*;

use super::kda::KdaRecurrence;
use super::test_support::{
    Fp8Linear, Gpu, activations, ensure_pack, f16_to_f32, f16s, f32s, kda_state, silu, upload,
};
use super::{Glm5Exec, Glm5KdaBatch, Glm5KdaLayer, Glm5KdaScratch, Glm5KdaSpec, Glm5Workspace};

const LAYER: usize = 0;
const SPLIT: &str = "1,1,43";
/// Width of one low-rank gate branch.
const RANK: usize = 128;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Row-major FP16 matrix `[rows, cols]` as f32.
struct Dense {
    values: Vec<f32>,
    cols: usize,
}

impl Dense {
    fn load(gpu: &Gpu, name: &str, cols: usize) -> Result<Self> {
        Ok(Self {
            values: f16s(&gpu.whole(name)?),
            cols,
        })
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        self.values
            .par_chunks(self.cols)
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }
}

/// Weights and the running state of one sequence, all in f32.
pub(super) struct Reference {
    spec: Glm5KdaSpec,
    in_qkv: Fp8Linear,
    in_bfg: Dense,
    f_b: Dense,
    g_b: Dense,
    o_proj: Fp8Linear,
    conv_weight: Vec<f32>,
    o_norm: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
}

pub(super) struct SequenceState {
    /// The last `conv_width - 1` pre-convolution inputs, oldest first, `[3, channels]`.
    history: Vec<Vec<f32>>,
    /// `[head][V][K]`.
    delta: Vec<f32>,
}

impl SequenceState {
    pub(super) fn new(spec: &Glm5KdaSpec) -> Self {
        let channels = 3 * (spec.num_heads * spec.head_dim) as usize;
        Self {
            history: vec![vec![0.0; channels]; spec.conv_width as usize - 1],
            delta: vec![0.0; (spec.num_heads * spec.head_dim * spec.head_dim) as usize],
        }
    }
}

impl Reference {
    pub(super) fn load(gpu: &Gpu, spec: &Glm5KdaSpec, attn: &str) -> Result<Self> {
        let inner = (spec.num_heads * spec.head_dim) as usize;
        Ok(Self {
            spec: *spec,
            in_qkv: Fp8Linear::load(gpu, &format!("{attn}.in_proj_qkv"))?,
            in_bfg: Dense::load(
                gpu,
                &format!("{attn}.in_proj_bfg_a.weight"),
                spec.hidden_size as usize,
            )?,
            f_b: Dense::load(gpu, &format!("{attn}.f_b_proj.weight"), RANK)?,
            g_b: Dense::load(gpu, &format!("{attn}.g_b_proj.weight"), RANK)?,
            o_proj: Fp8Linear::load(gpu, &format!("{attn}.o_proj"))?,
            conv_weight: f16s(&gpu.whole(&format!("{attn}.qkv_conv1d.weight"))?),
            o_norm: f16s(&gpu.whole(&format!("{attn}.o_norm.weight"))?),
            a_log: f32s(&gpu.whole(&format!("{attn}.A_log"))?),
            dt_bias: {
                let bias = f32s(&gpu.whole(&format!("{attn}.dt_bias"))?);
                assert_eq!(bias.len(), inner);
                bias
            },
        })
    }

    /// One token through the whole block; advances `state`.
    pub(super) fn token(&self, x: &[f32], state: &mut SequenceState) -> Vec<f32> {
        let spec = &self.spec;
        let (heads, dim) = (spec.num_heads as usize, spec.head_dim as usize);
        let inner = heads * dim;
        let width = spec.conv_width as usize;

        let qkv = self.in_qkv.apply(x);
        let bfg = self.in_bfg.apply(x);
        let (beta_raw, f_a, g_a) = (
            &bfg[..heads],
            &bfg[heads..heads + RANK],
            &bfg[heads + RANK..],
        );
        let g_raw = self.f_b.apply(f_a);
        let gate = self.g_b.apply(g_a);

        // Causal convolution over [history..., current]: tap `j` weighs input `t - (width-1-j)`.
        let conv: Vec<f32> = (0..qkv.len())
            .map(|c| {
                let mut sum = self.conv_weight[c * width + width - 1] * qkv[c];
                for (j, past) in state.history.iter().enumerate() {
                    sum += self.conv_weight[c * width + j] * past[c];
                }
                silu(sum)
            })
            .collect();
        state.history.remove(0);
        state.history.push(qkv);

        let (q_all, rest) = conv.split_at(inner);
        let (k_all, v_all) = rest.split_at(inner);
        let mut normed = vec![0f32; inner];
        for h in 0..heads {
            let head = h * dim..(h + 1) * dim;
            let normalise = |v: &[f32], scale: f32| -> Vec<f32> {
                let norm = scale / (v.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
                v.iter().map(|x| x * norm).collect()
            };
            let q = normalise(&q_all[head.clone()], (dim as f32).powf(-0.5));
            let k = normalise(&k_all[head.clone()], 1.0);
            let v = &v_all[head.clone()];
            let beta = sigmoid(beta_raw[h]);
            let gate_scale = self.a_log[h].exp();
            let decay: Vec<f32> = (0..dim)
                .map(|d| {
                    let g = g_raw[h * dim + d] + self.dt_bias[h * dim + d];
                    (spec.gate_lower_bound * sigmoid(gate_scale * g)).exp()
                })
                .collect();
            // Delta rule on the `[V, K]` matrix of this head.
            let matrix = &mut state.delta[h * dim * dim..(h + 1) * dim * dim];
            let mut out = vec![0f32; dim];
            for (row_index, row) in matrix.chunks_mut(dim).enumerate() {
                row.iter_mut().zip(&decay).for_each(|(s, d)| *s *= d);
                let predicted: f32 = row.iter().zip(&k).map(|(s, k)| s * k).sum();
                let correction = beta * (v[row_index] - predicted);
                row.iter_mut()
                    .zip(&k)
                    .for_each(|(s, k)| *s += correction * k);
                out[row_index] = row.iter().zip(&q).map(|(s, q)| s * q).sum();
            }
            // Gated RMSNorm over the head.
            let rstd =
                1.0 / (out.iter().map(|x| x * x).sum::<f32>() / dim as f32 + spec.rms_eps).sqrt();
            for d in 0..dim {
                normed[h * dim + d] = out[d] * rstd * self.o_norm[d] * sigmoid(gate[h * dim + d]);
            }
        }
        self.o_proj.apply(&normed)
    }
}

/// One step of two sequences: tokens of each, and the kernel the step must take.
type Step = ([usize; 2], KdaRecurrence);

#[test]
fn kda_layer_matches_the_cpu_reference() -> Result<()> {
    use KdaRecurrence::Recurrent;
    check_against_reference(&[
        ([20, 3], Recurrent),
        ([1, 1], Recurrent),
        ([3, 2], Recurrent),
    ])
}

/// Prefill of 150 and 70 tokens (the chunk kernel, with a partial last chunk each), a decode token
/// each, 65 and 3 tokens (68 < 2 * 64: recurrent), then 70 and 64 tokens (the chunk kernel resumes
/// from the state the other kernel left).
#[test]
fn kda_layer_chunked_prefill_matches_the_cpu_reference() -> Result<()> {
    use KdaRecurrence::{Chunked, Recurrent};
    check_against_reference(&[
        ([150, 70], Chunked),
        ([1, 1], Recurrent),
        ([65, 3], Recurrent),
        ([70, 64], Chunked),
    ])
}

/// Which kernel a step takes: the chunk kernel from 64 tokens per sequence on, counted over the
/// whole step; decode, verify and short tails stay on the recurrent one.
#[test]
fn kda_recurrence_follows_the_tokens_per_sequence() {
    use KdaRecurrence::{Chunked, Recurrent};
    let step = |num_tokens: i32, num_seqs: i32| {
        KdaRecurrence::for_step(&Glm5KdaBatch {
            state_slots: DevicePtr::null(),
            query_start_loc: DevicePtr::null(),
            num_seqs,
            num_tokens,
        })
    };
    for (num_tokens, num_seqs, expected) in [
        (1, 1, Recurrent),
        (8, 1, Recurrent),
        (63, 1, Recurrent),
        (64, 1, Chunked),
        (4096, 1, Chunked),
        (127, 2, Recurrent),
        (128, 2, Chunked),
        (220, 2, Chunked),
        (8687, 4, Chunked),
        (255, 4, Recurrent),
        (0, 0, Recurrent),
    ] {
        assert_eq!(
            step(num_tokens, num_seqs),
            expected,
            "{num_tokens} tokens, {num_seqs} sequences"
        );
    }
}

fn check_against_reference(steps: &[Step]) -> Result<()> {
    let Some(checkpoint) = std::env::var_os("GLM_CHECKPOINT_DIR").map(PathBuf::from) else {
        return Ok(());
    };
    let pack_dir = PathBuf::from(
        std::env::var_os("GLM5_TEST_KDA_PACK_DIR").expect("GLM5_TEST_KDA_PACK_DIR must be set"),
    );
    ensure_pack(&checkpoint, &pack_dir, SPLIT, 0)?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5KdaSpec::from_model_config(&cfg);
    assert_eq!(
        (
            spec.hidden_size,
            spec.num_heads,
            spec.head_dim,
            spec.conv_width
        ),
        (4096, 64, 128, 4)
    );
    assert_eq!(spec.gate_lower_bound, -5.0);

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

    let layer = Glm5KdaLayer::resolve(&arena, &spec, LAYER)?;
    let reference = Reference::load(&gpu, &spec, &format!("layers.{LAYER}.self_attn"))?;
    let max_tokens = steps
        .iter()
        .map(|(counts, _)| counts.iter().sum::<usize>())
        .max()
        .unwrap_or(0) as i32;
    let scratch = Glm5KdaScratch::new(&sess, &spec, max_tokens)?;
    let workspace = Glm5Workspace::new(&sess)?;
    let (_pool, state) = kda_state(&sess, &spec, 3, stream)?;
    let hidden = spec.hidden_size as usize;

    // (sequence, state slot, token counts per step); sequence B starts after A's rows.
    const SLOTS: [i32; 2] = [0, 2];
    let total: [usize; 2] = [0, 1].map(|s| steps.iter().map(|(counts, _)| counts[s]).sum());
    let all = activations(total[0] + total[1], hidden);
    let rows = |sequence: usize, from: usize, count: usize| -> Vec<u16> {
        let base = if sequence == 0 { 0 } else { total[0] };
        all[(base + from) * hidden..(base + from + count) * hidden].to_vec()
    };
    let mut states = [SequenceState::new(&spec), SequenceState::new(&spec)];
    let mut consumed = [0usize; 2];
    let slots = upload(&sess, &SLOTS)?;

    // The chunk kernel's workspace starts zeroed: its first value (a gate sum, never 0) shows that
    // a step ran the chunk kernel, and a recurrent step leaves it alone.
    ops_mem::memset_async(
        DeviceMutPtr::from_buf(&scratch.chunk),
        0,
        scratch.chunk.len(),
        stream,
    )?;
    let mut chunk_ran = false;
    for (step, (counts, expected_kernel)) in steps.iter().enumerate() {
        let mut host_x = Vec::new();
        let mut offsets = vec![0i32];
        for (sequence, &count) in counts.iter().enumerate() {
            host_x.extend(rows(sequence, consumed[sequence], count));
            offsets.push(offsets[sequence] + count as i32);
        }
        let tokens = host_x.len() / hidden;
        let x_buf = upload(&sess, &host_x)?;
        let offsets_buf = upload(&sess, &offsets)?;
        let out_buf = sess.alloc_buffer(tokens * hidden * 2)?;
        let batch = Glm5KdaBatch {
            state_slots: DevicePtr::from_buf(&slots),
            query_start_loc: DevicePtr::from_buf(&offsets_buf),
            num_seqs: 2,
            num_tokens: tokens as i32,
        };
        assert_eq!(
            KdaRecurrence::for_step(&batch),
            *expected_kernel,
            "step {step}"
        );
        layer.forward(
            &Glm5Exec {
                sess: &sess,
                workspace: &workspace,
                stream,
            },
            &scratch,
            &state,
            &batch,
            DevicePtr::from_buf(&x_buf),
            DeviceMutPtr::from_buf(&out_buf),
        )?;
        ops_mem::stream_sync(stream)?;
        chunk_ran |= *expected_kernel == KdaRecurrence::Chunked;
        let first_gate_sums = gpu.copy_out(DevicePtr::from_buf(&scratch.chunk), 512)?;
        assert_eq!(
            first_gate_sums.iter().any(|&byte| byte != 0),
            chunk_ran,
            "step {step}: the chunk workspace shows the wrong kernel ran"
        );
        let gpu_out = f16s(&gpu.copy_out(DevicePtr::from_buf(&out_buf), tokens * hidden * 2)?);

        let mut expected = Vec::with_capacity(tokens * hidden);
        for (sequence, &count) in counts.iter().enumerate() {
            for row in
                host_x[offsets[sequence] as usize * hidden..][..count * hidden].chunks(hidden)
            {
                let x: Vec<f32> = row.iter().map(|&b| f16_to_f32(b)).collect();
                expected.extend(reference.token(&x, &mut states[sequence]));
            }
            consumed[sequence] += count;
        }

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
        assert!(
            err / rms < 2e-2,
            "step {step}: relative rms error {} too large",
            err / rms
        );
    }
    Ok(())
}
