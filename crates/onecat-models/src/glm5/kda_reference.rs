// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// CPU reference of the GLM-5.3-Flash KDA block, computed in f32 from the weights of the pack, for
// the tests of `kda_tests`.

use anyhow::Result;
use rayon::prelude::*;

use super::Glm5KdaSpec;
use super::test_support::{Fp8Linear, Gpu, f16s, f32s, sigmoid, silu};

/// Width of one low-rank gate branch.
const RANK: usize = 128;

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
