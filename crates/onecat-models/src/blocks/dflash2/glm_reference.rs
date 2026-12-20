// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — CPU FP32 reference of the DFlash2 drafter for the GPU engine tests.
//
// The math follows the V1 model (`qwen3_dflash2.py`): a context path (`fc` over the tapped
// target states, RMSNorm, K/V projections, per-head K norm, RoPE) and a query-block path (grouped
// two-tap convolutions around attention and MLP, Qwen3 attention with a bidirectional sliding
// window, SwiGLU, RMSNorm on an FP32 residual). `Numerics::bf16` rounds at the same places as V1's
// SM70 BF16 emulation (norm outputs, residual sums, SwiGLU stages); `Numerics::exact` rounds
// nowhere.

use anyhow::Result;
use rayon::prelude::*;

use crate::glm5::test_support::{Gpu, f16s};

/// Weight rows (`OUT_BLOCK`), activation rows (`ROW_BLOCK`) and reduction slice (`K_TILE`) kept
/// together so they stay in L1.
const OUT_BLOCK: usize = 4;
const ROW_BLOCK: usize = 8;
const K_TILE: usize = 512;

/// Where the reference rounds to BF16.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Numerics {
    Exact,
    Bf16,
}

impl Numerics {
    fn round(self, x: f32) -> f32 {
        match self {
            Numerics::Exact => x,
            Numerics::Bf16 => bf16_round(x),
        }
    }
}

/// Round to nearest even BF16, returned as f32.
pub(super) fn bf16_round(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

/// Shapes and conventions of the drafter under test.
#[derive(Clone, Copy, Debug)]
pub(super) struct Dims {
    pub hidden: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub taps: usize,
    pub group: usize,
    pub window: usize,
    pub eps: f32,
    pub theta: f64,
    /// Rows of the query block (anchor plus mask rows).
    pub k1: usize,
    /// Position of the first query row (= number of context rows).
    pub ctx_len: usize,
}

impl Dims {
    pub(super) fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    pub(super) fn q_dim(&self) -> usize {
        self.q_heads * self.head_dim
    }

    /// First context position any query row can attend to.
    pub(super) fn first_ctx_pos(&self) -> usize {
        self.ctx_len.saturating_sub(self.window - 1)
    }
}

/// Row-major `[n, k]` FP32 weight read back from the arena.
pub(super) struct Mat {
    pub n: usize,
    pub k: usize,
    w: Vec<f32>,
}

impl Mat {
    pub(super) fn load(gpu: &Gpu, name: &str) -> Result<Self> {
        let (meta, _) = gpu.arena.get(name)?;
        Ok(Self {
            n: meta.shape[0] as usize,
            k: meta.shape[1] as usize,
            w: f16s(&gpu.whole(name)?),
        })
    }

    /// `x [rows, k] -> [rows, n]` (`x @ w^T`), tiled so weights and activations are reused from L1.
    pub(super) fn apply(&self, x: &[f32], rows: usize) -> Vec<f32> {
        assert_eq!(x.len(), rows * self.k);
        assert_eq!(self.n % OUT_BLOCK, 0);
        let (n, k) = (self.n, self.k);
        let blocks: Vec<Vec<f32>> = (0..n / OUT_BLOCK)
            .into_par_iter()
            .map(|jb| {
                let mut part = vec![0f32; rows * OUT_BLOCK];
                for rb in (0..rows).step_by(ROW_BLOCK) {
                    let r_count = ROW_BLOCK.min(rows - rb);
                    let mut acc = [[0f32; ROW_BLOCK]; OUT_BLOCK];
                    for kt in (0..k).step_by(K_TILE) {
                        let len = K_TILE.min(k - kt);
                        for (ji, acc_row) in acc.iter_mut().enumerate() {
                            let wrow = &self.w[(jb * OUT_BLOCK + ji) * k + kt..][..len];
                            for (ri, a) in acc_row.iter_mut().enumerate().take(r_count) {
                                *a += dot(wrow, &x[(rb + ri) * k + kt..][..len]);
                            }
                        }
                    }
                    for (ji, acc_row) in acc.iter().enumerate() {
                        for (ri, &a) in acc_row.iter().enumerate().take(r_count) {
                            part[(rb + ri) * OUT_BLOCK + ji] = a;
                        }
                    }
                }
                part
            })
            .collect();
        let mut out = vec![0f32; rows * n];
        for (jb, part) in blocks.iter().enumerate() {
            for r in 0..rows {
                out[r * n + jb * OUT_BLOCK..][..OUT_BLOCK]
                    .copy_from_slice(&part[r * OUT_BLOCK..][..OUT_BLOCK]);
            }
        }
        out
    }
}

/// Eight partial sums, so the FP32 accumulation of a long row does not drift like one running sum;
/// the elements past the last full chunk go into the first partial sums.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot of rows of different length");
    let mut acc = [0f32; 8];
    let (chunks_a, tail_a) = a.as_chunks::<8>();
    let (chunks_b, tail_b) = b.as_chunks::<8>();
    for (ca, cb) in chunks_a.iter().zip(chunks_b) {
        for i in 0..8 {
            acc[i] += ca[i] * cb[i];
        }
    }
    for (i, (x, y)) in tail_a.iter().zip(tail_b).enumerate() {
        acc[i] += x * y;
    }
    acc.iter().sum()
}

#[cfg(test)]
mod dot_tests {
    use super::dot;

    /// A row whose length is no multiple of eight loses nothing: 11 ones times 3 is 33, not the 24
    /// of its first chunk.
    #[test]
    fn dot_keeps_the_remainder_of_a_row() {
        assert_eq!(dot(&[1.0; 11], &[3.0; 11]), 33.0);
        assert_eq!(dot(&[1.0; 3], &[2.0; 3]), 6.0);
        assert_eq!(dot(&[1.0; 16], &[1.0; 16]), 16.0);
    }
}

/// Rows of `x` normalised and scaled by `weight`; with BF16 numerics the result is rounded.
pub(super) fn rms_norm(x: &[f32], weight: &[f32], eps: f32, num: Numerics) -> Vec<f32> {
    let h = weight.len();
    x.chunks_exact(h)
        .flat_map(|row| {
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / h as f32 + eps).sqrt();
            row.iter()
                .zip(weight)
                .map(|(v, w)| num.round(v * inv * num.round(*w)))
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Per-head RMSNorm (weight `[head_dim]`) over `x [rows, heads_per_row * head_dim]`, then neox
/// RoPE with row `r` at position `first_pos + r`.
fn norm_rope(
    x: &[f32],
    norm: &[f32],
    first_pos: usize,
    heads_per_row: usize,
    d: &Dims,
) -> Vec<f32> {
    let hd = d.head_dim;
    let half = hd / 2;
    let mut out = rms_norm(x, norm, d.eps, Numerics::Exact);
    for (idx, head) in out.chunks_exact_mut(hd).enumerate() {
        let pos = first_pos + idx / heads_per_row;
        for i in 0..half {
            let angle = pos as f64 * d.theta.powf(-(i as f64) / half as f64);
            let (sin, cos) = (angle.sin() as f32, angle.cos() as f32);
            let (a, b) = (head[i], head[i + half]);
            head[i] = a * cos - b * sin;
            head[i + half] = b * cos + a * sin;
        }
    }
    out
}

/// Two-tap (or `taps`-tap) grouped convolution of `x [rows, hidden]` with side `side` of `base`
/// plus the per-row coefficients `coeff [rows, 2 * taps * groups]`; taps never reach across the
/// query block.
fn grouped_conv(x: &[f32], coeff: &[f32], base: &[f32], side: usize, d: &Dims) -> Vec<f32> {
    let h = d.hidden;
    let groups = h / d.group;
    let stride = 2 * d.taps * groups;
    let rows = x.len() / h;
    let mut out = vec![0f32; rows * h];
    for t in 0..rows {
        let pos = t % d.k1;
        for c in 0..h {
            let group = c / d.group;
            let mut acc = 0f32;
            for tap in 0..d.taps.min(pos + 1) {
                let cf = base[(side * d.taps + tap) * h + c]
                    + coeff[t * stride + (side * d.taps + tap) * groups + group];
                acc += cf * x[(t - tap) * h + c];
            }
            out[t * h + c] = acc;
        }
    }
    out
}

/// Context K and V of one layer for the positions `first_ctx_pos..ctx_len`.
pub(super) struct CtxKv {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

/// Context hidden `RMSNorm(fc_out) * hidden_norm` of the rows.
pub(super) fn ctx_hidden(fc_out: &[f32], hidden_norm: &[f32], d: &Dims, num: Numerics) -> Vec<f32> {
    rms_norm(fc_out, hidden_norm, d.eps, num)
}

/// Weights of one drafter layer, loaded from the arena.
pub(super) struct LayerRef {
    input_ln: Vec<f32>,
    post_ln: Vec<f32>,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    attn_conv_base: Vec<f32>,
    attn_conv_proj: Mat,
    mlp_conv_base: Vec<f32>,
    mlp_conv_proj: Mat,
    gate_up: Mat,
    down: Mat,
}

pub(super) fn vector(gpu: &Gpu, name: &str) -> Result<Vec<f32>> {
    Ok(f16s(&gpu.whole(name)?))
}

impl LayerRef {
    pub(super) fn load(gpu: &Gpu, layer: usize) -> Result<Self> {
        let p = format!("dflash2.layers.{layer}");
        Ok(Self {
            input_ln: vector(gpu, &format!("{p}.input_layernorm.weight"))?,
            post_ln: vector(gpu, &format!("{p}.post_attention_layernorm.weight"))?,
            q: Mat::load(gpu, &format!("{p}.self_attn.q_proj.weight"))?,
            k: Mat::load(gpu, &format!("{p}.self_attn.k_proj.weight"))?,
            v: Mat::load(gpu, &format!("{p}.self_attn.v_proj.weight"))?,
            o: Mat::load(gpu, &format!("{p}.self_attn.o_proj.weight"))?,
            q_norm: vector(gpu, &format!("{p}.self_attn.q_norm.weight"))?,
            k_norm: vector(gpu, &format!("{p}.self_attn.k_norm.weight"))?,
            attn_conv_base: vector(gpu, &format!("{p}.attention_conv.base_kernel"))?,
            attn_conv_proj: Mat::load(
                gpu,
                &format!("{p}.attention_conv.kernel_projection.weight"),
            )?,
            mlp_conv_base: vector(gpu, &format!("{p}.mlp_conv.base_kernel"))?,
            mlp_conv_proj: Mat::load(gpu, &format!("{p}.mlp_conv.kernel_projection.weight"))?,
            gate_up: Mat::load(gpu, &format!("{p}.mlp.gate_up_proj.weight"))?,
            down: Mat::load(gpu, &format!("{p}.mlp.down_proj.weight"))?,
        })
    }

    pub(super) fn input_ln(&self) -> &[f32] {
        &self.input_ln
    }

    /// K and V of the context rows (`ctx_hidden` rows start at `first_ctx_pos`).
    pub(super) fn ctx_kv(&self, ctx_hidden: &[f32], d: &Dims) -> CtxKv {
        let rows = ctx_hidden.len() / d.hidden;
        CtxKv {
            k: norm_rope(
                &self.k.apply(ctx_hidden, rows),
                &self.k_norm,
                d.first_ctx_pos(),
                d.kv_heads,
                d,
            ),
            v: self.v.apply(ctx_hidden, rows),
        }
    }

    /// One layer of the query block: `(residual, hidden)` in -> `(residual, hidden)` out, where the
    /// output `hidden` is already normed with `next_norm` (next layer's input norm or the final norm).
    pub(super) fn forward(
        &self,
        residual: &[f32],
        hidden: &[f32],
        next_norm: &[f32],
        ctx: &CtxKv,
        d: &Dims,
        num: Numerics,
    ) -> (Vec<f32>, Vec<f32>) {
        let rows = d.k1;
        let attn_coeff = self.attn_conv_proj.apply(hidden, rows);
        let conv_in = grouped_conv(hidden, &attn_coeff, &self.attn_conv_base, 0, d);
        let q = norm_rope(
            &self.q.apply(&conv_in, rows),
            &self.q_norm,
            d.ctx_len,
            d.q_heads,
            d,
        );
        let k = norm_rope(
            &self.k.apply(&conv_in, rows),
            &self.k_norm,
            d.ctx_len,
            d.kv_heads,
            d,
        );
        let v = self.v.apply(&conv_in, rows);
        let attn = attention(&q, &k, &v, ctx, d);
        let o = self.o.apply(&attn, rows);
        let o = grouped_conv(&o, &attn_coeff, &self.attn_conv_base, 1, d);
        let residual: Vec<f32> = o
            .iter()
            .zip(residual)
            .map(|(a, b)| num.round(a + b))
            .collect();
        let hidden = rms_norm(&residual, &self.post_ln, d.eps, num);

        let mlp_coeff = self.mlp_conv_proj.apply(&hidden, rows);
        let conv_in = grouped_conv(&hidden, &mlp_coeff, &self.mlp_conv_base, 0, d);
        let gate_up = self.gate_up.apply(&conv_in, rows);
        let inter = self.down.k;
        let mid: Vec<f32> = gate_up
            .chunks_exact(2 * inter)
            .flat_map(|row| {
                (0..inter)
                    .map(|i| {
                        let g = num.round(row[i]);
                        let u = num.round(row[inter + i]);
                        num.round(num.round(g / (1.0 + (-g).exp())) * u)
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let down = self.down.apply(&mid, rows);
        let down = grouped_conv(&down, &mlp_coeff, &self.mlp_conv_base, 1, d);
        let residual: Vec<f32> = down
            .iter()
            .zip(&residual)
            .map(|(a, b)| num.round(a + b))
            .collect();
        let hidden = rms_norm(&residual, next_norm, d.eps, num);
        (residual, hidden)
    }
}

/// Bidirectional sliding-window GQA of the query block over `[context | block]` keys.
fn attention(q: &[f32], k: &[f32], v: &[f32], ctx: &CtxKv, d: &Dims) -> Vec<f32> {
    let (hd, kv_dim) = (d.head_dim, d.kv_dim());
    let group = d.q_heads / d.kv_heads;
    let ctx_rows = ctx.k.len() / kv_dim;
    let first = d.first_ctx_pos();
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0f32; d.k1 * d.q_dim()];
    for t in 0..d.k1 {
        let q_pos = d.ctx_len + t;
        // A key at `pos` is visible when `|q_pos - pos| < window`; keys of the block never lie
        // further right than the window allows.
        let visible = |pos: usize| pos + d.window > q_pos && pos < q_pos + d.window;
        for head in 0..d.q_heads {
            let kvh = head / group;
            let qv = &q[t * d.q_dim() + head * hd..][..hd];
            let mut keys: Vec<(&[f32], &[f32])> = Vec::new();
            for j in 0..ctx_rows {
                if visible(first + j) {
                    keys.push((
                        &ctx.k[j * kv_dim + kvh * hd..][..hd],
                        &ctx.v[j * kv_dim + kvh * hd..][..hd],
                    ));
                }
            }
            for i in 0..d.k1 {
                if visible(d.ctx_len + i) {
                    keys.push((
                        &k[i * kv_dim + kvh * hd..][..hd],
                        &v[i * kv_dim + kvh * hd..][..hd],
                    ));
                }
            }
            let scores: Vec<f32> = keys.iter().map(|(kk, _)| dot_any(qv, kk) * scale).collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = weights.iter().sum();
            let o = &mut out[t * d.q_dim() + head * hd..][..hd];
            for ((_, vv), w) in keys.iter().zip(&weights) {
                for (oc, vc) in o.iter_mut().zip(*vv) {
                    *oc += w / sum * vc;
                }
            }
        }
    }
    out
}

fn dot_any(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_round_ties_to_even() {
        // 1 + 2^-8 is exactly between two BF16 values (1.0 and 1 + 2^-7): ties go to the even one.
        assert_eq!(bf16_round(1.0 + 2f32.powi(-8)), 1.0);
        assert_eq!(bf16_round(1.0 + 3.0 * 2f32.powi(-8)), 1.0 + 2f32.powi(-6));
        assert_eq!(bf16_round(-0.3), -0.30078125);
    }

    #[test]
    fn conv_taps_stop_at_the_query_block_start() {
        let d = Dims {
            hidden: 4,
            q_heads: 1,
            kv_heads: 1,
            head_dim: 4,
            taps: 2,
            group: 2,
            window: 8,
            eps: 1e-5,
            theta: 1e4,
            k1: 3,
            ctx_len: 0,
        };
        // Four rows over a block of three: row 3 starts the next block and must not see row 2.
        let x: Vec<f32> = (1..=16).map(|v| v as f32).collect();
        let coeff = vec![0f32; 4 * 2 * 2 * 2];
        let base: Vec<f32> = (0..16).map(|i| if i < 8 { 1.0 } else { 2.0 }).collect();
        let y = grouped_conv(&x, &coeff, &base, 0, &d);
        // Side 0 base is 1 for tap 0 and 1 for tap 1 (first eight values): y = x[t] + x[t-1].
        assert_eq!(&y[0..4], &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(&y[4..8], &[6.0, 8.0, 10.0, 12.0]);
        assert_eq!(&y[8..12], &[14.0, 16.0, 18.0, 20.0]);
        assert_eq!(&y[12..16], &[13.0, 14.0, 15.0, 16.0]);
    }

    #[test]
    fn matmul_tiles_match_a_naive_product() {
        let (n, k, rows) = (8, 1024, 11);
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i * 31 % 17) as f32 - 8.0) / 16.0)
            .collect();
        let x: Vec<f32> = (0..rows * k)
            .map(|i| ((i * 13 % 23) as f32 - 11.0) / 8.0)
            .collect();
        let mat = Mat { n, k, w: w.clone() };
        let got = mat.apply(&x, rows);
        for r in 0..rows {
            for j in 0..n {
                let want: f32 = (0..k).map(|c| w[j * k + c] * x[r * k + c]).sum();
                assert!((got[r * n + j] - want).abs() < 1e-2, "row {r} col {j}");
            }
        }
    }
}
