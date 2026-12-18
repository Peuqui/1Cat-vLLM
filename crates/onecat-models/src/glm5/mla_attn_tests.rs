// SPDX-License-Identifier: Apache-2.0
// GPU tests of the latent MLA attention entry (`onecat_attn_mla_latent_fp16`: NoPE, K == V, no
// window, no sink) against an independent CPU reference.
//
// Runs on the device `GLM5_TEST_GPU` names (device 0 when unset); no external data. Geometry follows GLM-5.3-Flash (latent 512,
// 64 heads); a second case with 12 heads covers a partial head group. Each case runs a decode
// step (two tokens, split-K path) and a prefill step (many tokens), with a paged latent cache over
// shuffled physical blocks and top-k lists that hold skipped entries (-1 and future positions).

use anyhow::Result;
use onecat_ops::linear::{
    gemm_fp16_head_batched, gemm_fp16_head_batched_cublas, gemm_fp16_head_batched_skinny,
    gemm_fp16_head_batched_skinny_supported,
};
use onecat_ops::mla::attn_mla_latent_fp16;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatGemmFp16HeadBatchedDesc, OnecatMlaAttnDesc,
    OnecatStream, Session,
};
use onecat_plan::test_env;
use rayon::prelude::*;

use super::test_support::{Lcg, download, halves, random_f16, rel_rms, session, upload};

pub(super) const LATENT: usize = 512;
pub(super) const BLOCK_SIZE: usize = 16;
pub(super) const SOFTMAX_SCALE: f32 = 1.0 / 16.0;

/// Cache geometry of a case: sequence `s` holds `seq_len[s]` rows in the physical blocks
/// `s * max_blocks ..` (shuffled), and every token has a top-k list of `topk` entries.
pub(super) struct Shape {
    pub(super) seq_len: Vec<usize>,
    pub(super) max_blocks: usize,
    pub(super) topk: usize,
}

/// One token of the batch: its sequence, its position and its top-k list.
pub(super) struct Token {
    pub(super) seq: usize,
    pub(super) pos: usize,
    pub(super) topk: Vec<i32>,
}

/// Top-k list of a token: visible positions in a scrambled order, then -1 and future positions.
pub(super) fn topk_list(rng: &mut Lcg, pos: usize, topk: usize) -> Vec<i32> {
    let mut list: Vec<i32> = (0..=pos as i32).collect();
    rng.shuffle(&mut list);
    list.truncate(topk - 4);
    list.extend([-1, pos as i32 + 1, pos as i32 + 5, -1]);
    list.resize(topk, -1);
    list
}

pub(super) fn reference(
    q: &[f32],
    latent: &[Vec<f32>],
    tokens: &[Token],
    heads: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; tokens.len() * heads * LATENT];
    out.par_chunks_mut(LATENT).enumerate().for_each(|(i, dst)| {
        let token = &tokens[i / heads];
        let visible: Vec<usize> = token
            .topk
            .iter()
            .filter(|&&k| k >= 0 && (k as usize) <= token.pos)
            .map(|&k| k as usize)
            .collect();
        let qh = &q[i * LATENT..][..LATENT];
        let scores: Vec<f32> = visible
            .iter()
            .map(|&k| {
                let key = &latent[token.seq][k * LATENT..][..LATENT];
                qh.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * SOFTMAX_SCALE
            })
            .collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
        let norm: f32 = weights.iter().sum();
        for (&k, w) in visible.iter().zip(&weights) {
            let key = &latent[token.seq][k * LATENT..][..LATENT];
            for (d, v) in dst.iter_mut().zip(key) {
                *d += w / norm * v;
            }
        }
    });
    out
}

/// Physical block of logical block `b` of sequence `s`: reversed inside the sequence's range.
pub(super) fn physical_block(shape: &Shape, s: usize, b: usize) -> i32 {
    (s * shape.max_blocks + (shape.max_blocks - 1 - b)) as i32
}

/// Cache row of position `pos` of sequence `s`.
pub(super) fn cache_row(shape: &Shape, s: usize, pos: usize) -> usize {
    physical_block(shape, s, pos / BLOCK_SIZE) as usize * BLOCK_SIZE + pos % BLOCK_SIZE
}

pub(super) struct Cache {
    pub(super) device: DeviceBuffer,
    pub(super) block_table: DeviceBuffer,
    /// Per sequence, the latent rows as f32 (what the device holds after FP16 rounding).
    pub(super) rows: Vec<Vec<f32>>,
}

/// The FP16 latent cache over `source` (`shape.seq_len[s]` rows of `LATENT` values per sequence)
/// with the block table that maps it.
pub(super) fn build_paged_fp16(
    sess: &Session,
    shape: &Shape,
    source: &[Vec<u16>],
) -> Result<Cache> {
    let blocks = shape.seq_len.len() * shape.max_blocks;
    let table: Vec<i32> = (0..shape.seq_len.len())
        .flat_map(|s| (0..shape.max_blocks).map(move |b| physical_block(shape, s, b)))
        .collect();
    let mut cache = vec![0u16; blocks * BLOCK_SIZE * LATENT];
    for (s, (&len, rows)) in shape.seq_len.iter().zip(source).enumerate() {
        for pos in 0..len {
            cache[cache_row(shape, s, pos) * LATENT..][..LATENT]
                .copy_from_slice(&rows[pos * LATENT..][..LATENT]);
        }
    }
    Ok(Cache {
        device: upload(sess, &cache)?,
        block_table: upload(sess, &table)?,
        rows: source.iter().map(|rows| halves(rows)).collect(),
    })
}

fn build_cache(sess: &Session, rng: &mut Lcg, shape: &Shape) -> Result<Cache> {
    let source: Vec<Vec<u16>> = shape
        .seq_len
        .iter()
        .map(|&len| random_f16(rng, len * LATENT))
        .collect();
    build_paged_fp16(sess, shape, &source)
}

fn run_case(
    sess: &Session,
    heads: usize,
    tokens: &[Token],
    shape: &Shape,
    cache: &Cache,
    rng: &mut Lcg,
) -> Result<f32> {
    let q_host = random_f16(rng, tokens.len() * heads * LATENT);
    let q_f32 = halves(&q_host);
    let q = upload(sess, &q_host)?;
    let token_to_seq: Vec<i32> = tokens.iter().map(|t| t.seq as i32).collect();
    let positions: Vec<i32> = tokens.iter().map(|t| t.pos as i32).collect();
    let topk: Vec<i32> = tokens.iter().flat_map(|t| t.topk.iter().copied()).collect();
    let (token_to_seq, positions, topk) = (
        upload(sess, &token_to_seq)?,
        upload(sess, &positions)?,
        upload(sess, &topk)?,
    );
    let out_len = tokens.len() * heads * LATENT;
    let out = sess.alloc_buffer(out_len * 2)?;
    let workspace = sess.alloc_buffer(64 << 20)?;

    let desc = OnecatMlaAttnDesc {
        q_fp16: DevicePtr::from_buf(&q).as_ptr(),
        comp_cache_fp16: DevicePtr::from_buf(&cache.device).as_ptr(),
        block_table: DevicePtr::from_buf(&cache.block_table).as_ptr().cast(),
        token_to_seq: DevicePtr::from_buf(&token_to_seq).as_ptr().cast(),
        positions: DevicePtr::from_buf(&positions).as_ptr().cast(),
        topk_indices: DevicePtr::from_buf(&topk).as_ptr().cast(),
        out_fp16: DeviceMutPtr::from_buf(&out).as_mut_ptr(),
        workspace: DeviceMutPtr::from_buf(&workspace).as_mut_ptr(),
        workspace_bytes: workspace.len(),
        num_tokens: tokens.len() as i32,
        num_q_heads: heads as i32,
        head_dim: LATENT as i32,
        max_blocks_per_seq: shape.max_blocks as i32,
        block_size: BLOCK_SIZE as i32,
        ratio: 1,
        window_size: 0,
        topk: shape.topk as i32,
        softmax_scale: SOFTMAX_SCALE,
        ..OnecatMlaAttnDesc::default()
    };
    attn_mla_latent_fp16(sess, &desc, sess.compute_stream())?;
    let got = halves(&download::<u16>(sess, &out, out_len)?);
    Ok(rel_rms(
        &got,
        &reference(&q_f32, &cache.rows, tokens, heads),
    ))
}

/// Runs a decode step (the last token of every sequence) and a prefill step (the last
/// `prefill_tail` tokens of every sequence) for 64 and for 12 heads.
fn check_shape(sess: &Session, shape: &Shape, prefill_tail: usize, label: &str) -> Result<()> {
    let mut rng = Lcg(0x9e37_79b9_7f4a_7c15);
    let cache = build_cache(sess, &mut rng, shape)?;
    let token = |rng: &mut Lcg, seq: usize, pos: usize| Token {
        seq,
        pos,
        topk: topk_list(rng, pos, shape.topk),
    };
    let decode: Vec<Token> = shape
        .seq_len
        .iter()
        .enumerate()
        .map(|(seq, &len)| token(&mut rng, seq, len - 1))
        .collect();
    let mut prefill = Vec::new();
    for (seq, &len) in shape.seq_len.iter().enumerate() {
        for pos in len.saturating_sub(prefill_tail)..len {
            prefill.push(token(&mut rng, seq, pos));
        }
    }
    for heads in [64, 12] {
        for (name, tokens) in [("decode", &decode), ("prefill", &prefill)] {
            let err = run_case(sess, heads, tokens, shape, &cache, &mut rng)?;
            println!(
                "latent attention {label} {name}, {heads} heads: relative RMS error {err:.2e}"
            );
            assert!(
                err < 2e-3,
                "{label} {name} with {heads} heads: relative RMS error {err}"
            );
        }
    }
    Ok(())
}

#[test]
fn latent_attention_matches_the_cpu_reference() -> Result<()> {
    let sess = session()?;
    let shape = Shape {
        seq_len: vec![57, 33],
        max_blocks: 4,
        topk: 24,
    };
    check_shape(&sess, &shape, usize::MAX, "short")
}

/// The width the indexer produces (`index_topk` plus the tail of a pool) over contexts that
/// need the split-K path with many partial results.
#[test]
fn latent_attention_matches_the_cpu_reference_with_a_full_width_top_k() -> Result<()> {
    let sess = session()?;
    let shape = Shape {
        seq_len: vec![2615, 2301],
        max_blocks: 164,
        topk: 2051,
    };
    check_shape(&sess, &shape, 24, "long")
}

/// `out[t, h, :n] = x[t, h, :k] @ w[h]` in f32 on the host.
fn head_batched_reference(
    x: &[f32],
    w: &[f32],
    m: usize,
    heads: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; m * heads * n];
    for t in 0..m {
        for h in 0..heads {
            let xv = &x[(t * heads + h) * k..][..k];
            let wh = &w[h * k * n..][..k * n];
            let dst = &mut out[(t * heads + h) * n..][..n];
            for (i, &xi) in xv.iter().enumerate() {
                for (d, &wv) in dst.iter_mut().zip(&wh[i * n..][..n]) {
                    *d += xi * wv;
                }
            }
        }
    }
    out
}

#[test]
fn head_batched_gemm_matches_the_cpu_reference() -> Result<()> {
    let sess = session()?;
    let mut rng = Lcg(0x2545_f491_4f6c_dd1d);
    // The two absorbed MLA projections of GLM-5.3-Flash (64 heads), decode and prefill rows, and
    // a head count that is no power of two.
    for (heads, k, n) in [(64, 256, 512), (64, 512, 256), (12, 256, 512)] {
        for m in [1, 7, 90] {
            let x_host = random_f16(&mut rng, m * heads * k);
            let w_host = random_f16(&mut rng, heads * k * n);
            let (x, w) = (upload(&sess, &x_host)?, upload(&sess, &w_host)?);
            let out_len = m * heads * n;
            let out = sess.alloc_buffer(out_len * 2)?;
            let desc = OnecatGemmFp16HeadBatchedDesc {
                x: DevicePtr::from_buf(&x).as_ptr(),
                w: DevicePtr::from_buf(&w).as_ptr(),
                out: DeviceMutPtr::from_buf(&out).as_mut_ptr(),
                m: m as i32,
                heads: heads as i32,
                k: k as i32,
                n: n as i32,
            };
            gemm_fp16_head_batched(&sess, &desc, sess.compute_stream())?;
            let got_bits = download::<u16>(&sess, &out, out_len)?;
            let want = head_batched_reference(&halves(&x_host), &halves(&w_host), m, heads, k, n);
            let err = rel_rms(&halves(&got_bits), &want);
            println!(
                "head-batched GEMM m={m} heads={heads} k={k} n={n}: relative RMS error {err:.2e}"
            );
            assert!(
                err < 1e-3,
                "m={m} heads={heads} k={k} n={n}: relative RMS error {err}"
            );
        }
    }
    Ok(())
}

/// The rule that sends a shape to the skinny kernels, as `fp16_head_batched_skinny.h` documents it
/// (`kSkinnySm70`, `kSkinnySm75`), written down here once more so that the test does not ask the
/// code under test what the code under test decides: rows up to the rows of A of the tensor-core
/// instruction (8 on Volta, 16 on Turing), `n` and `k` multiples of what one CTA covers.
fn skinny_rule_of_the_device(sm: (i32, i32), m: usize, k: usize, n: usize) -> bool {
    let (max_rows, n_multiple, k_multiple) = if sm == (7, 5) {
        (16, 64, 128)
    } else {
        (8, 256, 32)
    };
    (1..=max_rows).contains(&m) && n.is_multiple_of(n_multiple) && k.is_multiple_of(k_multiple)
}

/// The dispatcher takes the skinny kernel exactly where the device's rule covers the shape and
/// cuBLAS elsewhere (same bytes as the explicit path), and both agree within the rounding of
/// their different summation orders, for the two absorbed projections of GLM-5.3-Flash.
#[test]
fn head_batched_dispatch_follows_the_skinny_rule() -> Result<()> {
    let sess = session()?;
    let device = onecat_ops::device_query(test_env::gpu_device()?)?;
    let sm = (device.sm_major, device.sm_minor);
    let mut rng = Lcg(0x9e37_79b9_7f4a_7c15);
    let mut skinny_rows = 0;
    for (heads, k, n) in [(64, 256, 512), (64, 512, 256)] {
        let w_host = random_f16(&mut rng, heads * k * n);
        let w = upload(&sess, &w_host)?;
        for m in [1, 2, 5, 7, 8, 9, 12, 16, 17, 40] {
            let x = upload(&sess, &random_f16(&mut rng, m * heads * k))?;
            let out_len = m * heads * n;
            let run =
                |path: fn(&Session, &OnecatGemmFp16HeadBatchedDesc, OnecatStream) -> Result<()>| {
                    let out = sess.alloc_buffer(out_len * 2)?;
                    let desc = OnecatGemmFp16HeadBatchedDesc {
                        x: DevicePtr::from_buf(&x).as_ptr(),
                        w: DevicePtr::from_buf(&w).as_ptr(),
                        out: DeviceMutPtr::from_buf(&out).as_mut_ptr(),
                        m: m as i32,
                        heads: heads as i32,
                        k: k as i32,
                        n: n as i32,
                    };
                    path(&sess, &desc, sess.compute_stream())?;
                    download::<u16>(&sess, &out, out_len)
                };
            let probe = OnecatGemmFp16HeadBatchedDesc {
                m: m as i32,
                heads: heads as i32,
                k: k as i32,
                n: n as i32,
                ..Default::default()
            };
            let skinny = gemm_fp16_head_batched_skinny_supported(&sess, &probe)?;
            assert_eq!(
                skinny,
                skinny_rule_of_the_device(sm, m, k, n),
                "m={m} k={k} n={n} on sm_{}{}: the probe disagrees with the documented rule",
                sm.0,
                sm.1
            );
            let dispatched = run(gemm_fp16_head_batched)?;
            let cublas = run(gemm_fp16_head_batched_cublas)?;
            let chosen = if skinny {
                skinny_rows += 1;
                run(gemm_fp16_head_batched_skinny)?
            } else {
                cublas.clone()
            };
            assert_eq!(
                dispatched, chosen,
                "m={m} k={k} n={n}: dispatcher took another path"
            );
            let err = rel_rms(&halves(&dispatched), &halves(&cublas));
            println!(
                "head-batched dispatch m={m} k={k} n={n} skinny={skinny}: rel RMS to cuBLAS {err:.2e}"
            );
            assert!(err < 1e-3, "m={m} k={k} n={n}: relative RMS error {err}");
        }
    }
    assert!(
        skinny_rows > 0,
        "no row count of the test lies in the skinny range"
    );
    Ok(())
}
