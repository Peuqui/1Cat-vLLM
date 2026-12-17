// SPDX-License-Identifier: Apache-2.0
// GPU tests of the latent MLA attention entry (`onecat_attn_mla_latent_fp16`: NoPE, K == V, no
// window, no sink) against an independent CPU reference.
//
// Runs only when `GLM5_TEST_GPU` names a device. Geometry follows GLM-5.3-Flash (latent 512,
// 64 heads); a second case with 12 heads covers a partial head group. Each case runs a decode
// step (two tokens, split-K path) and a prefill step (many tokens), with a paged latent cache over
// shuffled physical blocks and top-k lists that hold skipped entries (-1 and future positions).

use anyhow::Result;
use onecat_ops::linear::gemm_fp16_head_batched;
use onecat_ops::mem as ops_mem;
use onecat_ops::mla::attn_mla_latent_fp16;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatGemmFp16HeadBatchedDesc, OnecatMlaAttnDesc,
    Session,
};
use onecat_weights::f32_to_f16;

use super::test_support::f16_to_f32;

const LATENT: usize = 512;
const BLOCK_SIZE: usize = 16;
const MAX_BLOCKS: usize = 4;
const TOPK: usize = 24;
const SOFTMAX_SCALE: f32 = 1.0 / 16.0;
/// Sequence lengths in the cache; sequence `s` owns physical blocks `s * MAX_BLOCKS ..`, shuffled.
const SEQ_LEN: [usize; 2] = [57, 33];

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }

    /// Uniform in `[-0.5, 0.5)`.
    fn unit(&mut self) -> f32 {
        (self.next() % 1_000_000) as f32 / 1_000_000.0 - 0.5
    }
}

fn random_f16(rng: &mut Lcg, count: usize) -> Vec<u16> {
    (0..count).map(|_| f32_to_f16(rng.unit())).collect()
}

fn halves(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|&b| f16_to_f32(b)).collect()
}

fn upload<T: Copy>(sess: &Session, host: &[T]) -> Result<DeviceBuffer> {
    let buf = sess.alloc_buffer(std::mem::size_of_val(host))?;
    ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&buf), host, sess.compute_stream())?;
    Ok(buf)
}

/// One token of the batch: its sequence, its position and its top-k list.
struct Token {
    seq: usize,
    pos: usize,
    topk: Vec<i32>,
}

/// Top-k list of a token: visible positions in a scrambled order, then -1 and future positions.
fn topk_list(rng: &mut Lcg, pos: usize) -> Vec<i32> {
    let mut list: Vec<i32> = (0..=pos as i32).collect();
    for i in (1..list.len()).rev() {
        list.swap(i, (rng.next() as usize) % (i + 1));
    }
    list.truncate(TOPK - 4);
    list.extend([-1, pos as i32 + 1, pos as i32 + 5, -1]);
    list.resize(TOPK, -1);
    list
}

fn reference(q: &[f32], latent: &[Vec<f32>], tokens: &[Token], heads: usize) -> Vec<f32> {
    let mut out = vec![0f32; tokens.len() * heads * LATENT];
    for (t, token) in tokens.iter().enumerate() {
        let visible: Vec<usize> = token
            .topk
            .iter()
            .filter(|&&k| k >= 0 && (k as usize) <= token.pos)
            .map(|&k| k as usize)
            .collect();
        for h in 0..heads {
            let qh = &q[(t * heads + h) * LATENT..][..LATENT];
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
            let dst = &mut out[(t * heads + h) * LATENT..][..LATENT];
            for (&k, w) in visible.iter().zip(&weights) {
                let key = &latent[token.seq][k * LATENT..][..LATENT];
                for (d, v) in dst.iter_mut().zip(key) {
                    *d += w / norm * v;
                }
            }
        }
    }
    out
}

fn rel_rms(got: &[f32], want: &[f32]) -> f32 {
    let err: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let norm: f32 = want.iter().map(|b| b * b).sum();
    (err / norm).sqrt()
}

struct Cache {
    device: DeviceBuffer,
    block_table: DeviceBuffer,
    /// Per sequence, the latent rows as f32 (what the device holds after FP16 rounding).
    rows: Vec<Vec<f32>>,
}

fn build_cache(sess: &Session, rng: &mut Lcg) -> Result<Cache> {
    let blocks = SEQ_LEN.len() * MAX_BLOCKS;
    // Physical block of logical block `b` of sequence `s`: reversed inside the sequence's range.
    let physical = |s: usize, b: usize| (s * MAX_BLOCKS + (MAX_BLOCKS - 1 - b)) as i32;
    let table: Vec<i32> = (0..SEQ_LEN.len())
        .flat_map(|s| (0..MAX_BLOCKS).map(move |b| physical(s, b)))
        .collect();
    let mut cache = vec![0u16; blocks * BLOCK_SIZE * LATENT];
    let mut rows = Vec::new();
    for (s, &len) in SEQ_LEN.iter().enumerate() {
        let seq_rows = random_f16(rng, len * LATENT);
        for pos in 0..len {
            let slot = physical(s, pos / BLOCK_SIZE) as usize * BLOCK_SIZE + pos % BLOCK_SIZE;
            cache[slot * LATENT..][..LATENT].copy_from_slice(&seq_rows[pos * LATENT..][..LATENT]);
        }
        rows.push(halves(&seq_rows));
    }
    Ok(Cache {
        device: upload(sess, &cache)?,
        block_table: upload(sess, &table)?,
        rows,
    })
}

fn run_case(
    sess: &Session,
    heads: usize,
    tokens: &[Token],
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
        max_blocks_per_seq: MAX_BLOCKS as i32,
        block_size: BLOCK_SIZE as i32,
        ratio: 1,
        window_size: 0,
        topk: TOPK as i32,
        softmax_scale: SOFTMAX_SCALE,
        ..OnecatMlaAttnDesc::default()
    };
    attn_mla_latent_fp16(sess, &desc, sess.compute_stream())?;
    let mut got_bits = vec![0u16; out_len];
    ops_mem::memcpy_d2h_slice_async(
        &mut got_bits,
        DevicePtr::from_buf(&out),
        sess.compute_stream(),
    )?;
    ops_mem::stream_sync(sess.compute_stream())?;
    let got = halves(&got_bits);
    Ok(rel_rms(
        &got,
        &reference(&q_f32, &cache.rows, tokens, heads),
    ))
}

#[test]
fn latent_attention_matches_the_cpu_reference() -> Result<()> {
    let Some(device) = std::env::var("GLM5_TEST_GPU")
        .ok()
        .map(|v| v.parse::<i32>().expect("GLM5_TEST_GPU"))
    else {
        return Ok(());
    };
    let sess = Session::new(device)?;
    sess.bind_thread()?;
    let mut rng = Lcg(0x9e37_79b9_7f4a_7c15);
    let cache = build_cache(&sess, &mut rng)?;

    let decode: Vec<Token> = SEQ_LEN
        .iter()
        .enumerate()
        .map(|(seq, &len)| Token {
            seq,
            pos: len - 1,
            topk: topk_list(&mut rng, len - 1),
        })
        .collect();
    let mut prefill = Vec::new();
    for (seq, &len) in SEQ_LEN.iter().enumerate() {
        for pos in 0..len {
            prefill.push(Token {
                seq,
                pos,
                topk: topk_list(&mut rng, pos),
            });
        }
    }

    for heads in [64, 12] {
        for (name, tokens) in [("decode", &decode), ("prefill", &prefill)] {
            let err = run_case(&sess, heads, tokens, &cache, &mut rng)?;
            println!("latent attention {name}, {heads} heads: relative RMS error {err:.2e}");
            assert!(
                err < 2e-3,
                "{name} with {heads} heads: relative RMS error {err}"
            );
        }
    }
    Ok(())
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
    let Some(device) = std::env::var("GLM5_TEST_GPU")
        .ok()
        .map(|v| v.parse::<i32>().expect("GLM5_TEST_GPU"))
    else {
        return Ok(());
    };
    let sess = Session::new(device)?;
    sess.bind_thread()?;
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
            let mut got_bits = vec![0u16; out_len];
            ops_mem::memcpy_d2h_slice_async(
                &mut got_bits,
                DevicePtr::from_buf(&out),
                sess.compute_stream(),
            )?;
            ops_mem::stream_sync(sess.compute_stream())?;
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
