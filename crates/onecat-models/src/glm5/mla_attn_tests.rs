// SPDX-License-Identifier: Apache-2.0
// Shared helpers of the latent MLA attention tests (`mla_attn_int8_tests.rs`: NoPE, K == V, no
// window, no sink): the independent CPU reference, the top-k lists and the cache geometry. Also the
// GPU tests of the head-batched GEMM.
//
// Runs on the device `GLM5_TEST_GPU` names (device 0 when unset); no external data. Geometry
// follows GLM-5.3-Flash (latent 512, 64 heads).

use anyhow::Result;
use onecat_ops::linear::{
    gemm_fp16_head_batched, gemm_fp16_head_batched_cublas, gemm_fp16_head_batched_skinny,
    gemm_fp16_head_batched_skinny_supported,
};
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatGemmFp16HeadBatchedDesc, OnecatStream, Session};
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
    for i in (1..list.len()).rev() {
        list.swap(i, (rng.next() as usize) % (i + 1));
    }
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
#[ignore = "needs a GPU: run with --ignored"]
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
#[ignore = "needs a GPU: run with --ignored"]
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
