// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — GPU test of the DFlash2 unary candidates over GLM-5.3's real MXFP8 LM head:
// `UnifiedLmHead::topk_rows` against a CPU reference in double precision: up to `FP8_TOPK_MAX_ROWS`
// rows the exact FP8 Top-K kernel, one row more the logits path (FP16 logits + local Top-K).
// Needs GLM_CHECKPOINT_DIR and GLM5_TEST_PACK_DIR (packs the last stage, layer 44 + head); the
// test is `#[ignore]`d for that reason.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr};
use onecat_plan::{LmHeadAccelPolicy, LmHeadTop1Policy, ModelConfig};
use rayon::prelude::*;

use super::stage_tests::load_arena;
use super::test_support::{
    Gpu, activations, checkpoint, e4m3_to_f32, e8m0_to_f32s, f16_round, f16_to_f32, f32s, session,
    upload,
};
use super::{Glm5Head, Glm5HeadCapacity, Glm5LayerSpec};
use crate::blocks::FP8_TOPK_MAX_ROWS;

/// Draft rows of one DFlash2 round (six positions) plus one more: the kernel's row tail.
const ROWS: usize = 7;
const TOP_K: usize = 16;
/// Workspace of the logits path (the FP8 GEMM), larger than the Top-K lists of any row count.
const WORKSPACE_BYTES: usize = 64 << 20;

/// Every vocabulary score of `x` in f64, best first; equal scores order by the smaller id.
fn exact_order(codes: &[u8], scales: &[f32], x: &[f64]) -> Vec<(f64, i32)> {
    let k = x.len();
    let blocks = scales.len() / (codes.len() / k);
    let block_k = k / blocks;
    let mut scored: Vec<(f64, i32)> = (0..codes.len() / k)
        .into_par_iter()
        .map(|row| {
            let code_row = &codes[row * k..][..k];
            let scale_row = &scales[row * blocks..][..blocks];
            let score = (0..blocks)
                .map(|b| {
                    let part: f64 = (b * block_k..(b + 1) * block_k)
                        .map(|c| f64::from(e4m3_to_f32(code_row[c])) * x[c])
                        .sum();
                    part * f64::from(scale_row[b])
                })
                .sum();
            (score, row as i32)
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    scored
}

/// `topk_rows` of `rows` activation rows: (scores, ids) as `[rows, TOP_K]`.
fn topk_rows(
    gpu: &Gpu,
    head: &Glm5Head,
    input: &[u16],
    rows: usize,
) -> Result<(Vec<f32>, Vec<i32>)> {
    let sess = gpu.sess;
    let stream = sess.compute_stream();
    let d_input = upload(sess, input)?;
    let d_vals = sess.alloc_buffer(rows * TOP_K * 4)?;
    let d_ids = sess.alloc_buffer(rows * TOP_K * 4)?;
    let d_ws = sess.alloc_buffer(WORKSPACE_BYTES)?;
    head.lm_head.topk_rows(
        sess,
        DevicePtr::from_buf(&d_input),
        rows,
        TOP_K as i32,
        DeviceMutPtr::from_buf(&d_vals),
        DeviceMutPtr::from_buf(&d_ids),
        DeviceMutPtr::from_buf(&d_ws),
        WORKSPACE_BYTES,
        stream,
    )?;
    ops_mem::stream_sync(stream)?;
    let vals = f32s(&gpu.copy_out(DevicePtr::from_buf(&d_vals), rows * TOP_K * 4)?);
    let ids = gpu
        .copy_out(DevicePtr::from_buf(&d_ids), rows * TOP_K * 4)?
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Ok((vals, ids))
}

fn row_as_f64(input: &[u16], hidden: usize, row: usize) -> Vec<f64> {
    input[row * hidden..][..hidden]
        .iter()
        .map(|&h| f64::from(f16_to_f32(h)))
        .collect()
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn fp8_head_topk_matches_the_exact_scores() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg);
    let hidden = spec.hc.hidden_size as usize;
    let sess = session()?;
    let stream = sess.compute_stream();
    let arena = load_arena(&sess, &checkpoint, "44,1", 1)?;
    let head = Glm5Head::new(
        &sess,
        &arena,
        &cfg,
        &spec.hc,
        &Glm5HeadCapacity {
            max_logit_rows: 1,
            lm_head_policy: LmHeadAccelPolicy::Fp8LmHead,
            top1_policy: LmHeadTop1Policy::DeviceArgmax,
        },
        stream,
    )?;
    let gpu = Gpu {
        sess: &sess,
        arena: &arena,
    };
    let codes = gpu.whole("lm_head.weight")?;
    let scales = e8m0_to_f32s(&gpu.whole("lm_head.weight_scale_inv")?);
    assert_eq!(codes.len(), cfg.vocab_size * hidden);

    // Up to FP8_TOPK_MAX_ROWS rows the exact kernel serves the call.
    let input = activations(ROWS, hidden);
    let (got_vals, got_ids) = topk_rows(&gpu, &head, &input, ROWS)?;
    for row in 0..ROWS {
        let want = exact_order(&codes, &scales, &row_as_f64(&input, hidden, row));
        let magnitude = want[0].0.abs().max(1.0);
        // The boundary of the Top-K is far wider than the FP32 summation error, so the ids must
        // match in order; values to FP32 rounding (FP16 logits would be off by ~1e-3 relative).
        assert!(
            want[TOP_K - 1].0 - want[TOP_K].0 > 1e-4 * magnitude,
            "row {row}: reference boundary too narrow for an id check"
        );
        for rank in 0..TOP_K {
            let (want_v, want_id) = want[rank];
            let got_id = got_ids[row * TOP_K + rank];
            let got_v = f64::from(got_vals[row * TOP_K + rank]);
            assert_eq!(got_id, want_id, "row {row} rank {rank}");
            assert!(
                (got_v - want_v).abs() <= 1e-5 * magnitude,
                "row {row} rank {rank}: {got_v} vs {want_v}"
            );
        }
    }
    assert!(
        got_vals.iter().any(|&v| f16_round(v) != v),
        "the kernel scores are FP32, not FP16 logits"
    );

    // One row more takes the logits path: FP16 logits through the head, then the local Top-K.
    let rows = FP8_TOPK_MAX_ROWS + 1;
    let input = activations(rows, hidden);
    let (got_vals, got_ids) = topk_rows(&gpu, &head, &input, rows)?;
    assert!(
        got_vals.iter().all(|&v| f16_round(v) == v),
        "above FP8_TOPK_MAX_ROWS the scores must be FP16 logits"
    );
    for row in 0..rows {
        let want = exact_order(&codes, &scales, &row_as_f64(&input, hidden, row));
        let magnitude = want[0].0.abs().max(1.0);
        let exact_of = |id: i32| want.iter().find(|w| w.1 == id).map(|w| w.0);
        for rank in 0..TOP_K {
            let got_v = f64::from(got_vals[row * TOP_K + rank]);
            let got_id = got_ids[row * TOP_K + rank];
            let exact = exact_of(got_id).expect("id inside the vocabulary");
            assert!(
                (got_v - exact).abs() <= 5e-3 * magnitude,
                "row {row} rank {rank}: logit {got_v} vs exact {exact}"
            );
            assert!(
                exact >= want[TOP_K - 1].0 - 1e-2 * magnitude,
                "row {row} rank {rank}: id {got_id} is not a Top-{TOP_K} candidate"
            );
            if rank > 0 {
                assert!(got_vals[row * TOP_K + rank] <= got_vals[row * TOP_K + rank - 1]);
            }
        }
    }
    Ok(())
}
