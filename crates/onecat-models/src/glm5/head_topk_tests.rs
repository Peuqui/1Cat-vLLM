// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of the FP8 Top-K over GLM-5.3's real MXFP8 LM head (`UnifiedLmHead::fp8_topk_head`),
// the route of the DFlash2 unary candidates: the kernel against a CPU reference in double
// precision and against the logits route the selector takes without it, and the candidate
// selector on that route (`SpecCandidateSelector::select_greedy`).
// Need GLM_CHECKPOINT_DIR and GLM5_TEST_PACK_DIR (packs the last stage, layer 44 + head), the
// selector test also GLM_DFLASH2_PACK_DIR (the packed drafter with its candidate selector);
// `GLM5_TEST_GPU` picks the device (default 0).

use std::ptr;

use anyhow::{Context, Result};
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatLocalTopkDesc, OnecatStream, Session};
use onecat_plan::{
    DRAFT_WORKSPACE_BYTES, LmHeadAccelPolicy, LmHeadTop1Policy, ModelConfig, test_env,
};
use onecat_weights::{LoadOptions, WeightArena};
use rayon::prelude::*;

use super::stage_tests::{load_arena, token_ids, whole_stage};
use super::test_support::{
    Gpu, activations, checkpoint, download, e4m3_to_f32, e8m0_to_f32s, f16_round, f16_to_f32,
    session, upload,
};
use super::{Glm5Head, Glm5HeadCapacity, Glm5LayerSpec};
use crate::blocks::{DEFAULT_SELECTOR_TOP_K, SpecCandidateSelector};

/// Draft rows of one DFlash2 round (six positions) plus three: a second kernel row group of one row.
const ROWS: usize = 9;
/// Mask rows of one DFlash2 round of one sequence.
const DRAFT_STEPS: usize = 6;
const TOP_K: usize = DEFAULT_SELECTOR_TOP_K;
/// K per E8M0 scale byte of an MXFP8 weight.
const SCALE_BLOCK: usize = 32;

/// Distance between neighbouring FP16 values at the magnitude of `v` (a normal number).
fn f16_step(v: f64) -> f64 {
    2f64.powi(v.abs().log2().floor() as i32 - 10)
}

/// Every vocabulary score of `x` in f64, best first; equal scores order by the smaller id.
fn exact_order(codes: &[u8], scales: &[f32], x: &[f64]) -> Vec<(f64, i32)> {
    let k = x.len();
    let blocks = k / SCALE_BLOCK;
    let mut scored: Vec<(f64, i32)> = codes
        .par_chunks(k)
        .zip(scales.par_chunks(blocks))
        .enumerate()
        .map(|(row, (code_row, scale_row))| {
            let score = (0..blocks)
                .map(|b| {
                    let part: f64 = (b * SCALE_BLOCK..(b + 1) * SCALE_BLOCK)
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

/// The head of the last stage's `arena` with a logit buffer of one row, so its logits route reads
/// the head once per row.
fn one_row_head(
    sess: &Session,
    arena: &WeightArena,
    cfg: &ModelConfig,
    spec: &Glm5LayerSpec,
    stream: OnecatStream,
) -> Result<Glm5Head> {
    Glm5Head::new(
        sess,
        arena,
        cfg,
        &spec.hc,
        &Glm5HeadCapacity {
            max_logit_rows: 1,
            lm_head_policy: LmHeadAccelPolicy::Fp8LmHead,
            top1_policy: LmHeadTop1Policy::DeviceArgmax,
        },
        &whole_stage(cfg),
        0,
        stream,
    )
}

/// The head's E4M3 codes and its scales as FP32, read back from the card.
fn head_weight(gpu: &Gpu, vocab: usize, hidden: usize) -> Result<(Vec<u8>, Vec<f32>)> {
    let codes = gpu.whole("lm_head.weight")?;
    let scales = e8m0_to_f32s(&gpu.whole("lm_head.weight_scale_inv")?);
    assert_eq!(codes.len(), vocab * hidden);
    assert_eq!(scales.len(), vocab * hidden / SCALE_BLOCK);
    Ok((codes, scales))
}

/// The FP16 row `row` of `input` in f64.
fn row_f64(input: &[u16], row: usize, hidden: usize) -> Vec<f64> {
    input[row * hidden..][..hidden]
        .iter()
        .map(|&h| f64::from(f16_to_f32(h)))
        .collect()
}

/// The exact score of vocabulary row `id` in the reference order `want`.
fn exact_score(want: &[(f64, i32)], id: i32) -> Option<f64> {
    want.iter().find(|w| w.1 == id).map(|w| w.0)
}

/// Checks the kernel's Top-K of input row `row` (`ids`, `vals`, best first) against the reference
/// order `want`: every entry is a Top-K row with its exact score, and the order is the reference's
/// wherever that separates neighbours by more than the FP32 summation error (closer neighbours
/// may swap).
fn assert_exact_topk(row: usize, want: &[(f64, i32)], ids: &[i32], vals: &[f32]) -> Result<()> {
    let tolerance = 1e-5 * want[0].0.abs().max(1.0);
    for rank in 0..TOP_K {
        let (want_v, want_id) = want[rank];
        let separated = (rank == 0 || want[rank - 1].0 - want_v > 2.0 * tolerance)
            && want_v - want[rank + 1].0 > 2.0 * tolerance;
        if separated {
            assert_eq!(ids[rank], want_id, "row {row} rank {rank}");
        }
        let got_id = ids[rank];
        let got_v = f64::from(vals[rank]);
        let exact = exact_score(want, got_id)
            .with_context(|| format!("row {row} rank {rank}: id {got_id} outside the head"))?;
        assert!(
            (got_v - exact).abs() <= tolerance,
            "row {row} rank {rank}: {got_v} vs {exact}"
        );
        assert!(
            exact >= want[TOP_K - 1].0 - 2.0 * tolerance,
            "row {row} rank {rank}: id {got_id} is not a Top-{TOP_K} row"
        );
    }
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn fp8_head_topk_matches_the_exact_scores() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &whole_stage(&cfg));
    let hidden = spec.hc.hidden_size as usize;
    let sess = session()?;
    let stream = sess.compute_stream();
    let arena = load_arena(&sess, &checkpoint, "44,1", 1)?;
    let head = one_row_head(&sess, &arena, &cfg, &spec, stream)?;
    let gpu = Gpu {
        sess: &sess,
        arena: &arena,
    };
    let (codes, scales) = head_weight(&gpu, cfg.vocab_size, hidden)?;

    // The limits of the route. This head's logit buffer holds one row, so its logits route reads
    // the head once per row and the kernel is the faster route from two rows up to its own limit
    // of 64, at every candidate count the kernel takes. One row, more rows or more candidates
    // than the kernel takes are left to the logits route.
    let top_k = TOP_K as i32;
    assert_eq!(head.lm_head.max_logit_rows_cap(), 1);
    for rows in [2, 64] {
        assert!(head.lm_head.fp8_topk_head(rows, top_k)?.is_some(), "{rows}");
    }
    for rows in [1, 65] {
        assert!(head.lm_head.fp8_topk_head(rows, top_k)?.is_none(), "{rows}");
    }
    for (candidates, served) in [(1, true), (8, true), (32, true), (33, false)] {
        assert_eq!(
            head.lm_head.fp8_topk_head(ROWS, candidates)?.is_some(),
            served,
            "top_k {candidates}"
        );
    }
    let fp8_head = head
        .lm_head
        .fp8_topk_head(ROWS, top_k)?
        .context("GLM-5.3's MXFP8 head is not served by the FP8 Top-K")?;

    let input = activations(ROWS, hidden);
    let d_input = upload(&sess, &input)?;
    let d_vals = sess.alloc_buffer(ROWS * TOP_K * 4)?;
    let d_ids = sess.alloc_buffer(ROWS * TOP_K * 4)?;
    let ws_bytes = onecat_ops::lm_head::lm_head_fp8_topk_workspace_bytes(ROWS as i32, top_k);
    let d_ws = sess.alloc_buffer(ws_bytes)?;
    fp8_head.topk_rows(
        DevicePtr::from_buf(&d_input),
        ROWS,
        top_k,
        DeviceMutPtr::from_buf(&d_vals),
        DeviceMutPtr::from_buf(&d_ids),
        DeviceMutPtr::from_buf(&d_ws),
        ws_bytes,
        stream,
    )?;
    ops_mem::stream_sync(stream)?;
    let got_vals: Vec<f32> = download(&sess, DevicePtr::from_buf(&d_vals), ROWS * TOP_K)?;
    let got_ids: Vec<i32> = download(&sess, DevicePtr::from_buf(&d_ids), ROWS * TOP_K)?;

    // The same rows on the logits route, as the selector runs it for a row count the kernel does
    // not serve: FP16 logits, one row per head read (this head's logit buffer holds one row), and
    // the local Top-K.
    let d_logit_vals = sess.alloc_buffer(ROWS * TOP_K * 4)?;
    let d_logit_ids = sess.alloc_buffer(ROWS * TOP_K * 4)?;
    for row in 0..ROWS {
        head.lm_head.project_logits_only(
            &sess,
            DevicePtr::from_buf_offset(&d_input, row * hidden * 2),
            1,
            DeviceMutPtr::from_buf(&d_ws),
            ws_bytes,
            8,
            0,
            stream,
        )?;
        head.lm_head.mask_padded_tail_fp16(1, stream)?;
        ops_spec::local_topk_fp16(
            &OnecatLocalTopkDesc {
                logits: head.lm_head.logits_ptr(),
                temperatures: ptr::null(),
                probe_token_ids: ptr::null(),
                out_topk_vals: DeviceMutPtr::from_buf_offset(&d_logit_vals, row * TOP_K * 4)
                    .as_typed_mut_ptr::<f32>(),
                out_topk_ids: DeviceMutPtr::from_buf_offset(&d_logit_ids, row * TOP_K * 4)
                    .as_typed_mut_ptr::<i32>(),
                out_local_lse: ptr::null_mut(),
                out_probe_vals: ptr::null_mut(),
                out_packed: ptr::null_mut(),
                num_rows: 1,
                local_vocab_size: head.lm_head.vocab_size,
                vocab_offset: 0,
                k: top_k,
                rows_per_seq: 1,
                logits_fp32: false,
            },
            stream,
        )?;
    }
    ops_mem::stream_sync(stream)?;
    let logit_vals: Vec<f32> = download(&sess, DevicePtr::from_buf(&d_logit_vals), ROWS * TOP_K)?;
    let logit_ids: Vec<i32> = download(&sess, DevicePtr::from_buf(&d_logit_ids), ROWS * TOP_K)?;
    let mut same_ranks = 0;
    let mut same_lists = 0;
    let mut max_logit_error_steps = 0.0f64;
    let mut max_kernel_error_steps = 0.0f64;
    let mut kernel_reference_ranks = 0;
    let mut logit_reference_ranks = 0;

    for row in 0..ROWS {
        let want = exact_order(&codes, &scales, &row_f64(&input, row, hidden));
        let row_ids = &got_ids[row * TOP_K..][..TOP_K];
        let row_vals = &got_vals[row * TOP_K..][..TOP_K];
        assert_exact_topk(row, &want, row_ids, row_vals)?;
        for rank in 0..TOP_K {
            let (want_v, want_id) = want[rank];
            let got_id = row_ids[rank];
            let got_v = f64::from(row_vals[rank]);
            let exact = exact_score(&want, got_id).context("checked above")?;

            // The logits route returns the same score rounded to FP16, so the two routes name the
            // same row wherever the reference separates neighbours by more than FP16 resolves;
            // closer neighbours may swap between the routes.
            let logit_id = logit_ids[row * TOP_K + rank];
            let logit_exact = exact_score(&want, logit_id)
                .with_context(|| format!("row {row} rank {rank}: logits id {logit_id}"))?;
            let step = f16_step(want_v);
            let logit_error = (f64::from(logit_vals[row * TOP_K + rank]) - logit_exact).abs();
            max_logit_error_steps = max_logit_error_steps.max(logit_error / step);
            max_kernel_error_steps = max_kernel_error_steps.max((got_v - exact).abs() / step);
            kernel_reference_ranks += usize::from(got_id == want_id);
            logit_reference_ranks += usize::from(logit_id == want_id);
            assert!(
                logit_error <= step,
                "row {row} rank {rank}: logit off by {logit_error}, one FP16 step is {step}"
            );
            let fp16_separated = (rank == 0 || want[rank - 1].0 - want_v > 2.0 * step)
                && want_v - want[rank + 1].0 > 2.0 * step;
            if fp16_separated {
                assert_eq!(logit_id, got_id, "row {row} rank {rank}: the routes differ");
            }
            same_ranks += usize::from(logit_id == got_id);
        }
        same_lists +=
            usize::from(logit_ids[row * TOP_K..][..TOP_K] == got_ids[row * TOP_K..][..TOP_K]);
    }
    let ranks = ROWS * TOP_K;
    println!(
        "FP8 Top-K against the logits route: {same_ranks} of {ranks} ranks name the same row, \
         {same_lists} of {ROWS} rows the same ordered list; a logit is at most \
         {max_logit_error_steps:.3} FP16 steps from the exact score"
    );
    println!(
        "Against the reference order: the FP8 Top-K names the reference's row at \
         {kernel_reference_ranks} of {ranks} ranks and is at most {max_kernel_error_steps:.5} FP16 \
         steps from the exact score, the logits route at {logit_reference_ranks} of {ranks} ranks"
    );
    assert!(
        got_vals.iter().any(|&v| f16_round(v) != v),
        "the scores are FP32, not FP16 logits"
    );
    Ok(())
}

/// The largest call of the kernel fits the draft workspace of the plan, which the draft pass hands
/// to the selector: the route takes no memory of its own.
#[test]
fn the_draft_workspace_holds_the_largest_fp8_topk_call() -> Result<()> {
    let need = crate::blocks::fp8_topk_max_workspace_bytes()?;
    assert!(need <= DRAFT_WORKSPACE_BYTES, "{need}");
    Ok(())
}

/// One round of the candidate selector over the real head: `select_greedy` takes the unary
/// candidates of all mask rows from the FP8 Top-K in the head workspace of the plan and walks them.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR, GLM_DFLASH2_PACK_DIR: the GLM-5.3-Flash checkpoint, a folder next to which the stage packs are made and the packed drafter with its candidate selector"]
fn the_selector_takes_its_candidates_from_the_fp8_head() -> Result<()> {
    let checkpoint = checkpoint()?;
    let drafter_dir = test_env::require_path("GLM_DFLASH2_PACK_DIR")?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &whole_stage(&cfg));
    let hidden = spec.hc.hidden_size as usize;
    let sess = session()?;
    let stream = sess.compute_stream();
    let arena = load_arena(&sess, &checkpoint, "44,1", 1)?;
    let head = one_row_head(&sess, &arena, &cfg, &spec, stream)?;
    let gpu = Gpu {
        sess: &sess,
        arena: &arena,
    };
    let (codes, scales) = head_weight(&gpu, cfg.vocab_size, hidden)?;
    let drafter = WeightArena::load_rank(
        &sess,
        None,
        &drafter_dir,
        0,
        1,
        &LoadOptions {
            strict_plan: false,
            ..LoadOptions::default()
        },
    )?;
    let selector = SpecCandidateSelector::try_load(
        &sess,
        &drafter,
        0,
        1,
        cfg.vocab_size as i32,
        hidden as i32,
        1,
        DRAFT_STEPS,
        TOP_K,
        stream,
    )?
    .context("the drafter pack holds no candidate selector")?;
    // The route `select_greedy` takes for the rows of this round.
    assert!(
        head.lm_head
            .fp8_topk_head(DRAFT_STEPS, selector.top_k)?
            .is_some()
    );

    let input = activations(DRAFT_STEPS, hidden);
    let d_input = upload(&sess, &input)?;
    // The verified tokens of the sequence; the first is the anchor of the walk.
    let d_anchors = upload(&sess, &token_ids(DRAFT_STEPS + 1, cfg.vocab_size))?;
    let d_drafts = sess.alloc_buffer(DRAFT_STEPS * 4)?;
    let d_ws = sess.alloc_buffer(DRAFT_WORKSPACE_BYTES)?;
    let select = |ws_bytes: usize| {
        selector.select_greedy(
            &sess,
            None,
            &head.lm_head,
            DevicePtr::from_buf(&d_input),
            DevicePtr::from_buf(&d_anchors),
            (DRAFT_STEPS + 1) as i32,
            1,
            DRAFT_STEPS,
            DeviceMutPtr::from_buf(&d_drafts),
            DeviceMutPtr::from_buf(&d_ws),
            ws_bytes,
            stream,
        )
    };
    select(DRAFT_WORKSPACE_BYTES)?;
    ops_mem::stream_sync(stream)?;
    let (d_vals, d_ids) = selector.local_candidates();
    let got_vals: Vec<f32> = download(&sess, d_vals, DRAFT_STEPS * TOP_K)?;
    let got_ids: Vec<i32> = download(&sess, d_ids, DRAFT_STEPS * TOP_K)?;
    let drafts: Vec<i32> = download(&sess, DevicePtr::from_buf(&d_drafts), DRAFT_STEPS)?;

    for row in 0..DRAFT_STEPS {
        let want = exact_order(&codes, &scales, &row_f64(&input, row, hidden));
        let row_ids = &got_ids[row * TOP_K..][..TOP_K];
        assert_exact_topk(row, &want, row_ids, &got_vals[row * TOP_K..][..TOP_K])?;
        assert!(
            row_ids.contains(&drafts[row]),
            "row {row}: draft {} is none of the row's candidates",
            drafts[row]
        );
    }
    // The logits route leaves FP16 logits in the candidates; these are the kernel's FP32 scores.
    assert!(
        got_vals.iter().any(|&v| f16_round(v) != v),
        "the candidates are FP16 logits: the selector did not take the FP8 Top-K"
    );
    println!("drafts of the round: {drafts:?}");

    // A workspace below the kernel's need stops the round with the need named.
    let need =
        onecat_ops::lm_head::lm_head_fp8_topk_workspace_bytes(DRAFT_STEPS as i32, selector.top_k);
    let error = select(need - 1).unwrap_err().to_string();
    assert!(
        error.contains(&format!("need a workspace of {need} bytes")),
        "{error}"
    );
    Ok(())
}
