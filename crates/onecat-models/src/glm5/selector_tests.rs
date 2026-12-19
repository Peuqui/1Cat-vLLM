// SPDX-License-Identifier: Apache-2.0
// GPU test of the DFlash2 candidate selector over the real GLM-5.3 weights: the selector tensors
// of the packed drafter and GLM's MXFP8 LM head (`SpecCandidateSelector::select_greedy`) against a
// CPU reference of the path the drafter walks (the one of V1's `CandidateSelector`): per mask row
// the Top-16 candidates of the head, the edge score
//   `unary[l, c] + fp16(<fp16(pred[prev] * h_proj[l]), succ[cand[l, c]]>)`
// with the anchor as the predecessor of step 0 and the candidate chosen at step l - 1 as that of
// step l, and the best edge (lower candidate index on a tie) as the draft of step l.
//
// Needs `GLM_DFLASH2_PACK_DIR` (the packed drafter), `GLM_PACKS_DIR` (the stage packs, `stage4`
// holds the head), `GLM_CHECKPOINT_DIR` (the config) and `GLM5_TEST_GPU`: a card of 48 GiB, the
// last stage pack is 40 GB. The test is `#[ignore]`d for that.

use anyhow::{Context, Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr};
use onecat_plan::{LmHeadAccelPolicy, LmHeadTop1Policy, ModelConfig, test_env};

use super::stage_tests::load_pack;
use super::test_support::{
    Gpu, activations, checkpoint, f16_round, f16_to_f32, f32s, session, upload,
};
use super::{Glm5Head, Glm5HeadCapacity, Glm5LayerSpec};
use crate::blocks::{DEFAULT_SELECTOR_TOP_K, SpecCandidateSelector};

const HIDDEN: usize = 4096;
const VOCAB: usize = 154_880;
const RANK: usize = 256;
/// Drafts of one round and rows of the query block (anchor plus the mask rows).
const STEPS: usize = 6;
const BLOCK_ROWS: i32 = STEPS as i32 + 1;
const TOP_K: usize = DEFAULT_SELECTOR_TOP_K;
const TRIALS: usize = 8;
const WORKSPACE_BYTES: usize = 64 << 20;
/// Largest score gap under which the GPU's pick may differ from the reference's best edge: the
/// FP16 roundings of the two sides (projection, product, dot) differ in the last bit.
const SCORE_TOLERANCE: f64 = 0.05;

fn halves(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
        .collect()
}

/// The reference: `hidden` is `[STEPS, HIDDEN]`, `cand_ids` / `cand_vals` the head's Top-K of
/// every row. Returns, for each step given the predecessor the GPU walked, the 16 edge scores.
struct Reference<'a> {
    projection: &'a [f32],
    pred: &'a [f32],
    succ: &'a [f32],
}

impl Reference<'_> {
    fn projected(&self, hidden: &[f32]) -> Vec<f32> {
        (0..RANK)
            .map(|j| {
                let row = &self.projection[j * HIDDEN..][..HIDDEN];
                let dot: f64 = row
                    .iter()
                    .zip(hidden)
                    .map(|(w, h)| f64::from(*w) * f64::from(*h))
                    .sum();
                f16_round(dot as f32)
            })
            .collect()
    }

    fn edge_scores(
        &self,
        projected: &[f32],
        predecessor: usize,
        candidates: &[i32],
        unary: &[f32],
    ) -> Vec<f64> {
        let pred_row = &self.pred[predecessor * RANK..][..RANK];
        let scaled: Vec<f32> = pred_row
            .iter()
            .zip(projected)
            .map(|(p, h)| f16_round(p * h))
            .collect();
        candidates
            .iter()
            .zip(unary)
            .map(|(&id, &u)| {
                let succ_row = &self.succ[id as usize * RANK..][..RANK];
                let dot: f64 = scaled
                    .iter()
                    .zip(succ_row)
                    .map(|(a, b)| f64::from(*a) * f64::from(*b))
                    .sum();
                f64::from(u) + f64::from(f16_round(dot as f32))
            })
            .collect()
    }
}

#[test]
#[ignore = "needs GLM_DFLASH2_PACK_DIR, GLM_PACKS_DIR, GLM_CHECKPOINT_DIR and a 48 GiB card (GLM5_TEST_GPU)"]
fn select_greedy_walks_the_edges_of_the_real_glm_selector() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg);
    ensure!(
        cfg.vocab_size == VOCAB && spec.hc.hidden_size as usize == HIDDEN,
        "not GLM-5.3-Flash"
    );
    let sess = session()?;
    let stream = sess.compute_stream();

    let drafter_arena = load_pack(&sess, &test_env::require_path("GLM_DFLASH2_PACK_DIR")?)?;
    let head_arena = load_pack(
        &sess,
        &test_env::require_path("GLM_PACKS_DIR")?.join("stage4"),
    )?;
    let head = Glm5Head::new(
        &sess,
        &head_arena,
        &cfg,
        &spec.hc,
        &Glm5HeadCapacity {
            max_logit_rows: 1,
            lm_head_policy: LmHeadAccelPolicy::Fp8LmHead,
            top1_policy: LmHeadTop1Policy::DeviceArgmax,
        },
        stream,
    )?;
    let selector = SpecCandidateSelector::try_load(
        &sess,
        &drafter_arena,
        0,
        1,
        VOCAB as i32,
        HIDDEN as i32,
        1,
        STEPS,
        TOP_K,
        stream,
    )?
    .context("the drafter pack holds a selector")?;
    assert_eq!(
        (selector.rank_dim as usize, selector.top_k as usize),
        (RANK, TOP_K)
    );

    let drafter = Gpu {
        sess: &sess,
        arena: &drafter_arena,
    };
    let projection = halves(&drafter.whole("dflash2.candidate_selector.hidden_projection.weight")?);
    let pred = halves(&drafter.whole("dflash2.candidate_selector.predecessor_codebook")?);
    let succ = halves(&drafter.whole("dflash2.candidate_selector.successor_codebook")?);
    let reference = Reference {
        projection: &projection,
        pred: &pred,
        succ: &succ,
    };

    let all_hidden = activations(STEPS * TRIALS, HIDDEN);
    let d_ws = sess.alloc_buffer(WORKSPACE_BYTES)?;
    let d_out = sess.alloc_buffer(STEPS * 4)?;
    let d_vals = sess.alloc_buffer(STEPS * TOP_K * 4)?;
    let d_ids = sess.alloc_buffer(STEPS * TOP_K * 4)?;
    let mut off_unary_best = 0usize;
    let mut exact = 0usize;
    let mut worst_gap = 0f64;
    for trial in 0..TRIALS {
        let hidden = &all_hidden[trial * STEPS * HIDDEN..][..STEPS * HIDDEN];
        let anchor = 1000 + trial as i32 * 977;
        let mut block = vec![anchor];
        block.extend(std::iter::repeat_n(154_856, STEPS));
        let (d_hidden, d_block) = (upload(&sess, hidden)?, upload(&sess, &block)?);
        selector.select_greedy(
            &sess,
            None,
            &head.lm_head,
            DevicePtr::from_buf(&d_hidden),
            DevicePtr::from_buf(&d_block),
            BLOCK_ROWS,
            1,
            STEPS,
            DeviceMutPtr::from_buf(&d_out),
            DeviceMutPtr::from_buf(&d_ws),
            WORKSPACE_BYTES,
            stream,
        )?;
        // The unary candidates the selector worked from (checked against exact scores by
        // `head_topk_tests`).
        head.lm_head.topk_rows(
            &sess,
            DevicePtr::from_buf(&d_hidden),
            STEPS,
            TOP_K as i32,
            DeviceMutPtr::from_buf(&d_vals),
            DeviceMutPtr::from_buf(&d_ids),
            DeviceMutPtr::from_buf(&d_ws),
            WORKSPACE_BYTES,
            stream,
        )?;
        ops_mem::stream_sync(stream)?;
        let gpu = Gpu {
            sess: &sess,
            arena: &head_arena,
        };
        let drafts: Vec<i32> = gpu
            .copy_out(DevicePtr::from_buf(&d_out), STEPS * 4)?
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let unary = f32s(&gpu.copy_out(DevicePtr::from_buf(&d_vals), STEPS * TOP_K * 4)?);
        let ids: Vec<i32> = gpu
            .copy_out(DevicePtr::from_buf(&d_ids), STEPS * TOP_K * 4)?
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();

        let mut predecessor = anchor as usize;
        for step in 0..STEPS {
            let candidates = &ids[step * TOP_K..][..TOP_K];
            let projected = reference.projected(
                &hidden[step * HIDDEN..][..HIDDEN]
                    .iter()
                    .map(|&h| f16_to_f32(h))
                    .collect::<Vec<_>>(),
            );
            let scores = reference.edge_scores(
                &projected,
                predecessor,
                candidates,
                &unary[step * TOP_K..][..TOP_K],
            );
            let picked = candidates
                .iter()
                .position(|&id| id == drafts[step])
                .with_context(|| {
                    format!(
                        "trial {trial} step {step}: draft {} is no candidate",
                        drafts[step]
                    )
                })?;
            let best = scores
                .iter()
                .enumerate()
                .fold(
                    (0usize, f64::MIN),
                    |acc, (i, &s)| if s > acc.1 { (i, s) } else { acc },
                );
            let gap = best.1 - scores[picked];
            worst_gap = worst_gap.max(gap);
            ensure!(
                gap <= SCORE_TOLERANCE,
                "trial {trial} step {step}: the selector took candidate {picked} (edge {:.4}), the reference's best is {} ({:.4})",
                scores[picked],
                best.0,
                best.1
            );
            exact += usize::from(picked == best.0);
            off_unary_best += usize::from(picked != 0);
            predecessor = drafts[step] as usize;
        }
    }
    eprintln!(
        "{TRIALS} blocks of {STEPS} steps: {exact} of {} picks are the reference's best edge, {off_unary_best} are not the head's best token (the plain argmax), worst gap to the best edge {worst_gap:.4}",
        TRIALS * STEPS
    );
    ensure!(
        off_unary_best > 0,
        "the selector never left the plain argmax: its edges carry no weight"
    );
    Ok(())
}
