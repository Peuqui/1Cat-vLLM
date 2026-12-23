// SPDX-License-Identifier: Apache-2.0
// The planner (`onecat-plan`, `glm_scratch.rs`) sizes the activation scratch of a GLM stage from
// formulas and the runner allocates it from the same ones; this module allocates the real scratch
// for the numbers of the real GLM-5.3-Flash `config.json` and compares the bytes with the planner's
// layout total, for a stage with and without a dense layer and for stages missing the other layer kinds.
// A buffer that is added or resized on one side only turns the test red. Needs one GPU
// (`GLM5_TEST_GPU`, default 0); no checkpoint.

use anyhow::Result;
use onecat_plan::fixtures::glm_config;
use onecat_plan::{
    GlmScratchDims, GlmStageLayers, GlmTpDims, INDEXER_SCORES_BUDGET_BYTES, ModelConfig,
    glm_head_scratch_bytes, glm_stage_scratch_bytes, glm_state_slots, indexer_score_rows,
    indexer_scores_bytes, kda_slot_bytes,
};

use super::head::lm_head_config;
use super::test_support::session;
use super::{Glm5HeadCapacity, Glm5LayerSpec, Glm5StageCapacity, Glm5StageScratch};
use crate::blocks::{HybridGdnPool, LmHeadWeight, UnifiedLmHead};

const MAX_TOKENS: i32 = 64;
const MAX_CONTEXT: i32 = 8192;
const MAX_SEQS: i32 = 4;

fn capacity() -> Glm5StageCapacity {
    Glm5StageCapacity {
        max_tokens: MAX_TOKENS,
        max_context: MAX_CONTEXT,
        max_seqs: MAX_SEQS,
        block_size: 16,
        num_blocks: 2,
        indexer_ring: 4,
    }
}

/// The planner's sum for `layers`, from the config alone: the indexer's score buffer is what its
/// budget allows at `MAX_CONTEXT`.
fn planned_bytes(cfg: &ModelConfig, layers: &GlmStageLayers, width: usize) -> usize {
    let max_pools = MAX_CONTEXT as usize / cfg.index_kpool;
    let rows = indexer_score_rows(MAX_TOKENS as usize, max_pools, INDEXER_SCORES_BUDGET_BYTES);
    glm_stage_scratch_bytes(
        &GlmScratchDims::from_model_config(cfg, &GlmTpDims::new(cfg, width).expect("a width")),
        layers,
        MAX_TOKENS as usize,
        indexer_scores_bytes(rows, max_pools),
        capacity().owned(),
    )
    .total()
}

fn allocated_bytes(cfg: &ModelConfig, layers: &GlmStageLayers, width: usize) -> Result<usize> {
    let sess = session()?;
    let spec = Glm5LayerSpec::from_model_config(cfg, &GlmTpDims::new(cfg, width)?);
    let scratch =
        Glm5StageScratch::for_layers(&sess, &spec, layers, &capacity(), sess.compute_stream())?;
    Ok(scratch.allocated_bytes())
}

fn stage(cfg: &ModelConfig, range: std::ops::Range<usize>) -> GlmStageLayers {
    GlmStageLayers::from_model_config(cfg, range.start, range.len(), range.start == 0).unwrap()
}

/// The scratch of a stage of two cards: the planner's sum for one rank equals what the rank
/// allocates, and an MLA stage needs less than on one card because the rank holds half of the heads
/// (`q`, `q_latent`, `o_latent`, `o_heads`).
#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn scratch_of_a_stage_of_two_cards_matches_the_planner() -> Result<()> {
    let cfg = glm_config()?;
    for range in [0..3, 3..4, 10..17] {
        let layers = stage(&cfg, range.clone());
        let two = allocated_bytes(&cfg, &layers, 2)?;
        assert_eq!(
            two,
            planned_bytes(&cfg, &layers, 2),
            "layers {range:?} at width 2"
        );
        let one = allocated_bytes(&cfg, &layers, 1)?;
        assert!(
            two < one,
            "layers {range:?}: {two} B on a rank of two, {one} B on one card"
        );
        eprintln!("layers {range:?}: scratch {one} B on one card, {two} B per rank of two");
    }
    Ok(())
}

/// Layers 10..17 of the 5-stage plan: five KDA and two MLA layers, no dense MLP.
#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn scratch_of_a_stage_without_dense_layer_matches_the_planner() -> Result<()> {
    let cfg = glm_config()?;
    let layers = stage(&cfg, 10..17);
    assert!(layers.has_kda && layers.has_mla && layers.has_moe);
    assert!(!layers.has_dense && !layers.is_first);
    assert_eq!(
        allocated_bytes(&cfg, &layers, 1)?,
        planned_bytes(&cfg, &layers, 1)
    );
    Ok(())
}

/// Layers 0..10: the embedding, three dense layers and MoE layers after them.
#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn scratch_of_a_stage_with_dense_layers_matches_the_planner() -> Result<()> {
    let cfg = glm_config()?;
    let layers = stage(&cfg, 0..10);
    assert!(layers.has_dense && layers.has_moe && layers.is_first);
    assert_eq!(
        allocated_bytes(&cfg, &layers, 1)?,
        planned_bytes(&cfg, &layers, 1)
    );

    // Without the dense layer the stage allocates what the planner gives it for that, too.
    let without_dense = GlmStageLayers {
        has_dense: false,
        ..layers
    };
    assert_eq!(
        allocated_bytes(&cfg, &without_dense, 1)?,
        planned_bytes(&cfg, &without_dense, 1)
    );
    Ok(())
}

/// Stages that miss a layer kind allocate nothing for it: layers 0..3 are KDA with dense MLPs
/// (no MLA, no MoE), layer 3 alone is MLA with a MoE (no KDA, no dense).
#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn stages_without_a_layer_kind_allocate_no_scratch_for_it() -> Result<()> {
    let cfg = glm_config()?;
    let kda_dense = stage(&cfg, 0..3);
    assert!(kda_dense.has_kda && kda_dense.has_dense);
    assert!(!kda_dense.has_mla && !kda_dense.has_moe);
    assert_eq!(
        allocated_bytes(&cfg, &kda_dense, 1)?,
        planned_bytes(&cfg, &kda_dense, 1)
    );
    let mla_moe = stage(&cfg, 3..4);
    assert!(mla_moe.has_mla && mla_moe.has_moe);
    assert!(!mla_moe.has_kda && !mla_moe.has_dense);
    assert_eq!(
        allocated_bytes(&cfg, &mla_moe, 1)?,
        planned_bytes(&cfg, &mla_moe, 1)
    );
    Ok(())
}

/// The last stage's head: the `UnifiedLmHead` buffers of a rank of a stage of one and of two cards
/// (the head cut by vocabulary rows, with the gather buffer of the full logits) equal the planner's
/// term (the other three buffers of `Glm5Head` are allocated from the same function).
#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn lm_head_buffers_match_the_planner() -> Result<()> {
    let cfg = glm_config()?;
    let sess = session()?;
    let rows = 4;
    let capacity = Glm5HeadCapacity {
        max_logit_rows: rows,
        lm_head_policy: onecat_plan::LmHeadAccelPolicy::Fp16Sharded,
        top1_policy: onecat_plan::LmHeadTop1Policy::DeviceArgmax,
    };
    // Only the weight's pointer decides that the head is active; it is never read here.
    let weight = sess.alloc_buffer(16)?;
    for width in [1, 2] {
        let tp = GlmTpDims::new(&cfg, width)?;
        for rank in 0..width {
            let head = UnifiedLmHead::new(
                &sess,
                lm_head_config(
                    cfg.vocab_size as i32,
                    cfg.hidden_size as i32,
                    &capacity,
                    &tp,
                    rank,
                    LmHeadWeight::RawFp16(onecat_ops::DevicePtr::from_buf(&weight)),
                ),
                sess.compute_stream(),
            )?;
            assert_eq!(head.is_sharded(), width > 1);
            let allocated: usize = [
                &head.d_last_hidden,
                &head.d_logits,
                &head.d_full_logits,
                &head.d_local_max_vals,
                &head.d_local_max_ids,
                &head.d_gather_max_vals,
                &head.d_gather_max_ids,
                &head.d_local_argmax_packed,
                &head.d_gather_argmax_packed,
                &head.d_verify_tokens,
            ]
            .iter()
            .map(|buffer| buffer.len())
            .sum();
            assert_eq!(
                allocated,
                glm_head_scratch_bytes(rows, cfg.hidden_size, cfg.vocab_size, &tp).lm_head,
                "width {width} rank {rank}"
            );
        }
    }
    Ok(())
}

/// The planner's slot count of the recurrent state and the indexer rings is the physical slot
/// count of the `HybridGdnPool` the runner allocates for `max_batch` sequences, and one KDA slot
/// costs what the planner counts.
#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn state_slots_match_the_planner() -> Result<()> {
    let cfg = glm_config()?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &super::stage_tests::whole_stage(&cfg));
    let sess = session()?;
    let max_batch = 4;
    let pool = HybridGdnPool::alloc(
        &sess,
        &spec.kda.pool_config(1, max_batch, 0),
        sess.compute_stream(),
    )?;
    assert_eq!(pool.phys_total_slots as u64, glm_state_slots(max_batch));
    let layer = &pool.layers[0];
    assert_eq!(
        (layer.conv_state.len() + layer.ssm_state.len()) as u64,
        glm_state_slots(max_batch) * kda_slot_bytes(&cfg, cfg.linear_num_value_heads)
    );
    Ok(())
}
