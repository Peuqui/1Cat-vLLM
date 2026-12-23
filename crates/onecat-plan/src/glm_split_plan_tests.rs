// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The plan of the C1 pipeline (GLM-5.3-Flash, PP3, stage widths 1, 2 and 2) with split prefill
//! steps: which stage pays for them, and how much.

use crate::fixtures::{glm_config, pp_config, rtx8000, v100};
use crate::{
    EngineConfig, GlmScratchBytes, GlmScratchDims, GlmStageLayers, GlmTpDims,
    INDEXER_SCORES_BUDGET_BYTES, ModelConfig, PARTNER_BUILD_BYTES, PARTNER_SESSION_BYTES,
    SM70ExecutionPlan, SchedulerPolicyConfig, StageLayout, glm_indexer_owned, glm_max_batch,
    glm_split_rows, glm_stage_scratch_bytes, glm_step_tokens, split_stage_bytes,
};
use onecat_ops::DeviceInfo;

const CONTEXT: usize = 200_000;
const MIN_TOKENS: usize = 256;

fn cards() -> [DeviceInfo; 5] {
    [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)]
}

fn config() -> EngineConfig {
    EngineConfig {
        stage_layout: StageLayout::parse("1,2,2").unwrap(),
        max_concurrency: 1,
        max_context: CONTEXT,
        prefill_chunk: 1024,
        gpu_memory_util: 0.97,
        mtp_steps: 0,
        enable_prefix_cache: false,
        strict_plan: false,
        ..pp_config(&cards()).unwrap()
    }
}

fn plan(min_tokens: usize) -> SM70ExecutionPlan {
    SM70ExecutionPlan::resolve_with_scheduler_config(
        &config(),
        &cards(),
        &glm_config().unwrap(),
        false,
        SchedulerPolicyConfig {
            prefill_overlap_min_tokens: min_tokens,
            ..SchedulerPolicyConfig::default()
        },
    )
    .unwrap()
}

/// What the scratch of a stage of two cards with `num_layers` layers from `first` (no dense layer)
/// grows by when its steps of `step` rows are split.
fn scratch_growth(cfg: &ModelConfig, first: usize, num_layers: usize, step: usize) -> usize {
    let layers = GlmStageLayers::of_layers(cfg, first, &vec![false; num_layers], false);
    let dims = GlmScratchDims::from_model_config(cfg, &GlmTpDims::new(cfg, 2).unwrap());
    let owned = glm_indexer_owned(glm_max_batch(1), CONTEXT, config().block_size);
    let split = GlmScratchBytes::of_stage(
        &layers,
        step,
        glm_split_rows(true, 2, step),
        |layers, rows| {
            let scores = INDEXER_SCORES_BUDGET_BYTES as usize;
            glm_stage_scratch_bytes(&dims, layers, rows, scores, owned)
        },
    );
    split.total() - split.one_pass.total()
}

#[test]
fn only_the_stages_of_two_cards_pay_for_split_prefill_steps() {
    let (off, on) = (plan(0), plan(MIN_TOKENS));
    assert_eq!(on.prefill_overlap_min_tokens, MIN_TOKENS);
    assert_eq!(on.prefill_chunk, off.prefill_chunk);
    let cfg = glm_config().unwrap();
    let step = glm_step_tokens(on.prefill_chunk, glm_max_batch(1), 0);
    let (off, on) = (off.pp_stages.unwrap(), on.pp_stages.unwrap());
    assert_eq!(off.layer_split(), on.layer_split());
    for (stage, (off, on)) in off.stages.iter().zip(&on.stages).enumerate() {
        assert_eq!(on.estimated_weights_bytes, off.estimated_weights_bytes);
        let expected = if stage == 0 {
            0
        } else {
            let partner = split_stage_bytes(2, step, cfg.hidden_size)
                + PARTNER_SESSION_BYTES
                + PARTNER_BUILD_BYTES;
            (scratch_growth(&cfg, on.first_layer, on.num_layers, step) + partner) as u64
        };
        assert_eq!(
            on.reserved_bytes - off.reserved_bytes,
            expected,
            "stage {stage}"
        );
    }
}
