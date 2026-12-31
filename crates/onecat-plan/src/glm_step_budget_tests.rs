// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The GLM stage budget sizes the step scratch for the context and the step the
// runner will resolve, not for the raw request.

use crate::config::EngineConfig;
use crate::fixtures::{glm_config, pp_config, v100};
use crate::glm_budget;
use crate::pp_stages::StageShare;

const MIB: u64 = 1024 * 1024;

fn stage_workspace(max_context: usize, prefill_chunk: usize, max_concurrency: usize) -> u64 {
    let cfg = glm_config().unwrap();
    let config = EngineConfig {
        max_concurrency,
        max_context,
        ..pp_config(&[v100(0), v100(1)]).unwrap()
    };
    let share = StageShare {
        first_layer: 10,
        num_layers: 7,
        is_first: false,
        is_last: false,
    };
    glm_budget::glm_stage_budget(
        &config,
        &cfg,
        &crate::glm_weights::GlmWeightLayout::new(&cfg, 1).unwrap(),
        (crate::accel::SpecAccelPolicy::None, 0),
        None,
        1,
        prefill_chunk,
        0,
        share,
        32768 * MIB,
        32495 * MIB,
    )
    .activation_workspace_bytes
}

/// `max_context == 0` resolves to at most the model's context. The runner sizes the owned-block
/// lists of the indexer for the resolved context, so the plan must not size them for one block.
#[test]
fn an_auto_context_is_budgeted_for_the_models_own_context() {
    let native = glm_config().unwrap().max_position_embeddings;
    assert!(native > 0);
    assert_eq!(
        stage_workspace(0, 4096, 4),
        stage_workspace(native, 4096, 4)
    );
}

/// A verify step carries `1 + mtp_steps` tokens per sequence. With 80 sequences and 6 drafts that
/// is 560 tokens, more than the smallest prefill chunk of 512, and the stage scratch must cover it.
#[test]
fn the_step_scratch_covers_a_verify_step_of_every_sequence() {
    assert_eq!(glm_budget::glm_step_tokens(512, 80, 6), 560);
    assert_eq!(glm_budget::glm_step_tokens(512, 80, 0), 512);
    assert_eq!(glm_budget::glm_step_tokens(512, 4, 6), 512);
    assert_eq!(crate::generic_budget::verify_step_tokens(32, 3), 128);
}
