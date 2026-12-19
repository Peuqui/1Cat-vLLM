// SPDX-License-Identifier: Apache-2.0
// The planner counts the last stage's drafter with formulas of its own (`onecat-plan`
// `spec_drafter.rs`); the runner allocates with the engine's. A drift between the two would
// over-commit the card or waste its memory, so the numbers are held side by side here.

use std::path::PathBuf;

use anyhow::Result;
use onecat_plan::{DRAFT_RING_PAGE, DRAFT_WORKSPACE_BYTES, DrafterPlan, KvCodecKind};

use super::runner_draft::drafts_per_anchor;

use crate::blocks::{
    DEFAULT_SELECTOR_TOP_K, DFlash2Meta, SelectorBufferBytes, df_kv_bytes_per_block,
};

/// Two short prompts that finish prefill in one step reach the drafter as two anchors.
#[test]
fn every_anchor_of_a_step_gets_its_own_draft_round_in_anchor_order() -> Result<()> {
    let mut rounds = Vec::new();
    let drafts = drafts_per_anchor(
        &[11, 22],
        &[5, 9],
        &[1, 0],
        3,
        |token, position, slot, out| {
            rounds.push((token, position, slot));
            for (i, id) in out.iter_mut().enumerate() {
                *id = token * 100 + i32::try_from(i)?;
            }
            Ok(())
        },
    )?;
    assert_eq!(rounds, [(11, 5, 1), (22, 9, 0)]);
    assert_eq!(drafts, [1100, 1101, 1102, 2200, 2201, 2202]);
    Ok(())
}

/// The DFlash2 drafter of GLM-5.3-Flash.
fn glm_drafter() -> (DrafterPlan, DFlash2Meta) {
    let tap_layers = vec![5, 14, 24, 33, 42];
    let plan = DrafterPlan {
        dir: PathBuf::new(),
        arena_bytes: 3_610_938_368,
        num_layers: 5,
        hidden_size: 4096,
        intermediate_size: 12288,
        num_heads: 32,
        num_kv_heads: 8,
        head_dim: 128,
        block_size: 8,
        sliding_window: 2048,
        tap_layers: tap_layers.clone(),
        selector_rank: 256,
    };
    let meta = DFlash2Meta {
        num_layers: 5,
        hidden_size: 4096,
        intermediate_size: 12288,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        head_dim: 128,
        block_size: 8,
        mask_token_id: 154856,
        conv_taps: 0,
        conv_group_size: 0,
        sliding_window: 2048,
        target_layer_ids: tap_layers,
        is_causal: false,
        rope_theta: Some(10000.0),
    };
    (plan, meta)
}

#[test]
fn the_planned_engine_scratch_is_the_engines_estimate_plus_its_workspace() {
    let (plan, meta) = glm_drafter();
    for (max_batch, max_step_tokens) in [(1, 64), (1, 1024), (2, 1024), (4, 2048)] {
        assert_eq!(
            plan.engine_scratch_bytes(max_batch, max_step_tokens),
            (meta.estimate_scratch_vram_bytes(1, max_batch, max_step_tokens)
                + DRAFT_WORKSPACE_BYTES
                + SelectorBufferBytes::new(
                    max_batch,
                    meta.max_steps(),
                    DEFAULT_SELECTOR_TOP_K,
                    plan.selector_rank,
                    1,
                    false
                )
                .total()) as u64,
            "batch {max_batch}, step tokens {max_step_tokens}"
        );
    }
}

#[test]
fn the_planned_ring_is_the_engines_block_size_times_the_ring_blocks() {
    let (plan, meta) = glm_drafter();
    let slots = 3;
    let blocks = plan
        .ring(slots, 7)
        .expect("the GLM window fits a ring")
        .blocks();
    let per_block = df_kv_bytes_per_block(
        meta.num_layers,
        meta.num_key_value_heads,
        meta.head_dim as usize,
        1,
        DRAFT_RING_PAGE,
        KvCodecKind::Fp16,
    );
    assert_eq!(
        plan.ring_kv_bytes(slots, 7),
        Some((blocks * per_block) as u64)
    );
}
