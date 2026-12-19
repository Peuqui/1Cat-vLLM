// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Planner tests of the short-prompt chunk cap: it is checked against the chunk the
// planner resolves, which can be lower than the requested one.

use onecat_ops::DeviceInfo;

use crate::config::{EngineConfig, HostMemory};
use crate::fixtures::{glm_config, pp_config, rtx8000, v100};
use crate::plan::SM70ExecutionPlan;
use crate::short_prompt_chunking::ShortPromptChunking;

fn mini_cards() -> [DeviceInfo; 5] {
    [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)]
}

/// The setup of `glm_pp5_halves_the_prefill_chunk_past_a_step_that_frees_no_block`: a requested
/// chunk of 4096 resolves to 2048.
fn glm_pp5_config(short: Option<ShortPromptChunking>) -> EngineConfig {
    EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.95,
        mtp_steps: 0,
        prefill_chunk: 4096,
        host_memory: HostMemory {
            embed_on_host: true,
            ..HostMemory::default()
        },
        short_prompt_chunking: short,
        ..pp_config(&mini_cards())
    }
}

fn short(chunk_tokens: usize) -> Option<ShortPromptChunking> {
    ShortPromptChunking::from_flags(Some(chunk_tokens), Some(12288)).unwrap()
}

#[test]
fn the_plan_carries_a_short_chunk_that_fits_the_resolved_chunk() {
    let (cards, model) = (mini_cards(), glm_config().unwrap());
    let plan = SM70ExecutionPlan::resolve(&glm_pp5_config(short(512)), &cards, &model).unwrap();
    assert_eq!(plan.prefill_chunk, 2048);
    assert_eq!(plan.short_prompt_chunking, short(512));
    assert!(plan.manifest_string().contains("short_prompt_chunk=512"));
}

#[test]
fn a_short_chunk_above_the_resolved_chunk_fails_the_plan() {
    let (cards, model) = (mini_cards(), glm_config().unwrap());
    // 3000 is below the requested 4096, but the planner steps the chunk down to 2048.
    let err = SM70ExecutionPlan::resolve(&glm_pp5_config(short(3000)), &cards, &model)
        .unwrap_err()
        .to_string();
    assert!(err.contains("exceeds the prefill chunk 2048"), "{err}");
}

#[test]
fn without_the_setting_the_plan_names_none() {
    let (cards, model) = (mini_cards(), glm_config().unwrap());
    let plan = SM70ExecutionPlan::resolve(&glm_pp5_config(None), &cards, &model).unwrap();
    assert_eq!(plan.short_prompt_chunking, None);
    assert!(plan.manifest_string().contains("short_prompt_chunk=off"));
}
