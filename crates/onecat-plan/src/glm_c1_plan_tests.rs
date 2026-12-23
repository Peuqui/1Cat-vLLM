// SPDX-License-Identifier: Apache-2.0
// The plan of GLM-5.3-Flash on five cards as pipeline C1 (PP3, stage widths 1, 2 and 2: one V100,
// two V100, two Quadro RTX 8000), with the DFlash2 drafter cut for two cards: what the last stage's
// cache holds once the LM head is divided by vocabulary rows over its two cards.

use crate::DEFAULT_PREFIX_STATE_VRAM_RATIO;
use crate::accel::SpecAccelPolicy;
use crate::config::{EngineConfig, HostMemory};
use crate::fixtures::{glm_config, rtx8000, v100};
use crate::glm_drafter_budget_tests::drafter_cut_for;
use crate::pp_stages::{PpStagePlan, plan_pp_stages, stage_cards};
use crate::spec_drafter::SpecBudget;
use crate::stage_layout::StageLayout;

const BLOCK_TOKENS: usize = 16;

/// The last stage's cache with the head replicated on both of its cards (the weight cut of the
/// commit before this one, which the negative control of this test puts back): 967 904 tokens at
/// utilisation 0.97.
const LAST_STAGE_TOKENS_WITH_REPLICATED_HEAD: usize = 967_904;
/// The same with the head divided by vocabulary rows: the two cards share the weight and the
/// logits of the rows each of them projects, 113 184 tokens (7 074 blocks) more.
const LAST_STAGE_TOKENS_WITH_DIVIDED_HEAD: usize = 1_081_088;

fn c1_plan(util: f32) -> PpStagePlan {
    let devices = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let order = [1, 3, 4, 0, 2];
    let selected: Vec<_> = order
        .iter()
        .map(|id| devices.iter().find(|d| d.device_id == *id).unwrap())
        .collect();
    let config = EngineConfig {
        stage_layout: StageLayout::parse("1,2,2").unwrap(),
        devices: order.to_vec(),
        max_concurrency: 1,
        max_context: 3_000_000,
        gpu_memory_util: util,
        mtp_steps: 6,
        prefill_chunk: 1024,
        strict_plan: false,
        host_memory: HostMemory {
            embed_on_host: true,
            ..HostMemory::default()
        },
        ..EngineConfig::default()
    };
    let cards = stage_cards(&config, &selected);
    let drafter = drafter_cut_for(2);
    let spec = SpecBudget::new(SpecAccelPolicy::DFlash2Parallel, 6).with_drafter(Some(&drafter));
    plan_pp_stages(
        &config,
        &glm_config().unwrap(),
        spec,
        1,
        config.prefill_chunk,
        false,
        DEFAULT_PREFIX_STATE_VRAM_RATIO,
        &cards,
    )
    .unwrap()
    .0
}

fn tokens(plan: &PpStagePlan, stage: usize) -> usize {
    plan.stages[stage]
        .num_kv_blocks
        .unwrap_or(usize::MAX)
        .saturating_sub(1)
        * BLOCK_TOKENS
}

#[test]
fn the_last_stage_of_c1_holds_the_cache_the_divided_head_frees() {
    let plan = c1_plan(0.97);
    assert_eq!(plan.stages.len(), 3);
    let last = tokens(&plan, 2);
    assert!(
        last > LAST_STAGE_TOKENS_WITH_REPLICATED_HEAD,
        "{last} tokens, no more than with the head replicated"
    );
    assert_eq!(last, LAST_STAGE_TOKENS_WITH_DIVIDED_HEAD);
}
