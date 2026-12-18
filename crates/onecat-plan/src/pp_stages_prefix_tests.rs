// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Tests of the prefix cache in the pipeline plan: which runners the planner keeps
// it for, and what the GLM-5.3 KDA snapshot slots cost each stage.

use anyhow::Result;

use super::*;
use crate::fixtures::{deepseek_config, device, glm_config, pp_config, rtx8000, v100};
use crate::glm_budget;
use crate::glm_weights::GlmWeightLayout;
use crate::plan::SM70ExecutionPlan;

const MIB: u64 = 1024 * 1024;

#[test]
fn prefix_cache_is_resolved_against_what_the_runner_can_carry() {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        ..pp_config(&cards)
    };
    assert!(config.enable_prefix_cache);

    // The GLM runner restores the KDA state from snapshot slots, so the planner keeps the cache.
    let glm = SM70ExecutionPlan::resolve(&config, &cards, &glm_config().unwrap()).unwrap();
    assert!(glm.enable_prefix_cache);
    assert!(glm.prefix_cache_unavailable.is_none());

    let off = EngineConfig {
        enable_prefix_cache: false,
        ..config.clone()
    };
    let glm_off = SM70ExecutionPlan::resolve(&off, &cards, &glm_config().unwrap()).unwrap();
    assert!(!glm_off.enable_prefix_cache);
    assert!(glm_off.prefix_cache_unavailable.is_none());
    // The snapshots cost the stages memory, which the cache-less plan keeps as KV blocks.
    assert!(
        glm_off.pp_stages.as_ref().unwrap().num_kv_blocks()
            > glm.pp_stages.as_ref().unwrap().num_kv_blocks()
    );

    let big_cards: Vec<DeviceInfo> = (0..4)
        .map(|id| device(id, 0, 81920, 80896, "80 GiB card"))
        .collect();
    let deepseek = SM70ExecutionPlan::resolve(
        &pp_config(&big_cards),
        &big_cards,
        &deepseek_config().unwrap(),
    )
    .unwrap();
    assert!(deepseek.enable_prefix_cache);
    assert!(deepseek.prefix_cache_unavailable.is_none());
}

/// Without prefix cache there are no snapshot slots and the stage budgets only the sequences.
#[test]
fn glm_stage_budget_has_no_snapshots_without_prefix_cache() {
    let cfg = glm_config().unwrap();
    let config = EngineConfig {
        max_concurrency: 4,
        ..pp_config(&[v100(0), v100(1)])
    };
    let share = StageShare {
        first_layer: 10,
        num_layers: 7,
        is_first: false,
        is_last: false,
    };
    let budget_with = |prefix_slots: usize| {
        glm_budget::glm_stage_budget(
            &config,
            &cfg,
            &GlmWeightLayout::new(&cfg).unwrap(),
            (crate::accel::SpecAccelPolicy::None, 0),
            1,
            4096,
            prefix_slots,
            share,
            32768 * MIB,
            32495 * MIB,
        )
    };
    let slot_bytes = 2 * glm_budget::mla_slot_bytes(&cfg, 0) + 5 * glm_budget::kda_slot_bytes(&cfg);
    assert_eq!(budget_with(0).gdn_state_bytes, 5 * slot_bytes);
    assert_eq!(
        budget_with(3).gdn_state_bytes,
        5 * slot_bytes + 3 * 5 * glm_budget::kda_slot_bytes(&cfg)
    );
}

/// Plan of GLM-5.3 on five cards (three V100, two RTX 8000; `--prefill-chunk 1024`, embedding in host RAM) with
/// `max_context` requested (`0` = auto) and the prefix cache on or off.
fn five_card_plan(
    max_context: usize,
    max_concurrency: usize,
    enable_prefix_cache: bool,
) -> Result<SM70ExecutionPlan> {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        max_concurrency,
        prefill_chunk: 1024,
        gpu_memory_util: 0.97,
        max_context,
        host_memory: crate::config::HostMemory {
            embed_on_host: true,
            ..Default::default()
        },
        enable_prefix_cache,
        ..pp_config(&cards)
    };
    SM70ExecutionPlan::resolve(&config, &cards, &glm_config().unwrap())
}

/// What a plan reports about its snapshot slots: (slots, shared blocks, context in tokens).
fn slots_blocks_context(plan: &SM70ExecutionPlan) -> (usize, usize, usize) {
    let pp = plan.pp_stages.as_ref().unwrap();
    (pp.prefix_slots, pp.num_kv_blocks(), plan.max_context)
}

/// The blocks the pipeline keeps with `slots` snapshot slots on the five cards, one sequence.
fn blocks_with_slots(slots: usize) -> usize {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let cfg = glm_config().unwrap();
    let config = EngineConfig {
        max_concurrency: 1,
        gpu_memory_util: 0.97,
        host_memory: crate::config::HostMemory {
            embed_on_host: true,
            ..Default::default()
        },
        ..pp_config(&cards)
    };
    let selected: Vec<&DeviceInfo> = cards.iter().collect();
    let (plan, _) = plan_stages(
        &config,
        &cfg,
        Some(&GlmWeightLayout::new(&cfg).unwrap()),
        (crate::accel::SpecAccelPolicy::None, 0),
        1,
        1024,
        &stage_cards(&config, &selected),
        slots,
    )
    .unwrap();
    plan.num_kv_blocks()
}

/// Each snapshot slot costs the bottleneck stage its KDA layers' state, about a thousand blocks
/// (16 000 tokens) of the pool: the numbers the planner trades context against.
#[test]
fn glm_snapshot_slots_cost_a_thousand_blocks_each_on_five_cards() {
    let blocks: Vec<usize> = (0..=4).map(blocks_with_slots).collect();
    assert_eq!(blocks, vec![27_354, 26_356, 25_358, 24_361, 23_363]);
}

/// The context request comes first; the memory it leaves becomes snapshot slots (at most the
/// shared cap), and without a request the model's own context is kept and the rest is slots.
#[test]
fn glm_snapshot_slots_are_what_the_requested_context_leaves() {
    // 400 000 tokens need 25 001 blocks: two slots fit (25 358), the third (24 361) would not.
    let at_400k = five_card_plan(400_000, 1, true).unwrap();
    assert_eq!(slots_blocks_context(&at_400k), (2, 25_358, 400_000));
    // 300 000 tokens need 18 751 blocks: eight slots fit (19 372).
    let at_300k = five_card_plan(300_000, 1, true).unwrap();
    assert_eq!(slots_blocks_context(&at_300k), (8, 19_372, 300_000));
    // The fixture's model holds 262 144 tokens: three slots are reserved first, the rest of the
    // memory beyond that context becomes more slots.
    let auto = five_card_plan(0, 1, true).unwrap();
    assert_eq!(slots_blocks_context(&auto), (10, 17_377, 262_144));
    assert!(auto.pp_stages.as_ref().unwrap().prefix_slots >= crate::DEFAULT_PREFIX_SNAPSHOT_SLOTS);
    // Without prefix cache the stages keep all the memory as blocks and have no slots.
    let off = five_card_plan(0, 1, false).unwrap();
    assert_eq!(slots_blocks_context(&off), (0, 27_354, 262_144));
}

/// A context the pool cannot hold even with one snapshot slot per sequence fails at planning.
#[test]
fn glm_context_beyond_the_floor_of_one_slot_per_sequence_fails_loudly() {
    let error = five_card_plan(500_000, 1, true).unwrap_err().to_string();
    assert!(
        error.contains("requested max_context=500000 exceeds maximum possible GPU KV capacity"),
        "{error}"
    );
    // Four sequences need four slots; the same request fits without the cache's slots.
    assert!(five_card_plan(440_000, 4, true).is_err());
    assert!(five_card_plan(440_000, 4, false).is_ok());
}

/// Every stage reserves exactly its KDA layers' snapshots; nothing else changes.
#[test]
fn glm_snapshot_slots_cost_the_stages_exactly_their_kda_state() {
    let cfg = glm_config().unwrap();
    let on = five_card_plan(400_000, 1, true).unwrap();
    let off = five_card_plan(400_000, 1, false).unwrap();
    let (pp_on, pp_off) = (
        on.pp_stages.as_ref().unwrap(),
        off.pp_stages.as_ref().unwrap(),
    );
    assert_eq!(pp_on.layer_counts(), pp_off.layer_counts());
    assert_eq!(pp_on.prefix_slots, 2);
    assert_eq!(pp_off.prefix_slots, 0);
    for (with, without) in pp_on.stages.iter().zip(&pp_off.stages) {
        let kinds = &cfg.layer_types[with.first_layer..with.first_layer + with.num_layers];
        let kda_layers = kinds
            .iter()
            .filter(|kind| **kind != crate::model_config::LayerKind::MlaAttention)
            .count() as u64;
        assert_eq!(
            with.reserved_bytes - without.reserved_bytes,
            pp_on.prefix_slots as u64 * kda_layers * glm_budget::kda_slot_bytes(&cfg),
            "stage {}",
            with.stage
        );
    }
    assert!(on.manifest_string().contains("true (2 snapshot slots)"));
}

/// A stage that holds no KDA layer has no snapshot slots, and the engine takes the smallest slot
/// count over the stages: the planner refuses such a split instead of leaving the cache off.
#[test]
fn glm_stage_without_a_kda_layer_fails_loudly_with_the_prefix_cache() {
    let cfg = glm_config().unwrap();
    // 22 stages over 45 layers leave one stage with a single MLA layer.
    let cards: Vec<DeviceInfo> = (0..22).map(v100).collect();
    let config = EngineConfig {
        max_concurrency: 1,
        gpu_memory_util: 0.97,
        ..pp_config(&cards)
    };
    let selected: Vec<&DeviceInfo> = cards.iter().collect();
    let plan_with = |prefix_slots: usize| {
        plan_stages(
            &config,
            &cfg,
            Some(&GlmWeightLayout::new(&cfg).unwrap()),
            (crate::accel::SpecAccelPolicy::None, 0),
            1,
            1024,
            &stage_cards(&config, &selected),
            prefix_slots,
        )
    };
    let error = plan_with(1).unwrap_err().to_string();
    assert!(error.contains("holds no KDA layer"), "{error}");
    plan_with(0).unwrap();
}
