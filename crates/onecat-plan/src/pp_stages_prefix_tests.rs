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
fn the_requested_prefix_cache_stays_on_for_every_family_with_a_runner() {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        ..pp_config(&cards)
    };
    assert!(config.enable_prefix_cache);

    // Every runner restores its recurrent state from snapshot slots, so the plan keeps the request.
    let glm = SM70ExecutionPlan::resolve(&config, &cards, &glm_config().unwrap()).unwrap();
    assert!(glm.enable_prefix_cache);

    let off = EngineConfig {
        enable_prefix_cache: false,
        ..config.clone()
    };
    let glm_off = SM70ExecutionPlan::resolve(&off, &cards, &glm_config().unwrap()).unwrap();
    assert!(!glm_off.enable_prefix_cache);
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

/// Each snapshot slot costs the bottleneck stage (stage 0: eight KDA layers of 4 341 760 B state each,
/// 34 734 080 B) about 1 878 blocks of its 18 496 B (two INT8 MLA layers), 30 000 tokens of the pool:
/// the numbers the planner trades context against. The FP16 cache (34 816 B blocks, 998 blocks per
/// slot) held 27 354 blocks without slots. The six-bit expert scales took 105.75 MiB off each of the
/// 7 MoE layers of stage 0 (740.25 MiB, 41 966 blocks of 18 496 B): 59 228 + 41 966 = 101 194 blocks
/// without slots, the cost of a slot is unchanged.
#[test]
fn glm_snapshot_slots_cost_about_nineteen_hundred_blocks_each_on_five_cards() {
    let blocks: Vec<usize> = (0..=4).map(blocks_with_slots).collect();
    assert_eq!(blocks, vec![101_194, 99_316, 97_438, 95_560, 93_682]);
}

/// The context request comes first; the memory it leaves becomes snapshot slots (at most the
/// shared cap of 16), and without a request the model's own context is kept and the rest is slots.
/// The INT8 cache doubled the blocks, and the six-bit expert scales gave the stages back 740 MiB
/// (stage 0 holds 101 194 blocks without slots, 59 228 before), so the cap is reached up to about
/// 1 150 000 tokens; the requests below it are the ones the slots are not capped at. Each slot costs
/// 1 878 blocks (`glm_snapshot_slots_cost_about_nineteen_hundred_blocks_each_on_five_cards`).
#[test]
fn glm_snapshot_slots_are_what_the_requested_context_leaves() {
    // 1 500 000 tokens need 93 751 blocks: three slots fit (95 540), the fourth (93 662) would not.
    let at_1500k = five_card_plan(1_500_000, 1, true).unwrap();
    assert_eq!(slots_blocks_context(&at_1500k), (3, 95_540, 1_500_000));
    // 1 400 000 tokens need 87 501 blocks: seven slots fit (88 030), the eighth (86 152) would not.
    let at_1400k = five_card_plan(1_400_000, 1, true).unwrap();
    assert_eq!(slots_blocks_context(&at_1400k), (7, 88_030, 1_400_000));
    // 1 200 000 tokens need 75 001 blocks: thirteen slots fit (76 765), the fourteenth (74 887)
    // would not.
    let at_1200k = five_card_plan(1_200_000, 1, true).unwrap();
    assert_eq!(slots_blocks_context(&at_1200k), (13, 76_765, 1_200_000));
    // 1 100 000 tokens need 68 751 blocks: the memory beyond them (2 382 blocks) would hold more
    // than one slot, but the cap of sixteen slots is reached, which are reserved (71 133 blocks).
    let at_1100k = five_card_plan(1_100_000, 1, true).unwrap();
    assert_eq!(slots_blocks_context(&at_1100k), (16, 71_133, 1_100_000));
    // The fixture's model holds 262 144 tokens: the three default slots are reserved first, the
    // rest of the memory beyond that context becomes slots up to the cap.
    let auto = five_card_plan(0, 1, true).unwrap();
    assert_eq!(slots_blocks_context(&auto), (16, 71_144, 262_144));
    assert!(auto.pp_stages.as_ref().unwrap().prefix_slots >= crate::DEFAULT_PREFIX_SNAPSHOT_SLOTS);
    // Without prefix cache the stages keep all the memory as blocks and have no slots.
    let off = five_card_plan(0, 1, false).unwrap();
    assert_eq!(slots_blocks_context(&off), (0, 101_191, 262_144));
}

/// A context the pool cannot hold even with one snapshot slot per sequence fails at planning. With
/// one slot the pool holds up to 1 731 232 tokens (108 202 blocks; the plan then halves the chunk to
/// 512), so 1 750 000 tokens fail, while the cache-less plan keeps 110 081 blocks for them (its own
/// ceiling is 1 761 264 tokens). Four sequences need four slots: the ceiling is 1 549 936 tokens, and
/// 1 600 000 fit without the cache (104 383 blocks). Before the six-bit expert scales the ceilings
/// were 1 059 904 and 879 072 tokens.
#[test]
fn glm_context_beyond_the_floor_of_one_slot_per_sequence_fails_loudly() {
    let error = five_card_plan(1_750_000, 1, true).unwrap_err().to_string();
    assert!(
        error.contains("requested max_context=1750000 exceeds maximum possible GPU KV capacity"),
        "{error}"
    );
    assert!(error.contains("1731232 tokens"), "{error}");
    assert!(five_card_plan(1_750_000, 1, false).is_ok());
    // Four sequences need four slots; the same request fits without the cache's slots.
    assert!(five_card_plan(1_600_000, 4, true).is_err());
    assert!(five_card_plan(1_600_000, 4, false).is_ok());
}

/// Every stage reserves exactly its KDA layers' snapshots; nothing else changes.
#[test]
fn glm_snapshot_slots_cost_the_stages_exactly_their_kda_state() {
    let cfg = glm_config().unwrap();
    // 1 500 000 tokens leave room for exactly the three default slots (see above).
    let on = five_card_plan(1_500_000, 1, true).unwrap();
    let off = five_card_plan(1_500_000, 1, false).unwrap();
    let (pp_on, pp_off) = (
        on.pp_stages.as_ref().unwrap(),
        off.pp_stages.as_ref().unwrap(),
    );
    assert_eq!(pp_on.layer_counts(), pp_off.layer_counts());
    assert_eq!(pp_on.prefix_slots, 3);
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
    assert!(on.manifest_string().contains("true (3 snapshot slots)"));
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

/// The floor of one snapshot slot per sequence cannot exceed what a pool holds: the planner refuses
/// the request instead of planning slots the pool then cuts back to its limit.
#[test]
fn glm_floor_of_one_slot_per_sequence_must_fit_the_pool_limit() {
    let error = five_card_plan(0, crate::MAX_PREFIX_POOL_SLOTS + 1, true)
        .unwrap_err()
        .to_string();
    assert!(error.contains("slots a pool holds"), "{error}");
    // Without the prefix cache no snapshot slot is asked for.
    let cacheless = five_card_plan(0, crate::MAX_PREFIX_POOL_SLOTS + 1, false);
    assert!(
        cacheless.is_ok()
            || !cacheless
                .unwrap_err()
                .to_string()
                .contains("slots a pool holds")
    );
}
