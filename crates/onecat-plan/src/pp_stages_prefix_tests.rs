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
            crate::spec_drafter::SpecBudget::new(crate::accel::SpecAccelPolicy::None, 0),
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
        crate::spec_drafter::SpecBudget::new(crate::accel::SpecAccelPolicy::None, 0),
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
/// without slots, the cost of a slot is unchanged. The stage scratch sharing memory by the steps of
/// its kernels (`glm_scratch_steps.rs`) gave the stage 8 182 blocks more: 109 376 without slots.
#[test]
fn glm_snapshot_slots_cost_about_nineteen_hundred_blocks_each_on_five_cards() {
    let blocks: Vec<usize> = (0..=4).map(blocks_with_slots).collect();
    assert_eq!(blocks, vec![109_376, 107_499, 105_621, 103_743, 101_865]);
}

/// The context request comes first; the memory it leaves becomes snapshot slots (at most the
/// shared cap of 16), and without a request the model's own context is kept and the rest is slots.
/// The INT8 cache doubled the blocks, and the six-bit expert scales gave the stages back 740 MiB
/// (stage 0 held 101 194 blocks without slots, 59 228 before), and the shared stage scratch
/// (`glm_scratch_steps.rs`) 109 376: the cap is reached up to about 1 300 000 tokens, the requests
/// above it are the ones the slots are not capped at. Each slot costs
/// 1 878 blocks (`glm_snapshot_slots_cost_about_nineteen_hundred_blocks_each_on_five_cards`).
#[test]
fn glm_snapshot_slots_are_what_the_requested_context_leaves() {
    // 1 500 000 tokens need 93 751 blocks: eight slots fit (94 353), the ninth would not.
    let at_1500k = five_card_plan(1_500_000, 1, true).unwrap();
    assert_eq!(slots_blocks_context(&at_1500k), (8, 94_353, 1_500_000));
    // 1 400 000 tokens need 87 501 blocks: eleven slots fit (88 719), the twelfth would not.
    let at_1400k = five_card_plan(1_400_000, 1, true).unwrap();
    assert_eq!(slots_blocks_context(&at_1400k), (11, 88_719, 1_400_000));
    // 1 300 000 tokens need 81 251 blocks: fourteen slots fit (83 086).
    let at_1300k = five_card_plan(1_300_000, 1, true).unwrap();
    assert_eq!(slots_blocks_context(&at_1300k), (14, 83_086, 1_300_000));
    // 1 200 000 tokens need 75 001 blocks: the memory beyond them would hold more than sixteen
    // slots, but the cap is reached, which are reserved (79 330 blocks).
    let at_1200k = five_card_plan(1_200_000, 1, true).unwrap();
    assert_eq!(slots_blocks_context(&at_1200k), (16, 79_330, 1_200_000));
    // The fixture's model holds 262 144 tokens: the three default slots are reserved first, the
    // rest of the memory beyond that context becomes slots up to the cap.
    let auto = five_card_plan(0, 1, true).unwrap();
    assert_eq!(slots_blocks_context(&auto), (16, 79_330, 262_144));
    assert!(auto.pp_stages.as_ref().unwrap().prefix_slots >= crate::DEFAULT_PREFIX_SNAPSHOT_SLOTS);
    // Without prefix cache the stages keep all the memory as blocks and have no slots.
    let off = five_card_plan(0, 1, false).unwrap();
    assert_eq!(slots_blocks_context(&off), (0, 109_376, 262_144));
}

/// A context the pool cannot hold even with one snapshot slot per sequence fails at planning. With
/// one slot the pool holds up to 1 829 744 tokens (114 359 blocks), so 1 900 000 tokens fail, while
/// the cache-less plan keeps 116 237 blocks for 1 850 000 (its own ceiling is 1 859 792 tokens).
/// Four sequences need four slots: 1 600 000 tokens still fit with them, 1 700 000 do not and fit
/// without the cache (110 604 blocks). Before the stage scratch shared memory by kernel steps
/// (`glm_scratch_steps.rs`) the ceilings were 1 731 232 and 1 549 936 tokens.
#[test]
fn glm_context_beyond_the_floor_of_one_slot_per_sequence_fails_loudly() {
    let error = five_card_plan(1_900_000, 1, true).unwrap_err().to_string();
    assert!(
        error.contains("requested max_context=1900000 exceeds maximum possible GPU KV capacity"),
        "{error}"
    );
    assert!(error.contains("1829744 tokens"), "{error}");
    assert!(five_card_plan(1_850_000, 1, false).is_ok());
    // Four sequences need four slots; the same request fits without the cache's slots.
    assert!(five_card_plan(1_600_000, 4, true).is_ok());
    assert!(five_card_plan(1_700_000, 4, true).is_err());
    assert!(five_card_plan(1_700_000, 4, false).is_ok());
}

/// Every stage reserves exactly its KDA layers' snapshots; nothing else changes.
#[test]
fn glm_snapshot_slots_cost_the_stages_exactly_their_kda_state() {
    let cfg = glm_config().unwrap();
    // 1 600 000 tokens leave room for four slots, at the same chunk with and without the cache.
    let on = five_card_plan(1_600_000, 1, true).unwrap();
    let off = five_card_plan(1_600_000, 1, false).unwrap();
    let (pp_on, pp_off) = (
        on.pp_stages.as_ref().unwrap(),
        off.pp_stages.as_ref().unwrap(),
    );
    assert_eq!(pp_on.layer_counts(), pp_off.layer_counts());
    assert_eq!(on.prefill_chunk, off.prefill_chunk);
    assert_eq!(pp_on.prefix_slots, 4);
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
    assert!(on.manifest_string().contains("true (4 snapshot slots)"));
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
            crate::spec_drafter::SpecBudget::new(crate::accel::SpecAccelPolicy::None, 0),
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
