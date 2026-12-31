// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Tests of the prefix cache in the pipeline plan: what the GLM-5.3 KDA snapshot
// slots cost each stage and how many the planner keeps.

use anyhow::Result;

use super::*;
use crate::fixtures::{glm_config, pp_config, rtx8000, v100};
use crate::glm_budget;
use crate::glm_weights::GlmWeightLayout;
use crate::plan::SM70ExecutionPlan;

const MIB: u64 = 1024 * 1024;

#[test]
fn glm_plan_keeps_the_prefix_cache_and_pays_for_it_in_blocks() {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        // The five cards mix Volta and Turing; the test library serves one architecture.
        strict_plan: false,
        ..pp_config(&cards).unwrap()
    };
    assert!(config.enable_prefix_cache);
    let glm = SM70ExecutionPlan::resolve(&config, &cards, &glm_config().unwrap()).unwrap();
    assert!(glm.enable_prefix_cache);
    assert!(glm.prefix_state.l1_gpu_slots >= config.max_concurrency);

    let off = EngineConfig {
        enable_prefix_cache: false,
        ..config.clone()
    };
    let glm_off = SM70ExecutionPlan::resolve(&off, &cards, &glm_config().unwrap()).unwrap();
    assert!(!glm_off.enable_prefix_cache);
    assert_eq!(glm_off.prefix_state.l1_gpu_slots, 0);
    // The snapshots cost the stages memory, which the cache-less plan keeps as KV blocks.
    assert!(
        glm_off.pp_stages.as_ref().unwrap().num_kv_blocks()
            > glm.pp_stages.as_ref().unwrap().num_kv_blocks()
    );
}

/// Without prefix cache there are no snapshot slots and the stage budgets only the sequences.
#[test]
fn glm_stage_budget_has_no_snapshots_without_prefix_cache() {
    let cfg = glm_config().unwrap();
    let config = EngineConfig {
        max_concurrency: 4,
        ..pp_config(&[v100(0), v100(1)]).unwrap()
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
            &GlmWeightLayout::new(&cfg, 1).unwrap(),
            (crate::accel::SpecAccelPolicy::None, 0),
            None,
            1,
            4096,
            prefix_slots,
            share,
            32768 * MIB,
            32495 * MIB,
        )
    };
    let slot_bytes = 2 * glm_budget::mla_slot_bytes(&cfg, 0)
        + 5 * glm_budget::kda_slot_bytes(&cfg, cfg.linear_num_value_heads);
    assert_eq!(budget_with(0).gdn_state_bytes, 5 * slot_bytes);
    assert_eq!(
        budget_with(3).gdn_state_bytes,
        5 * slot_bytes + 3 * 5 * glm_budget::kda_slot_bytes(&cfg, cfg.linear_num_value_heads)
    );
}

/// Plan of GLM-5.3 on five cards (three V100, two RTX 8000; `--prefill-chunk 1024`, embedding in host RAM) with
/// `max_context` requested (`0` = auto) and the prefix cache on or off.
fn five_card_plan(
    max_context: usize,
    max_concurrency: usize,
    enable_prefix_cache: bool,
) -> Result<SM70ExecutionPlan> {
    let config = five_card_config(max_context, max_concurrency, enable_prefix_cache);
    SM70ExecutionPlan::resolve(&config, &five_cards(), &glm_config().unwrap())
}

fn five_card_config(
    max_context: usize,
    max_concurrency: usize,
    enable_prefix_cache: bool,
) -> EngineConfig {
    EngineConfig {
        max_concurrency,
        prefill_chunk: 1024,
        gpu_memory_util: 0.97,
        strict_plan: false,
        max_context,
        host_memory: crate::config::HostMemory {
            embed_on_host: true,
            ..Default::default()
        },
        enable_prefix_cache,
        ..pp_config(&five_cards()).unwrap()
    }
}

fn five_cards() -> [DeviceInfo; 5] {
    [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)]
}

/// What a plan reports about its snapshot slots: (slots, shared blocks, context in tokens).
fn slots_blocks_context(plan: &SM70ExecutionPlan) -> (usize, usize, usize) {
    let pp = plan.pp_stages.as_ref().unwrap();
    (
        plan.prefix_state.l1_gpu_slots,
        pp.num_kv_blocks(),
        plan.max_context,
    )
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
        ..pp_config(&cards).unwrap()
    };
    let selected: Vec<&DeviceInfo> = cards.iter().collect();
    let (plan, _, _) = plan_stages(
        &config,
        &cfg,
        (crate::accel::SpecAccelPolicy::None, 0),
        None,
        1,
        1024,
        crate::DEFAULT_PREFIX_STATE_VRAM_RATIO,
        None,
        &stage_cards(&config, &selected),
        slots,
    )
    .unwrap();
    plan.num_kv_blocks()
}

/// Each snapshot slot costs the bottleneck stage its KDA layers' state, 1 878 blocks (30 048
/// tokens) of the pool: the numbers the planner trades context against.
#[test]
fn glm_snapshot_slots_cost_the_same_blocks_each_on_five_cards() {
    let blocks: Vec<usize> = (0..=4).map(blocks_with_slots).collect();
    assert_eq!(blocks, vec![131_704, 129_826, 127_948, 126_070, 124_193]);
}

/// The context request comes first; the memory it leaves becomes snapshot slots (at most the
/// shared cap), and without a request the model's own context is kept and the rest is slots.
#[test]
fn glm_snapshot_slots_are_what_the_requested_context_leaves() {
    // 1 970 000 tokens need 123 126 blocks: four slots fit (124 193), the fifth (122 315) would not.
    let at_1970k = five_card_plan(1_970_000, 1, true).unwrap();
    assert_eq!(slots_blocks_context(&at_1970k), (4, 124_193, 1_970_000));
    // 2 060 000 tokens need 128 751 blocks: one slot fits (129 826), the floor for one sequence.
    let at_2060k = five_card_plan(2_060_000, 1, true).unwrap();
    assert_eq!(slots_blocks_context(&at_2060k), (1, 129_826, 2_060_000));
    // Without a request the context is the model's, 1 048 576 tokens (65 536 blocks and the
    // padding block): even 16 slots, the shared cap, leave more blocks than that.
    let auto = five_card_plan(0, 1, true).unwrap();
    assert_eq!(slots_blocks_context(&auto), (16, 101_657, 1_048_576));
    // Without prefix cache the stages keep all the memory as blocks and have no slots.
    let off = five_card_plan(0, 1, false).unwrap();
    assert_eq!(slots_blocks_context(&off), (0, 131_704, 1_048_576));
}

/// A context the pool cannot hold even with one snapshot slot per sequence stays unmet by the
/// planner (it keeps the floor of one slot) and is rejected by the plan's capacity check, which
/// `strict_plan` turns into an error (the tests plan mixed cards, so they run without it). The
/// smallest prefill chunk is set, because the concurrency search would otherwise halve the chunk
/// to win blocks back for the request.
#[test]
fn glm_context_beyond_the_floor_of_one_slot_per_sequence_stays_unmet() {
    let at_smallest_chunk = |max_context: usize, enable_prefix_cache: bool| {
        let config = EngineConfig {
            prefill_chunk: 512,
            ..five_card_config(max_context, 1, enable_prefix_cache)
        };
        SM70ExecutionPlan::resolve(&config, &five_cards(), &glm_config().unwrap()).unwrap()
    };
    // The request that exactly fills the cache-less pool.
    let blocks_without_cache = at_smallest_chunk(0, false)
        .pp_stages
        .as_ref()
        .unwrap()
        .num_kv_blocks();
    let request = (blocks_without_cache - 1) * 16;
    let needed = crate::capacity::blocks_for_context(request, 16);
    assert_eq!(needed, blocks_without_cache);

    let off = at_smallest_chunk(request, false);
    assert!(off.pp_stages.as_ref().unwrap().num_kv_blocks() >= needed);
    let on = at_smallest_chunk(request, true);
    assert_eq!(slots_blocks_context(&on).0, 1);
    assert!(on.pp_stages.as_ref().unwrap().num_kv_blocks() < needed);
}

/// Every stage reserves exactly its KDA layers' snapshots; nothing else changes.
#[test]
fn glm_snapshot_slots_cost_the_stages_exactly_their_kda_state() {
    let cfg = glm_config().unwrap();
    let on = five_card_plan(1_970_000, 1, true).unwrap();
    let pp_on = on.pp_stages.as_ref().unwrap();
    let slots = on.prefix_state.l1_gpu_slots;
    assert_eq!(slots, 4);
    // The same layer split without the slots: only the reserved bytes differ.
    let config = EngineConfig {
        max_concurrency: 1,
        prefill_chunk: 1024,
        gpu_memory_util: 0.97,
        strict_plan: false,
        max_context: 1_970_000,
        host_memory: crate::config::HostMemory {
            embed_on_host: true,
            ..Default::default()
        },
        ..pp_config(&five_cards()).unwrap()
    };
    let cards = five_cards();
    let selected: Vec<&DeviceInfo> = cards.iter().collect();
    let (pp_zero, _, _) = plan_stages(
        &config,
        &cfg,
        (crate::accel::SpecAccelPolicy::None, 0),
        None,
        1,
        1024,
        crate::DEFAULT_PREFIX_STATE_VRAM_RATIO,
        None,
        &stage_cards(&config, &selected),
        0,
    )
    .unwrap();
    assert_eq!(pp_on.layer_counts(), pp_zero.layer_counts());
    for (with, without) in pp_on.stages.iter().zip(&pp_zero.stages) {
        let kinds = &cfg.layer_types[with.first_layer..with.first_layer + with.num_layers];
        let kda_layers = kinds
            .iter()
            .filter(|kind| **kind != crate::model_config::LayerKind::MlaAttention)
            .count() as u64;
        assert_eq!(
            with.reserved_bytes - without.reserved_bytes,
            slots as u64
                * kda_layers
                * glm_budget::kda_slot_bytes(&cfg, cfg.linear_num_value_heads),
            "stage {}",
            with.stage
        );
    }
}

/// The plan of the stages on `count` V100 with `prefix_slots` snapshot slots.
fn plan_on_v100(count: i32, prefix_slots: usize) -> Result<(PpStagePlan, VramBudget, usize)> {
    let cfg = glm_config().unwrap();
    let cards: Vec<DeviceInfo> = (0..count).map(v100).collect();
    let config = EngineConfig {
        max_concurrency: 1,
        gpu_memory_util: 0.97,
        ..pp_config(&cards).unwrap()
    };
    let selected: Vec<&DeviceInfo> = cards.iter().collect();
    plan_stages(
        &config,
        &cfg,
        (crate::accel::SpecAccelPolicy::None, 0),
        None,
        1,
        1024,
        crate::DEFAULT_PREFIX_STATE_VRAM_RATIO,
        None,
        &stage_cards(&config, &selected),
        prefix_slots,
    )
}

/// A stage that holds no KDA layer has no snapshot slots, and the engine takes the smallest slot
/// count over the stages. The split therefore keeps a KDA layer on every stage.
#[test]
fn glm_split_keeps_a_kda_layer_on_every_stage_with_the_prefix_cache() {
    let cfg = glm_config().unwrap();
    // The split without snapshots leaves one of 22 stages with a single MLA layer.
    let kda_on = |plan: &PpStagePlan| {
        plan.stages.iter().all(|stage| {
            cfg.layer_types[stage.first_layer..stage.first_layer + stage.num_layers]
                .contains(&LayerKind::KdaAttention)
        })
    };
    assert!(!kda_on(&plan_on_v100(22, 0).unwrap().0));
    assert!(kda_on(&plan_on_v100(22, 1).unwrap().0));
}

/// 45 layers with 34 KDA layers cannot give each of 40 stages one: the planner refuses the split
/// instead of leaving the cache off.
#[test]
fn glm_stage_without_a_kda_layer_fails_loudly_with_the_prefix_cache() {
    let error = plan_on_v100(40, 1).unwrap_err().to_string();
    assert!(error.contains("holds no KDA layer"), "{error}");
    plan_on_v100(40, 0).unwrap();
}

#[test]
fn glm_drafter_with_the_prefix_cache_needs_blocks_of_whole_ring_pages() {
    let cards = five_cards();
    let drafter = crate::glm_drafter_budget_tests::drafter_cut_for(2);
    let config = EngineConfig {
        block_size: 8,
        ..five_card_config(0, 1, true)
    };
    let selected: Vec<&DeviceInfo> = cards.iter().collect();
    let error = plan_pp_stages(
        &config,
        &glm_config().unwrap(),
        (crate::accel::SpecAccelPolicy::None, 0),
        Some(drafter.for_run(1, 6).unwrap()),
        1,
        1024,
        crate::DEFAULT_PREFIX_STATE_VRAM_RATIO,
        None,
        &stage_cards(&config, &selected),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("multiple of 16 tokens"), "{error}");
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
    // Without it the request is priced as it is: the state of 257 sequences alone does not fit
    // beside the weights of a stage, so the plan fails for the memory and not for the slots.
    let error = cacheless.unwrap_err().to_string();
    assert!(error.contains("insufficient VRAM"), "{error}");
}
