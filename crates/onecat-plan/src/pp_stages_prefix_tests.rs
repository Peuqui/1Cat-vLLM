// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Tests of the prefix cache in the pipeline plan: what the GLM-5.3 KDA snapshot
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
        ..pp_config(&cards)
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
            SpecBudget::new(crate::accel::SpecAccelPolicy::None, 0),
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
        ..pp_config(&five_cards())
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
        ..pp_config(&cards)
    };
    let selected: Vec<&DeviceInfo> = cards.iter().collect();
    let (plan, _, _) = plan_stages(
        &config,
        &cfg,
        Some(&GlmWeightLayout::new(&cfg).unwrap()),
        SpecBudget::new(crate::accel::SpecAccelPolicy::None, 0),
        1,
        1024,
        crate::DEFAULT_PREFIX_STATE_VRAM_RATIO,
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
    assert_eq!(blocks, vec![114_470, 112_592, 110_714, 108_836, 106_958]);
}

/// The context request comes first; the memory it leaves becomes snapshot slots (at most the
/// shared cap), and without a request the model's own context is kept and the rest is slots.
#[test]
fn glm_snapshot_slots_are_what_the_requested_context_leaves() {
    // 1 700 000 tokens need 106 251 blocks: four slots fit (106 958), the fifth (105 080) would not.
    let at_1700k = five_card_plan(1_700_000, 1, true).unwrap();
    assert_eq!(slots_blocks_context(&at_1700k), (4, 106_958, 1_700_000));
    // 1 800 000 tokens need 112 501 blocks: one slot fits (112 592), the floor for one sequence.
    let at_1800k = five_card_plan(1_800_000, 1, true).unwrap();
    assert_eq!(slots_blocks_context(&at_1800k), (1, 112_592, 1_800_000));
    // The fixture's model holds 262 144 tokens: three slots are reserved first, and the memory
    // beyond that context becomes more slots, up to the shared cap.
    let auto = five_card_plan(0, 1, true).unwrap();
    assert_eq!(slots_blocks_context(&auto), (16, 84_423, 262_144));
    // Without prefix cache the stages keep all the memory as blocks and have no slots.
    let off = five_card_plan(0, 1, false).unwrap();
    assert_eq!(slots_blocks_context(&off), (0, 114_470, 262_144));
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
    let on = five_card_plan(1_700_000, 1, true).unwrap();
    let pp_on = on.pp_stages.as_ref().unwrap();
    let slots = on.prefix_state.l1_gpu_slots;
    assert_eq!(slots, 4);
    // The same layer split without the slots: only the reserved bytes differ.
    let config = EngineConfig {
        max_concurrency: 1,
        prefill_chunk: 1024,
        gpu_memory_util: 0.97,
        strict_plan: false,
        max_context: 1_700_000,
        host_memory: crate::config::HostMemory {
            embed_on_host: true,
            ..Default::default()
        },
        ..pp_config(&five_cards())
    };
    let cards = five_cards();
    let selected: Vec<&DeviceInfo> = cards.iter().collect();
    let (pp_zero, _, _) = plan_stages(
        &config,
        &cfg,
        Some(&GlmWeightLayout::new(&cfg).unwrap()),
        SpecBudget::new(crate::accel::SpecAccelPolicy::None, 0),
        1,
        1024,
        crate::DEFAULT_PREFIX_STATE_VRAM_RATIO,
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
            slots as u64 * kda_layers * glm_budget::kda_slot_bytes(&cfg),
            "stage {}",
            with.stage
        );
    }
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
            SpecBudget::new(crate::accel::SpecAccelPolicy::None, 0),
            1,
            1024,
            crate::DEFAULT_PREFIX_STATE_VRAM_RATIO,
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
    // Without the prefix cache no snapshot slot is asked for. The cards are four times as large,
    // so that the KV cache and states of that many sequences fit and nothing else refuses them.
    let large = five_cards().map(|mut card| {
        card.total_vram_bytes *= 4;
        card.free_vram_bytes = card.free_vram_bytes.map(|bytes| bytes * 4);
        card
    });
    let config = five_card_config(0, crate::MAX_PREFIX_POOL_SLOTS + 1, false);
    SM70ExecutionPlan::resolve(&config, &large, &glm_config().unwrap()).unwrap();
}

/// Fake plans `(slots, blocks)`: counts above 40 split a stage off without KDA layer.
fn split_without_kda_above_40(slots: usize) -> anyhow::Result<(usize, usize)> {
    if slots > 40 {
        return Err(super::StageWithoutKda {
            stage: 1,
            first_layer: 3,
            end: 4,
        }
        .into());
    }
    Ok((slots, 1000 - slots))
}

#[test]
fn a_slot_count_without_kda_stage_is_no_candidate_of_the_search() {
    let search = |wanted: usize, requested: Option<usize>| {
        super::most_snapshot_slots(
            4,
            wanted,
            256,
            requested,
            100_000,
            |plan: &(usize, usize)| plan.1,
            split_without_kda_above_40,
        )
    };
    // With a requested context: the largest count that has a KDA layer on every stage.
    assert_eq!(search(64, Some(100)).unwrap(), (40, 960));
    // Without one and `wanted` itself unusable, the context of the floor is kept.
    assert_eq!(search(64, None).unwrap(), (4, 996));
}

#[test]
fn the_slot_search_passes_other_errors_on() {
    let error = super::most_snapshot_slots(
        4,
        64,
        256,
        Some(100),
        100_000,
        |&blocks: &usize| blocks,
        |slots| {
            anyhow::ensure!(slots <= 40, "out of memory");
            Ok(500)
        },
    )
    .unwrap_err();
    assert!(error.to_string().contains("out of memory"), "{error}");
}
