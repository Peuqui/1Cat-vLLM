// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Tests of the pipeline layer split: optimality of the search, equality with the
// even split on equal cards, and the GLM-5.3 plan on mixed V100 / RTX cards.

use super::*;
use crate::fixtures::{deepseek_config, device, glm_config, pp_config, rtx8000, v100};
use crate::glm_budget;
use crate::glm_scratch::{
    GlmScratchDims, GlmStageLayers, IndexerOwned, glm_head_scratch_bytes, glm_stage_scratch_bytes,
};
use crate::plan::SM70ExecutionPlan;

const MIB: u64 = 1024 * 1024;

/// Snapshot slots the stage-budget tests give a stage.
const SNAPSHOT_SLOTS: usize = 6;

/// The owned-block lists the GLM tests size the stage scratch with: four sequences of the default
/// context, like `glm_stage` and the pp=5 config.
fn test_owned() -> IndexerOwned {
    let config = EngineConfig::default();
    glm_budget::glm_indexer_owned(4, config.max_context, config.block_size)
}

/// Deterministic pseudo-random numbers (LCG), so failures reproduce.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self, bound: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % bound
    }
}

/// Stage model of the search tests: weights and KV bytes per layer, a fixed cost on the first
/// (embedding) and last (head) stage, and the free bytes of each stage's card.
struct ToyPipeline {
    weight: Vec<u64>,
    kv_per_block: Vec<u64>,
    first_fixed: u64,
    last_fixed: u64,
    card: Vec<u64>,
}

impl ToyPipeline {
    fn blocks(&self, first: usize, count: usize, stage: usize) -> usize {
        let range = first..first + count;
        let mut fixed = 0;
        if stage == 0 {
            fixed += self.first_fixed;
        }
        if stage + 1 == self.card.len() {
            fixed += self.last_fixed;
        }
        let used: u64 = self.weight[range.clone()].iter().sum::<u64>() + fixed;
        let kv: u64 = self.kv_per_block[range].iter().sum();
        self.card[stage]
            .saturating_sub(used)
            .checked_div(kv)
            .unwrap_or(u64::MAX) as usize
    }

    fn min_blocks(&self, counts: &[usize]) -> usize {
        let mut first = 0;
        counts
            .iter()
            .enumerate()
            .map(|(stage, &n)| {
                let blocks = self.blocks(first, n, stage);
                first += n;
                blocks
            })
            .min()
            .unwrap_or(0)
    }
}

fn all_splits(layers: usize, stages: usize) -> Vec<Vec<usize>> {
    if stages == 1 {
        return vec![vec![layers]];
    }
    (1..=layers - (stages - 1))
        .flat_map(|head| {
            all_splits(layers - head, stages - 1)
                .into_iter()
                .map(move |mut tail| {
                    tail.insert(0, head);
                    tail
                })
        })
        .collect()
}

#[test]
fn layer_split_matches_the_brute_force_optimum_on_random_pipelines() {
    let mut rng = Lcg(7);
    for case in 0..300 {
        let stages = 2 + rng.next(4) as usize;
        let layers = stages + rng.next(9) as usize;
        let pipeline = ToyPipeline {
            weight: (0..layers).map(|_| 50 + rng.next(400)).collect(),
            kv_per_block: (0..layers).map(|_| rng.next(5)).collect(),
            first_fixed: rng.next(300),
            last_fixed: rng.next(300),
            card: (0..stages).map(|_| 600 + rng.next(2500)).collect(),
        };
        let found = optimal_layer_split(layers, stages, &|f, n, s| pipeline.blocks(f, n, s))
            .expect("enough layers for every stage");
        assert_eq!(found.iter().sum::<usize>(), layers, "case {case}");
        assert!(found.iter().all(|&n| n > 0), "case {case}: {found:?}");
        let best = all_splits(layers, stages)
            .iter()
            .map(|counts| pipeline.min_blocks(counts))
            .max()
            .unwrap();
        assert_eq!(pipeline.min_blocks(&found), best, "case {case}: {found:?}");
    }
}

#[test]
fn layer_split_needs_a_layer_per_stage() {
    assert!(optimal_layer_split(3, 4, &|_, _, _| 1).is_none());
    assert!(optimal_layer_split(4, 0, &|_, _, _| 1).is_none());
}

#[test]
fn equal_stages_get_an_even_split_when_blocks_do_not_depend_on_the_layer() {
    // Every split reaches the same count, so balancing must land on the even one.
    let split = optimal_layer_split(40, 4, &|_, _, _| 100).unwrap();
    assert_eq!(split, vec![10, 10, 10, 10]);
    let split = optimal_layer_split(45, 5, &|_, _, _| 100).unwrap();
    assert_eq!(split, vec![9, 9, 9, 9, 9]);
}

#[test]
fn deepseek_on_equal_cards_keeps_todays_even_split_and_block_count() {
    // Block counts of the single-rank estimate (weights / pp on every stage) before the stage
    // planner existed: 80 GiB cards, 40 layers.
    for (stages, blocks_before, even) in [(4usize, 1_660_736usize, 10usize), (5, 2_654_934, 8)] {
        let cards: Vec<DeviceInfo> = (0..stages as i32)
            .map(|id| device(id, 0, 81920, 80896, "80 GiB card"))
            .collect();
        let plan =
            SM70ExecutionPlan::resolve(&pp_config(&cards), &cards, &deepseek_config().unwrap())
                .unwrap();
        let pp = plan.pp_stages.expect("pipeline plan");
        assert_eq!(pp.layer_counts(), vec![even; stages]);
        assert!(
            plan.vram.num_kv_blocks >= blocks_before,
            "{} < {blocks_before}",
            plan.vram.num_kv_blocks
        );
        assert_eq!(plan.vram.num_kv_blocks, pp.num_kv_blocks());
    }
}

#[test]
fn glm_kv_and_state_bytes_follow_the_cache_layouts() {
    let cfg = glm_config().unwrap();
    // Latent 512 x INT8 and 8 FP32 scales per token, plus one 128-wide INT8 pooled key with 2
    // scales per 4 tokens (544 B per block of 4 tokens).
    assert_eq!(
        glm_budget::mla_kv_bytes_per_block(&cfg, 16),
        16 * (512 + 8 * 4) + 4 * (128 + 2 * 4)
    );
    // Key and gate ring of the indexer: (pool 4 + k) rounded up to a multiple of 4 tokens.
    assert_eq!(glm_budget::mla_slot_bytes(&cfg, 0), 2 * 4 * 128 * 2);
    assert_eq!(glm_budget::mla_slot_bytes(&cfg, 5), 2 * 12 * 128 * 2);
    // KDA: conv history 3 x (64 x 128) x 3 columns FP16, delta-rule matrices 64 x 128 x 128 FP32.
    assert_eq!(
        glm_budget::kda_slot_bytes(&cfg),
        3 * 64 * 128 * 3 * 2 + 64 * 128 * 128 * 4
    );
    // Verify recordings of 1 + 6 tokens: two sides of k | g | beta and one of v for the delta
    // rule, the pre-convolution inputs of all 3 x 8192 channels; nothing without speculation.
    assert_eq!(glm_budget::kda_replay_slot_bytes(&cfg, 0), 0);
    assert_eq!(
        glm_budget::kda_replay_slot_bytes(&cfg, 6),
        (2 * 7 * (2 * 8192 + 64) + 7 * 8192) * 2 + 7 * 3 * 8192 * 2
    );
}

#[test]
fn glm_pp5_on_three_v100_then_two_rtx_balances_layers_by_card_memory() {
    // Peuqui's order: the three 32 GiB V100 are stages 0..3, the two 48 GiB RTX stages 3 and 4.
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    // Without prefix cache: the numbers below are the layer split and the scratch arena's; what
    // the snapshot slots take from them is `glm_snapshot_slots_cost_the_stages_exactly_...`.
    let config = EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        enable_prefix_cache: false,
        ..pp_config(&cards)
    };
    let plan = SM70ExecutionPlan::resolve(&config, &cards, &glm_config().unwrap()).unwrap();
    let pp = plan.pp_stages.as_ref().expect("pipeline plan");
    // The split maximises the smallest block count; the 48 GiB cards take the most layers.
    assert_eq!(pp.layer_counts(), vec![9, 7, 7, 11, 11]);
    assert_eq!(pp.bottleneck_stage, 4);
    // The six-bit expert scales take 105.75 MiB less per MoE layer (see `glm_int8_budget_tests.rs`),
    // so the stages hold 25 775.80, 27 648.34, 27 644.78, 43 446.88 and 44 070.79 MiB of weights
    // (26 410.30, 28 388.59, 28 385.03, 44 610.13 and 45 234.04 MiB before: 634.5, 740.25, 740.25,
    // 1 163.25 and 1 163.25 MiB less). The layer split stays. At the default chunk of 4096 tokens the
    // bottleneck stage 4 (27 744 B per block) reserves about 1 647 MiB for scratch and state (2 232.51
    // MiB before the scratch buffers shared memory by the steps of their kernels and the GEMM
    // workspaces moved into their phases, `glm_scratch_steps.rs`) and keeps
    // 46 951.88 - 44 070.79 - 1 647 = 1 233.7 MiB for KV: 46 628 blocks (24 512 before). With
    // the FP8 scales it had 522 MiB too little at 4096; the FP16 cache held 5 052 and 8 127 blocks
    // at chunks 1024 and 512. Started at 512 the same plan holds 68 973 blocks.
    assert_eq!(plan.prefill_chunk, 4096);
    assert_eq!(pp.num_kv_blocks(), 46_628);
    let at_512 = SM70ExecutionPlan::resolve(
        &EngineConfig {
            prefill_chunk: 512,
            ..config.clone()
        },
        &cards,
        &glm_config().unwrap(),
    )
    .unwrap();
    assert_eq!(at_512.prefill_chunk, 512);
    assert_eq!(at_512.pp_stages.as_ref().unwrap().num_kv_blocks(), 68_973);
    assert_eq!(plan.vram.num_kv_blocks, pp.num_kv_blocks());
    assert_eq!(pp.stages[4].num_kv_blocks, Some(pp.num_kv_blocks()));
    // The stage cards follow the device list order.
    let devices: Vec<i32> = pp.stages.iter().map(|s| s.device_id).collect();
    assert_eq!(devices, vec![1, 3, 4, 0, 2]);
    // No stage may beat a neighbour holding the same layers on a smaller card.
    assert!(
        pp.stages
            .iter()
            .all(|s| s.num_kv_blocks.is_some_and(|b| b >= 46_628))
    );
    assert!(plan.to_string().contains("s4=GPU2 layers 34..45"));
    assert!(plan.to_string().contains("<- bottleneck"));
}

#[test]
fn glm_stage_without_mla_layer_never_limits_the_block_pool() {
    let cfg = glm_config().unwrap();
    let config = EngineConfig {
        max_concurrency: 4,
        ..pp_config(&[v100(0), v100(1)])
    };
    let budget = glm_budget::glm_stage_budget(
        &config,
        &cfg,
        &crate::glm_weights::GlmWeightLayout::new(&cfg).unwrap(),
        crate::spec_drafter::SpecBudget::new(crate::accel::SpecAccelPolicy::None, 0),
        1,
        4096,
        0,
        StageShare {
            first_layer: 0,
            num_layers: 3,
            is_first: true,
            is_last: false,
        },
        32768 * MIB,
        32495 * MIB,
    );
    // Layers 0..3 are KDA only.
    assert_eq!(budget.kv_block_bytes, 0);
    assert_eq!(budget.num_kv_blocks, usize::MAX);
}

#[test]
fn glm_stage_budget_reserves_the_indexer_score_buffer() {
    let cfg = glm_config().unwrap();
    let config = EngineConfig {
        max_concurrency: 4,
        ..pp_config(&[v100(0), v100(1)])
    };
    let budget = glm_budget::glm_stage_budget(
        &config,
        &cfg,
        &crate::glm_weights::GlmWeightLayout::new(&cfg).unwrap(),
        crate::spec_drafter::SpecBudget::new(crate::accel::SpecAccelPolicy::None, 0),
        1,
        4096,
        0,
        StageShare {
            first_layer: 3,
            num_layers: 4,
            is_first: false,
            is_last: false,
        },
        32768 * MIB,
        32495 * MIB,
    );
    assert!(budget.kv_block_bytes > 0);
    // The score buffer is part of the workspace, so every post-load recount finds it; what the
    // stage leaves unspent is only the block remainder.
    assert!(budget.activation_workspace_bytes >= glm_budget::INDEXER_SCORES_BUDGET_BYTES);
    let spent = budget.estimated_weights_bytes
        + budget.activation_workspace_bytes
        + budget.gdn_state_bytes
        + budget.kv_cache_bytes;
    let unspent = budget.usable_vram_bytes - spent;
    assert!(unspent < budget.kv_block_bytes, "unspent {unspent} B");
}

#[test]
fn indexer_score_rows_follow_the_budget() {
    let budget = glm_budget::INDEXER_SCORES_BUDGET_BYTES;
    // 511088 / 4 pools of 2 B (FP16) per row: 262 rows of 4096 fit 64 MiB.
    let rows = glm_budget::indexer_score_rows(4096, 511088 / 4, budget);
    assert_eq!(rows, 262);
    assert!(rows as u64 * (511088 / 4) as u64 * 2 <= budget);
    // Short contexts score all rows at once; a row wider than the budget still gets one.
    assert_eq!(glm_budget::indexer_score_rows(4096, 2048, budget), 4096);
    assert_eq!(glm_budget::indexer_score_rows(4096, 1 << 30, budget), 1);
}

#[test]
fn a_pack_with_another_layer_split_than_the_plan_is_refused_with_both_ranges() {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        ..pp_config(&cards)
    };
    let plan = SM70ExecutionPlan::resolve(&config, &cards, &glm_config().unwrap()).unwrap();
    let stages = plan.pp_stages.expect("pipeline plan");
    let counts = stages.layer_counts();
    assert_eq!(stages.layer_split().split(',').count(), 5);

    let first = counts[..4].iter().sum::<usize>();
    stages.check_stage_layers(4, &(first..45)).unwrap();

    // The even split a hand-made pack would have: 9 layers per stage.
    let err = stages
        .check_stage_layers(4, &(36..45))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("36..45") && err.contains(&format!("{first}..45")),
        "{err}"
    );
    assert!(err.contains(&stages.layer_split()), "{err}");
    assert!(stages.check_stage_layers(5, &(0..1)).is_err());
}

/// The five Mini cards in boot order (`--devices 1,3,4,0,2`): three V100, then two RTX 8000.
fn mini_cards() -> [DeviceInfo; 5] {
    [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)]
}

fn mini_stage_config(cards: &[DeviceInfo], pp_stage: usize) -> EngineConfig {
    EngineConfig {
        pp_stage,
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        ..pp_config(cards)
    }
}

#[test]
fn each_stage_runs_on_its_own_card_of_the_full_device_list() {
    let cards = mini_cards();
    let expected = [[1], [3], [4], [0], [2]];
    for (stage, own) in expected.iter().enumerate() {
        let config = mini_stage_config(&cards, stage);
        assert!(config.lists_all_stages());
        assert_eq!(config.stage_devices().unwrap(), own, "stage {stage}");
    }
}

#[test]
fn all_stages_plan_the_same_split_and_budget_each_stage_by_its_own_card() {
    let cards = mini_cards();
    let model = glm_config().unwrap();
    let plans: Vec<SM70ExecutionPlan> = (0..5)
        .map(|stage| {
            SM70ExecutionPlan::resolve(&mini_stage_config(&cards, stage), &cards, &model).unwrap()
        })
        .collect();

    let first = plans[0].pp_stages.as_ref().unwrap();
    for plan in &plans {
        // The plan names every stage's card, whichever stage plans it ...
        assert_eq!(plan.devices, vec![1, 3, 4, 0, 2]);
        // ... and all stages come to one layer split and block budget.
        let stages = plan.pp_stages.as_ref().unwrap();
        assert_eq!(stages.layer_split(), first.layer_split());
        assert_eq!(plan.vram.num_kv_blocks, plans[0].vram.num_kv_blocks);
    }
    // Stage 3 and 4 are budgeted on the 48 GiB RTX cards, not on the 32 GiB card 1 of the list.
    for (stage, planned) in first.stages.iter().enumerate() {
        assert_eq!(planned.device_id, cards[stage].device_id);
    }
    let selected: Vec<&DeviceInfo> = cards.iter().collect();
    let budgeted = stage_cards(&mini_stage_config(&cards, 4), &selected);
    let totals: Vec<u64> = budgeted.iter().map(|c| c.total_vram_bytes / MIB).collect();
    assert_eq!(totals, vec![32495, 32495, 32495, 48404, 48404]);
}

#[test]
fn stage_devices_of_tensor_parallel_stages_and_of_a_stage_per_node() {
    // TP2 x PP2 on four listed cards: stage 1 owns the third and fourth entry.
    let tp2 = EngineConfig {
        tp_size: 2,
        pp_size: 2,
        pp_stage: 1,
        devices: vec![5, 6, 7, 8],
        ..EngineConfig::default()
    };
    assert_eq!(tp2.stage_devices().unwrap(), vec![7, 8]);

    // A node that lists only its own cards plans and runs on exactly those.
    let node = EngineConfig {
        tp_size: 2,
        pp_size: 3,
        pp_stage: 2,
        devices: vec![0, 1],
        ..EngineConfig::default()
    };
    assert!(!node.lists_all_stages());
    assert_eq!(node.stage_devices().unwrap(), vec![0, 1]);

    // Without pipeline parallelism the whole list is the stage.
    let tp_only = EngineConfig {
        tp_size: 2,
        devices: vec![2, 3],
        ..EngineConfig::default()
    };
    assert_eq!(tp_only.stage_devices().unwrap(), vec![2, 3]);

    let outside = EngineConfig {
        pp_stage: 5,
        ..mini_stage_config(&mini_cards(), 0)
    };
    assert!(outside.stage_devices().is_err());
}

/// The Mini cards as one stage process sees them: foreign contexts leave different memory free.
fn mini_cards_with_free(free_mib: [u64; 5]) -> [DeviceInfo; 5] {
    let mut cards = mini_cards();
    for (card, free) in cards.iter_mut().zip(free_mib) {
        card.free_vram_bytes = Some(free * MIB);
    }
    cards
}

#[test]
fn stage_processes_plan_the_same_whatever_free_vram_they_see() {
    let model = glm_config().unwrap();
    // The first run saw foreign contexts on cards 3 and 4 (stage processes started one after the
    // other); the second saw empty cards.
    let seen = [
        mini_cards_with_free([20000, 10000, 32000, 40000, 45000]),
        mini_cards_with_free([32495, 32495, 32495, 48404, 48404]),
    ];
    let plans: Vec<SM70ExecutionPlan> = seen
        .iter()
        .enumerate()
        .map(|(run, cards)| {
            SM70ExecutionPlan::resolve(&mini_stage_config(cards, run * 3), cards, &model).unwrap()
        })
        .collect();
    let (a, b) = (&plans[0], &plans[1]);
    assert_eq!(a.to_string(), b.to_string());
    assert_eq!(a.vram.num_kv_blocks, b.vram.num_kv_blocks);
    assert_eq!(a.max_context, b.max_context);
    assert_eq!(a.pp_stages.as_ref().unwrap().layer_split(), "9,7,7,11,11");
    // The usable memory of a stage is its card's total times the utilisation, nothing measured.
    let stages = &a.pp_stages.as_ref().unwrap().stages;
    assert_eq!(
        stages[4].usable_vram_bytes,
        ((48404 * MIB) as f64 * f64::from(0.97_f32)) as u64
    );
}

#[test]
fn a_single_process_refuses_a_card_whose_free_vram_was_not_measured() {
    let model = glm_config().unwrap();
    let config = EngineConfig {
        pp_size: 1,
        tp_size: 1,
        devices: vec![0],
        max_concurrency: 4,
        ..Default::default()
    };
    let mut card = [rtx8000(0)];
    card[0].free_vram_bytes = None;
    let err = SM70ExecutionPlan::resolve(&config, &card, &model)
        .unwrap_err()
        .to_string();
    assert!(err.contains("free VRAM of GPU 0 was not measured"), "{err}");
}

#[test]
fn a_stage_card_must_have_the_planned_vram_free() {
    let cards = mini_cards();
    let model = glm_config().unwrap();
    let plan = SM70ExecutionPlan::resolve(&mini_stage_config(&cards, 4), &cards, &model).unwrap();
    let stages = plan.pp_stages.as_ref().unwrap();
    let usable = stages.stages[4].usable_vram_bytes;
    stages.check_card_free(4, 2, usable).unwrap();
    let err = stages
        .check_card_free(4, 2, usable - 1)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("stage 4") && err.contains("GPU 2") && err.contains("--gpu-memory-util"),
        "{err}"
    );
    assert!(stages.check_card_free(5, 2, usable).is_err());
}

fn mini_glm_stage(index: usize) -> (PpStagePlan, SM70ExecutionPlan) {
    let cards = mini_cards();
    let model = glm_config().unwrap();
    let plan =
        SM70ExecutionPlan::resolve(&mini_stage_config(&cards, index), &cards, &model).unwrap();
    (plan.pp_stages.clone().unwrap(), plan)
}

#[test]
fn a_loaded_stage_recounts_its_blocks_from_the_real_arena() {
    let (stages, plan) = mini_glm_stage(2);
    let stage = &stages.stages[2];
    // The stage plan's own count is what its estimate leaves; the shared plan is the bottleneck's.
    assert!(stage.num_kv_blocks.unwrap() > plan.vram.num_kv_blocks);
    let free_est = stage.usable_vram_bytes - stage.estimated_weights_bytes;
    let at_estimate = stage
        .for_loaded_stage(stage.estimated_weights_bytes, free_est)
        .unwrap();
    assert_eq!(at_estimate, stage.num_kv_blocks.unwrap());

    // A larger arena than estimated costs blocks (the boot at 19:28 loaded 29.83 against an
    // estimated 27.21 GiB). Take a quarter of the stage's KV bytes.
    let quarter = stage.num_kv_blocks.unwrap() as u64 * stage.kv_block_bytes / 4;
    let arena = stage.estimated_weights_bytes + quarter;
    let loaded = stage.for_loaded_stage(arena, free_est - quarter).unwrap();
    assert!(loaded < at_estimate);
    let lost = (at_estimate - loaded) as u64 * stage.kv_block_bytes;
    assert!(lost + stage.kv_block_bytes > quarter && lost < quarter + stage.kv_block_bytes);
    // The plan's blocks (bottleneck) are not carried when the card cannot hold them.
    assert!(loaded < plan.vram.num_kv_blocks.max(at_estimate));

    // Memory taken by another process after planning lowers the count further.
    let squeezed = stage
        .for_loaded_stage(arena, free_est - 2 * quarter)
        .unwrap();
    assert!(squeezed < loaded);
}

#[test]
fn a_loaded_stage_without_room_for_the_minimum_fails_loudly() {
    let (stages, _) = mini_glm_stage(2);
    let stage = &stages.stages[2];
    let err = stage
        .for_loaded_stage(stage.usable_vram_bytes, 0)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("stage 2") && err.contains("insufficient VRAM"),
        "{err}"
    );
}

#[test]
fn a_stage_runs_with_its_own_block_bytes_and_the_blocks_it_carries() {
    let (stages, plan) = mini_glm_stage(2);
    let stage = &stages.stages[2];
    let vram = stage.vram_with_blocks(&plan.vram, 1000, plan.block_size);
    assert_eq!(vram.num_kv_blocks, 1000);
    assert_eq!(vram.kv_block_bytes, stage.kv_block_bytes);
    assert_eq!(vram.kv_cache_bytes, 1000 * stage.kv_block_bytes);
    assert_eq!(vram.kv_capacity_tokens, 999 * plan.block_size);
    assert_eq!(vram.usable_vram_bytes, plan.vram.usable_vram_bytes);
}

/// The budget of GLM stage `layers` of the pp=5 config, as `glm_stage_budget` computes it.
fn glm_stage(first_layer: usize, num_layers: usize, is_last: bool) -> (VramBudget, GlmStageLayers) {
    let cfg = glm_config().unwrap();
    let config = EngineConfig {
        max_concurrency: 4,
        ..pp_config(&[v100(0), v100(1)])
    };
    let share = StageShare {
        first_layer,
        num_layers,
        is_first: first_layer == 0,
        is_last,
    };
    let budget = glm_budget::glm_stage_budget(
        &config,
        &cfg,
        &crate::glm_weights::GlmWeightLayout::new(&cfg).unwrap(),
        crate::spec_drafter::SpecBudget::new(crate::accel::SpecAccelPolicy::None, 0),
        1,
        4096,
        SNAPSHOT_SLOTS,
        share,
        32768 * MIB,
        32495 * MIB,
    );
    let layers = GlmStageLayers::from_model_config(&cfg, first_layer, num_layers, share.is_first);
    (budget, layers)
}

/// The workspace a GLM stage reserves is the scratch the runner allocates (the sizes
/// `Glm5StageScratch` is built from), the LM head of the last stage and the CUDA runtime overhead:
/// nothing from the generic estimate, which sized a different (dense-transformer) activation set.
#[test]
fn glm_stage_budget_reserves_the_scratch_the_runner_allocates() {
    let cfg = glm_config().unwrap();
    let dims = GlmScratchDims::from_model_config(&cfg);
    let tokens = glm_budget::glm_step_tokens(4096, 4, 0);
    assert_eq!(tokens, 4096);
    let cap = glm_budget::INDEXER_SCORES_BUDGET_BYTES as usize;
    let overhead = crate::generic_budget::CUDA_RUNTIME_OVERHEAD_BYTES;

    // Layers 10..17: five KDA and two MLA layers, no dense MLP.
    let (middle, layers) = glm_stage(10, 7, false);
    assert!(!layers.has_dense && layers.has_kda && layers.has_mla);
    let scratch = glm_stage_scratch_bytes(&dims, &layers, tokens, cap, test_owned());
    assert_eq!(scratch.dense, Default::default());
    assert_eq!(
        middle.activation_workspace_bytes,
        scratch.total() as u64 + overhead
    );

    // Layers 0..10 hold dense layers and so pay for the dense MLP scratch; 35..45 hold the head.
    let (first, first_layers) = glm_stage(0, 10, false);
    assert!(first_layers.has_dense);
    let first_scratch = glm_stage_scratch_bytes(&dims, &first_layers, tokens, cap, test_owned());
    assert!(first_scratch.dense.gate_up > 0);
    assert_eq!(
        first.activation_workspace_bytes,
        first_scratch.total() as u64 + overhead
    );
    let (last, last_layers) = glm_stage(35, 10, true);
    let head = glm_head_scratch_bytes(4, cfg.hidden_size, cfg.vocab_size).total();
    assert_eq!(
        last.activation_workspace_bytes,
        (glm_stage_scratch_bytes(&dims, &last_layers, tokens, cap, test_owned()).total() + head)
            as u64
            + overhead
    );
}

/// The recurrent state holds the sequences in flight and the dummy slot, the slots
/// `HybridGdnPool` allocates for `max_batch` usable slots.
#[test]
fn glm_stage_budget_counts_the_state_slots_the_runner_allocates() {
    let cfg = glm_config().unwrap();
    let (budget, _) = glm_stage(10, 7, false);
    let slot_bytes = 2 * glm_budget::mla_slot_bytes(&cfg, 0) + 5 * glm_budget::kda_slot_bytes(&cfg);
    assert_eq!(glm_budget::glm_state_slots(4), 5);
    // Snapshots are KDA state alone: `SNAPSHOT_SLOTS` of the stage's five KDA layers.
    assert_eq!(
        budget.gdn_state_bytes,
        5 * slot_bytes + SNAPSHOT_SLOTS as u64 * 5 * glm_budget::kda_slot_bytes(&cfg)
    );
}

/// With speculative verify every KDA layer also holds the recordings of the verify tokens per slot,
/// and the indexer rings grow by the drafted tokens; the prefix snapshots stay plain KDA state.
#[test]
fn glm_stage_budget_counts_the_kda_verify_recordings() {
    const PREFIX_SLOTS: usize = 2;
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
    let budget = glm_budget::glm_stage_budget(
        &config,
        &cfg,
        &crate::glm_weights::GlmWeightLayout::new(&cfg).unwrap(),
        crate::spec_drafter::SpecBudget::new(crate::accel::SpecAccelPolicy::DFlash2Parallel, 6),
        1,
        4096,
        PREFIX_SLOTS,
        share,
        32768 * MIB,
        32495 * MIB,
    );
    let kda = glm_budget::kda_slot_bytes(&cfg) + glm_budget::kda_replay_slot_bytes(&cfg, 6);
    let slot_bytes = 2 * glm_budget::mla_slot_bytes(&cfg, 6) + 5 * kda;
    // Prefix snapshots hold the KDA state alone: they never verify, so no recordings.
    let snapshot_bytes = PREFIX_SLOTS as u64 * 5 * glm_budget::kda_slot_bytes(&cfg);
    assert_eq!(budget.gdn_state_bytes, 5 * slot_bytes + snapshot_bytes);
}

/// What `PpStage::for_loaded_stage` recounts after the load is the stage's reserve: the workspace
/// (scratch sum) plus the recurrent state, as `glm_stage_budget` reserved them in the plan.
#[test]
fn pp_stage_reserve_carries_the_scratch_sum_into_the_post_load_recount() {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        ..pp_config(&cards)
    };
    let cfg = glm_config().unwrap();
    let plan = SM70ExecutionPlan::resolve(&config, &cards, &cfg).unwrap();
    let pp = plan.pp_stages.as_ref().expect("pipeline plan");
    let dims = GlmScratchDims::from_model_config(&cfg);
    let tokens = glm_budget::glm_step_tokens(plan.prefill_chunk, 4, 0);
    for stage in &pp.stages {
        let layers = GlmStageLayers::from_model_config(
            &cfg,
            stage.first_layer,
            stage.num_layers,
            stage.stage == 0,
        );
        let scratch = glm_stage_scratch_bytes(
            &dims,
            &layers,
            tokens,
            glm_budget::INDEXER_SCORES_BUDGET_BYTES as usize,
            test_owned(),
        );
        let head = if stage.stage + 1 == pp.stages.len() {
            glm_head_scratch_bytes(4, cfg.hidden_size, cfg.vocab_size).total()
        } else {
            0
        };
        let kinds = &cfg.layer_types[stage.first_layer..stage.first_layer + stage.num_layers];
        let kda_layers = kinds
            .iter()
            .filter(|kind| **kind != crate::model_config::LayerKind::MlaAttention)
            .count() as u64;
        let state = glm_budget::glm_state_slots(4)
            * kinds
                .iter()
                .map(|kind| match kind {
                    crate::model_config::LayerKind::MlaAttention => {
                        glm_budget::mla_slot_bytes(&cfg, 0)
                    }
                    _ => glm_budget::kda_slot_bytes(&cfg),
                })
                .sum::<u64>()
            + pp.prefix_slots as u64 * kda_layers * glm_budget::kda_slot_bytes(&cfg);
        assert_eq!(
            stage.reserved_bytes,
            (scratch.total() + head) as u64
                + crate::generic_budget::CUDA_RUNTIME_OVERHEAD_BYTES
                + state,
            "stage {}",
            stage.stage
        );
    }
}

#[test]
fn a_plan_without_room_for_kv_names_its_bottleneck_stage() {
    // The budget of a pipeline plan is its bottleneck stage's; the error has to say which one,
    // or its weight figure reads like the whole model's.
    let cards = mini_cards();
    let model = glm_config().unwrap();
    let config = EngineConfig {
        gpu_memory_util: 0.85,
        ..mini_stage_config(&cards, 0)
    };
    let err = SM70ExecutionPlan::resolve(&config, &cards, &model)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("insufficient VRAM for KV cache on pipeline stage"),
        "{err}"
    );
}
