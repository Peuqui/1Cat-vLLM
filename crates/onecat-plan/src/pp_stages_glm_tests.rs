// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — The GLM-5.3 stage plan on mixed V100 / RTX cards: cache layouts, layer split by
// card memory, the stages that hold no KV and the indexer score buffer.

use crate::config::EngineConfig;
use crate::fixtures::{glm_config, pp_config, rtx8000, v100};
use crate::glm_budget;
use crate::plan::SM70ExecutionPlan;
use crate::pp_stages::StageShare;

const MIB: u64 = 1024 * 1024;
/// Blocks of the model's whole context of 1 048 576 tokens (16 per block) and the padding block.
const FULL_CONTEXT_BLOCKS: usize = 65_537;
const SPLIT: [usize; 5] = [9, 7, 7, 11, 11];
const BOTTLENECK: usize = 4;
const BLOCKS_4096: usize = 50_233;
const BLOCKS_512: usize = 73_542;
const SUMMARY_STAGE: &str = "s4=GPU2 layers 34..45";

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
        glm_budget::kda_slot_bytes(&cfg, cfg.linear_num_value_heads),
        3 * 64 * 128 * 3 * 2 + 64 * 128 * 128 * 4
    );
    // Verify recordings of 1 + 6 tokens: two sides of k | g | beta and one of v for the delta
    // rule, the pre-convolution inputs of all 3 x 8192 channels; nothing without speculation.
    assert_eq!(
        glm_budget::kda_replay_slot_bytes(&cfg, cfg.linear_num_value_heads, 0),
        0
    );
    assert_eq!(
        glm_budget::kda_replay_slot_bytes(&cfg, cfg.linear_num_value_heads, 6),
        (2 * 7 * (2 * 8192 + 64) + 7 * 8192) * 2 + 7 * 3 * 8192 * 2
    );
}

#[test]
fn glm_pp5_on_three_v100_then_two_rtx_balances_layers_by_card_memory() {
    // Card order of the mixed machine: the three 32 GiB V100 come first, the two 48 GiB RTX last.
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        enable_prefix_cache: false,
        // One planner prices the V100 and the RTX stages, which no single backend library serves.
        strict_plan: false,
        ..pp_config(&cards).unwrap()
    };
    let plan = SM70ExecutionPlan::resolve(&config, &cards, &glm_config().unwrap()).unwrap();
    let pp = plan.pp_stages.as_ref().expect("pipeline plan");
    // The split maximises the smallest block count; the 48 GiB cards take the most layers.
    assert_eq!(pp.layer_counts(), SPLIT.to_vec());
    assert_eq!(pp.bottleneck_stage, BOTTLENECK);
    // At the default chunk of 4096 tokens the bottleneck stage holds three MLA layers.
    assert_eq!(plan.prefill_chunk, 4096);
    assert_eq!(pp.num_kv_blocks(), BLOCKS_4096);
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
    assert_eq!(
        at_512.pp_stages.as_ref().unwrap().num_kv_blocks(),
        BLOCKS_512
    );
    assert_eq!(plan.vram.num_kv_blocks, pp.num_kv_blocks());
    assert_eq!(pp.stages[4].num_kv_blocks, Some(pp.num_kv_blocks()));
    // The stage cards follow the device list order.
    let devices: Vec<i32> = pp.stages.iter().map(|s| s.device_id).collect();
    assert_eq!(devices, vec![1, 3, 4, 0, 2]);
    // No stage may beat a neighbour holding the same layers on a smaller card.
    assert!(
        pp.stages
            .iter()
            .all(|s| s.num_kv_blocks.is_some_and(|b| b >= BLOCKS_4096))
    );
    assert!(plan.to_string().contains(SUMMARY_STAGE));
    assert!(plan.to_string().contains("<- bottleneck"));
}

#[test]
fn glm_stage_without_mla_layer_never_limits_the_block_pool() {
    let cfg = glm_config().unwrap();
    let config = EngineConfig {
        max_concurrency: 4,
        ..pp_config(&[v100(0), v100(1)]).unwrap()
    };
    let budget = glm_budget::glm_stage_budget(
        &config,
        &cfg,
        &crate::glm_weights::GlmWeightLayout::new(&cfg, 1).unwrap(),
        crate::spec_drafter::SpecBudget::new(crate::accel::SpecAccelPolicy::None, 0),
        1,
        4096,
        false,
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
        ..pp_config(&[v100(0), v100(1)]).unwrap()
    };
    let budget = glm_budget::glm_stage_budget(
        &config,
        &cfg,
        &crate::glm_weights::GlmWeightLayout::new(&cfg, 1).unwrap(),
        crate::spec_drafter::SpecBudget::new(crate::accel::SpecAccelPolicy::None, 0),
        1,
        4096,
        false,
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

fn five_card_plan(prefill_chunk: usize) -> anyhow::Result<SM70ExecutionPlan> {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        mtp_steps: 0,
        max_context: 1_048_576,
        prefill_chunk,
        enable_prefix_cache: false,
        // One planner prices the V100 and the RTX stages, which no single backend library serves.
        strict_plan: false,
        host_memory: crate::config::HostMemory {
            embed_on_host: true,
            ..crate::config::HostMemory::default()
        },
        ..pp_config(&cards).unwrap()
    };
    SM70ExecutionPlan::resolve(&config, &cards, &glm_config()?)
}

/// `onecat plan --model GLM-5.3-Flash --pp 5 --devices 1,3,4,0,2 --prefill-chunk 4096
/// --embed-on-host --mtp-steps 0 --max-concurrency 4 --gpu-memory-util 0.97`: with the step
/// lifetimes of the scratch the first stage reaches the model's whole context.
#[test]
fn the_first_stage_reaches_the_full_context_at_prefill_chunk_4096() -> anyhow::Result<()> {
    let plan = five_card_plan(4096)?;
    let stages = plan.pp_stages.as_ref().expect("pipeline plan");
    assert!(
        stages.stages[0].num_kv_blocks.unwrap() >= FULL_CONTEXT_BLOCKS,
        "first stage: {:?}",
        stages.stages[0].num_kv_blocks
    );
    assert!(plan.vram.num_kv_blocks >= FULL_CONTEXT_BLOCKS);
    Ok(())
}

/// From the default chunk 4096 there is no room for KV at 4096 and none at 2048 either; the
/// planner keeps halving and resolves 1024 instead of giving up after one step that frees nothing.
#[test]
fn glm_pp5_halves_the_prefill_chunk_past_a_step_that_frees_no_block() {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let model = glm_config().unwrap();
    let resolve = |prefill_chunk| {
        let config = EngineConfig {
            max_concurrency: 4,
            gpu_memory_util: 0.933,
            prefill_chunk,
            enable_prefix_cache: false,
            strict_plan: false,
            ..pp_config(&cards).unwrap()
        };
        SM70ExecutionPlan::resolve(&config, &cards, &model).unwrap()
    };
    let plan = resolve(4096);
    assert_eq!(plan.prefill_chunk, 1024);
    assert_eq!(plan.vram.num_kv_blocks, 3_431);
    // Started at 2048 the search lands on the same plan.
    let from_2048 = resolve(2048);
    assert_eq!(from_2048.prefill_chunk, 1024);
    assert_eq!(from_2048.vram.num_kv_blocks, plan.vram.num_kv_blocks);
}

/// The chunk search belongs to every family. Where every halving gains blocks it lands on the
/// first chunk that holds the requested context, as it did before it learned to pass a step
/// without gain; DeepSeek in four stages of four V100 each is the example.
#[test]
fn a_model_whose_halvings_all_gain_stops_at_the_first_chunk_that_fits() {
    let cards = [v100(0), v100(1), v100(2), v100(3)];
    let model = crate::fixtures::deepseek_config().unwrap();
    let resolve = |prefill_chunk, max_context| {
        let config = EngineConfig {
            stage_layout: crate::StageLayout::uniform(4, 4).unwrap(),
            mtp_steps: 0,
            max_concurrency: 4,
            // Little enough memory that the requested context below stays under the ceiling.
            gpu_memory_util: 0.6,
            prefill_chunk,
            max_context,
            // The fixture cards are V100; the plan must not depend on the linked backend library.
            strict_plan: false,
            ..EngineConfig::default()
        };
        SM70ExecutionPlan::resolve(&config, &cards, &model).unwrap()
    };
    // Without a requested context every chunk holds the 512 blocks the search asks for, so each
    // one is planned as given.
    let chunks = [4096, 2048, 1024, 512];
    let blocks: Vec<usize> = chunks
        .iter()
        .map(|&chunk| {
            let plan = resolve(chunk, 0);
            assert_eq!(plan.prefill_chunk, chunk);
            plan.vram.num_kv_blocks
        })
        .collect();
    assert!(blocks.windows(2).all(|w| w[0] < w[1]), "{blocks:?}");
    // A request beyond the longest priced context reserves the whole rotary table, the same number
    // of blocks on every chunk.
    let table = blocks[3] - resolve(512, 100_000_000).vram.num_kv_blocks;
    // A context that 2048 just misses and 1024 holds: the search from 4096 ends at 1024.
    let block_size = EngineConfig::default().block_size;
    let plan = resolve(4096, (blocks[1] - table + 1) * block_size);
    assert_eq!(plan.prefill_chunk, 1024);
}

/// GLM-5.3 has no budget outside its pipeline stages: a plan without stages is refused instead of
/// being sized by the generic estimate, which knows none of its layers.
#[test]
fn glm_without_pipeline_stages_is_refused() {
    let cards = [rtx8000(0)];
    let config = EngineConfig {
        enable_prefix_cache: false,
        strict_plan: false,
        ..pp_config(&cards).unwrap()
    };
    assert_eq!(config.pp_size(), 1);
    let err = SM70ExecutionPlan::resolve(&config, &cards, &glm_config().unwrap()).unwrap_err();
    assert!(format!("{err:#}").contains("pipeline stages"), "{err:#}");
}

/// With pipeline stages the plan's budget is the bottleneck stage's, so the error says which stage
/// and card ran out of room instead of presenting its weights as the whole model's.
#[test]
fn a_plan_without_room_for_kv_names_the_stage_and_its_card() {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.92,
        enable_prefix_cache: false,
        strict_plan: false,
        ..pp_config(&cards).unwrap()
    };
    let err = SM70ExecutionPlan::resolve(&config, &cards, &glm_config().unwrap())
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("insufficient VRAM for KV cache on pipeline stage 1 (GPU 3)"),
        "{err}"
    );
}

#[test]
fn a_loaded_stage_recounts_its_blocks_from_the_real_arena() -> anyhow::Result<()> {
    let plan = five_card_plan(4096)?;
    let stage = &plan.pp_stages.as_ref().expect("pipeline plan").stages[2];
    // The stage's own count is what its estimate leaves; the shared plan carries the bottleneck's.
    assert!(stage.num_kv_blocks.unwrap() > plan.vram.num_kv_blocks);
    let free_estimated = stage.usable_vram_bytes - stage.estimated_weights_bytes;
    let at_estimate = stage.for_loaded_stage(stage.estimated_weights_bytes, free_estimated)?;
    assert_eq!(at_estimate, stage.num_kv_blocks.unwrap());

    // A larger arena than estimated costs blocks: take a quarter of the stage's KV bytes.
    let quarter = stage.num_kv_blocks.unwrap() as u64 * stage.kv_block_bytes / 4;
    let arena = stage.estimated_weights_bytes + quarter;
    let loaded = stage.for_loaded_stage(arena, free_estimated - quarter)?;
    assert!(loaded < at_estimate);
    let lost = (at_estimate - loaded) as u64 * stage.kv_block_bytes;
    assert!(lost + stage.kv_block_bytes > quarter && lost < quarter + stage.kv_block_bytes);

    // Memory taken by another process after planning lowers the count further.
    let squeezed = stage.for_loaded_stage(arena, free_estimated - 2 * quarter)?;
    assert!(squeezed < loaded);
    Ok(())
}

#[test]
fn a_loaded_stage_that_cannot_carry_the_minimum_fails() -> anyhow::Result<()> {
    let plan = five_card_plan(4096)?;
    let stage = &plan.pp_stages.as_ref().expect("pipeline plan").stages[2];
    let error = stage
        .for_loaded_stage(stage.usable_vram_bytes, 0)
        .unwrap_err()
        .to_string();
    assert!(error.contains("stage 2 (GPU 4)"), "{error}");
    Ok(())
}

/// With speculative verify every KDA layer also holds the recordings of the verify tokens per slot,
/// and the indexer rings grow by the drafted tokens; the prefix snapshots stay plain KDA state.
#[test]
fn glm_stage_budget_counts_the_kda_verify_recordings() {
    const PREFIX_SLOTS: usize = 2;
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
    let budget = glm_budget::glm_stage_budget(
        &config,
        &cfg,
        &crate::glm_weights::GlmWeightLayout::new(&cfg, 1).unwrap(),
        crate::spec_drafter::SpecBudget::new(crate::accel::SpecAccelPolicy::DFlash2Parallel, 6),
        1,
        4096,
        false,
        PREFIX_SLOTS,
        share,
        32768 * MIB,
        32495 * MIB,
    );
    let kda = glm_budget::kda_slot_bytes(&cfg, cfg.linear_num_value_heads)
        + glm_budget::kda_replay_slot_bytes(&cfg, cfg.linear_num_value_heads, 6);
    let slot_bytes = 2 * glm_budget::mla_slot_bytes(&cfg, 6) + 5 * kda;
    // Prefix snapshots hold the KDA state alone: they never verify, so no recordings.
    let snapshot_bytes =
        PREFIX_SLOTS as u64 * 5 * glm_budget::kda_slot_bytes(&cfg, cfg.linear_num_value_heads);
    assert_eq!(budget.gdn_state_bytes, 5 * slot_bytes + snapshot_bytes);
}
