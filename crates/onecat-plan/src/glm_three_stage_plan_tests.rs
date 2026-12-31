// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The plan of GLM-5.3-Flash on five cards in three pipeline stages (TP 1, 2 and 2: one V100,
// two V100, two Quadro RTX 8000), with the DFlash2 drafter cut for two cards: what the last stage's
// cache holds once the LM head is divided by vocabulary rows over its two cards.

use crate::DEFAULT_PREFIX_STATE_VRAM_RATIO;
use crate::accel::SpecAccelPolicy;
use crate::capacity::blocks_for_context;
use crate::config::{EngineConfig, HostMemory};
use crate::draft_row_fp16_tests::dense_drafter;
use crate::fixtures::{glm_config, rtx8000, v100};
use crate::glm_budget::glm_stage_reserve_bytes;
use crate::glm_drafter_budget_tests::drafter_cut_for;
use crate::glm_weights::GlmWeightLayout;
use crate::pp_stages::{PpStagePlan, StageShare, plan_pp_stages, stage_cards};
use crate::spec_drafter::{DrafterPlan, qpn8_copy_bytes};
use crate::stage_layout::StageLayout;

const BLOCK_TOKENS: usize = 16;

/// The last stage's cache with the head replicated on both of its cards: 967 904 tokens at
/// utilisation 0.97.
const LAST_STAGE_TOKENS_WITH_REPLICATED_HEAD: usize = 967_904;
/// The same with the head divided by vocabulary rows: the two cards share the weight and the
/// logits of the rows each of them projects. These counts are those of a plan without prefix
/// snapshot slots; the planner reserves no card memory for the collective group, which the recount
/// of a loaded stage measures.
const LAST_STAGE_TOKENS_WITH_DIVIDED_HEAD: usize = 1_125_024;
/// What the drafter worked in beside the scratch of the last stage: per token of a step the five
/// taps, the context (FP16, hidden 4096) and K and V of 4 heads of 128, and a workspace of 128 MiB.
const DRAFTER_SCRATCH_BYTES: usize = 1024 * (6 * 4096 * 2 + 2 * 4 * 128 * 2) + (128 << 20);

/// What the plan kept back for the runtime of a stage when those numbers were taken.
const EARLIER_RESERVE_BYTES: usize = 512 << 20;
/// The transfer ring rank 0 of the last stage receives in: two slots of a step of 1024 tokens of the
/// streams and the three taps before its layers.
const RECEIVE_RING_BYTES: usize = 2 * 1024 * (4 * 4096 * 4 + 3 * 4096 * 2);

/// The plan with the split it chooses.
pub(crate) fn five_card_plan(util: f32) -> PpStagePlan {
    five_card_plan_with_split(util, None)
}

/// The plan with the layers of the stages fixed, or with the split it chooses.
fn five_card_plan_with_split(util: f32, split: Option<[usize; 3]>) -> PpStagePlan {
    three_stage_plan_with(&drafter_cut_for(2), 1, util, 3_000_000, 1024, split)
}

fn three_stage_plan_with(
    drafter: &DrafterPlan,
    sequences: usize,
    util: f32,
    max_context: usize,
    chunk: usize,
    split: Option<[usize; 3]>,
) -> PpStagePlan {
    let devices = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let order = [1, 3, 4, 0, 2];
    let selected: Vec<_> = order
        .iter()
        .map(|id| devices.iter().find(|d| d.device_id == *id).unwrap())
        .collect();
    let layout = StageLayout::parse("1,2,2").unwrap();
    let config = EngineConfig {
        stage_layout: match split {
            Some(counts) => layout.with_layer_split(counts.to_vec()).unwrap(),
            None => layout,
        },
        devices: order.to_vec(),
        max_concurrency: sequences,
        max_context,
        gpu_memory_util: util,
        mtp_steps: 6,
        prefill_chunk: chunk,
        // The recorded token counts are those of the layers, the head and the drafter alone.
        enable_prefix_cache: false,
        strict_plan: false,
        host_memory: HostMemory {
            embed_on_host: true,
            ..HostMemory::default()
        },
        ..EngineConfig::default()
    };
    let cards = stage_cards(&config, &selected);
    plan_pp_stages(
        &config,
        &glm_config().unwrap(),
        (SpecAccelPolicy::DFlash2Parallel, 6),
        Some(drafter.for_run(sequences, 6).unwrap()),
        1,
        config.prefill_chunk,
        DEFAULT_PREFIX_STATE_VRAM_RATIO,
        None,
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
fn the_last_of_three_stages_holds_the_cache_the_divided_head_frees() {
    let plan = five_card_plan_with_split(0.97, Some([10, 15, 20]));
    assert_eq!(plan.stages.len(), 3);
    let last = tokens(&plan, 2);
    assert!(
        last > LAST_STAGE_TOKENS_WITH_REPLICATED_HEAD,
        "{last} tokens, no more than with the head replicated"
    );
    // The drafter works in the scratch of the layers, so what it had beside it is cache. So is
    // what the reserve was larger by; the ring and the INT8 copy of the candidate selector the
    // plan counts since are not.
    let gained = last - LAST_STAGE_TOKENS_WITH_DIVIDED_HEAD;
    let block_bytes = plan.stages[2].kv_block_bytes as usize;
    let reserve = glm_stage_reserve_bytes(plan.stages[2].kv_layers as u64) as usize;
    let drafter = drafter_cut_for(2);
    let copy = qpn8_copy_bytes(drafter.selector_rank, drafter.hidden_size).expect("the copy packs");
    let selector_copy = (copy.codes + copy.scales) as usize;
    let blocks = (DRAFTER_SCRATCH_BYTES + EARLIER_RESERVE_BYTES
        - reserve
        - RECEIVE_RING_BYTES
        - selector_copy)
        / block_bytes;
    assert!(
        [blocks, blocks + 1].contains(&(gained / BLOCK_TOKENS)),
        "{gained} tokens gained, {blocks} blocks freed"
    );
}

/// The split the plan chooses is the one whose tightest stage holds the most: with the drafter in the
/// scratch the last stage takes a layer more than it did, and the run holds a longer context for it.
#[test]
fn the_split_of_three_stages_gives_the_freed_memory_to_the_tightest_stage() {
    let tightest = |split| {
        let plan = five_card_plan_with_split(0.97, split);
        (0..3).map(|stage| tokens(&plan, stage)).min().unwrap()
    };
    let chosen = five_card_plan(0.97);
    let counts: Vec<_> = chosen.stages.iter().map(|s| s.num_layers).collect();
    assert_eq!(counts, [10, 14, 21]);
    assert!(tightest(None) > tightest(Some([10, 15, 20])));
}

/// The drafter's pack loads after the recount, so the recount of the last stage compares its arena
/// with the weights of the stage alone: an arena that is larger than those costs blocks, however
/// much less than the drafter the excess is.
#[test]
fn an_arena_larger_than_the_stage_weights_costs_blocks_on_the_drafters_stage() {
    let plan = five_card_plan(0.97);
    let stage = &plan.stages[2];
    let config = EngineConfig {
        host_memory: HostMemory {
            embed_on_host: true,
            ..HostMemory::default()
        },
        ..EngineConfig::default()
    };
    let cfg = glm_config().unwrap();
    let share = StageShare {
        first_layer: stage.first_layer,
        num_layers: stage.num_layers,
        is_first: false,
        is_last: true,
    };
    let weights = GlmWeightLayout::new(&cfg, 2)
        .unwrap()
        .stage_vram_bytes(share, config.host_memory.embed_on_host);
    let excess = 200 << 20;
    assert!(excess < drafter_cut_for(2).arena_bytes);
    let blocks = stage
        .for_loaded_stage(weights + excess, stage.usable_vram_bytes - weights - excess)
        .unwrap();
    let lost = stage.num_kv_blocks.unwrap() - blocks;
    let expected = (excess / stage.kv_block_bytes) as usize;
    assert!(
        lost == expected || lost == expected + 1,
        "{lost} blocks lost to an excess of {expected}"
    );
}

/// Bytes of one rank's file of the drafter pack cut for two cards, as the packer writes it.
const DRAFTER_RANK_BYTES: u64 = 2_567_998_464;

/// Blocks the coordinator keeps back for drafts: 8 for each of 18 slots.
const DRAFT_STAGING_BLOCKS: usize = 144;

/// The production profile (the dense drafter pack cut for two cards, 6 draft tokens, prefill chunk
/// 2048, embedding on the host, no `--max-context`).
fn production_profile(sequences: usize) -> PpStagePlan {
    let drafter = DrafterPlan {
        arena_bytes: DRAFTER_RANK_BYTES,
        ..dense_drafter(2)
    };
    three_stage_plan_with(&drafter, sequences, 0.97, 0, 2048, None)
}

/// The layers split 10/14/21 as the run of this profile does. Every stage holds the model's whole
/// context with one sequence, and 1.003 million tokens with three beside the staging blocks of the
/// drafts.
#[test]
fn every_stage_of_the_production_profile_holds_a_million_tokens() {
    for (sequences, context) in [(1, 1_048_576), (3, 1_003_000)] {
        let plan = production_profile(sequences);
        let layers: Vec<usize> = plan.stages.iter().map(|stage| stage.num_layers).collect();
        assert_eq!(layers, [10, 14, 21]);
        let needed = blocks_for_context(context, BLOCK_TOKENS) + DRAFT_STAGING_BLOCKS;
        for (stage, planned) in plan.stages.iter().enumerate() {
            let blocks = planned.num_kv_blocks.expect("a planned stage");
            assert!(
                blocks >= needed,
                "{sequences} sequences, stage {stage}: {blocks} of {needed} blocks"
            );
        }
    }
}

/// One rank's file of a pack: the bytes of its tensors in an arena (each at the tensor alignment of
/// the file), without the vision tower, which no budget counts, and without the embedding, which
/// this profile keeps in host memory.
fn header_weight_bytes(rank_file: &std::path::Path) -> u64 {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(rank_file).expect("a rank file");
    let mut header = [0u8; 80];
    file.read_exact(&mut header).unwrap();
    let word = |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap());
    let mut manifest = vec![0u8; word(24) as usize];
    file.seek(SeekFrom::Start(word(16))).unwrap();
    file.read_exact(&mut manifest).unwrap();
    let manifest: serde_json::Value = serde_json::from_slice(&manifest).unwrap();
    let tensors = manifest["tensors"].as_array().unwrap();
    tensors
        .iter()
        .filter(|tensor| {
            let name = tensor["name"].as_str().unwrap();
            !name.contains("visual.") && name != "embed_tokens.weight"
        })
        .map(|tensor| tensor["nbytes"].as_u64().unwrap().next_multiple_of(256))
        .sum()
}

/// The weights the plan budgets per stage against the headers of real packs of this profile
/// (layers 10/14/21, stages of 1, 2 and 2 cards): `ONECAT_TEST_GLM_PACKS` names the directory
/// with `stage0` to `stage2`. Only the headers of the rank files are read.
#[test]
#[ignore = "needs the headers of real GLM-5.3-Flash stage packs"]
fn the_planned_weights_of_every_stage_are_those_of_the_packs() {
    let root = std::path::PathBuf::from(
        std::env::var_os("ONECAT_TEST_GLM_PACKS").expect("ONECAT_TEST_GLM_PACKS"),
    );
    let plan = five_card_plan_with_split(0.97, Some([10, 14, 21]));
    for (stage, planned) in plan.stages.iter().enumerate() {
        let actual = header_weight_bytes(&root.join(format!("stage{stage}/rank0.1cw")));
        let budget = planned.estimated_weights_bytes;
        println!("stage {stage}: budget {budget} bytes, pack {actual} bytes");
        assert_eq!(budget, actual, "stage {stage}");
    }
}
