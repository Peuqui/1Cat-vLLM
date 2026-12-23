// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — The GLM-5.3 pipeline plan with tensor-parallel stages: three stages of one, two
// and two cards on the mixed V100 / RTX machine, and the layouts the model does not divide into.

use onecat_ops::DeviceInfo;

use crate::accel::SpecAccelPolicy;
use crate::config::{EngineConfig, HostMemory};
use crate::fixtures::{glm_config, pp_config, rtx8000, v100};
use crate::glm_budget::{glm_stage_budget, mla_kv_bytes_per_block};
use crate::glm_weights::GlmWeightLayout;
use crate::model_config::ModelConfig;
use crate::plan::SM70ExecutionPlan;
use crate::pp_stages::{PpStage, PpStagePlan, StageShare};
use crate::spec_drafter::SpecBudget;
use crate::stage_layout::StageLayout;

const MIB: u64 = 1024 * 1024;
/// Layers of the three stages of `1,2,2` and of the five stages of one card each.
const SPLIT_1_2_2: [usize; 3] = [10, 14, 21];
const SPLIT_PP5: [usize; 5] = [10, 7, 7, 11, 10];
/// The two V100 of stage 1 hold the fewest blocks.
const BOTTLENECK_1_2_2: usize = 1;
const BLOCKS_1_2_2: usize = 79_054;
const BLOCKS_PP5: usize = 109_470;
/// Blocks of the model's whole context of 1 048 576 tokens (16 per block) and the padding block.
const FULL_CONTEXT_BLOCKS: usize = 65_537;
/// Weights, workspace with recurrent state, and blocks of one rank of each stage of `1,2,2`:
/// 27.85, 27.09 and 40.92 GiB of weights on cards of 32, 32 and 48 GiB (the last stage holds half
/// of the LM head on each of its cards). The workspace of a rank of stages 1 and 2 holds the
/// 94 422 016 bytes of its collective group.
const RANKS_1_2_2: [(u64, u64, usize); 3] = [
    (29_899_666_688, 1_126_834_176, 109_470),
    (29_084_478_976, 1_042_417_152, 79_054),
    (43_941_346_560, 1_069_018_408, 91_311),
];

const REFUSED_ATTENTION_HEADS: &str =
    "pipeline stage 1 (TP2): num_attention_heads (63) not divisible by tp_size (2)";
const REFUSED_KDA_HEADS: &str =
    "pipeline stage 1: TP2: KDA value heads 63 do not divide into 2 equal slices";
const REFUSED_SHARED_EXPERT: &str = "pipeline stage 1: 'mlp.shared_experts.down_proj' of \
     layers.3: Fp8Block128 cannot hold a [4096, 1088] FP8 weight (needs MXFP8 with K a multiple \
     of 32 or block-128 FP8 with both dimensions a multiple of 128)";
const REFUSED_ROUTED_EXPERTS: &str =
    "pipeline stage 1: six-bit scale planes need a group count divisible by 4, got 66";

/// The mixed machine: the three 32 GiB V100 first, the two 48 GiB RTX 8000 last.
fn machine() -> Vec<DeviceInfo> {
    vec![v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)]
}

fn run_config(widths: &str) -> EngineConfig {
    EngineConfig {
        stage_layout: StageLayout::parse(widths).unwrap(),
        max_concurrency: 1,
        gpu_memory_util: 0.97,
        prefill_chunk: 2048,
        enable_prefix_cache: false,
        // One planner prices the V100 and the RTX stages, which no single backend library serves.
        strict_plan: false,
        host_memory: HostMemory {
            embed_on_host: true,
            ..HostMemory::default()
        },
        ..pp_config(&machine()).unwrap()
    }
}

fn stages_of(config: &EngineConfig, model: &ModelConfig) -> (SM70ExecutionPlan, PpStagePlan) {
    let plan = SM70ExecutionPlan::resolve(config, &machine(), model).unwrap();
    let stages = plan.pp_stages.clone().expect("pipeline plan");
    (plan, stages)
}

fn numbers(stage: &PpStage) -> (u64, u64, usize) {
    (
        stage.estimated_weights_bytes,
        stage.reserved_bytes,
        stage.num_kv_blocks.unwrap(),
    )
}

#[test]
fn widths_1_2_2_plan_three_stages_on_the_first_card_of_each_group() {
    let (plan, pp) = stages_of(&run_config("1,2,2"), &glm_config().unwrap());
    let ranks: Vec<(u64, u64, usize)> = pp.stages.iter().map(numbers).collect();
    assert_eq!(
        (
            pp.layer_counts(),
            pp.bottleneck_stage,
            pp.num_kv_blocks(),
            ranks
        ),
        (
            SPLIT_1_2_2.to_vec(),
            BOTTLENECK_1_2_2,
            BLOCKS_1_2_2,
            RANKS_1_2_2.to_vec()
        )
    );
    assert_eq!(plan.vram.num_kv_blocks, BLOCKS_1_2_2);
    // Stage 0 is V100 1, stage 1 the V100 3 and 4, stage 2 the two RTX; a stage reports its first
    // card and is limited by its smallest.
    let devices: Vec<i32> = pp.stages.iter().map(|s| s.device_id).collect();
    assert_eq!(devices, vec![1, 3, 0]);
    let usable: Vec<u64> = pp.stages.iter().map(|s| s.usable_vram_bytes).collect();
    assert_eq!(usable[0], usable[1]);
    assert!(usable[2] > usable[1]);
}

#[test]
fn every_stage_of_1_2_2_is_the_budget_of_one_rank_of_its_width() {
    let cfg = glm_config().unwrap();
    let config = run_config("1,2,2");
    let (plan, pp) = stages_of(&config, &cfg);
    let layouts = GlmWeightLayout::per_stage(&cfg, &config.stage_layout).unwrap();
    let cards = [32495 * MIB, 32495 * MIB, 48404 * MIB];
    for stage in &pp.stages {
        let share = StageShare {
            first_layer: stage.first_layer,
            num_layers: stage.num_layers,
            is_first: stage.stage == 0,
            is_last: stage.stage == 2,
        };
        let budget = |layout: &GlmWeightLayout, width_config: &EngineConfig| {
            glm_stage_budget(
                width_config,
                &cfg,
                layout,
                SpecBudget::new(SpecAccelPolicy::None, 0),
                1,
                plan.prefill_chunk,
                false,
                0,
                share,
                cards[stage.stage],
                cards[stage.stage],
            )
        };
        let own = budget(
            &layouts[stage.stage],
            &config.for_stage(stage.stage).unwrap(),
        );
        assert_eq!(layouts[stage.stage].tp().width, [1, 2, 2][stage.stage]);
        assert_eq!(stage.estimated_weights_bytes, own.estimated_weights_bytes);
        assert_eq!(
            stage.estimated_weights_bytes,
            layouts[stage.stage].stage_vram_bytes(share, true)
        );
        assert_eq!(
            stage.reserved_bytes,
            own.activation_workspace_bytes + own.gdn_state_bytes
        );
        assert_eq!(stage.num_kv_blocks, Some(own.num_kv_blocks));
        // Every rank holds the whole latent cache of the stage's MLA layers.
        assert_eq!(
            stage.kv_block_bytes,
            stage.kv_layers as u64 * mla_kv_bytes_per_block(&cfg, 16)
        );
        if stage.stage == 0 {
            continue;
        }
        // The same layers on one card of the stage, undivided: more weights and scratch, fewer
        // blocks, the same cache bytes per block. A single card has no collective group, whose
        // buffers the workspace of a rank of two holds.
        let whole = budget(&layouts[0], &config.for_stage(0).unwrap());
        let group = onecat_ops::comm::group_rank_bytes(2) as u64;
        assert!(whole.estimated_weights_bytes > own.estimated_weights_bytes);
        assert!(2 * own.estimated_weights_bytes > whole.estimated_weights_bytes);
        assert!(whole.activation_workspace_bytes > own.activation_workspace_bytes - group);
        assert!(whole.gdn_state_bytes > own.gdn_state_bytes);
        assert_eq!(whole.kv_block_bytes, own.kv_block_bytes);
        assert!(whole.num_kv_blocks < own.num_kv_blocks);
    }
}

#[test]
fn every_stage_process_plans_the_same_pipeline() {
    let cfg = glm_config().unwrap();
    let config = run_config("1,2,2");
    for stage in 0..3 {
        let (plan, pp) = stages_of(&config.for_stage(stage).unwrap(), &cfg);
        assert_eq!(plan.tp_size(), [1, 2, 2][stage]);
        assert_eq!(pp.layer_counts(), SPLIT_1_2_2.to_vec(), "stage {stage}");
        assert_eq!(pp.bottleneck_stage, BOTTLENECK_1_2_2);
        let ranks: Vec<(u64, u64, usize)> = pp.stages.iter().map(numbers).collect();
        assert_eq!(ranks, RANKS_1_2_2.to_vec(), "stage {stage}");
    }
}

/// Three stages hold the model's whole context, but fewer blocks than five stages of one card
/// each: a rank of two saves about half the weights of its layers, while its stage holds twice the
/// layers of a single-card stage and every rank keeps their whole latent cache.
#[test]
fn widths_1_2_2_hold_the_whole_context_in_fewer_blocks_than_five_single_cards() {
    let cfg = glm_config().unwrap();
    let (_, pp5) = stages_of(&run_config("1,1,1,1,1"), &cfg);
    assert_eq!(
        (pp5.layer_counts(), pp5.num_kv_blocks()),
        (SPLIT_PP5.to_vec(), BLOCKS_PP5)
    );
    let (_, wide) = stages_of(&run_config("1,2,2"), &cfg);
    assert_eq!(wide.num_kv_blocks(), BLOCKS_1_2_2);
    assert!(FULL_CONTEXT_BLOCKS < wide.num_kv_blocks());
    assert!(wide.num_kv_blocks() < pp5.num_kv_blocks());
}

/// What a stage of two cards cannot hold of an otherwise valid model is refused by every stage
/// process with the same message, which names the stage; five stages of one card each plan it.
#[test]
fn a_model_a_wide_stage_cannot_divide_is_refused_by_every_stage_process() {
    type Field = fn(&mut ModelConfig) -> &mut usize;
    let cases: [(Field, usize, &str); 4] = [
        // Heads: the check every family shares speaks first.
        (|c| &mut c.num_attention_heads, 63, REFUSED_ATTENTION_HEADS),
        (|c| &mut c.linear_num_value_heads, 63, REFUSED_KDA_HEADS),
        // A shared expert of 17 blocks of 128: half of it is no whole number of FP8 blocks.
        (
            |c| &mut c.shared_expert_intermediate_size,
            2176,
            REFUSED_SHARED_EXPERT,
        ),
        // Routed experts of 132 scale groups of 16: half of them, 66, is no whole number of the
        // four groups a six-bit scale plane packs.
        (
            |c| &mut c.moe_intermediate_size,
            2112,
            REFUSED_ROUTED_EXPERTS,
        ),
    ];
    let mut seen = Vec::new();
    for (field, value, _) in cases {
        let mut cfg = glm_config().unwrap();
        *field(&mut cfg) = value;
        let config = run_config("1,2,2");
        let messages: Vec<String> = (0..3)
            .map(|stage| {
                let stage_config = config.for_stage(stage).unwrap();
                let error =
                    SM70ExecutionPlan::resolve(&stage_config, &machine(), &cfg).unwrap_err();
                format!("{error:#}")
            })
            .collect();
        assert_eq!(messages[1], messages[0], "stage 1 against stage 0");
        assert_eq!(messages[2], messages[0], "stage 2 against stage 0");
        seen.push(messages[0].clone());
        // One card a stage holds every tensor whole.
        let whole = SM70ExecutionPlan::resolve(&run_config("1,1,1,1,1"), &machine(), &cfg);
        assert!(whole.is_ok(), "{value}: {:?}", whole.err());
    }
    let expected: Vec<&str> = cases.iter().map(|case| case.2).collect();
    assert_eq!(seen, expected);
}
