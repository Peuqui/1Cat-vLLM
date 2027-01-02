// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Plans of pipelines whose stages have different tensor-parallel widths.

use crate::plan::{resolve_on_volta, resolve_on_volta_with};
use serde_json::json;

use super::*;
use crate::AgreedPlanValues;
use crate::model_config::ModelConfig;
use crate::plan::{resolve_on_volta, resolve_on_volta_with};
use crate::pp_stages::stage_cards;
use crate::scheduler_config::{PdRole, SchedulerPolicyConfig};
use crate::short_prompt_chunking::ShortPromptChunking;

const GIB: u64 = 1024 * 1024 * 1024;

/// The cards of a 1,2,2 run in stage order: card 1 alone, cards 3 and 4, cards 0 and 2.
const DEVICE_ORDER: [i32; 5] = [1, 3, 4, 0, 2];

fn v100(id: i32, total_gib: u64, nvlink_peers_mask: u32) -> DeviceInfo {
    DeviceInfo {
        device_id: id,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: total_gib * GIB,
        free_vram_bytes: Some((total_gib - 1) * GIB),
        nvlink_peers_mask,
        ecc_uncorrected: 0,
        name: "Tesla V100-SXM2-32GB".to_string(),
    }
}

/// `n` fully NVLink-meshed 32 GiB cards; card 3 has 16 GiB.
fn cards(n: usize) -> Vec<DeviceInfo> {
    let all_bits = (1u32 << n) - 1;
    (0..n as i32)
        .map(|id| v100(id, if id == 3 { 16 } else { 32 }, all_bits & !(1u32 << id)))
        .collect()
}

fn mixed_config(widths: &str, devices: Vec<i32>) -> EngineConfig {
    EngineConfig {
        stage_layout: StageLayout::parse(widths).unwrap(),
        devices,
        max_concurrency: 4,
        max_context: 8192,
        mtp_steps: 0,
        strict_plan: false,
        ..EngineConfig::default()
    }
}

/// DeepSeek-V4.1 (the family with pipeline parallelism) cut down to 32 experts, so that one
/// stage of a third of its layers fits a single card.
fn small_deepseek(num_attention_heads: usize) -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "mxfp4", "scale_fmt": "ue8m0"},
        "vocab_size": 129280, "hidden_size": 5120, "intermediate_size": 12288,
        "num_hidden_layers": 40, "num_attention_heads": num_attention_heads,
        "num_key_value_heads": 64, "head_dim": 192, "n_routed_experts": 32,
        "num_experts_per_tok": 8, "moe_intermediate_size": 1536,
        "shared_expert_intermediate_size": 1536
    }))
    .unwrap()
}

/// Plans without decode context parallelism, whose size follows the stage width (see
/// `one_dcp_size_has_to_serve_every_stage`).
fn plan_without_dcp(config: &EngineConfig, model: &ModelConfig) -> Result<SM70ExecutionPlan> {
    resolve_on_volta_with(config, &cards(5), model, false, Default::default())
}

#[test]
fn stages_of_different_widths_take_their_cards_from_the_device_list_in_order() {
    let hw = cards(5);
    let selected: Vec<&DeviceInfo> = DEVICE_ORDER
        .iter()
        .map(|&id| hw.iter().find(|c| c.device_id == id).unwrap())
        .collect();
    let config = mixed_config("1,2,2", DEVICE_ORDER.to_vec());
    assert!(config.stage_groups(&config.devices).is_some());
    assert_eq!(config.world_size(), 5);
    assert_eq!(config.pp_size(), 3);
    let stages = stage_cards(&config, &selected);
    let first_cards: Vec<i32> = stages.iter().map(|c| c.device_id).collect();
    assert_eq!(first_cards, vec![1, 3, 0]);
    // A stage is limited by the smallest card of its group: card 3 has 16 GiB.
    let totals: Vec<u64> = stages.iter().map(|c| c.total_vram_bytes / GIB).collect();
    assert_eq!(totals, vec![32, 16, 32]);
    for (stage, expected) in [(0, vec![1]), (1, vec![3, 4]), (2, vec![0, 2])] {
        let own = config.for_stage(stage).unwrap();
        assert_eq!(own.stage_devices(), expected);
        assert_eq!(own.tp_size(), expected.len());
    }
}

#[test]
fn a_card_twice_in_one_stage_of_a_mixed_layout_is_refused() {
    let model = small_deepseek(64);
    // Stage 0 has one card, so groups of its width would never hold the repeated card twice.
    let twice = mixed_config("1,2,2", vec![1, 3, 3, 0, 2]);
    let error = plan_without_dcp(&twice, &model).unwrap_err().to_string();
    assert!(error.contains("duplicate GPU device 3"), "{error}");
}

#[test]
fn a_mixed_layout_resolves_to_a_plan_that_reports_every_stage_width() {
    let model = small_deepseek(64);
    let config = mixed_config("1,2,2", DEVICE_ORDER.to_vec());
    let plan = plan_without_dcp(&config, &model).unwrap();
    assert_eq!(plan.stage_layout.widths(), [1, 2, 2]);
    assert_eq!(plan.pp_size(), 3);
    assert_eq!(plan.tp_size(), 1, "stage 0 plans its own width");
    assert!(plan.manifest_string().contains("TP=1,2,2 PP=3"));
    let stage1 = plan_without_dcp(&config.for_stage(1).unwrap(), &model).unwrap();
    assert_eq!(stage1.tp_size(), 2);
    assert_eq!(stage1.stage_layout.widths(), plan.stage_layout.widths());
    // Every process plans the same pipeline: same split, same shared block count.
    let (a, b) = (plan.pp_stages.unwrap(), stage1.pp_stages.unwrap());
    assert_eq!(a.layer_counts(), b.layer_counts());
    assert_eq!(a.num_kv_blocks(), b.num_kv_blocks());
}

#[test]
fn a_stage_plans_without_the_free_memory_of_any_card() {
    let model = small_deepseek(64);
    let config = mixed_config("1,2,2", DEVICE_ORDER.to_vec());
    let plan = |config: &EngineConfig, cards: &[DeviceInfo]| {
        SM70ExecutionPlan::resolve_with_dcp(config, cards, &model, false)
    };
    let expected = plan(&config, &cards(5)).unwrap().vram.num_kv_blocks;
    // A stage measures its own cards only, and the plan of a pipeline counts total memory.
    let mut hw = cards(5);
    for card in hw.iter_mut() {
        card.free_vram_bytes = None;
    }
    for stage in 0..3 {
        let own = config.for_stage(stage).unwrap();
        assert_eq!(plan(&own, &hw).unwrap().vram.num_kv_blocks, expected);
    }
}

#[test]
fn every_stage_is_priced_with_its_own_width() {
    let model = small_deepseek(64);
    let mixed = plan_without_dcp(&mixed_config("1,2,2", DEVICE_ORDER.to_vec()), &model).unwrap();
    let single = plan_without_dcp(&mixed_config("1,1,1", vec![1, 3, 0]), &model).unwrap();
    let (mixed, single) = (mixed.pp_stages.unwrap(), single.pp_stages.unwrap());
    let weights = |plan: &PpStagePlan, stage: usize| plan.stages[stage].estimated_weights_bytes;
    // Stage 0 has one card in both layouts; stages 1 and 2 hold half as much per card on two.
    assert_eq!(weights(&mixed, 0), weights(&single, 0));
    for stage in 1..3 {
        assert!(
            weights(&mixed, stage) < weights(&single, stage) * 3 / 4,
            "stage {stage}: {} vs {}",
            weights(&mixed, stage),
            weights(&single, stage)
        );
    }
}

#[test]
fn the_pipeline_shares_the_block_count_of_its_bottleneck_stage() {
    let model = small_deepseek(64);
    let plan = plan_without_dcp(&mixed_config("1,2,2", DEVICE_ORDER.to_vec()), &model).unwrap();
    let pp = plan.pp_stages.as_ref().unwrap();
    let blocks: Vec<usize> = pp.stages.iter().map(|s| s.num_kv_blocks.unwrap()).collect();
    let fewest = *blocks.iter().min().unwrap();
    assert_eq!(blocks[pp.sizing_stage], fewest, "{blocks:?}");
    assert_eq!(pp.num_kv_blocks(), fewest);
    assert_eq!(plan.vram.num_kv_blocks, fewest);
    // Stage 1 runs on cards 3 and 4 and is limited by the 16 GiB of card 3; moved to stage 2, the
    // small card costs stage 2 the blocks instead.
    let moved = plan_without_dcp(&mixed_config("1,2,2", vec![1, 0, 2, 3, 4]), &model).unwrap();
    let moved = moved.pp_stages.unwrap();
    let blocks_of = |plan: &PpStagePlan, stage: usize| plan.stages[stage].num_kv_blocks.unwrap();
    assert!(blocks_of(pp, 1) < blocks_of(&moved, 1), "{blocks:?}");
    assert!(blocks_of(&moved, 2) < blocks_of(pp, 2), "{blocks:?}");
}

#[test]
fn a_card_list_that_is_neither_the_own_stage_nor_all_stages_is_refused() {
    let model = small_deepseek(64);
    // Three cards: neither the one card of stage 0 nor the five of the whole pipeline.
    let err = plan_without_dcp(&mixed_config("1,2,2", vec![0, 1, 2]), &model)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("count 3 != local tp_size (1) or world_size (5)"),
        "{err}"
    );
    // One card is the own stage of stage 0, but not of stage 1, which is two cards wide.
    let stage1 = mixed_config("1,2,2", vec![0]).for_stage(1).unwrap();
    let err = plan_without_dcp(&stage1, &model).unwrap_err().to_string();
    assert!(
        err.contains("count 1 != local tp_size (2) or world_size (5)"),
        "{err}"
    );
}

/// One stage per node: the stage lists only its own cards and plans every stage on them, each with
/// the width of that stage.
#[test]
fn a_stage_that_lists_only_its_own_cards_prices_every_stage_with_its_width() {
    let model = small_deepseek(64);
    let full = plan_without_dcp(&mixed_config("1,2,2", DEVICE_ORDER.to_vec()), &model).unwrap();
    let own_cards = mixed_config("1,2,2", vec![0, 2]).for_stage(2).unwrap();
    assert!(own_cards.stage_groups(&own_cards.devices).is_none());
    let own = plan_without_dcp(&own_cards, &model).unwrap();
    assert_eq!(own.tp_size(), 2);
    assert_eq!(own.stage_layout.widths(), [1, 2, 2]);
    let (full, own) = (full.pp_stages.unwrap(), own.pp_stages.unwrap());
    assert_eq!(own.layer_counts(), full.layer_counts());
    for stage in 0..3 {
        assert_eq!(
            own.stages[stage].estimated_weights_bytes, full.stages[stage].estimated_weights_bytes,
            "stage {stage}"
        );
    }
    // Stage 1 is planned on the two 32 GiB cards of this node, not on the 16 GiB card it runs on.
    assert!(own.stages[1].usable_vram_bytes > full.stages[1].usable_vram_bytes);
}

#[test]
fn every_wide_stage_needs_its_own_nvlink_mesh() {
    let config = mixed_config("1,2,2", DEVICE_ORDER.to_vec());
    let mut hw = cards(5);
    // The one-card stage needs no link at all.
    hw[1].nvlink_peers_mask = 0;
    assert!(config.nvlink_full_mesh(&hw));
    // Stage 2 runs on cards 0 and 2; without a link between them its group is not meshed.
    hw[0].nvlink_peers_mask &= !(1 << 2);
    hw[2].nvlink_peers_mask &= !1;
    assert!(!config.nvlink_full_mesh(&hw));
}

#[test]
fn a_uniform_layout_prints_the_width_once() {
    let model = small_deepseek(64);
    let config = EngineConfig {
        stage_layout: StageLayout::uniform(1, 4).unwrap(),
        ..mixed_config("1", (0..4).collect())
    };
    let plan = plan_without_dcp(&config, &model).unwrap();
    assert!(plan.manifest_string().contains("TP=1 PP=4"));
}

#[test]
fn heads_that_a_stage_width_does_not_divide_name_the_stage() {
    // Six attention heads split over two cards, not over four.
    let model = small_deepseek(6);
    let err = plan_without_dcp(&mixed_config("1,4", vec![0, 1, 2, 3, 4]), &model)
        .unwrap_err()
        .to_string();
    assert!(err.contains("pipeline stage 1 (TP4)"), "{err}");
    assert!(err.contains("num_attention_heads (6)"), "{err}");
    // The same model plans when every stage width divides the heads.
    plan_without_dcp(&mixed_config("1,2,2", DEVICE_ORDER.to_vec()), &model).unwrap();
}

#[test]
fn one_dcp_size_has_to_serve_every_stage() {
    let model = small_deepseek(64);
    // DeepSeek follows the stage width with its decode context parallelism: TP1 needs 1, TP2 2.
    let err = resolve_on_volta(
        &mixed_config("1,2,2", DEVICE_ORDER.to_vec()),
        &cards(5),
        &model,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("pipeline stage 1 (TP2)") && err.contains("DCP"),
        "{err}"
    );
    // Widths that resolve to the same DCP size plan with it: TP4 and TP8 both use DCP 4.
    let plan =
        resolve_on_volta(&mixed_config("4,8", (0..12).collect()), &cards(12), &model).unwrap();
    assert_eq!(plan.dcp_size, 4);
}

#[test]
fn disaggregated_prefill_decode_needs_equal_stage_widths() {
    let model = small_deepseek(64);
    let scheduler = SchedulerPolicyConfig {
        pd_role: PdRole::Prefill,
        ..SchedulerPolicyConfig::default()
    };
    let err = resolve_on_volta_with(
        &mixed_config("1,2,2", DEVICE_ORDER.to_vec()),
        &cards(5),
        &model,
        false,
        scheduler,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("equal width") && err.contains("TP=1,2,2"),
        "{err}"
    );
}

/// Every stage process plans on its own and the master compares the shared values of its plan with
/// each stage's at the hello. Started with the same `--max-concurrency` and `--max-context`, every
/// stage of a layout comes to the master's values, whether it lists the cards of all stages or only
/// its own, and whatever memory share it runs with: no stage has to plan again.
#[test]
fn every_stage_of_a_layout_comes_to_the_values_the_master_compares() {
    let model = small_deepseek(64);
    let hw = cards(12);
    // Without DCP (its size follows the width, so 1,2,2 cannot use it) and with DCP 4 (4,8).
    let cases = [
        ("1,2,2", false),
        ("2,2", false),
        ("1,1,1,1,1", false),
        ("4,8", true),
    ];
    for (widths, dcp) in cases {
        let all: Vec<i32> = (0..StageLayout::parse(widths).unwrap().world_size() as i32).collect();
        let full = mixed_config(widths, all.clone());
        let master = SM70ExecutionPlan::resolve_with_dcp(&full, &hw, &model, dcp).unwrap();
        let shared = AgreedPlanValues::of(&master);
        let expected = [
            master.block_size,
            master.dcp_size,
            master.max_concurrency,
            master.prefill_chunk,
            master.max_context,
        ];
        assert_eq!(shared.values(), expected.map(|value| value as u64));
        for stage in 1..full.pp_size() {
            let all_cards = full.for_stage(stage).unwrap();
            let own_cards = EngineConfig {
                devices: all[full.stage_layout.stage_range(stage).unwrap()].to_vec(),
                gpu_memory_util: 0.8,
                ..all_cards.clone()
            };
            for config in [all_cards, own_cards] {
                let plan = SM70ExecutionPlan::resolve_with_dcp(&config, &hw, &model, dcp).unwrap();
                assert_eq!(
                    AgreedPlanValues::of(&plan),
                    shared,
                    "{widths} stage {stage} cards {:?}",
                    config.devices
                );
            }
        }
    }
}

/// One stage per node, each process seeing only its own card, all with the same flags and the
/// context and batch left automatic: the process on a 7.5 GiB card plans a smaller batch and context
/// than those on 32 GiB cards. Planned again with the values all stages agree on, every stage comes
/// to exactly those, so all of them size their step buffers, block tables and slots alike.
#[test]
fn stages_that_plan_apart_come_to_the_agreed_values_when_they_plan_again() {
    let model = small_deepseek(64);
    let mut hw = cards(5);
    hw[3].total_vram_bytes = 75 * GIB / 10;
    hw[3].free_vram_bytes = Some(7 * GIB);
    let plan = |config: &EngineConfig| {
        AgreedPlanValues::of(
            &SM70ExecutionPlan::resolve_with_dcp(config, &hw, &model, false).unwrap(),
        )
    };
    let full = EngineConfig {
        max_concurrency: 0,
        max_context: 0,
        strict_plan: true,
        ..mixed_config("1,1,1,1,1", (0..5).collect())
    };
    let configs: Vec<EngineConfig> = (0..5)
        .map(|stage| EngineConfig {
            devices: vec![stage as i32],
            ..full.for_stage(stage).unwrap()
        })
        .collect();
    let planned: Vec<AgreedPlanValues> = configs.iter().map(&plan).collect();
    let (large, small) = (planned[0].values(), planned[3].values());
    // max_concurrency and max_context
    for index in [2, 4] {
        assert!(small[index] < large[index], "{planned:?}");
    }
    let agreed = AgreedPlanValues::agree(&planned[0], &planned[1..]);
    assert_eq!(
        agreed, planned[3],
        "the smallest card sets every sized value"
    );
    for (stage, config) in configs.iter().enumerate() {
        assert_eq!(
            plan(&agreed.applied_to(config).unwrap()),
            agreed,
            "stage {stage}"
        );
    }
}

/// Flags given to some stages only: the agreement takes each value from the stage that planned
/// the smallest, a strict plan keeps a given flag or stops before any link, and without it the
/// flag is lowered like an automatic value. After loading, the master checks the agreed context
/// against the usable KV blocks with the user's flags, and only clamps it to them.
#[test]
fn flags_given_to_some_stages_mix_into_the_agreement_and_hold_under_a_strict_plan() {
    let model = small_deepseek(64);
    let mut hw = cards(5);
    hw[3].total_vram_bytes = 75 * GIB / 10;
    hw[3].free_vram_bytes = Some(7 * GIB);
    let resolve = |config: &EngineConfig| {
        SM70ExecutionPlan::resolve_with_dcp(config, &hw, &model, false).unwrap()
    };
    let full = EngineConfig {
        max_concurrency: 0,
        max_context: 0,
        strict_plan: true,
        ..mixed_config("1,1,1,1,1", (0..5).collect())
    };
    let mut configs: Vec<EngineConfig> = (0..5)
        .map(|stage| EngineConfig {
            devices: vec![stage as i32],
            ..full.for_stage(stage).unwrap()
        })
        .collect();
    configs[0].max_context = 196608;
    configs[1].max_concurrency = 2;
    let planned: Vec<AgreedPlanValues> = configs
        .iter()
        .map(|config| AgreedPlanValues::of(&resolve(config)))
        .collect();
    let agreed = AgreedPlanValues::agree(&planned[0], &planned[1..]);
    // The batch comes from stage 1's flag, the context from the 7.5 GiB card of stage 3.
    let (batch, context) = (agreed.values()[2], agreed.values()[4]);
    assert_eq!(batch, 2);
    assert_eq!(context, planned[3].values()[4]);
    assert!(
        planned[3].values()[2] > batch && planned[1].values()[4] > context,
        "{planned:?}"
    );
    for (stage, config) in configs.iter().enumerate().skip(1) {
        let replanned = resolve(&agreed.applied_to(config).unwrap());
        assert_eq!(AgreedPlanValues::of(&replanned), agreed, "stage {stage}");
    }
    let err = agreed.applied_to(&configs[0]).unwrap_err().to_string();
    assert!(
        err.contains(&format!(
            "--max-context 196608 was given, the PP stages agreed on {context}"
        )),
        "{err}"
    );
    let lowered = EngineConfig {
        strict_plan: false,
        ..configs[0].clone()
    };
    let mut master = resolve(&agreed.applied_to(&lowered).unwrap());
    assert_eq!(AgreedPlanValues::of(&master), agreed);
    // A capacity between the agreed context and the flag keeps the agreed context; a smaller one
    // clamps it, as on a single node.
    let block_size = master.block_size;
    let between = (context as usize).div_ceil(block_size) + 1;
    assert!(between * block_size < 196608);
    master.reconcile_context(&lowered, between).unwrap();
    assert_eq!(master.max_context, context as usize);
    master.reconcile_context(&lowered, between / 2).unwrap();
    assert_eq!(master.max_context, between / 2 * block_size);
}

#[test]
fn a_stage_outside_the_layout_cannot_become_a_config() {
    let config = mixed_config("1,2,2", DEVICE_ORDER.to_vec());
    let err = config.for_stage(3).unwrap_err().to_string();
    assert!(
        err.contains("pipeline stage 3") && err.contains("1,2,2"),
        "{err}"
    );
}

/// GLM-5.4 keeps the budget of its own config: a list with the cards of all stages is measured and
/// sized on the own stage's cards only.
#[test]
fn a_looped_pipeline_counts_the_own_cards_out_of_all_listed_ones() {
    let model = crate::fixtures::glm54_config().unwrap();
    let hw: Vec<DeviceInfo> = (0..16)
        .map(|id| v100(id, 32, 0xffff & !(1 << id)))
        .collect();
    let config = EngineConfig {
        stage_layout: StageLayout::uniform(4, 4).unwrap(),
        devices: (0..16).collect(),
        max_concurrency: 4,
        mtp_steps: 0,
        ..EngineConfig::default()
    };
    let blocks = |cards: &[DeviceInfo]| {
        resolve_on_volta(&config, cards, &model).map(|plan| plan.vram.num_kv_blocks)
    };
    let expected = blocks(&hw).unwrap();
    // The other stages' cards are neither measured nor large enough.
    let mut others = hw.clone();
    for card in &mut others[4..] {
        card.free_vram_bytes = None;
        card.total_vram_bytes = 1;
    }
    assert_eq!(blocks(&others).unwrap(), expected);
    let mut own = hw;
    own[1].free_vram_bytes = None;
    let err = blocks(&own).unwrap_err().to_string();
    assert!(err.contains("free VRAM of GPU 1 was not measured"), "{err}");
}

/// Every process whose plan came to more than the agreed chunk plans again with it, and that plan
/// holds the short-prompt chunk against the chunk it really gets.
#[test]
fn planning_again_with_the_agreed_chunk_checks_the_short_prompt_chunk() {
    let model = small_deepseek(64);
    let config = mixed_config("1,2,2", DEVICE_ORDER.to_vec());
    let scheduler = SchedulerPolicyConfig {
        short_prompt_chunking: ShortPromptChunking::from_flags(Some(2048), Some(4096)).unwrap(),
        ..SchedulerPolicyConfig::default()
    };
    let resolve =
        |config: &EngineConfig| resolve_on_volta_with(config, &cards(5), &model, false, scheduler);
    let planned = AgreedPlanValues::of(&resolve(&config).unwrap());
    let mut agreed = planned.values().to_vec();
    agreed[3] = 1024;
    let agreed = AgreedPlanValues::from_wire(agreed).unwrap();
    let error = resolve(&agreed.applied_to(&config).unwrap())
        .unwrap_err()
        .to_string();
    assert!(error.contains("--short-prompt-chunk 2048"), "{error}");
}
