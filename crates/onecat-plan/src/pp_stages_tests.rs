// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Pipeline stage planning: the layer split, the per-stage budgets and the checks a stage runs
// against the plan.

use onecat_ops::DeviceInfo;

use super::*;
use crate::accel::SpecAccelPolicy;
use crate::backend::ArchBackend;
use crate::fixtures::{deepseek_config, glm54_config};
use crate::plan::SM70ExecutionPlan;
use crate::test_pack::{PackDir, write_fake_onecw};

const GIB: u64 = 1024 * 1024 * 1024;

fn v100(id: i32, total_gib: u64, free_gib: u64) -> DeviceInfo {
    DeviceInfo {
        device_id: id,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: total_gib * GIB,
        free_vram_bytes: Some(free_gib * GIB),
        nvlink_peers_mask: 0,
        ecc_uncorrected: 0,
        name: "Tesla V100-SXM2-32GB".to_string(),
    }
}

fn cards(free_gib: &[u64]) -> Vec<DeviceInfo> {
    free_gib
        .iter()
        .enumerate()
        .map(|(id, &free)| v100(id as i32, 32, free))
        .collect()
}

fn pipeline_config(pp_size: usize) -> EngineConfig {
    EngineConfig {
        stage_layout: crate::StageLayout::uniform(4, pp_size).unwrap(),
        mtp_steps: 0,
        max_concurrency: 4,
        ..EngineConfig::default()
    }
}

#[test]
fn stage_cards_follow_the_device_list_of_all_stages_or_repeat_the_own_cards() {
    let hw = [
        v100(0, 32, 31),
        v100(1, 16, 15),
        v100(2, 32, 31),
        v100(3, 32, 31),
    ];
    let refs: Vec<&DeviceInfo> = hw.iter().collect();
    let mut config = EngineConfig {
        stage_layout: crate::StageLayout::uniform(2, 2).unwrap(),
        devices: vec![0, 1, 2, 3],
        ..EngineConfig::default()
    };
    // The list names all stages: stage 0 is limited by the 16 GiB card among its two.
    let all = stage_cards(&config, &refs);
    assert_eq!(all.len(), 2);
    assert_eq!((all[0].device_id, all[0].total_vram_bytes), (0, 16 * GIB));
    assert_eq!((all[1].device_id, all[1].total_vram_bytes), (2, 32 * GIB));

    // A process that lists only its own cards plans every stage on them.
    config.devices = vec![0, 1];
    let own = stage_cards(&config, &refs[..2]);
    assert_eq!(own.len(), 2);
    assert!(own.iter().all(|c| c.total_vram_bytes == 16 * GIB));

    config.stage_layout = crate::StageLayout::uniform(2, 1).unwrap();
    assert!(stage_cards(&config, &refs).is_empty());
}

#[test]
fn stage_devices_are_the_own_section_of_a_list_of_all_stages() {
    let mut config = EngineConfig {
        stage_layout: crate::StageLayout::uniform(2, 3)
            .unwrap()
            .at_stage(1)
            .unwrap(),
        devices: vec![5, 4, 3, 2, 1, 0],
        ..EngineConfig::default()
    };
    assert!(config.stage_groups(&config.devices).is_some());
    assert_eq!(config.stage_devices(), vec![3, 2]);
    // A stage outside the pipeline cannot be named at all.
    assert!(config.stage_layout.clone().at_stage(3).is_err());
    // A process that lists only its own cards runs on all of them.
    config.devices = vec![3, 2];
    assert!(config.stage_groups(&config.devices).is_none());
    assert_eq!(config.stage_devices(), vec![3, 2]);
}

#[test]
fn deepseek_takes_its_legal_cut_defaults_and_the_other_counts_are_even() {
    let model = deepseek_config().unwrap();
    let plan =
        crate::plan::resolve_on_volta(&pipeline_config(4), &cards(&[31; 4]), &model).unwrap();
    let stages = plan.pp_stages.expect("a pipeline plan carries its stages");
    assert_eq!(stages.layer_counts(), vec![8, 12, 12, 8]);
    assert_eq!(stages.layer_split(), "8,12,12,8");
    assert_eq!(stages.stages[0].first_layer, 0);
    assert_eq!(stages.stages[3].first_layer, 32);

    for (pp_size, expected) in [
        (2, vec![20, 20]),
        (3, vec![14, 14, 12]),
        (5, vec![8, 8, 8, 8, 8]),
        (8, vec![5; 8]),
    ] {
        assert_eq!(pipeline_layer_split(&model, pp_size).unwrap(), expected);
    }
    assert!(pipeline_layer_split(&model, 0).is_err());
    assert!(pipeline_layer_split(&model, 41).is_err());
}

/// The split is the identity of a pack: a flag that moved it would make every pack made before the
/// flag changed fail the stage's check or force a full repack.
#[test]
fn the_layer_split_does_not_depend_on_runtime_flags_or_cards() {
    let model = deepseek_config().unwrap();
    for pp_size in [2, 3, 4] {
        let split = |config: &EngineConfig, hw: &[DeviceInfo]| {
            SM70ExecutionPlan::resolve_for_arch(ArchBackend::Sm70, config, hw, &model)
                .unwrap()
                .pp_stages
                .unwrap()
                .layer_counts()
        };
        let base = split(&pipeline_config(pp_size), &cards(&[31; 4]));
        assert_eq!(base, pipeline_layer_split(&model, pp_size).unwrap());
        let variants = [
            EngineConfig {
                gpu_memory_util: 0.95,
                ..pipeline_config(pp_size)
            },
            EngineConfig {
                prefill_chunk: 8192,
                ..pipeline_config(pp_size)
            },
            EngineConfig {
                max_concurrency: 64,
                ..pipeline_config(pp_size)
            },
            EngineConfig {
                max_context: 131_072,
                ..pipeline_config(pp_size)
            },
        ];
        for config in &variants {
            assert_eq!(split(config, &cards(&[31; 4])), base, "pp {pp_size}");
        }
        assert_eq!(split(&pipeline_config(pp_size), &cards(&[12; 4])), base);
    }
}

#[test]
fn a_stage_holds_the_embedding_or_the_head_only_where_the_model_has_them() {
    let model = deepseek_config().unwrap();
    let budget = |share: StageShare| {
        compute_generic_vram_budget(
            &pipeline_config(4),
            &model,
            (SpecAccelPolicy::None, 0),
            1,
            4096,
            share,
            32 * GIB,
            32 * GIB,
            None,
            crate::DEFAULT_PREFIX_STATE_VRAM_RATIO,
        )
        .0
    };
    let stage = |first_layer, is_first, is_last| StageShare {
        first_layer,
        num_layers: 10,
        is_first,
        is_last,
    };
    let first = budget(stage(0, true, false)).estimated_weights_bytes;
    let middle = budget(stage(10, false, false)).estimated_weights_bytes;
    let last = budget(stage(30, false, true)).estimated_weights_bytes;
    let vocab_bytes = (model.vocab_size * model.hidden_size * 2) as u64;
    // Same layer count, so the difference is the embedding resp. the untied head (x1.03 slack).
    assert!(
        first.abs_diff(middle + vocab_bytes) < vocab_bytes / 20,
        "first {first} middle {middle}"
    );
    assert!(last > middle, "last {last} middle {middle}");
}

#[test]
fn deepseek_comp_rows_follow_the_caches_a_stage_owns_or_imports() {
    let model = deepseek_config().unwrap();
    let rows = |first_layer, num_layers| {
        deepseek_v41_comp_rows_per_block(
            StageShare {
                first_layer,
                num_layers,
                is_first: first_layer == 0,
                is_last: first_layer + num_layers == model.num_hidden_layers,
            },
            16,
        )
    };
    // One stage: three ratio-2 caches and one ratio-1 cache, 2.5 rows per token.
    assert_eq!(rows(0, 40), 40);
    // The even four-stage split owns exactly one row per token on every stage.
    for first in [0, 10, 20, 30] {
        assert_eq!(rows(first, 10), 16, "layers {first}..{}", first + 10);
    }
    // The tuned split: stage 0 owns one ratio-2 cache; the 12-layer stages own or import two rows' worth.
    assert_eq!(
        (rows(0, 8), rows(8, 12), rows(20, 12), rows(32, 8)),
        (8, 16, 16, 16)
    );
    // Two stages: 1.5 rows on the first half, 1.0 on the second.
    assert_eq!((rows(0, 20), rows(20, 20)), (24, 16));
}

#[test]
fn stages_plan_from_total_vram_so_every_process_computes_the_same_plan() {
    let model = deepseek_config().unwrap();
    let config = pipeline_config(4);
    // Each stage process sees other foreign memory on the cards.
    let quiet = SM70ExecutionPlan::resolve_for_arch(
        ArchBackend::Sm70,
        &config,
        &cards(&[31, 31, 31, 31]),
        &model,
    )
    .unwrap();
    let busy = SM70ExecutionPlan::resolve_for_arch(
        ArchBackend::Sm70,
        &config,
        &cards(&[20, 12, 25, 31]),
        &model,
    )
    .unwrap();
    assert_eq!(quiet.vram.num_kv_blocks, busy.vram.num_kv_blocks);
    assert_eq!(quiet.max_context, busy.max_context);
    assert_eq!(
        quiet.pp_stages.unwrap().layer_counts(),
        busy.pp_stages.unwrap().layer_counts()
    );
}

#[test]
fn a_single_process_refuses_a_card_whose_free_vram_was_not_measured() {
    let model = deepseek_config().unwrap();
    let config = pipeline_config(1);
    let mut unmeasured = cards(&[31, 31, 31, 31]);
    unmeasured[2].free_vram_bytes = None;
    let err = crate::plan::resolve_on_volta(&config, &unmeasured, &model)
        .unwrap_err()
        .to_string();
    assert!(err.contains("free VRAM of GPU 2 was not measured"), "{err}");
    // A pipeline plans from total VRAM and never reads the free memory of the cards.
    let pipeline = pipeline_config(4);
    assert!(crate::plan::resolve_on_volta(&pipeline, &unmeasured, &model).is_ok());
}

#[test]
fn a_pipeline_plan_is_sized_by_its_bottleneck_stage() {
    let model = deepseek_config().unwrap();
    let plan = SM70ExecutionPlan::resolve_for_arch(
        ArchBackend::Sm70,
        &pipeline_config(4),
        &cards(&[31; 4]),
        &model,
    )
    .unwrap();
    let stages = plan.pp_stages.clone().unwrap();
    let smallest = stages
        .stages
        .iter()
        .filter_map(|s| s.num_kv_blocks)
        .min()
        .unwrap();
    assert_eq!(plan.vram.num_kv_blocks, smallest);
    assert_eq!(stages.num_kv_blocks(), smallest);
    assert_eq!(
        stages.stages[stages.sizing_stage].num_kv_blocks,
        Some(smallest)
    );
    assert!(plan.manifest_string().contains("[8b] PP stages"));
}

#[test]
fn the_summary_names_a_gpu_per_stage_only_when_the_stages_have_their_own_cards() {
    let model = deepseek_config().unwrap();
    let summary = |config: &EngineConfig, free: &[u64]| {
        SM70ExecutionPlan::resolve_for_arch(ArchBackend::Sm70, config, &cards(free), &model)
            .unwrap()
            .pp_stages
            .unwrap()
            .summary()
    };
    // A process that sees only its own stage's cards plans every stage on them: one GPU number
    // for all stages would be wrong.
    let own = summary(&pipeline_config(4), &[31; 4]);
    assert!(own.contains("s0=local cards"), "{own}");
    assert!(own.contains("s3=local cards"), "{own}");
    assert!(!own.contains("GPU"), "{own}");
    // A device list of all stages: every stage names its first card.
    let config = EngineConfig {
        devices: (0..16).collect(),
        ..pipeline_config(4)
    };
    let all = summary(&config, &[31; 16]);
    assert!(all.contains("s0=GPU0 "), "{all}");
    assert!(all.contains("s3=GPU12 "), "{all}");
}

fn sample_stages() -> PpStagePlan {
    let model = deepseek_config().unwrap();
    SM70ExecutionPlan::resolve_for_arch(
        ArchBackend::Sm70,
        &pipeline_config(4),
        &cards(&[31; 4]),
        &model,
    )
    .unwrap()
    .pp_stages
    .unwrap()
}

#[test]
fn a_pack_with_another_layer_split_than_the_plan_keeps_its_layers() {
    let stages = sample_stages();
    assert_eq!(
        stages.check_stage_layers(1, &(8..20)).unwrap(),
        StageLayers::AsPlanned
    );
    // A pack made with `--layer-split 10,10,10,10` is the user's choice: it stays valid and the
    // plan says what it had planned for the stage.
    assert_eq!(
        stages.check_stage_layers(1, &(10..20)).unwrap(),
        StageLayers::Differs { planned: 8..20 }
    );
    // Only a range outside the model is refused.
    for held in [20..41, 5..5] {
        let err = stages.check_stage_layers(1, &held).unwrap_err().to_string();
        assert!(err.contains("not within the model's 40 layers"), "{err}");
    }
    assert!(stages.check_stage_layers(4, &(0..8)).is_err());
}

#[test]
fn a_card_without_the_planned_memory_free_is_refused_before_loading() {
    let stages = sample_stages();
    let needed = stages.stages[2].required_vram_bytes;
    // A card with less free than the plan's whole budget still holds the stage: the KV pool is
    // sized from what is free after loading.
    let budget = (32.0 * GIB as f64 * f64::from(EngineConfig::default().gpu_memory_util)) as u64;
    assert!(needed < budget, "{needed} of {budget}");
    stages.check_card_free(2, 2, needed).unwrap();
    let err = stages
        .check_card_free(2, 2, needed - 1)
        .unwrap_err()
        .to_string();
    assert!(err.contains("stage 2"), "{err}");
    assert!(err.contains("GPU 2"), "{err}");
    assert!(err.contains("free the card"), "{err}");
    assert!(stages.check_card_free(9, 0, needed).is_err());
}

/// Eight V100 in a DGX-1 style hybrid cube mesh: cards 0-3 and 4-7 are each fully NVLink-meshed,
/// but no card of one group is connected to a card of the other.
fn two_meshed_groups_of_four() -> Vec<DeviceInfo> {
    (0..8)
        .map(|id| {
            let group_bits = if id < 4 { 0b0000_1111 } else { 0b1111_0000 };
            DeviceInfo {
                nvlink_peers_mask: group_bits & !(1u32 << id),
                ..v100(id, 32, 31)
            }
        })
        .collect()
}

#[test]
fn stages_that_are_each_fully_meshed_use_nvlink_although_the_stages_are_not_connected() {
    let hw = two_meshed_groups_of_four();
    for stage in 0..2 {
        let config = EngineConfig {
            devices: (0..8).collect(),
            stage_layout: crate::StageLayout::uniform(4, 2)
                .unwrap()
                .at_stage(stage)
                .unwrap(),
            ..pipeline_config(2)
        };
        let plan = SM70ExecutionPlan::resolve_for_arch(
            ArchBackend::Sm70,
            &config,
            &hw,
            &deepseek_config().unwrap(),
        )
        .unwrap();
        assert!(
            plan.nvlink_full_mesh,
            "stage {stage}: the plan sees no full mesh"
        );
        assert_eq!(
            plan.accel.comm.policy,
            crate::accel::CommAccelPolicy::P2pLl1Rtt,
            "stage {stage}: {}",
            plan.accel.comm.reason
        );
    }
}

#[test]
fn a_stage_whose_own_cards_are_not_meshed_falls_back_to_pcie_for_the_whole_pipeline() {
    let mut hw = two_meshed_groups_of_four();
    // Card 5 loses its link to card 6: stage 1 is no longer a full mesh.
    hw[5].nvlink_peers_mask &= !(1 << 6);
    let config = EngineConfig {
        devices: (0..8).collect(),
        ..pipeline_config(2)
    };
    let plan = SM70ExecutionPlan::resolve_for_arch(
        ArchBackend::Sm70,
        &config,
        &hw,
        &deepseek_config().unwrap(),
    )
    .unwrap();
    assert!(!plan.nvlink_full_mesh);
    assert_eq!(
        plan.accel.comm.policy,
        crate::accel::CommAccelPolicy::PcieLl
    );
}

/// The last stage of DeepSeek V4.1 has less KV per token than RoPE table per token: on a tight
/// card the table of its largest conceivable context does not fit although the requested one does.
#[test]
fn a_stage_sizes_its_rope_table_for_a_requested_context_that_fits() {
    let model = deepseek_config().unwrap();
    let share = StageShare {
        first_layer: 30,
        num_layers: 10,
        is_first: false,
        is_last: true,
    };
    let budget = |max_context, vram| {
        let config = EngineConfig {
            max_context,
            ..pipeline_config(4)
        };
        compute_generic_vram_budget(
            &config,
            &model,
            (SpecAccelPolicy::None, 0),
            1,
            4096,
            share,
            vram,
            vram,
            None,
            crate::DEFAULT_PREFIX_STATE_VRAM_RATIO,
        )
        .0
    };
    // Room for the weights, the working buffers and 150 MiB of KV.
    let roomy = budget(4096, 32 * GIB);
    let reserved =
        roomy.estimated_weights_bytes + roomy.activation_workspace_bytes + 150 * 1024 * 1024;
    let util = f64::from(EngineConfig::default().gpu_memory_util);
    let card = (reserved as f64 / util).ceil() as u64;
    assert!(budget(8192, card).kv_capacity_tokens >= 8192);
    assert!(budget(1 << 24, card).kv_capacity_tokens < 1 << 24);
}

/// DeepSeek-V4.1-Flash with the sizes of its checkpoint (the fixture is smaller).
fn flash_config() -> ModelConfig {
    ModelConfig::from_json_value(&serde_json::json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "mxfp4", "scale_fmt": "ue8m0"},
        "vocab_size": 129280, "hidden_size": 5120, "num_hidden_layers": 40,
        "num_attention_heads": 64, "num_key_value_heads": 1, "head_dim": 512,
        "n_routed_experts": 384, "num_experts_per_tok": 6, "moe_intermediate_size": 2304,
        "max_position_embeddings": 1_048_576
    }))
    .unwrap()
}

/// Plan of `docs/pp3-3node-v100-deployment.md`: PP3 x TP4 on 32 GiB V100.
fn flash_plan(mtp_steps: usize, max_context: usize, util: f32) -> SM70ExecutionPlan {
    flash_resolve(mtp_steps, max_context, util).unwrap()
}

fn flash_resolve(mtp_steps: usize, max_context: usize, util: f32) -> Result<SM70ExecutionPlan> {
    flash_resolve_stages(3, mtp_steps, max_context, util)
}

fn flash_resolve_stages(
    pp_size: usize,
    mtp_steps: usize,
    max_context: usize,
    util: f32,
) -> Result<SM70ExecutionPlan> {
    let mut hw = cards(&[31; 4]);
    for card in &mut hw {
        card.total_vram_bytes = 32_492 * 1024 * 1024;
        card.free_vram_bytes = Some(32_092 * 1024 * 1024);
    }
    let config = EngineConfig {
        mtp_steps,
        max_context,
        max_concurrency: 8,
        kv_codec: crate::config::KvCodecKind::Int8PerTokenHead,
        gpu_memory_util: util,
        ..pipeline_config(pp_size)
    };
    crate::plan::resolve_on_volta(&config, &hw, &flash_config())
}

#[test]
fn only_the_last_stage_pays_for_the_drafter() {
    let weights = |plan: SM70ExecutionPlan| {
        let stages = plan.pp_stages.unwrap().stages;
        stages
            .iter()
            .map(|s| s.estimated_weights_bytes)
            .collect::<Vec<_>>()
    };
    let with = weights(flash_plan(5, 393_216, 0.96));
    let without = weights(flash_plan(0, 393_216, 0.96));
    assert_eq!(with[..2], without[..2]);
    assert!(with[2] > without[2], "{with:?} {without:?}");
}

#[test]
fn a_stage_without_a_requested_context_plans_the_one_that_fits_its_card() {
    for util in [0.96, 0.98] {
        let plan = flash_plan(0, 0, util);
        assert!(plan.vram.kv_capacity_tokens >= plan.max_context);
        assert!(plan.max_context > 0);
    }
}

/// A planned context can be requested again: a stage that bounds its context by its own RoPE table
/// accepts the context it planned without a request, and the table it reserves holds that context:
/// the pool counts no more blocks than the table covers.
#[test]
fn a_stage_accepts_the_context_it_planned_without_a_request() {
    let model = deepseek_config().unwrap();
    let share = StageShare {
        first_layer: 30,
        num_layers: 10,
        is_first: false,
        is_last: true,
    };
    let budget = |max_context, vram| {
        let config = EngineConfig {
            max_context,
            ..pipeline_config(4)
        };
        compute_generic_vram_budget(
            &config,
            &model,
            (SpecAccelPolicy::None, 0),
            1,
            4096,
            share,
            vram,
            vram,
            None,
            crate::DEFAULT_PREFIX_STATE_VRAM_RATIO,
        )
        .0
    };
    let block_size = EngineConfig::default().block_size;
    let roomy = budget(4096, 32 * GIB);
    let reserved = roomy.estimated_weights_bytes + roomy.activation_workspace_bytes;
    let util = f64::from(EngineConfig::default().gpu_memory_util);
    // The bytes the RoPE table of a context needs beyond the one of 4096 tokens.
    let table = |ctx: usize| {
        let aux = |ctx| {
            let config = pipeline_config(4);
            crate::glimmer_budget::family_aux_headroom_bytes(&model, &config, None, 0, 0, ctx)
        };
        aux(ctx) - aux(4096)
    };
    for kv_mib in (20..=600).step_by(20) {
        let card = ((reserved + kv_mib * 1024 * 1024) as f64 / util).ceil() as u64;
        let capacity = budget(0, card).kv_capacity_tokens;
        let planned = capacity.min(model.max_position_embeddings).max(block_size);
        let planned_again = budget(planned, card);
        let again = planned_again.kv_capacity_tokens;
        assert!(
            planned_again.activation_workspace_bytes - roomy.activation_workspace_bytes
                >= table(planned),
            "{kv_mib} MiB: the reserved RoPE table does not hold {planned} tokens"
        );
        assert!(
            again >= planned,
            "{kv_mib} MiB: planned {planned}, fits {again}"
        );
    }
}

/// More memory never costs an automatic context half or more of its size: a stage gives up a
/// large prefill chunk when the smaller one at least doubles the context.
#[test]
fn an_automatic_context_does_not_collapse_with_more_memory() {
    let contexts: Vec<usize> = [0.90, 0.92, 0.94, 0.96, 0.98]
        .iter()
        .map(|&util| flash_resolve(0, 0, util).map_or(0, |plan| plan.max_context))
        .collect();
    for pair in contexts.windows(2) {
        assert!(2 * pair[1] > pair[0], "{contexts:?}");
    }
    assert!(
        contexts[3] >= contexts[2] && contexts[2] > 0,
        "{contexts:?}"
    );
}

/// Two chunk sizes without a single KV block do not end the ladder of a requested context.
#[test]
fn a_requested_context_is_planned_past_two_chunks_without_blocks() {
    for util in [0.755, 0.76, 0.765] {
        for max_context in [4096, 32_768, 131_072] {
            let plan = flash_resolve_stages(4, 0, max_context, util);
            assert!(plan.is_ok(), "{util} {max_context}: {:?}", plan.err());
        }
    }
}

#[test]
fn an_automatic_context_found_at_a_small_chunk_can_be_requested() {
    let auto = flash_plan(0, 0, 0.92).max_context;
    assert_eq!(flash_plan(0, auto, 0.92).max_context, auto);
}

/// The plan stage `stage` of the PP3 x TP4 run of [`flash_plan`] makes with `pack` as its pack.
fn flash_stage_plan(stage: usize, mtp_steps: usize, pack: Option<&PackDir>) -> SM70ExecutionPlan {
    let mut hw = cards(&[31; 4]);
    for card in &mut hw {
        card.total_vram_bytes = 32_492 * 1024 * 1024;
    }
    let config = EngineConfig {
        mtp_steps,
        max_concurrency: 8,
        kv_codec: crate::config::KvCodecKind::Int8PerTokenHead,
        gpu_memory_util: 0.96,
        pack_dir: pack.map_or_else(Default::default, |p| p.0.clone()),
        ..pipeline_config(3).for_stage(stage).unwrap()
    };
    crate::plan::resolve_on_volta(&config, &hw, &flash_config()).unwrap()
}

#[test]
fn a_stage_with_its_own_pack_is_planned_with_the_exact_size() {
    let estimated = flash_stage_plan(0, 0, None).pp_stages.unwrap();
    for stage in 0..3 {
        let arena = 20 * GIB + stage as u64;
        let pack = PackDir::new((4, 3, stage), arena, &[]);
        let plan = flash_stage_plan(stage, 0, Some(&pack));
        let stages = plan.pp_stages.clone().unwrap();
        for s in &stages.stages {
            let own = s.stage == stage;
            assert_eq!(s.weights_from_pack, own, "stage {}", s.stage);
            let expected = if own {
                arena
            } else {
                estimated.stages[s.stage].estimated_weights_bytes
            };
            assert_eq!(s.estimated_weights_bytes, expected, "stage {}", s.stage);
        }
        // The plan carries the own stage, and the card check asks for its exact size.
        assert_eq!(stages.sizing_stage, stage);
        assert_eq!(plan.vram.estimated_weights_bytes, arena);
        assert_eq!(
            stages.stages[stage].required_vram_bytes,
            arena
                + plan.vram.activation_workspace_bytes
                + plan.vram.gdn_state_bytes
                + MIN_PLANNED_KV_BLOCKS as u64 * plan.vram.kv_block_bytes
        );
        assert!(plan.manifest_string().contains("weights=20.00 GiB"));
    }
}

#[test]
fn estimates_of_other_stages_do_not_lower_the_plan_of_a_stage_that_knows_its_pack() {
    let pack = PackDir::new((4, 3, 2), 10 * GIB, &[]);
    let plan = flash_stage_plan(2, 0, Some(&pack));
    let stages = plan.pp_stages.clone().unwrap();
    let own = stages.stages[2].num_kv_blocks.unwrap();
    let others = stages.stages[..2]
        .iter()
        .filter_map(|s| s.num_kv_blocks)
        .min()
        .unwrap();
    assert!(others < own, "{others} {own}");
    assert_eq!(plan.vram.num_kv_blocks, own);
    assert_eq!(stages.num_kv_blocks(), own);
}

#[test]
fn without_a_pack_of_its_own_a_stage_plans_every_stage_from_estimates() {
    let estimated = flash_stage_plan(2, 0, None);
    let stages = estimated.pp_stages.clone().unwrap();
    assert!(stages.stages.iter().all(|s| !s.weights_from_pack));
    let fewest = stages.stages.iter().filter_map(|s| s.num_kv_blocks).min();
    assert_eq!(Some(estimated.vram.num_kv_blocks), fewest);
    assert!(estimated.manifest_string().contains("weights~="));
    // A pack of another stage, of another TP width or of a run without a pipeline is not the
    // stage's own: it prices nothing.
    for shape in [(4, 3, 1), (2, 3, 2), (4, 1, 0)] {
        let pack = PackDir::new(shape, 10 * GIB, &[]);
        let plan = flash_stage_plan(2, 0, Some(&pack));
        let other = plan.pp_stages.unwrap();
        assert!(
            other.stages.iter().all(|s| !s.weights_from_pack),
            "{shape:?}"
        );
        assert_eq!(plan.vram.num_kv_blocks, estimated.vram.num_kv_blocks);
    }
}

#[test]
fn a_pack_leaves_the_external_drafter_to_the_last_stage() {
    let arena = 20 * GIB;
    let weights = |stage: usize, tensors: &[(&str, &str, &str)]| {
        let pack = PackDir::new((4, 3, stage), arena, tensors);
        // The drafter sits beside the pack, as `has_dspark_sidecar` finds it.
        write_fake_onecw(&pack.0.join("dspark"), (4, 1, 0), GIB, &[]);
        flash_stage_plan(stage, 5, Some(&pack))
            .vram
            .estimated_weights_bytes
    };
    assert_eq!(weights(0, &[]), arena);
    assert_eq!(weights(1, &[]), arena);
    assert_eq!(weights(2, &[]), arena + 2 * GIB);
    // A drafter packed into the stage's own arena is not charged twice.
    assert_eq!(
        weights(2, &[("dspark.config_meta", "int32", "row_major")]),
        arena
    );
}

/// A looped family keeps the budget of its own config, from the memory that is free on its cards,
/// as without the stage planner.
#[test]
fn a_looped_pipeline_plans_from_free_vram() {
    let mut unmeasured = cards(&[31; 4]);
    unmeasured[0].free_vram_bytes = None;
    let config = EngineConfig {
        stage_layout: crate::StageLayout::uniform(4, 4).unwrap(),
        ..pipeline_config(4)
    };
    let model = glm54_config().unwrap();
    let err = crate::plan::resolve_on_volta(&config, &unmeasured, &model)
        .unwrap_err()
        .to_string();
    assert!(err.contains("free VRAM of GPU 0 was not measured"), "{err}");
}

/// A pack does not bring the chunk ladder of the stage planner to a looped family: with an
/// automatic context a tight stage keeps the chunk its own budget picked, and a stage that fits
/// no cache stays refused.
#[test]
fn a_looped_pipeline_with_a_pack_keeps_its_own_prefill_chunk() {
    let resolve = |arena_gib: f64| {
        let pack = PackDir::new((4, 4, 1), (arena_gib * GIB as f64) as u64, &[]);
        let config = EngineConfig {
            pack_dir: pack.0.clone(),
            gpu_memory_util: 0.96,
            max_context: 0,
            ..pipeline_config(4).for_stage(1).unwrap()
        };
        let model = glm54_config().unwrap();
        crate::plan::resolve_on_volta(&config, &cards(&[31; 4]), &model)
    };
    let tight = resolve(29.65).unwrap();
    assert_eq!(
        tight.prefill_chunk,
        EngineConfig::default().prefill_chunk,
        "{}",
        tight.max_context
    );
    let err = resolve(30.2).unwrap_err().to_string();
    assert!(err.contains("insufficient VRAM for KV cache"), "{err}");
}
