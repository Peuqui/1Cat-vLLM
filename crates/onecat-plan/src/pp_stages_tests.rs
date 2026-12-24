// SPDX-License-Identifier: Apache-2.0
// Pipeline stage planning: the layer split, the per-stage budgets and the checks a stage runs
// against the plan.

use onecat_ops::DeviceInfo;

use super::*;
use crate::accel::SpecAccelPolicy;
use crate::backend::ArchBackend;
use crate::fixtures::deepseek_config;
use crate::plan::SM70ExecutionPlan;
use crate::spec_drafter::SpecBudget;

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
fn deepseek_has_a_default_split_only_where_every_cut_is_legal() {
    let model = deepseek_config().unwrap();
    let plan = SM70ExecutionPlan::resolve_for_arch(
        ArchBackend::Sm70,
        &pipeline_config(4),
        &cards(&[31; 4]),
        &model,
    )
    .unwrap();
    let stages = plan.pp_stages.expect("a pipeline plan carries its stages");
    assert_eq!(stages.layer_counts(), vec![8, 12, 12, 8]);
    assert_eq!(stages.layer_split(), "8,12,12,8");
    assert_eq!(stages.stages[0].first_layer, 0);
    assert_eq!(stages.stages[3].first_layer, 32);

    for (pp_size, expected) in [(2, vec![20, 20]), (3, vec![14, 14, 12])] {
        assert_eq!(pipeline_layer_split(&model, pp_size).unwrap(), expected);
    }
    // The even split would start a stage at a layer the runtime refuses.
    for pp_size in 5..=8 {
        let err = pipeline_layer_split(&model, pp_size).unwrap_err();
        assert!(err.to_string().contains("--layer-split"), "{err}");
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
            SpecBudget::new(SpecAccelPolicy::None, 0),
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
        stages.stages[stages.bottleneck_stage].num_kv_blocks,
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
    let needed = stages.stages[2].usable_vram_bytes;
    stages.check_card_free(2, 2, needed).unwrap();
    let err = stages
        .check_card_free(2, 2, needed - 1)
        .unwrap_err()
        .to_string();
    assert!(err.contains("stage 2"), "{err}");
    assert!(err.contains("GPU 2"), "{err}");
    assert!(err.contains("lower --gpu-memory-util"), "{err}");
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
