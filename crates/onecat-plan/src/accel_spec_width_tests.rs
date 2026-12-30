// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The GLM drafter pack and the width of the last pipeline stage it runs on, and when a plan reads it.
// A child of `accel_spec_tests.rs`, whose pack writers and test scaffold it uses.

use std::fs;
use std::path::Path;

use serde_json::json;

use super::{
    TempDir, dflash2_manifest, probe_onecw_pack, write_minimal_onecw, write_onecw_manifest,
};
use crate::PackManifest;
use crate::accel::resolve_glm_drafter;
use crate::config::{EngineConfig, HostMemory};
use crate::fixtures::{glm_config, rtx8000, v100};
use crate::plan::resolve_on_volta;
use crate::stage_layout::StageLayout;

/// The drafter runs on the last pipeline stage, one rank of its pack per card: a pack cut for
/// another number of cards is refused with both numbers, whatever the other stages' widths are.
#[test]
fn a_glm_drafter_pack_cut_for_another_width_than_the_last_stage_is_refused() {
    let root = TempDir::new("glm_drafter_width");
    let stage = root.0.join("stage1");
    fs::create_dir_all(&stage).unwrap();
    write_minimal_onecw(
        &stage.join("rank0.1cw"),
        &["model.layers.10.mlp.gate.weight"],
    );
    let sidecar = root.0.join("dflash2");
    fs::create_dir_all(&sidecar).unwrap();
    // The manifest written here names four cards.
    write_onecw_manifest(&sidecar.join("rank0.1cw"), &dflash2_manifest(&[]));
    assert_eq!(probe_onecw_pack(&sidecar).unwrap().tp_size, 4);

    let model_cfg = glm_config().unwrap();
    let with_widths = |widths: &str| EngineConfig {
        pack_dir: stage.clone(),
        stage_layout: StageLayout::parse(widths).unwrap(),
        ..EngineConfig::default()
    };
    for (widths, last) in [("1,1", 1), ("4,1", 1), ("1,2,2", 2), ("4,8", 8)] {
        let error = resolve_glm_drafter(&with_widths(widths), &model_cfg)
            .unwrap_err()
            .to_string();
        assert_eq!(
            error,
            format!(
                "the drafter pack in '{}' is cut for 4 card(s), but the last pipeline stage runs \
                 on {last}",
                sidecar.display()
            ),
            "widths {widths}"
        );
    }
    for widths in ["1,4", "4,4", "2,1,4"] {
        assert!(
            resolve_glm_drafter(&with_widths(widths), &model_cfg).is_ok(),
            "widths {widths}"
        );
    }
}

/// A drafter pack cut for two cards whose meta names a KV window of 0 positions.
fn write_windowless_drafter(path: &Path) {
    write_drafter_of_window(path, 0, 4096);
}

/// A drafter pack cut for two cards, header and geometry, whose meta names a KV window of `window`
/// positions and whose manifest states an arena of `arena_bytes`.
fn write_drafter_of_window(path: &Path, window: i32, arena_bytes: u64) {
    // layers, hidden, FFN, heads, KV heads, head dim, block, -, conv taps, conv group, window,
    // tap count, tap layers.
    let meta: [i32; 17] = [
        5, 4096, 12288, 32, 8, 128, 8, 0, 2, 16, window, 5, 5, 14, 24, 33, 42,
    ];
    let manifest = serde_json::to_vec(&json!({
        "format": "1cw-v1", "tp_size": 2, "pp_size": 1, "arena_bytes": arena_bytes,
        "tensors": [
            { "name": "dflash2.config_meta", "offset": 0, "nbytes": 4 * meta.len() },
            { "name": "dflash2.fc.weight" }
        ]
    }))
    .unwrap();
    let data_offset = (80 + manifest.len()).next_multiple_of(4096);
    let mut out = vec![0u8; 80];
    out[0..8].copy_from_slice(b"1CW00001");
    out[8..12].copy_from_slice(&1u32.to_le_bytes());
    out[12..16].copy_from_slice(&80u32.to_le_bytes());
    out[16..24].copy_from_slice(&80u64.to_le_bytes());
    out[24..32].copy_from_slice(&(manifest.len() as u64).to_le_bytes());
    out[32..40].copy_from_slice(&(data_offset as u64).to_le_bytes());
    out.extend_from_slice(&manifest);
    out.resize(data_offset, 0);
    out.extend(meta.iter().flat_map(|value| value.to_le_bytes()));
    fs::write(path, out).unwrap();
}

/// Only a speculating plan reads the drafter: it refuses a pack whose ring cannot hold a round,
/// and the same pack does not concern a plan without speculation.
#[test]
fn a_glm_plan_checks_the_drafters_ring_only_when_it_speculates() {
    let root = TempDir::new("glm_drafter_rounds");
    let stage = root.0.join("stage1");
    let sidecar = root.0.join("dflash2");
    fs::create_dir_all(&stage).unwrap();
    fs::create_dir_all(&sidecar).unwrap();
    write_windowless_drafter(&sidecar.join("rank0.1cw"));
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let plan = |mtp_steps| {
        let config = EngineConfig {
            pack_dir: stage.clone(),
            stage_layout: StageLayout::parse("1,2,2").unwrap(),
            devices: vec![1, 3, 4, 0, 2],
            mtp_steps,
            max_concurrency: 1,
            host_memory: HostMemory {
                embed_on_host: true,
                ..HostMemory::default()
            },
            ..EngineConfig::default()
        };
        resolve_on_volta(&config, &cards, &glm_config().unwrap())
    };
    let error = format!("{:#}", plan(6).expect_err("no ring for the drafter"));
    assert!(error.contains("keeps no KV ring"), "{error}");
    plan(0).unwrap();
}

/// Speculation the planner cannot budget is refused: a drafter whose manifest carries no complete
/// geometry would otherwise be planned with no byte of its own.
#[test]
fn a_glm_plan_refuses_speculation_without_a_drafter_to_budget() {
    let root = TempDir::new("glm_drafter_no_geometry");
    let stage = root.0.join("stage1");
    let sidecar = root.0.join("dflash2");
    fs::create_dir_all(&stage).unwrap();
    fs::create_dir_all(&sidecar).unwrap();
    // The tensors that name a DFlash2 pack, without the meta tensor that holds its geometry.
    write_onecw_manifest(
        &sidecar.join("rank0.1cw"),
        &[json!({"name": "dflash2.fc.weight"})],
    );
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let plan = |mtp_steps, has_dflash2| {
        let config = EngineConfig {
            pack_dir: stage.clone(),
            stage_layout: StageLayout::parse("1,2,2").unwrap(),
            devices: vec![1, 3, 4, 0, 2],
            mtp_steps,
            max_concurrency: 1,
            host_memory: HostMemory {
                embed_on_host: true,
                ..HostMemory::default()
            },
            ..EngineConfig::default()
        };
        let mut model = glm_config().unwrap();
        model.has_dflash2 = has_dflash2;
        resolve_on_volta(&config, &cards, &model)
    };
    let refused = || {
        let error = format!("{:#}", plan(6, true).expect_err("nothing to budget"));
        assert!(error.contains("no GLM-5.3 drafter pack"), "{error}");
    };
    // The sidecar is there, but holds no geometry to budget.
    refused();
    plan(0, true).unwrap();
    // A run that was given a drafter for packing finds no drafter pack yet.
    fs::remove_dir_all(&sidecar).unwrap();
    refused();
    plan(6, false).unwrap();
}

/// The tensor list a run that is given the drafter carries in its configuration plans every stage
/// as the sidecar of that drafter beside the packs does, a stage without a sidecar included.
#[test]
fn a_drafter_list_plans_every_stage_as_the_sidecar_does() {
    let root = TempDir::new("glm_drafter_list");
    let stage = root.0.join("stage1");
    let lone = root.0.join("lone/stage0");
    let sidecar = root.0.join("dflash2");
    for dir in [&stage, &lone, &sidecar] {
        fs::create_dir_all(dir).unwrap();
    }
    write_drafter_of_window(&sidecar.join("rank0.1cw"), 2048, 2_567_998_464);
    let list = PackManifest::read(&sidecar.join("rank0.1cw")).unwrap();
    assert_eq!(list.meta[10], 2048);
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    for own in 0..3 {
        let plan = |pack_dir: &Path, drafter_manifest: Option<PackManifest>| {
            let config = EngineConfig {
                pack_dir: pack_dir.to_path_buf(),
                stage_layout: StageLayout::parse("1,2,2").unwrap().at_stage(own).unwrap(),
                devices: vec![1, 3, 4, 0, 2],
                mtp_steps: 6,
                max_concurrency: 3,
                max_context: 0,
                gpu_memory_util: 0.97,
                host_memory: HostMemory {
                    embed_on_host: true,
                    ..HostMemory::default()
                },
                drafter_manifest,
                // One planner prices the V100 and the RTX stages.
                strict_plan: false,
                ..EngineConfig::default()
            };
            let plan = resolve_on_volta(&config, &cards, &glm_config().unwrap()).unwrap();
            let staged = serde_json::to_value(plan.pp_stages.expect("staged")).unwrap();
            (plan.accel.spec_draft_steps, staged, plan.spec_drafter)
        };
        let beside = plan(&stage, None);
        assert_eq!(beside.0, 6, "stage {own}");
        // The runner of the last stage is built from the drafter the stages were budgeted with.
        let drafter = beside.2.as_ref().expect("the run's drafter");
        assert_eq!(drafter.tap_layers, [5, 14, 24, 33, 42], "stage {own}");
        assert_eq!(plan(&lone, Some(list.clone())), beside, "stage {own}");
        assert_ne!(plan(&lone, None), beside, "stage {own}");
    }
}
