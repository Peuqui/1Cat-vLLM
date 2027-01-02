// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Unit tests for `.1cw` pack probing and INT8-QPN8 plan/accel selection.

use onecat_ops::DeviceInfo;

use crate::accel::{AccelerationRegistry, GemmAccelPolicy};
use crate::{ArchBackend, EngineConfig, ModelConfig, SM70ExecutionPlan};

use super::{DrafterPresence, OnecwPackProbe, probe_onecw_pack};

fn write_test_onecw(dir: &std::path::Path, tensors: serde_json::Value) {
    let manifest = serde_json::to_vec(&serde_json::json!({
        "format": "onecw_v1",
        "model_arch": "MuseGlimmerForConditionalGeneration",
        "rank": 0,
        "world_size": 2,
        "tp_size": 2,
        "pp_size": 1,
        "arena_bytes": 16_000_000_000u64,
        "replicated_bytes": 0,
        "file_data_offset_in_arena": 0,
        "data_bytes": 0,
        "tensors": tensors,
    }))
    .expect("serialize manifest");
    let manifest_offset = 80u64;
    let manifest_bytes = manifest.len() as u64;
    let data_offset = (manifest_offset + manifest_bytes).div_ceil(4096) * 4096;
    let mut hdr = [0u8; 80];
    hdr[0..8].copy_from_slice(b"1CW00001");
    hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&80u32.to_le_bytes());
    hdr[16..24].copy_from_slice(&manifest_offset.to_le_bytes());
    hdr[24..32].copy_from_slice(&manifest_bytes.to_le_bytes());
    hdr[32..40].copy_from_slice(&data_offset.to_le_bytes());
    let mut blob = Vec::with_capacity(80 + manifest.len());
    blob.extend_from_slice(&hdr);
    blob.extend_from_slice(&manifest);
    std::fs::write(dir.join("rank0.1cw"), blob).expect("write rank0.1cw");
}

#[test]
fn pp_stage_probe_matches_tp_and_avoids_dspark_double_count() {
    let cfg_pp4 = EngineConfig {
        stage_layout: crate::StageLayout::uniform(4, 4).unwrap(),
        ..EngineConfig::default()
    };
    let mut p = OnecwPackProbe {
        arena_bytes: 16 * 1024 * 1024 * 1024,
        tp_size: 4,
        pp_size: 4,
        pp_stage: 3,
        ..OnecwPackProbe::default()
    };
    assert!(p.matches_pp_stage(&cfg_pp4));
    assert!(p.needs_pp_external_mtp(&cfg_pp4, 5));

    // Non-final PP stages do not load the external sidecar drafter.
    for stage in 0..3 {
        p.pp_stage = stage;
        assert!(p.matches_pp_stage(&cfg_pp4));
        assert!(!p.needs_pp_external_mtp(&cfg_pp4, 5));
    }
    p.pp_stage = 3;

    // Embedded DSpark in rank0.1cw must NOT double-count external mtp_weight_bytes!
    p.drafters = DrafterPresence {
        has_dspark: true,
        ..DrafterPresence::default()
    };
    assert!(!p.needs_pp_external_mtp(&cfg_pp4, 5));

    // Mismatched TP or PP stage must fall back cleanly to formula weights.
    p.tp_size = 2;
    assert!(!p.matches_pp_stage(&cfg_pp4));
    p.tp_size = 4;
    p.pp_stage = 4;
    assert!(!p.matches_pp_stage(&cfg_pp4));
}

fn muse_glimmer_test_model() -> ModelConfig {
    ModelConfig::from_json_value(&serde_json::json!({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": {
            "vocab_size": 202048,
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_hidden_layers": 52,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "tie_word_embeddings": false
        }
    }))
    .unwrap()
}

#[test]
fn int8_qpn8_onecw_pack_selects_int8_qpn8_gemm_plan_and_accel() {
    let dir = std::env::temp_dir().join(format!("onecat_plan_int8_qpn8_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    write_test_onecw(
        &dir,
        serde_json::json!([
            {"name": "layers.0.self_attn.qkvg_proj.weight", "dtype": "int8", "layout": "int8_qpn8", "offset": 0, "nbytes": 1024, "shape": [4352, 6656]},
            {"name": "lm_head.weight", "dtype": "fp16", "layout": "row_major", "offset": 1024, "nbytes": 1024, "shape": [101120, 6656]}
        ]),
    );
    let probe = probe_onecw_pack(&dir).expect("probe int8_qpn8 pack");
    assert!(probe.has_int8_qpn8);
    assert!(probe.has_fp16_lm_head);

    let model = muse_glimmer_test_model();
    let cfg = EngineConfig {
        pack_dir: dir.clone(),
        stage_layout: crate::StageLayout::uniform(2, 1).unwrap(),
        ..EngineConfig::default()
    };
    let gib = 1024 * 1024 * 1024u64;
    let hw: Vec<DeviceInfo> = (0..2i32)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 32 * gib,
            free_vram_bytes: Some(31 * gib),
            nvlink_peers_mask: 0b11 & !(1u32 << id),
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-32GB".to_string(),
        })
        .collect();
    let accel = AccelerationRegistry::resolve(&cfg, &hw, &model);
    assert_eq!(accel.gemm.policy, GemmAccelPolicy::Int8Qpn8);
    assert!(accel.gemm.active);
    let plan = SM70ExecutionPlan::resolve_for_arch(ArchBackend::Sm70, &cfg, &hw, &model).unwrap();
    assert_eq!(plan.kernels.gemm, "sm70_int8_qpn8_hmma");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn int8_qpn8_onecw_pack_is_rejected_on_non_sm70_gpus() {
    let dir = std::env::temp_dir().join(format!("onecat_plan_int8_sm80_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    write_test_onecw(
        &dir,
        serde_json::json!([
            {"name": "layers.0.self_attn.qkvg_proj.weight", "dtype": "int8", "layout": "int8_qpn8", "offset": 0, "nbytes": 1024, "shape": [4352, 6656]},
            {"name": "lm_head.weight", "dtype": "fp16", "layout": "row_major", "offset": 1024, "nbytes": 1024, "shape": [101120, 6656]}
        ]),
    );
    let model = muse_glimmer_test_model();
    let gib = 1024 * 1024 * 1024u64;
    for (arch, sm_major, sm_minor, name) in [
        (ArchBackend::Sm75, 7, 5, "Quadro RTX 8000"),
        (ArchBackend::Sm80, 8, 0, "NVIDIA A100-SXM4-80GB"),
        (ArchBackend::Sm86, 8, 6, "NVIDIA GeForce RTX 3090"),
    ] {
        let hw: Vec<DeviceInfo> = (0..2i32)
            .map(|id| DeviceInfo {
                device_id: id,
                sm_major,
                sm_minor,
                sm_count: 80,
                sm_clock_mhz: 1530,
                mem_clock_mhz: 1215,
                total_vram_bytes: 48 * gib,
                free_vram_bytes: Some(47 * gib),
                nvlink_peers_mask: 0b11 & !(1u32 << id),
                ecc_uncorrected: 0,
                name: name.to_string(),
            })
            .collect();
        for strict_plan in [true, false] {
            let cfg = EngineConfig {
                pack_dir: dir.clone(),
                stage_layout: crate::StageLayout::uniform(2, 1).unwrap(),
                strict_plan,
                ..EngineConfig::default()
            };
            let accel = AccelerationRegistry::resolve(&cfg, &hw, &model);
            assert_ne!(accel.gemm.policy, GemmAccelPolicy::Int8Qpn8);
            let reason = &accel.gemm.reason;
            assert!(!reason.contains("INT8-QPN8"), "{reason}");
            let err = SM70ExecutionPlan::resolve_for_arch(arch, &cfg, &hw, &model).unwrap_err();
            let msg = format!("{err:#}");
            assert!(
                msg.contains("SM70") && msg.contains(&format!("SM{sm_major}{sm_minor}")),
                "{msg}"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}
