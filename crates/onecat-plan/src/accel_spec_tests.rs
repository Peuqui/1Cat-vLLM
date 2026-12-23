// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Unit tests for `.1cw` legacy drafter probing and Axis-5 routing consistency.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use onecat_ops::DeviceInfo;
use serde_json::json;

use super::{SpecAccelPolicy, pack_has_dflash2, probe_onecw_pack};
use crate::fixtures::{rtx8000, v100};
use crate::{EngineConfig, ModelConfig, ModelFamily};

fn v100_32gb(idx: i32) -> DeviceInfo {
    DeviceInfo {
        device_id: idx,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 32 * 1024 * 1024 * 1024,
        free_vram_bytes: Some(31 * 1024 * 1024 * 1024),
        nvlink_peers_mask: 0xF & !(1u32 << idx),
        ecc_uncorrected: 0,
        name: "Tesla V100-SXM2-32GB".into(),
    }
}

fn hw4_v100() -> Vec<DeviceInfo> {
    (0..4).map(v100_32gb).collect()
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "onecat_rsi0054_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Writes a valid 80-byte `.1cw` v1 header + minimal JSON tensor manifest.
fn write_minimal_onecw(path: &Path, tensor_names: &[&str]) {
    let tensors: Vec<_> = tensor_names.iter().map(|n| json!({ "name": n })).collect();
    write_onecw_manifest(path, tensors);
}

/// Writes a valid 80-byte `.1cw` v1 header + a JSON manifest of the given tensor entries.
fn write_onecw_manifest(path: &Path, tensors: Vec<serde_json::Value>) {
    let manifest = serde_json::to_vec(&json!({
        "format": "1cw-v1",
        "model_arch": "TestArch",
        "rank": 0,
        "world_size": 4,
        "tp_size": 4,
        "pp_size": 1,
        "arena_bytes": 4096,
        "data_bytes": 0,
        "tensors": tensors
    }))
    .unwrap();
    let manifest_offset: u64 = 80;
    let manifest_bytes: u64 = manifest.len() as u64;
    let data_offset: u64 = (manifest_offset + manifest_bytes).div_ceil(4096) * 4096;

    let mut hdr = [0u8; 80];
    hdr[0..8].copy_from_slice(b"1CW00001");
    hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&80u32.to_le_bytes());
    hdr[16..24].copy_from_slice(&manifest_offset.to_le_bytes());
    hdr[24..32].copy_from_slice(&manifest_bytes.to_le_bytes());
    hdr[32..40].copy_from_slice(&data_offset.to_le_bytes());
    hdr[56..60].copy_from_slice(&0u32.to_le_bytes());
    hdr[60..64].copy_from_slice(&4u32.to_le_bytes());
    hdr[64..68].copy_from_slice(&4u32.to_le_bytes());
    hdr[68..72].copy_from_slice(&1u32.to_le_bytes());

    let mut out = Vec::with_capacity(80 + manifest.len());
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&manifest);
    fs::write(path, out).unwrap();
}

fn write_qwen4_config(dir: &Path, num_layers: usize, mtp_layers: Option<usize>) {
    let mut text = json!({
        "model_type": "qwen4_moe_text",
        "vocab_size": 248320,
        "hidden_size": 2048,
        "intermediate_size": 4096,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512
    });
    if let Some(n) = mtp_layers {
        text["mtp_num_hidden_layers"] = json!(n);
    }
    let cfg = json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "quantization_config": {"quant_method": "fp8"},
        "text_config": text
    });
    fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
}

fn write_qwen35_dense_config(dir: &Path, mtp_layers: Option<usize>) {
    let mut text = json!({
        "model_type": "qwen3_5_text",
        "vocab_size": 248320,
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "num_hidden_layers": 64,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128
    });
    if let Some(n) = mtp_layers {
        text["mtp_num_hidden_layers"] = json!(n);
    }
    let cfg = json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
        "text_config": text
    });
    fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
}

#[test]
fn legacy_dflash2_pack_without_pack_meta_resolves_k7_fixed_dynamic_and_disabled() {
    let hw4 = hw4_v100();
    let pack = TempDir::new("legacy_df7");
    write_qwen4_config(&pack.0, 40, Some(1));
    write_minimal_onecw(
        &pack.0.join("rank0.1cw"),
        &[
            "embed_tokens.weight",
            "dflash2.config_meta",
            "dflash2.fc.weight",
        ],
    );
    assert!(!pack.0.join("pack_meta.json").exists());
    assert!(pack_has_dflash2(&pack.0));

    // Also validate a read-only symlinked view without pack_meta.json (exact QA R25 repro).
    let link_view = TempDir::new("legacy_df7_symlink");
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(pack.0.join("config.json"), link_view.0.join("config.json"))
            .unwrap();
        std::os::unix::fs::symlink(pack.0.join("rank0.1cw"), link_view.0.join("rank0.1cw"))
            .unwrap();
    }
    #[cfg(not(unix))]
    {
        fs::copy(pack.0.join("config.json"), link_view.0.join("config.json")).unwrap();
        fs::copy(pack.0.join("rank0.1cw"), link_view.0.join("rank0.1cw")).unwrap();
    }

    for dir in [&pack.0, &link_view.0] {
        // 1. Fixed K=7 (exact RSI-0054 attempt 2 / RSI-0051 failing command).
        let cfg_fixed = EngineConfig {
            model_path: dir.clone(),
            pack_dir: dir.clone(),
            tp_size: 4,
            mtp_steps: 7,
            spec_dynamic: false,
            ..EngineConfig::default()
        };
        let model_cfg = ModelConfig::from_engine_config(&cfg_fixed).unwrap();
        assert!(model_cfg.has_dflash2);
        let plan_fixed = crate::plan::resolve_on_volta(&cfg_fixed, &hw4, &model_cfg).unwrap();
        assert_eq!(
            plan_fixed.accel.spec.policy,
            SpecAccelPolicy::DFlash2Parallel
        );
        assert!(plan_fixed.accel.spec.active);
        assert_eq!(plan_fixed.mtp_steps, 7);
        assert_eq!(plan_fixed.accel.spec_draft_steps, 7);
        assert!(!plan_fixed.spec_dynamic);
        assert!(
            plan_fixed
                .manifest_string()
                .contains("Spec: dflash2 (k=7, fixed)")
        );

        // 2. Dynamic K<=7.
        let cfg_dyn = EngineConfig {
            spec_dynamic: true,
            ..cfg_fixed.clone()
        };
        let plan_dyn = crate::plan::resolve_on_volta(&cfg_dyn, &hw4, &model_cfg).unwrap();
        assert_eq!(plan_dyn.accel.spec.policy, SpecAccelPolicy::DFlash2Parallel);
        assert_eq!(plan_dyn.mtp_steps, 7);
        assert_eq!(plan_dyn.accel.spec_draft_steps, 7);
        assert!(plan_dyn.spec_dynamic);
        assert!(
            plan_dyn
                .manifest_string()
                .contains("Spec: dflash2 (k=7, dynamic)")
        );
        assert!(plan_dyn.accel.spec.reason.contains("dynamic K<=7"));

        // 3. Disabled (mtp_steps=0).
        let cfg_off = EngineConfig {
            mtp_steps: 0,
            ..cfg_fixed
        };
        let plan_off = crate::plan::resolve_on_volta(&cfg_off, &hw4, &model_cfg).unwrap();
        assert_eq!(plan_off.accel.spec.policy, SpecAccelPolicy::None);
        assert!(!plan_off.accel.spec.active);
        assert_eq!(plan_off.mtp_steps, 0);
        assert_eq!(plan_off.accel.spec_draft_steps, 0);
        assert!(!plan_off.spec_dynamic);
    }
}

#[test]
fn partial_or_stale_pack_meta_never_masks_onecw_drafters() {
    let hw4 = hw4_v100();

    // 1. Partial pack_meta.json (`{"has_mtp": true}` without `has_dflash2`) + rank0.1cw with DFlash2.
    let partial = TempDir::new("partial_meta_df");
    write_qwen4_config(&partial.0, 40, Some(1));
    write_minimal_onecw(
        &partial.0.join("rank0.1cw"),
        &["dflash2.meta", "dflash2.fc.weight_packed"],
    );
    fs::write(
        partial.0.join("pack_meta.json"),
        serde_json::to_vec(&json!({ "has_mtp": true, "tp_size": 4 })).unwrap(),
    )
    .unwrap();
    let cfg = EngineConfig {
        model_path: partial.0.clone(),
        pack_dir: partial.0.clone(),
        tp_size: 4,
        mtp_steps: 7,
        spec_dynamic: false,
        ..EngineConfig::default()
    };
    let model = ModelConfig::from_engine_config(&cfg).unwrap();
    let plan = crate::plan::resolve_on_volta(&cfg, &hw4, &model).unwrap();
    assert!(pack_has_dflash2(&partial.0));
    assert_eq!(plan.accel.spec.policy, SpecAccelPolicy::DFlash2Parallel);
    assert_eq!(plan.mtp_steps, 7);
    assert_eq!(plan.accel.spec_draft_steps, 7);

    // 2. Stale pack_meta.json (`{"has_dflash2": false}`) overridden by actual rank0.1cw weights.
    fs::write(
        partial.0.join("pack_meta.json"),
        serde_json::to_vec(&json!({ "has_dflash2": false, "has_mtp": true })).unwrap(),
    )
    .unwrap();
    let model_stale = ModelConfig::from_engine_config(&cfg).unwrap();
    let plan_stale = crate::plan::resolve_on_volta(&cfg, &hw4, &model_stale).unwrap();
    assert!(pack_has_dflash2(&partial.0));
    assert_eq!(
        plan_stale.accel.spec.policy,
        SpecAccelPolicy::DFlash2Parallel
    );
    assert_eq!(plan_stale.mtp_steps, 7);

    // 3. Partial pack_meta.json without rank0.1cw (`{"has_dflash2": false}` only) falls back to
    //    config.json per-field for `has_mtp`.
    let meta_only = TempDir::new("partial_meta_only");
    write_qwen4_config(&meta_only.0, 48, Some(1));
    fs::write(
        meta_only.0.join("pack_meta.json"),
        serde_json::to_vec(&json!({ "has_dflash2": false })).unwrap(),
    )
    .unwrap();
    let cfg_mo = EngineConfig {
        model_path: meta_only.0.clone(),
        pack_dir: meta_only.0.clone(),
        tp_size: 4,
        mtp_steps: 7,
        spec_dynamic: false,
        ..EngineConfig::default()
    };
    let model_mo = ModelConfig::from_engine_config(&cfg_mo).unwrap();
    let plan_mo = crate::plan::resolve_on_volta(&cfg_mo, &hw4, &model_mo).unwrap();
    assert!(!pack_has_dflash2(&meta_only.0));
    assert_eq!(
        plan_mo.accel.spec.policy,
        SpecAccelPolicy::MtpAutoregressive
    );
    assert_eq!(plan_mo.mtp_steps, 5);
    assert!(plan_mo.accel.spec.reason.contains("48L"));
}

#[test]
fn legacy_mtp_only_coexisting_and_no_drafter_packs() {
    let hw4 = hw4_v100();

    // 1. Legacy MTP-only pack (no pack_meta.json, mtp.fc_embedding.weight present, no dflash2).
    let mtp_only = TempDir::new("legacy_mtp_only");
    write_qwen4_config(&mtp_only.0, 48, None);
    write_minimal_onecw(
        &mtp_only.0.join("rank0.1cw"),
        &["embed_tokens.weight", "mtp.fc_embedding.weight"],
    );
    assert!(!pack_has_dflash2(&mtp_only.0));
    let cfg_mtp = EngineConfig {
        model_path: mtp_only.0.clone(),
        pack_dir: mtp_only.0.clone(),
        tp_size: 4,
        mtp_steps: 4,
        spec_dynamic: false,
        ..EngineConfig::default()
    };
    let model_mtp = ModelConfig::from_engine_config(&cfg_mtp).unwrap();
    let plan_mtp = crate::plan::resolve_on_volta(&cfg_mtp, &hw4, &model_mtp).unwrap();
    assert_eq!(
        plan_mtp.accel.spec.policy,
        SpecAccelPolicy::MtpAutoregressive
    );
    assert_eq!(plan_mtp.mtp_steps, 4);
    assert_eq!(plan_mtp.accel.spec_draft_steps, 4);

    // 2. Coexisting DFlash2 + MTP in rank0.1cw (no pack_meta.json): DFlash2 takes precedence.
    let both = TempDir::new("legacy_both");
    write_qwen35_dense_config(&both.0, Some(1));
    write_minimal_onecw(
        &both.0.join("rank0.1cw"),
        &[
            "embed_tokens.weight",
            "mtp.fc.weight",
            "dflash2.meta",
            "dflash2.fc.qweight",
        ],
    );
    assert!(pack_has_dflash2(&both.0));
    let cfg_both = EngineConfig {
        model_path: both.0.clone(),
        pack_dir: both.0.clone(),
        tp_size: 4,
        mtp_steps: 7,
        spec_dynamic: true,
        ..EngineConfig::default()
    };
    let model_both = ModelConfig::from_engine_config(&cfg_both).unwrap();
    let plan_both = crate::plan::resolve_on_volta(&cfg_both, &hw4, &model_both).unwrap();
    assert_eq!(
        plan_both.accel.spec.policy,
        SpecAccelPolicy::DFlash2Parallel
    );
    assert_eq!(plan_both.mtp_steps, 7);
    assert_eq!(plan_both.accel.spec_draft_steps, 7);
    assert!(plan_both.spec_dynamic);

    // 3. Legacy pack with NO drafter weights at all (even when config.json sets mtp_num_hidden_layers=1).
    let none_pack = TempDir::new("legacy_no_drafter");
    write_qwen4_config(&none_pack.0, 40, Some(1));
    write_minimal_onecw(&none_pack.0.join("rank0.1cw"), &["embed_tokens.weight"]);
    assert!(!pack_has_dflash2(&none_pack.0));
    let cfg_none = EngineConfig {
        model_path: none_pack.0.clone(),
        pack_dir: none_pack.0.clone(),
        tp_size: 4,
        mtp_steps: 4,
        spec_dynamic: false,
        ..EngineConfig::default()
    };
    let model_none = ModelConfig::from_engine_config(&cfg_none).unwrap();
    let plan_none = crate::plan::resolve_on_volta(&cfg_none, &hw4, &model_none).unwrap();
    assert_eq!(plan_none.accel.spec.policy, SpecAccelPolicy::None);
    assert!(!plan_none.accel.spec.active);
    assert_eq!(plan_none.mtp_steps, 0);
    assert_eq!(plan_none.accel.spec_draft_steps, 0);
}

#[test]
fn rsi0083_distinguishes_dflash2_selector_greedy_fallback_native_mtp_and_k0() {
    use crate::LmHeadAccelPolicy;

    let hw4 = hw4_v100();

    // 1. Flash-Next 48L DFlash2 WITH all three CandidateSelector tensors -> FullVocabQpnSelector.
    let sel_pack = TempDir::new("rsi83_df_selector");
    write_qwen4_config(&sel_pack.0, 48, Some(1));
    write_minimal_onecw(
        &sel_pack.0.join("rank0.1cw"),
        &[
            "embed_tokens.weight",
            "lm_head.weight",
            "dflash2.config_meta",
            "dflash2.fc.weight",
            "dflash2.candidate_selector.hidden_projection.weight",
            "dflash2.candidate_selector.predecessor_codebook",
            "dflash2.candidate_selector.successor_codebook",
        ],
    );
    for dynamic in [false, true] {
        let cfg = EngineConfig {
            model_path: sel_pack.0.clone(),
            pack_dir: sel_pack.0.clone(),
            tp_size: 4,
            mtp_steps: 7,
            spec_dynamic: dynamic,
            ..EngineConfig::default()
        };
        let model = ModelConfig::from_engine_config(&cfg).unwrap();
        let plan = crate::plan::resolve_on_volta(&cfg, &hw4, &model).unwrap();
        assert_eq!(
            plan.accel.lm_head.policy,
            LmHeadAccelPolicy::FullVocabQpnSelector
        );
        assert!(plan.accel.lm_head.active);
        assert!(plan.accel.lm_head.reason.contains("CandidateSelector"));
        assert!(plan.accel.lm_head.reason.contains("full-vocab"));
        assert!(!plan.accel.lm_head.reason.contains("hot-vocab"));
    }

    // 2. K=0 on the same selector pack -> Fp16Sharded (never claims DFlash2/CandidateSelector).
    let cfg_k0 = EngineConfig {
        model_path: sel_pack.0.clone(),
        pack_dir: sel_pack.0.clone(),
        tp_size: 4,
        mtp_steps: 0,
        spec_dynamic: false,
        ..EngineConfig::default()
    };
    let model_k0 = ModelConfig::from_engine_config(&cfg_k0).unwrap();
    let plan_k0 = crate::plan::resolve_on_volta(&cfg_k0, &hw4, &model_k0).unwrap();
    assert_eq!(plan_k0.accel.lm_head.policy, LmHeadAccelPolicy::Fp16Sharded);
    assert!(!plan_k0.accel.lm_head.reason.contains("CandidateSelector"));
    assert!(!plan_k0.accel.lm_head.reason.contains("DFlash2"));

    // 3. DFlash2 pack WITHOUT selector tensors (or incomplete) -> FullVocabQpn greedy fallback.
    let no_sel_pack = TempDir::new("rsi83_df_no_selector");
    write_qwen4_config(&no_sel_pack.0, 48, Some(1));
    write_minimal_onecw(
        &no_sel_pack.0.join("rank0.1cw"),
        &[
            "embed_tokens.weight",
            "lm_head.weight",
            "dflash2.config_meta",
            "dflash2.fc.weight",
            "dflash2.candidate_selector.hidden_projection.weight",
        ],
    );
    let cfg_nosel = EngineConfig {
        model_path: no_sel_pack.0.clone(),
        pack_dir: no_sel_pack.0.clone(),
        tp_size: 4,
        mtp_steps: 7,
        spec_dynamic: false,
        ..EngineConfig::default()
    };
    let model_nosel = ModelConfig::from_engine_config(&cfg_nosel).unwrap();
    let plan_nosel = crate::plan::resolve_on_volta(&cfg_nosel, &hw4, &model_nosel).unwrap();
    assert_eq!(
        plan_nosel.accel.lm_head.policy,
        LmHeadAccelPolicy::FullVocabQpn
    );
    assert!(
        plan_nosel
            .accel
            .lm_head
            .reason
            .contains("no CandidateSelector weights")
    );
    assert!(!plan_nosel.accel.lm_head.reason.contains("hot-vocab"));

    // 4. Native MTP5 pack -> FullVocabQpn MTP draft (never claims CandidateSelector or DFlash2).
    let mtp_pack = TempDir::new("rsi83_native_mtp5");
    write_qwen4_config(&mtp_pack.0, 48, Some(1));
    write_minimal_onecw(
        &mtp_pack.0.join("rank0.1cw"),
        &["embed_tokens.weight", "lm_head.weight", "mtp.fc.weight"],
    );
    let cfg_mtp = EngineConfig {
        model_path: mtp_pack.0.clone(),
        pack_dir: mtp_pack.0.clone(),
        tp_size: 4,
        mtp_steps: 5,
        spec_dynamic: false,
        ..EngineConfig::default()
    };
    let model_mtp = ModelConfig::from_engine_config(&cfg_mtp).unwrap();
    let plan_mtp = crate::plan::resolve_on_volta(&cfg_mtp, &hw4, &model_mtp).unwrap();
    assert_eq!(
        plan_mtp.accel.lm_head.policy,
        LmHeadAccelPolicy::FullVocabQpn
    );
    assert!(plan_mtp.accel.lm_head.reason.contains("MTP draft"));
    assert!(!plan_mtp.accel.lm_head.reason.contains("CandidateSelector"));
    assert!(!plan_mtp.accel.lm_head.reason.contains("hot-vocab"));
}

/// Manifest entries of a DFlash2 pack: its meta and `fc`, and the selector tensors named in
/// `selector` with their shapes.
fn dflash2_manifest(selector: &[(&str, [i64; 2])]) -> Vec<serde_json::Value> {
    let mut tensors = vec![
        json!({ "name": "dflash2.meta" }),
        json!({ "name": "dflash2.fc.weight" }),
    ];
    tensors.extend(
        selector
            .iter()
            .map(|(name, shape)| json!({ "name": format!("dflash2.candidate_selector.{name}"), "shape": shape })),
    );
    tensors
}

#[test]
fn the_probe_reads_the_selector_rank_from_the_hidden_projection_of_a_complete_selector() {
    let complete = [
        ("hidden_projection.weight", [256, 4096]),
        ("predecessor_codebook", [154_880, 256]),
        ("successor_codebook", [154_880, 256]),
    ];
    let with = TempDir::new("selector_rank_complete");
    write_onecw_manifest(&with.0.join("rank0.1cw"), dflash2_manifest(&complete));
    let probe = probe_onecw_pack(&with.0).unwrap();
    assert!(probe.drafters.has_dflash2_selector);
    assert_eq!(probe.df_selector_rank, 256);

    // One codebook missing: no selector, so no rank to count buffers for.
    let partial = TempDir::new("selector_rank_partial");
    write_onecw_manifest(
        &partial.0.join("rank0.1cw"),
        dflash2_manifest(&complete[..2]),
    );
    let probe = probe_onecw_pack(&partial.0).unwrap();
    assert!(!probe.drafters.has_dflash2_selector);
    assert_eq!(probe.df_selector_rank, 0);

    let without = TempDir::new("selector_rank_none");
    write_onecw_manifest(&without.0.join("rank0.1cw"), dflash2_manifest(&[]));
    assert_eq!(probe_onecw_pack(&without.0).unwrap().df_selector_rank, 0);
}

#[test]
fn qwen35_dense_dflash2_profile_names_the_selector_draft_only_for_packs_with_the_selector() {
    use crate::LmHeadAccelPolicy;

    let hw4 = hw4_v100();
    let draft_head_reason = |tag: &str, selector_tensors: &[&str]| {
        let pack = TempDir::new(tag);
        write_qwen35_dense_config(&pack.0, Some(1));
        let mut tensors = vec![
            "embed_tokens.weight",
            "lm_head.weight",
            "dflash2.meta",
            "dflash2.fc.qweight",
        ];
        tensors.extend_from_slice(selector_tensors);
        write_minimal_onecw(&pack.0.join("rank0.1cw"), &tensors);
        let cfg = EngineConfig {
            model_path: pack.0.clone(),
            pack_dir: pack.0.clone(),
            tp_size: 4,
            mtp_steps: 7,
            spec_dynamic: false,
            ..EngineConfig::default()
        };
        let model = ModelConfig::from_engine_config(&cfg).unwrap();
        let plan = crate::plan::resolve_on_volta(&cfg, &hw4, &model).unwrap();
        assert_eq!(plan.accel.spec.policy, SpecAccelPolicy::DFlash2Parallel);
        assert_eq!(plan.accel.lm_head.policy, LmHeadAccelPolicy::BoundedW8A8);
        plan.accel.lm_head.reason
    };

    let with_selector = draft_head_reason(
        "qwen35_dense_selector",
        &[
            "dflash2.candidate_selector.hidden_projection.weight",
            "dflash2.candidate_selector.predecessor_codebook",
            "dflash2.candidate_selector.successor_codebook",
        ],
    );
    assert!(
        with_selector.contains("CandidateSelector"),
        "{with_selector}"
    );
    assert!(!with_selector.contains("HotVocab"), "{with_selector}");

    let without_selector = draft_head_reason("qwen35_dense_no_selector", &[]);
    assert!(
        without_selector.contains("HotVocab NVFP4 QPN2 DFlash2 draft"),
        "{without_selector}"
    );
    assert!(
        !without_selector.contains("CandidateSelector"),
        "{without_selector}"
    );
}

#[test]
fn locate_draft_dir_finds_the_sidecar_beside_and_inside_the_target_pack() {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "onecat_locate_draft_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let pack = root.join("pack");
    fs::create_dir_all(&pack).unwrap();
    assert_eq!(
        super::accel_spec::locate_draft_dir_with(ModelFamily::DeepseekV41, &pack, None),
        None,
        "no sidecar yet"
    );

    let beside = root.join("dsv41_dspark");
    fs::create_dir_all(&beside).unwrap();
    assert_eq!(
        super::accel_spec::locate_draft_dir_with(ModelFamily::DeepseekV41, &pack, None),
        None,
        "a directory without rank0.1cw is no pack"
    );
    fs::write(beside.join("rank0.1cw"), b"x").unwrap();
    assert_eq!(
        super::accel_spec::locate_draft_dir_with(ModelFamily::DeepseekV41, &pack, None),
        Some(beside)
    );

    let inside = pack.join("dspark");
    fs::create_dir_all(&inside).unwrap();
    fs::write(inside.join("rank0.1cw"), b"x").unwrap();
    assert_eq!(
        super::accel_spec::locate_draft_dir_with(ModelFamily::DeepseekV41, &pack, None),
        Some(inside),
        "the pack's own sidecar wins"
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn locate_draft_dir_prefers_a_valid_explicit_directory() {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "onecat_locate_explicit_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let pack = root.join("pack");
    let explicit = root.join("elsewhere");
    fs::create_dir_all(pack.join("dspark")).unwrap();
    fs::create_dir_all(&explicit).unwrap();
    fs::write(pack.join("dspark").join("rank0.1cw"), b"x").unwrap();
    assert_eq!(
        super::accel_spec::locate_draft_dir_with(
            ModelFamily::DeepseekV41,
            &pack,
            Some(explicit.clone())
        ),
        Some(pack.join("dspark")),
        "an explicit directory without rank0.1cw is skipped"
    );
    fs::write(explicit.join("rank0.1cw"), b"x").unwrap();
    assert_eq!(
        super::accel_spec::locate_draft_dir_with(
            ModelFamily::DeepseekV41,
            &pack,
            Some(explicit.clone())
        ),
        Some(explicit)
    );
    let _ = fs::remove_dir_all(&root);
}

/// A GLM pipeline pack keeps its drafter in `dflash2`; the DeepSeek sidecar names find nothing
/// there and the GLM name finds nothing in a DeepSeek pack.
#[test]
fn locate_draft_dir_uses_the_sidecar_name_of_the_family() {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "onecat_locate_glm_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let pack = root.join("glm-pack");
    for name in ["dflash2", "dspark"] {
        fs::create_dir_all(pack.join(name)).unwrap();
        fs::write(pack.join(name).join("rank0.1cw"), b"x").unwrap();
    }
    assert_eq!(
        super::accel_spec::locate_draft_dir_with(ModelFamily::Glm5Next, &pack, None),
        Some(pack.join("dflash2"))
    );
    assert_eq!(
        super::accel_spec::locate_draft_dir_with(ModelFamily::DeepseekV41, &pack, None),
        Some(pack.join("dspark"))
    );
    let _ = fs::remove_dir_all(&root);
}

/// A GLM pipeline stage loads its own pack (`<root>/stage<N>`, with a `rank0.1cw` of the target
/// weights only) and keeps the DFlash2 drafter in the `dflash2` sidecar beside it. The stage's own
/// manifest has no drafter tensors, so the presence must come from the sidecar; reading only the
/// stage manifest left every stage without a speculator and the first speculative step failed.
#[test]
fn a_glm_stage_pack_finds_its_dflash2_drafter_in_the_sidecar() {
    let root = TempDir::new("glm_stage_sidecar");
    let stage = root.0.join("stage1");
    fs::create_dir_all(&stage).unwrap();
    write_minimal_onecw(
        &stage.join("rank0.1cw"),
        &["model.layers.10.mlp.gate.weight"],
    );
    let config = EngineConfig {
        pack_dir: stage.clone(),
        ..crate::fixtures::pp_config(&[v100_32gb(0), v100_32gb(1)])
    };
    let model_cfg = crate::fixtures::glm_config().unwrap();
    assert!(
        !super::accel_spec::resolve_drafter_presence(&config, &model_cfg).has_dflash2,
        "no sidecar yet"
    );

    let sidecar = root.0.join("dflash2");
    fs::create_dir_all(&sidecar).unwrap();
    write_onecw_manifest(&sidecar.join("rank0.1cw"), dflash2_manifest(&[]));
    assert!(super::accel_spec::resolve_drafter_presence(&config, &model_cfg).has_dflash2);
}

/// Writes the drafter sidecar `dir` with `meta` as its `dflash2.meta` values.
fn write_drafter_sidecar(dir: &Path, meta: &[i32; 22]) {
    let mut tensors = dflash2_manifest(&[]);
    tensors[0] = json!({ "name": "dflash2.meta", "offset": 0, "nbytes": 88 });
    let path = dir.join("rank0.1cw");
    write_onecw_manifest(&path, tensors);
    let mut pack = fs::read(&path).unwrap();
    pack.resize(pack.len().div_ceil(4096) * 4096, 0);
    pack.extend(meta.iter().flat_map(|value| value.to_le_bytes()));
    fs::write(&path, pack).unwrap();
}

/// A drafter sidecar the planner cannot read stops the plan with the pack and the reason; it
/// must not become a run whose budget holds no drafter.
#[test]
fn a_glm_drafter_sidecar_with_unreadable_geometry_stops_the_plan() {
    let root = TempDir::new("glm_unreadable_sidecar");
    let stage = root.0.join("stage1");
    let sidecar = root.0.join("dflash2");
    fs::create_dir_all(&stage).unwrap();
    fs::create_dir_all(&sidecar).unwrap();
    let config = EngineConfig {
        pack_dir: stage,
        ..crate::fixtures::pp_config(&[v100_32gb(0), v100_32gb(1)])
    };
    let model_cfg = crate::fixtures::glm_config().unwrap();
    let resolve = || super::accel_spec::resolve_glm_drafter(&config, &model_cfg);
    assert_eq!(resolve().unwrap(), None, "no sidecar");

    let mut meta = [0i32; 22];
    meta[..7].copy_from_slice(&[5, 4096, 12288, 32, 8, 128, 8]);
    meta[10..17].copy_from_slice(&[2048, 5, 5, 14, 24, 33, 42]);
    write_drafter_sidecar(&sidecar, &meta);
    assert_eq!(resolve().unwrap().unwrap().tap_layers, [5, 14, 24, 33, 42]);

    meta[11] = 9;
    write_drafter_sidecar(&sidecar, &meta);
    let err = resolve().unwrap_err().to_string();
    assert!(
        err.contains(&sidecar.display().to_string()) && err.contains("states 9 taps"),
        "{err}"
    );
}

/// The probe reads the size of the target embedding a GLM drafter pack carries, padded to the
/// tensor alignment, so the planner can leave it off the card with `--embed-on-host`.
#[test]
fn the_probe_reads_the_arena_bytes_of_the_drafters_embedding() {
    let with = TempDir::new("drafter_embedding");
    let mut tensors = dflash2_manifest(&[]);
    tensors.push(json!({ "name": crate::GLM5_DRAFTER_EMBEDDING, "nbytes": 1000 }));
    write_onecw_manifest(&with.0.join("rank0.1cw"), tensors);
    assert_eq!(probe_onecw_pack(&with.0).unwrap().df_embedding_bytes, 1024);

    let without = TempDir::new("drafter_no_embedding");
    write_onecw_manifest(&without.0.join("rank0.1cw"), dflash2_manifest(&[]));
    assert_eq!(probe_onecw_pack(&without.0).unwrap().df_embedding_bytes, 0);
}

/// A sidecar with a `rank0.1cw` that is no drafter pack stops the whole plan, also though it
/// leaves the acceleration profile without drafts. Without speculation nobody reads it.
#[test]
fn a_glm_sidecar_without_a_usable_drafter_stops_the_plan() {
    let root = TempDir::new("glm_broken_sidecar");
    let stage = root.0.join("stage1");
    let sidecar = root.0.join("dflash2");
    fs::create_dir_all(&stage).unwrap();
    fs::create_dir_all(&sidecar).unwrap();
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        pack_dir: stage,
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        // The five cards mix Volta and Turing; the test library serves one architecture.
        strict_plan: false,
        ..crate::fixtures::pp_config(&cards)
    };
    let model_cfg = crate::fixtures::glm_config().unwrap();
    let plan = |config: &EngineConfig| {
        crate::plan::SM70ExecutionPlan::resolve(config, &cards, &model_cfg)
    };
    let refusal = || {
        let err = format!("{:#}", plan(&config).unwrap_err());
        assert!(err.contains(&sidecar.display().to_string()), "{err}");
        err
    };

    fs::write(sidecar.join("rank0.1cw"), b"not a pack").unwrap();
    assert!(refusal().contains("cannot be read"));
    write_minimal_onecw(&sidecar.join("rank0.1cw"), &["model.layers.0.mlp.gate.weight"]);
    assert!(refusal().contains("holds no DFlash2 drafter"));

    let without_drafts = EngineConfig {
        mtp_steps: 0,
        ..config.clone()
    };
    assert!(plan(&without_drafts).unwrap().spec_drafter.is_none());
}
