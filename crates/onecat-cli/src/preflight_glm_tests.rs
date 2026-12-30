// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Preflight of raw GLM-5.3 checkpoints.

use std::fs;
use std::path::Path;

use onecat_plan::fixtures::{
    GLM_TOWER_BLOCKS, GLM_TOWER_BYTES, glm_config_json, glm_config_with_tower,
    glm_config_with_tower_json, glm_processor_config_json, glm_vision_tower_headers, pp_config,
    rtx8000,
};
use onecat_plan::{
    PackManifest, PackTensor, STAGE_INFO_FILE, STAGE_INFO_STAGE, STAGE_INFO_VISION_TOWER,
    StageLayout, vision_switch, vision_tower_of_tensors,
};
use onecat_weights::{
    ONECW_DATA_ALIGN, ONECW_HEADER_BYTES, ONECW_MAGIC, ONECW_VERSION, OnecwHeader,
};
use serde_json::{Value, json};

use super::tests::{TmpGuard, write_min_st};
use super::*;

/// A raw GLM-5.3 checkpoint directory: the config and one tensor, enough for the preflight.
pub(crate) fn write_glm_raw(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let cfg = json!({
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next",
        "text_config": {
            "model_type": "glm5_next_text", "vocab_size": 512, "hidden_size": 256,
            "intermediate_size": 512, "num_hidden_layers": 4, "num_attention_heads": 8,
            "num_key_value_heads": 8, "head_dim": 0,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention",
                "deepseek_sparse_attention"],
            "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
            "n_routed_experts": 8, "n_shared_experts": 1, "num_experts_per_tok": 2,
            "moe_intermediate_size": 128, "q_lora_rank": 64, "kv_lora_rank": 512,
            "qk_nope_head_dim": 32, "v_head_dim": 32, "index_n_heads": 4,
            "index_head_dim": 128, "index_topk": 64, "index_kpool": 4,
            "max_position_embeddings": 1048576, "rms_norm_eps": 1e-5, "hc_eps": 1e-6,
            "hc_sinkhorn_iters": 20, "routed_scaling_factor": 2.5, "swiglu_limit": 10.0,
            "linear_attn_config": {"num_heads": 8, "head_dim": 128,
                "short_conv_kernel_size": 4, "gate_lower_bound": -5.0},
            "eos_token_id": [1]
        }
    });
    fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    write_min_st(
        &dir.join("model.safetensors"),
        &[("model.language_model.norm.weight", vec![256])],
    );
}

/// The preflight takes a GLM layout with stages of two cards from every stage of it and makes
/// no pack: a GLM stage runner serves any width its model dimensions divide.
#[test]
fn the_preflight_takes_a_wide_glm_layout_from_every_stage_and_makes_no_pack() {
    let tmp = TmpGuard::new("glm_wide");
    let raw = tmp.0.join("GLM-5.3-Flash");
    write_glm_raw(&raw);
    let entries = || {
        let mut names: Vec<_> = fs::read_dir(&raw)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        names.sort();
        names
    };
    let before = entries();
    let overlays = PackOverlayArgs::default();
    let wide = StageLayout::parse("1,2,2").unwrap();
    for stage in 0..3 {
        let layout = wide.clone().at_stage(stage).unwrap();
        let input = PreflightInput {
            model: &raw,
            pack_dir: None,
            layout: &layout,
            strict_stage: true,
            overlays: &overlays,
        };
        let planned = preflight_model_and_overlays(&input).unwrap();
        assert_eq!(planned.model_cfg.family, onecat_plan::ModelFamily::Glm5Next);
        assert!(
            planned.existing_pack_dir.as_os_str().is_empty(),
            "seen from stage {stage}"
        );
    }
    assert_eq!(entries(), before);
}

/// A safetensors file of tensors of the given types and shapes whose payload is a hole: the
/// preflight reads headers only.
pub(super) fn write_sparse_st(path: &Path, tensors: &[(String, &str, Vec<usize>)]) {
    let mut header = serde_json::Map::new();
    let mut end = 0usize;
    for (name, dtype, shape) in tensors {
        let width = match *dtype {
            "BF16" => 2,
            "F32" => 4,
            _ => 1,
        };
        let start = end;
        end += width * shape.iter().product::<usize>();
        header.insert(
            name.clone(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]}),
        );
    }
    let header = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&header);
    fs::write(path, &bytes).unwrap();
    let file = fs::OpenOptions::new().write(true).open(path).unwrap();
    file.set_len((bytes.len() + end) as u64).unwrap();
}

/// A raw checkpoint of the real one's text config and tower headers; `config` says whether it has
/// the tower.
fn write_checkpoint(dir: &Path, config: &Value, tower: &[(String, &str, Vec<usize>)]) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("config.json"), config.to_string()).unwrap();
    fs::write(
        dir.join("processor_config.json"),
        glm_processor_config_json().to_string(),
    )
    .unwrap();
    let mut tensors = vec![(
        "model.language_model.embed_tokens.weight".to_string(),
        "BF16",
        vec![154_880, 4096],
    )];
    tensors.extend_from_slice(tower);
    write_sparse_st(&dir.join("model.safetensors"), &tensors);
}

/// The pack of stage 0 as far as the planner reads it: the tower's bytes in the manifest, one
/// tensor per block, and the record of the tower.
fn write_stage0_pack(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let share = GLM_TOWER_BYTES / GLM_TOWER_BLOCKS as u64 / 256 * 256;
    let tensors: Vec<PackTensor> = (0..GLM_TOWER_BLOCKS)
        .map(|block| PackTensor {
            name: format!("visual.blocks.{block}.weight"),
            nbytes: if block == 0 {
                GLM_TOWER_BYTES - share * (GLM_TOWER_BLOCKS as u64 - 1)
            } else {
                share
            },
            ..PackTensor::default()
        })
        .collect();
    let record = vision_tower_of_tensors(tensors.iter().map(|t| (t.name.as_str(), t.nbytes)));
    fs::write(
        dir.join(STAGE_INFO_FILE),
        json!({STAGE_INFO_STAGE: 0, STAGE_INFO_VISION_TOWER: record}).to_string(),
    )
    .unwrap();
    let manifest = serde_json::to_vec(&PackManifest {
        tensors,
        ..PackManifest::default()
    })
    .unwrap();
    let header = OnecwHeader {
        magic: ONECW_MAGIC,
        version: ONECW_VERSION,
        header_bytes: ONECW_HEADER_BYTES,
        manifest_offset: 80,
        manifest_bytes: manifest.len() as u64,
        data_offset: (80 + manifest.len() as u64).next_multiple_of(ONECW_DATA_ALIGN),
        data_bytes: 0,
        manifest_fnv64: 0,
        rank: 0,
        world_size: 1,
        tp_size: 1,
        pp_size: 5,
        flags: 0,
        reserved: 0,
    };
    let mut bytes = header.to_bytes().to_vec();
    bytes.extend_from_slice(&manifest);
    bytes.resize(header.data_offset as usize, 0);
    fs::write(dir.join("rank0.1cw"), bytes).unwrap();
}

/// The plan of stage 0 of five RTX 8000 of one card each.
fn plan_of(pre: &PreflightModel) -> Value {
    let cards = [0, 1, 2, 3, 4].map(rtx8000);
    let cfg = EngineConfig {
        stage_layout: StageLayout::parse("1,1,1,1,1").unwrap(),
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        enable_prefix_cache: false,
        strict_plan: false,
        ..pp_config(&cards).unwrap()
    };
    serde_json::to_value(resolve_preflight_plan(pre, cfg, Some(0), &cards).unwrap()).unwrap()
}

fn preflight_of(model: &Path) -> PreflightModel {
    preflight_model_and_overlays(&PreflightInput {
        model,
        pack_dir: None,
        layout: &StageLayout::parse("1,1,1,1,1").unwrap(),
        strict_stage: true,
        overlays: &PackOverlayArgs::default(),
    })
    .unwrap()
}

/// Before the pack exists, the plan counts the checkpoint's tower: it is the plan of the finished
/// pack loaded with vision. With vision off the plan before packing stays the same, because the
/// split it cuts goes into the pack and its cache key, while the load of the pack plans no tower.
/// A text checkpoint plans none. The switch is the process's environment, so the second half runs
/// in a process of its own.
#[test]
fn the_plan_before_packing_counts_the_tower_whatever_the_switch_says() {
    const CHILD: &str = "ONECAT_TEST_PREFLIGHT_VISION_OFF_CHILD";
    let child = std::env::var_os(CHILD).is_some();
    assert_eq!(vision_switch::vision_switched_on(), !child);
    let tmp = TmpGuard::new("glm_tower_preflight");
    let (model, text, pack) = (
        tmp.0.join("GLM-5.3-Flash"),
        tmp.0.join("GLM-text"),
        tmp.0.join("pack"),
    );
    write_checkpoint(
        &model,
        &glm_config_with_tower_json(),
        &glm_vision_tower_headers(),
    );
    write_checkpoint(&text, &glm_config_json(), &[]);
    write_stage0_pack(&pack);

    let expected = glm_config_with_tower().unwrap();
    let before = preflight_of(&model);
    assert_eq!(before.model_cfg.vision_tower_bytes, GLM_TOWER_BYTES);
    assert_eq!(before.model_cfg.vision_workspace, expected.vision_workspace);
    let text = preflight_of(&text);
    assert_eq!(text.model_cfg.vision_tower_bytes, 0);
    assert_eq!(text.model_cfg.vision_workspace, None);
    assert_ne!(plan_of(&before), plan_of(&text));

    let packed = PreflightModel {
        model_cfg: ModelConfig::from_engine_config(&EngineConfig {
            model_path: model.clone(),
            pack_dir: pack,
            ..EngineConfig::default()
        })
        .unwrap(),
        ..preflight_of(&model)
    };
    if child {
        assert_eq!(packed.model_cfg.vision_tower_bytes, 0);
        assert_eq!(plan_of(&packed), plan_of(&text));
        return;
    }
    assert_eq!(plan_of(&before), plan_of(&packed));
    let module = module_path!().split_once("::").unwrap().1;
    let name =
        format!("{module}::the_plan_before_packing_counts_the_tower_whatever_the_switch_says");
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([name.as_str(), "--exact"])
        .env(CHILD, "1")
        .env("ONECAT_VISION", "0")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed"),
        "{stdout}"
    );
}
