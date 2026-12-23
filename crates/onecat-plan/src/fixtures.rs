// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Cards, engine configs and model configs shared by the planner tests here and
// by the tests of crates that resolve real plans (feature `test-support`).

use anyhow::Result;
use onecat_ops::DeviceInfo;
use serde_json::json;

use crate::config::EngineConfig;
use crate::model_config::ModelConfig;
use crate::stage_layout::StageLayout;

const MIB: u64 = 1024 * 1024;

pub fn device(id: i32, sm_minor: i32, total_mib: u64, free_mib: u64, name: &str) -> DeviceInfo {
    DeviceInfo {
        device_id: id,
        sm_major: 7,
        sm_minor,
        sm_count: if sm_minor == 0 { 80 } else { 72 },
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: total_mib * MIB,
        free_vram_bytes: Some(free_mib * MIB),
        nvlink_peers_mask: 0,
        ecc_uncorrected: 0,
        name: name.to_string(),
    }
}

pub fn v100(id: i32) -> DeviceInfo {
    device(id, 0, 32495, 32495, "Tesla V100-PCIE-32GB")
}

pub fn rtx8000(id: i32) -> DeviceInfo {
    device(id, 5, 48404, 48404, "Quadro RTX 8000")
}

/// A pipeline of one card per stage on `devices`, in their order.
pub fn pp_config(devices: &[DeviceInfo]) -> Result<EngineConfig> {
    Ok(EngineConfig {
        stage_layout: StageLayout::uniform(1, devices.len())?,
        devices: devices.iter().map(|d| d.device_id).collect(),
        ..EngineConfig::default()
    })
}

pub fn deepseek_config() -> Result<ModelConfig> {
    ModelConfig::from_json_value(&json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "mxfp4", "scale_fmt": "ue8m0"},
        "vocab_size": 129280, "hidden_size": 5120, "intermediate_size": 12288,
        "num_hidden_layers": 40, "num_attention_heads": 64, "num_key_value_heads": 64,
        "head_dim": 192, "n_routed_experts": 384, "num_experts_per_tok": 8,
        "moe_intermediate_size": 1536, "shared_expert_intermediate_size": 1536
    }))
}

/// `quantization_config.quantized_layers` of the real GLM-5.3-Flash checkpoint for layers
/// `0..45` and the LM head, plus the entries the planner ignores (the MTP layer 45 and the
/// vision tower). KDA layers have MXFP8 q/k/v/o, sparse-MLA layers block-128 FP8 q_a/q_b/kv_a/o,
/// dense MLPs MXFP8, shared experts block-128 FP8, routed experts NVFP4; the indexer, `kv_b_proj`
/// and the router are not listed (BF16).
fn glm_quantized_layers(layer_types: &[&str], mlp_types: &[&str]) -> serde_json::Value {
    let mxfp8 = json!({"quant_algo": "MXFP8", "weight_block_size": [1, 32]});
    let block128 = json!({"quant_algo": "FP8_PB_WO", "weight_block_size": [128, 128]});
    let nvfp4 =
        json!({"quant_algo": "NVFP4", "group_size": 16, "weight_scale_encoding": "csf_32x2_v1"});
    let mut listed = serde_json::Map::new();
    let mut add = |module: String, format: &serde_json::Value| {
        listed.insert(module, format.clone());
    };
    for (layer, (attention, mlp)) in layer_types.iter().zip(mlp_types).enumerate() {
        let at = |module: &str| format!("model.language_model.layers.{layer}.{module}");
        if *attention == "linear_attention" {
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                add(at(&format!("self_attn.{proj}")), &mxfp8);
            }
        } else {
            for proj in ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj"] {
                add(at(&format!("self_attn.{proj}")), &block128);
            }
        }
        if *mlp == "dense" {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                add(at(&format!("mlp.{proj}")), &mxfp8);
            }
        } else {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                add(at(&format!("mlp.shared_experts.{proj}")), &block128);
            }
            add(at("mlp.experts"), &nvfp4);
        }
    }
    add("lm_head".to_string(), &mxfp8);
    add(
        "model.language_model.layers.45.mlp.experts".to_string(),
        &json!({"quant_algo": "W4A16_NVFP4", "group_size": 16}),
    );
    add(
        "model.visual.blocks.0.attn.qkv".to_string(),
        &json!({"quant_algo": "MXFP8", "group_size": 32}),
    );
    serde_json::Value::Object(listed)
}

/// Numbers of the real GLM-5.3-Flash NVFP4 checkpoint (`config.json`).
pub fn glm_config() -> Result<ModelConfig> {
    ModelConfig::from_json_value(&glm_config_json())
}

/// `config.json` of `glm_config`.
pub fn glm_config_json() -> serde_json::Value {
    let layer_types: Vec<&str> = (0..45)
        .map(|i| {
            if i % 4 == 3 {
                "deepseek_sparse_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    let mlp_types: Vec<&str> = (0..45)
        .map(|i| if i < 3 { "dense" } else { "sparse" })
        .collect();
    json!({
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next",
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
            "quantized_layers": glm_quantized_layers(&layer_types, &mlp_types)},
        "text_config": {
            "model_type": "glm5_next_text", "vocab_size": 154880, "hidden_size": 4096,
            "intermediate_size": 12288, "num_hidden_layers": 45, "num_attention_heads": 64,
            "num_key_value_heads": 64, "head_dim": 0, "layer_types": layer_types,
            "mlp_layer_types": mlp_types, "n_routed_experts": 288, "n_shared_experts": 1,
            "num_experts_per_tok": 8, "moe_intermediate_size": 2048,
            "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 256, "v_head_dim": 256,
            "index_n_heads": 32, "index_head_dim": 128, "index_topk": 2048, "index_kpool": 4,
            "linear_attn_config": {"num_heads": 64, "head_dim": 128, "short_conv_kernel_size": 4,
                "gate_lower_bound": -5.0},
            "eos_token_id": [154820, 154827, 154829]
        }
    })
}

/// Transformer blocks of the real checkpoint's vision tower.
pub const GLM_TOWER_BLOCKS: usize = 24;

/// Bytes of the real checkpoint's packed vision tower (372.5 MiB, `visual.*` of stage 0).
pub const GLM_TOWER_BYTES: u64 = 372 * 1024 * 1024 + 512 * 1024;

/// `vision_config` of the real GLM-5.3-Flash checkpoint (24 blocks).
pub fn glm_vision_config_json() -> serde_json::Value {
    json!({
        "depth": GLM_TOWER_BLOCKS, "hidden_size": 1024, "intermediate_size": 4096, "num_heads": 16,
        "out_hidden_size": 4096, "patch_size": 14, "projection_intermediate_size": 10240,
        "spatial_merge_size": 2, "temporal_patch_size": 2, "in_channels": 3
    })
}

/// The vision tower's workspace shape of the real GLM-5.3-Flash checkpoint (`vision_config` of
/// `config.json` and `image_processor` of `processor_config.json`).
pub fn glm_vision_capacity() -> Result<crate::VisionWorkspaceCapacity> {
    let config = json!({"vision_config": glm_vision_config_json()});
    let processor = json!({"image_processor": {"min_image_tokens": 16, "max_image_tokens": 8000}});
    crate::VisionWorkspaceCapacity::glm_from_json(&config, &processor)
}

/// `glm_config` for a checkpoint with its vision tower packed on stage 0.
pub fn glm_config_with_tower() -> Result<ModelConfig> {
    let mut cfg = glm_config()?;
    cfg.vision_tower_bytes = GLM_TOWER_BYTES;
    cfg.vision_workspace = Some(glm_vision_capacity()?);
    Ok(cfg)
}
