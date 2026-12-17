// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Cards, engine configs and model configs shared by the planner tests here and
// the tests of crates that resolve real plans (feature `test-support`).

use anyhow::Result;
use serde_json::json;

use crate::config::EngineConfig;
use crate::model_config::ModelConfig;
use onecat_ops::DeviceInfo;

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
    device(id, 0, 32768, 32495, "Tesla V100-PCIE-32GB")
}

pub fn rtx8000(id: i32) -> DeviceInfo {
    device(id, 5, 49152, 48404, "Quadro RTX 8000")
}

pub fn pp_config(devices: &[DeviceInfo]) -> EngineConfig {
    EngineConfig {
        tp_size: 1,
        pp_size: devices.len(),
        devices: devices.iter().map(|d| d.device_id).collect(),
        ..EngineConfig::default()
    }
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

/// Numbers of the real GLM-5.3-Flash NVFP4 checkpoint (`config.json`).
pub fn glm_config() -> Result<ModelConfig> {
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
    ModelConfig::from_json_value(&json!({
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next",
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {"model.language_model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4"}}},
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
    }))
}
