// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — `ModelConfig` parsing tests for the GLM-5.3-Flash (Glm5Next) family.

use serde_json::json;

use super::*;
use crate::model_config::LayerKind;
use crate::test_env;

fn glm5_next_cfg() -> ModelConfig {
    let full_attn: Vec<usize> = (3..45).step_by(4).collect();
    let layer_types: Vec<&str> = (0..45)
        .map(|i| {
            if full_attn.contains(&i) {
                "deepseek_sparse_attention"
            } else {
                "linear_attention"
            }
        })
        .collect();
    ModelConfig::from_json_value(&json!({
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next",
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {"model.language_model.layers.3.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}}},
        "text_config": {
            "model_type": "glm5_next_text",
            "vocab_size": 154880,
            "hidden_size": 4096,
            "intermediate_size": 12288,
            "num_hidden_layers": 45,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "head_dim": 0,
            "layer_types": layer_types,
            "n_routed_experts": 288,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 2048,
            "eos_token_id": [154820, 154827, 154829]
        }
    }))
    .unwrap()
}

#[test]
fn glm5_next_family_and_layer_pattern() {
    let glm = glm5_next_cfg();
    assert_eq!(glm.family, ModelFamily::Glm5Next);
    assert_eq!(glm.num_kda_layers(), 34);
    assert_eq!(glm.num_gdn_layers(), 0);
    assert_eq!(glm.num_full_attention_layers(), 11);
    assert_eq!(glm.num_kv_layers(), 11);
    assert_eq!(glm.layer_types[0], LayerKind::KdaAttention);
    assert_eq!(glm.layer_types[3], LayerKind::MlaAttention);
    assert_eq!(glm.layer_types[43], LayerKind::MlaAttention);
    assert_eq!(glm.num_experts, 288);
    assert!(glm.family.capabilities().supports_pipeline_parallel);
}

/// The real checkpoint config (`GLM_CHECKPOINT_DIR`) parses to the same family and layer pattern.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint (its config.json)"]
fn glm5_next_real_config() {
    let dir = test_env::require_path("GLM_CHECKPOINT_DIR").unwrap();
    let cfg = ModelConfig::from_model_dir(&dir).unwrap();
    assert_eq!(cfg.family, ModelFamily::Glm5Next);
    assert_eq!(cfg.num_hidden_layers, 45);
    assert_eq!(cfg.num_kda_layers(), 34);
    assert_eq!(cfg.num_full_attention_layers(), 11);
    assert_eq!(cfg.num_experts, 288);
    assert_eq!(cfg.num_experts_per_tok, 8);
    assert_eq!(cfg.moe_intermediate_size, 2048);
    assert_eq!(cfg.hidden_size, 4096);
}
