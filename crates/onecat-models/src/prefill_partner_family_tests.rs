// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Which families ask the engine for a prefill partner (session and communicator of half B).

use onecat_plan::ModelConfig;
use serde_json::json;

use super::uses_prefill_partner;

fn qwen35_dense(layer_types: Option<&[&str]>) -> ModelConfig {
    let mut text = json!({
        "model_type": "qwen3_5_text",
        "vocab_size": 248320,
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "num_hidden_layers": 8,
        "num_attention_heads": 24,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128
    });
    if let Some(types) = layer_types {
        text["layer_types"] = json!(types);
    }
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": text
    }))
    .unwrap()
}

fn qwen4_moe() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 248320,
            "hidden_size": 2048,
            "intermediate_size": 4096,
            "num_hidden_layers": 8,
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
        }
    }))
    .unwrap()
}

#[test]
fn qwen4_asks_for_a_partner() {
    assert!(uses_prefill_partner(&qwen4_moe()));
}

#[test]
fn the_dense_family_asks_for_a_partner_only_with_gdn_layers() {
    let hybrid = qwen35_dense(None);
    assert!(hybrid.num_gdn_layers() > 0);
    assert!(uses_prefill_partner(&hybrid));

    let all_full = qwen35_dense(Some(&["full_attention"; 8]));
    assert_eq!(all_full.num_gdn_layers(), 0);
    assert!(!uses_prefill_partner(&all_full));
}
