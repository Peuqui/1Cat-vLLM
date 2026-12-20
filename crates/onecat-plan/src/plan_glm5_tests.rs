// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — GLM-5.3-Flash (Glm5Next): family detection and layer pattern of its config.

use crate::model_config::{LayerKind, ModelConfig, ModelFamily};

#[test]
fn glm5_next_family_and_layer_pattern() {
    let glm = crate::fixtures::glm_config().unwrap();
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

/// `n_shared_experts` sizes the shared experts of a GLM-5.3 config only. A DeepSeek-V4 config has
/// the same key next to `moe_intermediate_size` and no `shared_expert_intermediate_size`; it keeps
/// the default it had before this family existed, so its weight estimate does not move.
#[test]
fn a_shared_expert_count_sizes_the_shared_experts_of_glm_only() {
    let glm = crate::fixtures::glm_config().unwrap();
    assert_eq!(glm.moe_intermediate_size, 2048);
    assert_eq!(glm.shared_expert_intermediate_size, 2048);

    // The keys of a DeepSeek-V4-Flash `config.json` that this value depends on.
    let deepseek = ModelConfig::from_json_value(&serde_json::json!({
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "quantization_config": {"quant_method": "fp8", "scale_fmt": "ue8m0"},
        "vocab_size": 129280, "hidden_size": 4096, "num_hidden_layers": 43,
        "num_attention_heads": 64, "num_key_value_heads": 1, "head_dim": 512,
        "n_routed_experts": 256, "n_shared_experts": 1, "num_experts_per_tok": 6,
        "moe_intermediate_size": 2048
    }))
    .unwrap();
    assert_eq!(deepseek.family, ModelFamily::DeepseekV41);
    assert_eq!(deepseek.moe_intermediate_size, 2048);
    assert_eq!(deepseek.shared_expert_intermediate_size, 512);
}

/// `mlp_layer_types` names a layer `dense` or `sparse`. An entry that is neither (a typo, a kind
/// this runtime does not know, not a string) is refused with its layer, not counted as routed
/// experts; a config without the list has no flags.
#[test]
fn an_unknown_mlp_layer_type_is_refused_with_its_layer() {
    use crate::layer_types::parse_dense_mlp_layers;
    use serde_json::json;
    let parse =
        |list: serde_json::Value| parse_dense_mlp_layers(&json!({"mlp_layer_types": list}), 3);
    assert_eq!(
        parse(json!(["dense", "sparse", "sparse"])).unwrap(),
        [true, false, false]
    );
    let typo = parse(json!(["dense", "spars", "sparse"]))
        .unwrap_err()
        .to_string();
    assert!(typo.contains("layer 1") && typo.contains("spars"), "{typo}");
    let number = parse(json!(["dense", "dense", 7])).unwrap_err().to_string();
    assert!(number.contains("layer 2"), "{number}");
    assert!(parse(json!(["dense"])).is_err());
    assert!(parse_dense_mlp_layers(&json!({}), 3).unwrap().is_empty());
}

/// Only GLM-5.3 reads `mlp_layer_types`: another family with values of its own under this key
/// still loads.
#[test]
fn the_mlp_layer_types_of_another_family_are_not_read() {
    let other = ModelConfig::from_json_value(&serde_json::json!({
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "vocab_size": 129280, "hidden_size": 4096, "num_hidden_layers": 2,
        "num_attention_heads": 64,
        "mlp_layer_types": ["full_attention", "moe"]
    }))
    .unwrap();
    assert_eq!(other.family, ModelFamily::DeepseekV41);
    assert!(other.dense_mlp_layers.is_empty());
}

/// The real checkpoint config (`GLM_CHECKPOINT_DIR`) parses to the same family and layer pattern.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint"]
fn glm5_next_real_config() {
    let dir = crate::test_env::require_path("GLM_CHECKPOINT_DIR").unwrap();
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
