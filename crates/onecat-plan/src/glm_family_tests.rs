// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// What the planner makes of a GLM-5.3-Flash config: the family it reads, the facts that follow from
// it, and the plan it refuses while its stages have no budget.

use serde_json::json;

use crate::accel::{AccelerationRegistry, LmHeadAccelPolicy, SpecAccelPolicy};
use crate::config::{EngineConfig, KvCodecKind};
use crate::fixtures::{glm_config, v100};
use crate::glm_tp::GlmTpDims;
use crate::glm_weights::glm_head_tensors;
use crate::layer_types::parse_dense_mlp_layers;
use crate::model_config::{LayerKind, ModelConfig, ModelFamily};
use crate::recipe::{MacroBlockDesc, ModelRecipe};
use crate::stage_layout::StageLayout;
use crate::state_pool_budget::PrefixStateKind;

#[test]
fn the_layers_are_kda_and_latent_attention_with_dense_ffns_first() {
    let cfg = glm_config().unwrap();
    assert_eq!(cfg.family, ModelFamily::Glm5Next);
    assert_eq!(cfg.layer_types[0], LayerKind::KdaAttention);
    assert_eq!(cfg.layer_types[3], LayerKind::MlaAttention);
    let kda = cfg
        .layer_types
        .iter()
        .filter(|&&kind| kind == LayerKind::KdaAttention);
    assert_eq!((kda.count(), cfg.num_kv_layers()), (34, 11));
    assert_eq!(cfg.dense_mlp_layers[..4], [true, true, true, false]);
    // KDA numbers come from `linear_attn_config`, the shared expert from its count.
    assert_eq!(cfg.linear_num_value_heads, 64);
    assert_eq!(cfg.linear_value_head_dim, 128);
    assert_eq!(cfg.shared_expert_intermediate_size, 2048);
    assert_eq!((cfg.head_dim, cfg.rotary_dim), (256, 0));
    assert_eq!((cfg.mla_kv_lora_rank, cfg.index_topk), (512, 2048));
    assert_eq!(cfg.prefix_state_kind(), PrefixStateKind::Recurrent);
    assert_eq!(
        cfg.family.resolve_kv_codec(KvCodecKind::Fp16).unwrap(),
        KvCodecKind::Int8PerTokenHead
    );
    assert!(cfg.family.supports_pipeline_parallel());
    assert!(cfg.family.supports_host_embedding());
}

#[test]
fn the_keys_read_for_glm_leave_another_family_at_its_defaults() {
    let cfg = ModelConfig::from_json_value(&json!({
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "num_hidden_layers": 4, "n_routed_experts": 8, "n_shared_experts": 2,
        "moe_intermediate_size": 1536,
        "linear_attn_config": {"num_heads": 64},
        "mlp_layer_types": ["ffn"],
        "quantization_config": {"quantized_layers": {"lm_head": {"quant_algo": "W8A8"}}}
    }))
    .unwrap();
    assert_eq!(cfg.shared_expert_intermediate_size, 512);
    assert_eq!(cfg.linear_num_value_heads, 48);
    assert!(cfg.dense_mlp_layers.is_empty());
    assert_eq!(cfg.quantized_layers, Default::default());
}

#[test]
fn the_layer_names_of_glm_are_unknown_to_another_family() {
    let error = ModelConfig::from_json_value(&json!({
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "num_hidden_layers": 1,
        "layer_types": ["deepseek_sparse_attention"]
    }))
    .unwrap_err()
    .to_string();
    assert!(error.contains("unknown layer_type"), "{error}");
}

#[test]
fn only_the_glm5_next_architecture_is_read_as_glm_5_3() {
    for name in ["glm5", "glm5_4", "glm_moe_dsa"] {
        let cfg = ModelConfig::from_json_value(&json!({"model_type": name})).unwrap();
        assert_eq!(cfg.family, ModelFamily::Qwen35Dense, "{name}");
    }
}

/// `mlp_layer_types` names a layer `dense` or `sparse`. An entry that is neither is refused with
/// its layer, not counted as routed experts; a config without the list is refused.
#[test]
fn an_unknown_mlp_layer_type_is_refused_with_its_layer() {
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
    let missing = parse_dense_mlp_layers(&json!({}), 3)
        .unwrap_err()
        .to_string();
    assert!(missing.contains("mlp_layer_types"), "{missing}");
}

#[test]
fn only_kda_layers_decay_per_key_in_the_recipe() {
    let recipe = ModelRecipe::from_model_config(&glm_config().unwrap());
    let decays: Vec<bool> = recipe
        .blocks
        .iter()
        .filter_map(|block| match block {
            MacroBlockDesc::LinearSsm { per_key_decay, .. } => Some(*per_key_decay),
            _ => None,
        })
        .collect();
    assert_eq!(decays, [true; 34]);
}

#[test]
fn the_acceleration_axes_without_a_drafter_pack_name_no_drafter() {
    let config = EngineConfig {
        stage_layout: StageLayout::uniform(2, 1).unwrap(),
        devices: vec![0, 1],
        mtp_steps: 4,
        ..EngineConfig::default()
    };
    let profile =
        AccelerationRegistry::resolve(&config, &[v100(0), v100(1)], &glm_config().unwrap());
    assert_eq!(profile.spec.policy, SpecAccelPolicy::None);
    assert_eq!(profile.spec_draft_steps, 0);
    assert!(profile.spec.reason.contains("DFlash2"), "{profile:?}");
}

/// The head the plan reports is the one the tensor list packs: FP8, one byte per weight.
#[test]
fn the_reported_lm_head_is_the_fp8_one_of_the_tensor_list() {
    let cfg = glm_config().unwrap();
    for width in [1, 2] {
        let config = EngineConfig {
            stage_layout: StageLayout::uniform(width, 1).unwrap(),
            devices: (0..width as i32).collect(),
            ..EngineConfig::default()
        };
        let profile = AccelerationRegistry::resolve(&config, &[v100(0), v100(1)], &cfg);
        assert_eq!(profile.lm_head.policy, LmHeadAccelPolicy::Fp8LmHead);
        assert!(profile.lm_head.active, "{profile:?}");
        let sharded = format!("vocab-sharded FP8 LM head across TP{width}");
        let reason = if width == 1 { "FP8 LM head" } else { &sharded };
        assert_eq!(profile.lm_head.reason, reason);
        let head = glm_head_tensors(&cfg, &GlmTpDims::new(&cfg, width).unwrap()).unwrap();
        let weight = head.iter().find(|t| t.name == "lm_head.weight").unwrap();
        assert_eq!(
            weight.nbytes,
            (cfg.vocab_size / width * cfg.hidden_size) as u64
        );
    }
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
