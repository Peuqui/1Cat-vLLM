// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Preflight of raw GLM-5.3 checkpoints.

use std::fs;
use std::path::Path;

use onecat_plan::StageLayout;
use serde_json::json;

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
