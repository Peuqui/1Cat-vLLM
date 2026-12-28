// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The plan before packing of a GLM-5.3 run that is given the drafter checkpoint.

use std::fs;
use std::path::Path;

use onecat_plan::StageLayout;
use onecat_plan::fixtures::{glm_config_json, pp_config, rtx8000};
use serde_json::{Value, json};

use super::tests::TmpGuard;
use super::*;

const VOCAB: usize = 154_880;
const HIDDEN: usize = 4096;

/// A safetensors file of BF16 tensors of the given shapes whose payload is a hole: the preflight
/// reads headers only.
fn write_sparse_st(path: &Path, tensors: &[(String, Vec<usize>)]) {
    let mut header = serde_json::Map::new();
    let mut end = 0usize;
    for (name, shape) in tensors {
        let start = end;
        end += 2 * shape.iter().product::<usize>();
        header.insert(
            name.clone(),
            json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, end]}),
        );
    }
    let header = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(&header);
    fs::write(path, &bytes).unwrap();
    let file = fs::OpenOptions::new().write(true).open(path).unwrap();
    file.set_len((bytes.len() + end) as u64).unwrap();
}

/// A drafter checkpoint of the real one's geometry.
fn write_drafter(dir: &Path) {
    let (layers, inter, heads, kv_heads, head_dim) = (5, 12_288, 32, 8, 128);
    fs::create_dir_all(dir).unwrap();
    let config = json!({
        "architectures": ["DFlash2DraftModel"],
        "num_hidden_layers": layers, "hidden_size": HIDDEN, "intermediate_size": inter,
        "num_attention_heads": heads, "num_key_value_heads": kv_heads, "head_dim": head_dim,
        "block_size": 8, "conv_kernel_size": 2, "conv_group_size": 16, "sliding_window": 2048,
        "is_causal": false, "rope_parameters": {"rope_theta": 10_000_000.0},
        "dflash_config": {"target_layer_ids": [5, 14, 24, 33, 42], "mask_token_id": 255}
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec(&config).unwrap(),
    )
    .unwrap();
    let mut tensors = vec![
        ("fc.weight".to_string(), vec![HIDDEN, 5 * HIDDEN]),
        ("hidden_norm.weight".to_string(), vec![HIDDEN]),
        ("norm.weight".to_string(), vec![HIDDEN]),
    ];
    let (q, kv) = (heads * head_dim, kv_heads * head_dim);
    for layer in 0..layers {
        let mut add = |name: &str, shape: Vec<usize>| {
            tensors.push((format!("layers.{layer}.{name}"), shape));
        };
        add("input_layernorm.weight", vec![HIDDEN]);
        add("post_attention_layernorm.weight", vec![HIDDEN]);
        add("self_attn.q_norm.weight", vec![head_dim]);
        add("self_attn.k_norm.weight", vec![head_dim]);
        for conv in ["attention_conv", "mlp_conv"] {
            add(&format!("{conv}.base_kernel"), vec![2, 2, HIDDEN]);
            add(
                &format!("{conv}.kernel_projection.weight"),
                vec![1024, HIDDEN],
            );
        }
        add("self_attn.q_proj.weight", vec![q, HIDDEN]);
        add("self_attn.k_proj.weight", vec![kv, HIDDEN]);
        add("self_attn.v_proj.weight", vec![kv, HIDDEN]);
        add("self_attn.o_proj.weight", vec![HIDDEN, q]);
        add("mlp.gate_proj.weight", vec![inter, HIDDEN]);
        add("mlp.up_proj.weight", vec![inter, HIDDEN]);
        add("mlp.down_proj.weight", vec![HIDDEN, inter]);
    }
    write_sparse_st(&dir.join("model.safetensors"), &tensors);
}

/// Five stages of one card: the drafter takes room on the last one, so the layers are cut
/// otherwise than without it. Every stage plans that cut before anything is packed, and a first
/// stage of one card plans with a last stage of two.
#[test]
fn every_stage_plans_with_the_drafter_checkpoint_before_packing() {
    let tmp = TmpGuard::new("glm_drafter_preflight");
    let model = tmp.0.join("GLM-5.3-Flash");
    let drafter = tmp.0.join("drafter");
    fs::create_dir_all(&model).unwrap();
    let config = serde_json::to_vec(&glm_config_json()).unwrap();
    fs::write(model.join("config.json"), config).unwrap();
    write_sparse_st(
        &model.join("model.safetensors"),
        &[(
            "model.language_model.embed_tokens.weight".to_string(),
            vec![VOCAB, HIDDEN],
        )],
    );
    write_drafter(&drafter);
    let cards = [0, 1, 2, 3, 4].map(rtx8000);
    let layers =
        |widths: &str, own: usize, dflash2_dir: Option<&Path>, mtp_steps: Option<usize>| {
            let layout = StageLayout::parse(widths).unwrap().at_stage(own).unwrap();
            let overlays = PackOverlayArgs {
                dflash2_dir: dflash2_dir.map(Path::to_path_buf),
                ..PackOverlayArgs::default()
            };
            let pre = preflight_model_and_overlays(&PreflightInput {
                model: &model,
                pack_dir: None,
                layout: &layout,
                strict_stage: true,
                overlays: &overlays,
            })
            .unwrap();
            let cfg = EngineConfig {
                stage_layout: layout,
                max_concurrency: 4,
                gpu_memory_util: 0.97,
                enable_prefix_cache: false,
                strict_plan: false,
                ..pp_config(&cards).unwrap()
            };
            let plan = resolve_preflight_plan(&pre, cfg, mtp_steps, &cards).unwrap();
            (
                plan.accel.spec_draft_steps,
                plan.pp_stages.unwrap().layer_counts(),
            )
        };
    let ones = "1,1,1,1,1";
    let without = layers(ones, 0, None, Some(0));
    let with = layers(ones, 0, Some(&drafter), None);
    assert_eq!(with.0, 7);
    assert_ne!(with.1, without.1, "the drafter changes the cut");
    for own in 1..5 {
        assert_eq!(layers(ones, own, Some(&drafter), None), with, "stage {own}");
    }
    // The list is cut for the cards of the last stage, seen from a stage of another width.
    let wide = layers("1,2,2", 0, Some(&drafter), None);
    assert_eq!(wide.0, 7);
}
