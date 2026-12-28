// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Which prefill chunk a pipeline stage with an automatic context ends on.

use onecat_ops::DeviceInfo;
use serde_json::json;

use crate::plan::resolve_on_volta;
use crate::test_pack::PackDir;
use crate::{EngineConfig, ModelConfig, StageLayout};

const GIB: u64 = 1024 * 1024 * 1024;

fn v100(id: i32) -> DeviceInfo {
    DeviceInfo {
        device_id: id,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 32 * GIB,
        free_vram_bytes: Some(31 * GIB),
        nvlink_peers_mask: 0xf & !(1 << id),
        ecc_uncorrected: 0,
        name: "Tesla V100-SXM2-32GB".to_string(),
    }
}

/// Context and prefill chunk of one stage of V4.1-Flash on TP4 x `pp` V100 32 GiB, with a pack of
/// `arena_gib`.
fn stage_plan(pp: usize, stage: usize, util: f32, arena_gib: f64) -> (usize, usize) {
    let model = ModelConfig::from_json_value(&json!({
        "architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "mxfp4", "scale_fmt": "ue8m0"},
        "vocab_size": 129280, "hidden_size": 5120, "num_hidden_layers": 40,
        "num_attention_heads": 64, "num_key_value_heads": 1, "head_dim": 512,
        "n_routed_experts": 384, "num_experts_per_tok": 6, "moe_intermediate_size": 2304,
        "max_position_embeddings": 1_048_576
    }))
    .unwrap();
    let pack = PackDir::new((4, pp, stage), (arena_gib * GIB as f64) as u64, &[]);
    let config = EngineConfig {
        stage_layout: StageLayout::uniform(4, pp)
            .unwrap()
            .at_stage(stage)
            .unwrap(),
        pack_dir: pack.0.clone(),
        max_context: 0,
        max_concurrency: 8,
        mtp_steps: 0,
        gpu_memory_util: util,
        ..EngineConfig::default()
    };
    let cards: Vec<DeviceInfo> = (0..4).map(v100).collect();
    let plan = resolve_on_volta(&config, &cards, &model).unwrap();
    (plan.max_context, plan.prefill_chunk)
}

/// The second of three stages with 14 layers of 1.9 GiB: at 4096 it holds 956,752 tokens, and
/// the halving that reaches the model's context adds less than a tenth.
#[test]
fn a_stage_halves_the_chunk_for_context_that_less_than_doubles() {
    assert_eq!(stage_plan(3, 1, 0.98, 14.0 * 1.9), (1_048_576, 2048));
}

/// The same stage with layers of 1.8 GiB: a halving would add only 3.5 % to its context.
#[test]
fn a_stage_keeps_the_chunk_when_a_halving_adds_next_to_nothing() {
    assert_eq!(stage_plan(3, 1, 0.94, 14.0 * 1.8), (1_012_688, 4096));
}
