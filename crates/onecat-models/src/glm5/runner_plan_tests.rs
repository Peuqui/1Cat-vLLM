// SPDX-License-Identifier: Apache-2.0
// `Glm5RunnerConfig::from_plan` on a real plan: GLM-5.3-Flash on the five cards of the Mini (three
// V100 and two RTX 8000, devices 1, 3, 4, 0, 2). No GPU needed: `SM70ExecutionPlan::resolve` takes
// the card list as data. The fixture mirrors `onecat-plan/src/pp_stages_tests.rs`.

use anyhow::Result;
use onecat_ops::DeviceInfo;
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use serde_json::json;

use super::Glm5RunnerConfig;

const MIB: u64 = 1024 * 1024;

fn card(id: i32, sm_minor: i32, total_mib: u64, free_mib: u64, name: &str) -> DeviceInfo {
    DeviceInfo {
        device_id: id,
        sm_major: 7,
        sm_minor,
        sm_count: if sm_minor == 0 { 80 } else { 72 },
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: total_mib * MIB,
        free_vram_bytes: free_mib * MIB,
        nvlink_peers_mask: 0,
        ecc_uncorrected: 0,
        name: name.to_string(),
    }
}

/// Numbers of the real GLM-5.3-Flash NVFP4 checkpoint (`config.json`).
fn glm_config() -> Result<ModelConfig> {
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

#[test]
fn runner_config_follows_the_pp5_plan_of_the_mini() -> Result<()> {
    let cards = [
        card(1, 0, 32768, 32495, "Tesla V100-PCIE-32GB"),
        card(3, 0, 32768, 32495, "Tesla V100-PCIE-32GB"),
        card(4, 0, 32768, 32495, "Tesla V100-PCIE-32GB"),
        card(0, 5, 49152, 48404, "Quadro RTX 8000"),
        card(2, 5, 49152, 48404, "Quadro RTX 8000"),
    ];
    let config = EngineConfig {
        tp_size: 1,
        pp_size: cards.len(),
        devices: cards.iter().map(|d| d.device_id).collect(),
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        enable_prefix_cache: false,
        ..EngineConfig::default()
    };
    let plan = SM70ExecutionPlan::resolve(&config, &cards, &glm_config()?)?;
    let stages = plan.pp_stages.as_ref().expect("pipeline plan");

    let runner = Glm5RunnerConfig::from_plan(&plan)?;
    // Every stage allocates the bottleneck stage's block count, stage 4 (the last RTX) included.
    assert_eq!(runner.kv_blocks, plan.vram.num_kv_blocks);
    assert_eq!(runner.kv_blocks, stages.stages[4].num_kv_blocks.unwrap());
    assert_eq!(runner.spec_tokens, plan.mtp_steps);
    assert_eq!(runner.block_size, plan.block_size);
    assert_eq!(runner.max_context, plan.max_context);
    assert_eq!(
        runner.max_step_tokens,
        plan.prefill_chunk.max(runner.max_batch)
    );
    // The planner's split of the last stage, the layers the pack of that stage must hold.
    assert_eq!(
        stages.stages[4].first_layer..stages.stages[4].first_layer + stages.stages[4].num_layers,
        34..45
    );
    Ok(())
}
