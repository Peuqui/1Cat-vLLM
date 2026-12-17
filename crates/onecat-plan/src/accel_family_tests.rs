// SPDX-License-Identifier: Apache-2.0
// SM70 family (Volta + Turing) resolution of the acceleration axes, including mixed pools.

use serde_json::json;

use super::*;
use crate::config::EngineConfig;
use crate::model_config::ModelConfig;

const GIB: u64 = 1024 * 1024 * 1024;

fn device(id: i32, sm_minor: i32, nvlink_peers_mask: u32) -> DeviceInfo {
    let turing = sm_minor == 5;
    DeviceInfo {
        device_id: id,
        sm_major: 7,
        sm_minor,
        sm_count: if turing { 72 } else { 80 },
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: if turing { 48 } else { 32 } * GIB,
        free_vram_bytes: Some(if turing { 47 } else { 31 } * GIB),
        nvlink_peers_mask,
        ecc_uncorrected: 0,
        name: if turing {
            "Quadro RTX 8000"
        } else {
            "Tesla V100-PCIE-32GB"
        }
        .to_string(),
    }
}

fn v100(id: i32) -> DeviceInfo {
    device(id, 0, 0)
}

fn rtx(id: i32) -> DeviceInfo {
    device(id, 5, 0)
}

fn qwen4_fp8() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
        "text_config": {
            "model_type": "qwen4_moe_text", "vocab_size": 248320, "hidden_size": 2048,
            "intermediate_size": 4096, "num_hidden_layers": 40, "num_attention_heads": 16,
            "num_key_value_heads": 2, "head_dim": 256, "full_attention_interval": 4,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "num_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512
        }
    }))
    .unwrap()
}

fn glm5_nvfp4() -> ModelConfig {
    let layer_types: Vec<&str> = (0..45)
        .map(|i| {
            if i % 4 == 3 {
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
            "model_type": "glm5_next_text", "vocab_size": 154880, "hidden_size": 4096,
            "intermediate_size": 12288, "num_hidden_layers": 45, "num_attention_heads": 64,
            "num_key_value_heads": 64, "head_dim": 0, "layer_types": layer_types,
            "n_routed_experts": 288, "num_experts_per_tok": 8, "moe_intermediate_size": 2048,
            "eos_token_id": [154820, 154827, 154829]
        }
    }))
    .unwrap()
}

fn deepseek_mxfp4() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "mxfp4", "scale_fmt": "ue8m0"},
        "vocab_size": 129280, "hidden_size": 5120, "intermediate_size": 12288,
        "num_hidden_layers": 40, "num_attention_heads": 64, "num_key_value_heads": 64,
        "head_dim": 192, "n_routed_experts": 384, "num_experts_per_tok": 6,
        "moe_intermediate_size": 1536, "shared_expert_intermediate_size": 1536
    }))
    .unwrap()
}

fn tp_config(tp_size: usize, devices: Vec<i32>) -> EngineConfig {
    EngineConfig {
        tp_size,
        devices,
        strict_plan: false,
        ..EngineConfig::default()
    }
}

#[test]
fn v100_only_tp2_keeps_nvlink_ll_paths() {
    let hw = vec![device(0, 0, 0b10), device(1, 0, 0b01)];
    let p = AccelerationRegistry::resolve(&tp_config(2, vec![]), &hw, &qwen4_fp8());
    assert_eq!(p.gemm.policy, GemmAccelPolicy::Fp8Qpn8);
    assert_eq!(p.moe.policy, MoeAccelPolicy::FusedFp8);
    assert_eq!(p.lm_head_top1.policy, LmHeadTop1Policy::P2pLl1HopTop1x);
    assert_eq!(p.comm.policy, CommAccelPolicy::P2pLl1Rtt);
    assert!(p.comm.active);
}

#[test]
fn rtx_only_tp1_uses_sm70_family_paths() {
    let p = AccelerationRegistry::resolve(&tp_config(1, vec![0]), &[rtx(0)], &qwen4_fp8());
    assert_eq!(p.gemm.policy, GemmAccelPolicy::Fp8Qpn8);
    assert!(p.gemm.active);
    assert_eq!(p.moe.policy, MoeAccelPolicy::FusedFp8);
    assert!(p.moe.active);
    assert!(p.lm_head.active);
    assert!(!p.lm_head.reason.contains("non-SM70"));
    assert_eq!(p.lm_head_top1.policy, LmHeadTop1Policy::DeviceArgmax);
    assert_eq!(p.comm.policy, CommAccelPolicy::SingleGpu);
}

#[test]
fn rtx_only_tp2_without_nvlink_uses_host_mapped_ll() {
    let hw = vec![rtx(0), rtx(2)];
    let p = AccelerationRegistry::resolve(&tp_config(2, vec![0, 2]), &hw, &qwen4_fp8());
    assert_eq!(p.gemm.policy, GemmAccelPolicy::Fp8Qpn8);
    assert_eq!(p.moe.policy, MoeAccelPolicy::FusedFp8);
    assert!(p.moe.reason.contains("HCX requires TP4 NVLink"));
    assert!(p.lm_head.active);
    assert_eq!(p.lm_head_top1.policy, LmHeadTop1Policy::DeviceArgmax);
    assert_eq!(p.comm.policy, CommAccelPolicy::PcieHostMappedLl);
    assert!(p.comm.active);
}

#[test]
fn rtx_pair_with_nvlink_mesh_lacks_ll_capability() {
    // Mesh bits address device ids 0 and 1.
    let hw = vec![device(0, 5, 0b10), device(1, 5, 0b01)];
    let p = AccelerationRegistry::resolve(&tp_config(2, vec![0, 1]), &hw, &qwen4_fp8());
    assert_eq!(p.comm.policy, CommAccelPolicy::NcclRing);
    assert!(!p.comm.active);
    assert!(p.comm.reason.contains("sm75"));
    assert!(p.comm.reason.contains("NVLINK_P2P_LL"));
    assert_eq!(p.lm_head_top1.policy, LmHeadTop1Policy::DeviceArgmax);
    assert_eq!(p.moe.policy, MoeAccelPolicy::FusedFp8);
}

#[test]
fn mixed_pp5_pool_resolves_for_all_selected_cards() {
    // V100 on PCI 1/3/4, RTX on PCI 0/2; pipeline order 1,3,4,0,2.
    let hw: Vec<DeviceInfo> = (0..5)
        .map(|id| {
            if id == 0 || id == 2 {
                rtx(id)
            } else {
                v100(id)
            }
        })
        .collect();
    let cfg = EngineConfig {
        pp_size: 5,
        ..tp_config(1, vec![1, 3, 4, 0, 2])
    };
    let p = AccelerationRegistry::resolve(&cfg, &hw, &glm5_nvfp4());
    assert_eq!(p.gemm.policy, GemmAccelPolicy::Nvfp4Qpn2DirectPush);
    assert!(p.gemm.active);
    assert_eq!(p.moe.policy, MoeAccelPolicy::FusedNvfp4);
    assert!(p.moe.active);
    assert!(!p.lm_head.reason.contains("non-SM70"));
    assert_eq!(p.lm_head_top1.policy, LmHeadTop1Policy::DeviceArgmax);
    assert_eq!(p.comm.policy, CommAccelPolicy::SingleGpu);

    let mxfp4 = AccelerationRegistry::resolve(&cfg, &hw, &deepseek_mxfp4());
    assert_eq!(mxfp4.moe.policy, MoeAccelPolicy::None);
    assert!(!mxfp4.moe.active);
    assert!(mxfp4.moe.reason.contains("sm_75"));
}

#[test]
fn sm80_card_in_pool_stays_outside_the_family() {
    let mut sm80 = v100(1);
    sm80.sm_major = 8;
    let hw = vec![v100(0), sm80];
    let p = AccelerationRegistry::resolve(&tp_config(2, vec![0, 1]), &hw, &qwen4_fp8());
    assert_eq!(p.gemm.policy, GemmAccelPolicy::CuBlasLt);
    assert!(!p.gemm.active);
    assert!(p.gemm.reason.contains("non-SM70"));
    assert_eq!(p.moe.policy, MoeAccelPolicy::None);
    assert!(p.moe.reason.contains("non-SM70 GPU"));
    assert!(p.lm_head.reason.contains("non-SM70 GPU"));
    assert_eq!(p.comm.policy, CommAccelPolicy::NcclRing);
}
