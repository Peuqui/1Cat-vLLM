// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Tests of the pipeline layer split: optimality of the search, equality with the
// even split on equal cards, and the GLM-5.3 plan on mixed V100 / RTX cards.

use onecat_ops::DeviceInfo;
use serde_json::json;

use super::*;
use crate::glm_budget;
use crate::plan::SM70ExecutionPlan;

const MIB: u64 = 1024 * 1024;

/// Deterministic pseudo-random numbers (LCG), so failures reproduce.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self, bound: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % bound
    }
}

/// Stage model of the search tests: weights and KV bytes per layer, a fixed cost on the first
/// (embedding) and last (head) stage, and the free bytes of each stage's card.
struct ToyPipeline {
    weight: Vec<u64>,
    kv_per_block: Vec<u64>,
    first_fixed: u64,
    last_fixed: u64,
    card: Vec<u64>,
}

impl ToyPipeline {
    fn blocks(&self, first: usize, count: usize, stage: usize) -> usize {
        let range = first..first + count;
        let mut fixed = 0;
        if stage == 0 {
            fixed += self.first_fixed;
        }
        if stage + 1 == self.card.len() {
            fixed += self.last_fixed;
        }
        let used: u64 = self.weight[range.clone()].iter().sum::<u64>() + fixed;
        let kv: u64 = self.kv_per_block[range].iter().sum();
        self.card[stage]
            .saturating_sub(used)
            .checked_div(kv)
            .unwrap_or(u64::MAX) as usize
    }

    fn min_blocks(&self, counts: &[usize]) -> usize {
        let mut first = 0;
        counts
            .iter()
            .enumerate()
            .map(|(stage, &n)| {
                let blocks = self.blocks(first, n, stage);
                first += n;
                blocks
            })
            .min()
            .unwrap_or(0)
    }
}

fn all_splits(layers: usize, stages: usize) -> Vec<Vec<usize>> {
    if stages == 1 {
        return vec![vec![layers]];
    }
    (1..=layers - (stages - 1))
        .flat_map(|head| {
            all_splits(layers - head, stages - 1)
                .into_iter()
                .map(move |mut tail| {
                    tail.insert(0, head);
                    tail
                })
        })
        .collect()
}

#[test]
fn layer_split_matches_the_brute_force_optimum_on_random_pipelines() {
    let mut rng = Lcg(7);
    for case in 0..300 {
        let stages = 2 + rng.next(4) as usize;
        let layers = stages + rng.next(9) as usize;
        let pipeline = ToyPipeline {
            weight: (0..layers).map(|_| 50 + rng.next(400)).collect(),
            kv_per_block: (0..layers).map(|_| rng.next(5)).collect(),
            first_fixed: rng.next(300),
            last_fixed: rng.next(300),
            card: (0..stages).map(|_| 600 + rng.next(2500)).collect(),
        };
        let found = optimal_layer_split(layers, stages, &|f, n, s| pipeline.blocks(f, n, s))
            .expect("enough layers for every stage");
        assert_eq!(found.iter().sum::<usize>(), layers, "case {case}");
        assert!(found.iter().all(|&n| n > 0), "case {case}: {found:?}");
        let best = all_splits(layers, stages)
            .iter()
            .map(|counts| pipeline.min_blocks(counts))
            .max()
            .unwrap();
        assert_eq!(pipeline.min_blocks(&found), best, "case {case}: {found:?}");
    }
}

#[test]
fn layer_split_needs_a_layer_per_stage() {
    assert!(optimal_layer_split(3, 4, &|_, _, _| 1).is_none());
    assert!(optimal_layer_split(4, 0, &|_, _, _| 1).is_none());
}

#[test]
fn equal_stages_get_an_even_split_when_blocks_do_not_depend_on_the_layer() {
    // Every split reaches the same count, so balancing must land on the even one.
    let split = optimal_layer_split(40, 4, &|_, _, _| 100).unwrap();
    assert_eq!(split, vec![10, 10, 10, 10]);
    let split = optimal_layer_split(45, 5, &|_, _, _| 100).unwrap();
    assert_eq!(split, vec![9, 9, 9, 9, 9]);
}

fn device(id: i32, sm_minor: i32, total_mib: u64, free_mib: u64, name: &str) -> DeviceInfo {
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

fn v100(id: i32) -> DeviceInfo {
    device(id, 0, 32768, 32495, "Tesla V100-PCIE-32GB")
}

fn rtx8000(id: i32) -> DeviceInfo {
    device(id, 5, 49152, 48404, "Quadro RTX 8000")
}

fn pp_config(devices: &[DeviceInfo]) -> EngineConfig {
    EngineConfig {
        tp_size: 1,
        pp_size: devices.len(),
        devices: devices.iter().map(|d| d.device_id).collect(),
        ..EngineConfig::default()
    }
}

fn deepseek_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "mxfp4", "scale_fmt": "ue8m0"},
        "vocab_size": 129280, "hidden_size": 5120, "intermediate_size": 12288,
        "num_hidden_layers": 40, "num_attention_heads": 64, "num_key_value_heads": 64,
        "head_dim": 192, "n_routed_experts": 384, "num_experts_per_tok": 8,
        "moe_intermediate_size": 1536, "shared_expert_intermediate_size": 1536
    }))
    .unwrap()
}

/// Numbers of the real GLM-5.3-Flash NVFP4 checkpoint (`config.json`).
fn glm_cfg() -> ModelConfig {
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
    .unwrap()
}

#[test]
fn deepseek_on_equal_cards_keeps_todays_even_split_and_block_count() {
    // Block counts of the single-rank estimate (weights / pp on every stage) before the stage
    // planner existed: 80 GiB cards, 40 layers.
    for (stages, blocks_before, even) in [(4usize, 1_660_736usize, 10usize), (5, 2_654_934, 8)] {
        let cards: Vec<DeviceInfo> = (0..stages as i32)
            .map(|id| device(id, 0, 81920, 80896, "80 GiB card"))
            .collect();
        let plan = SM70ExecutionPlan::resolve(&pp_config(&cards), &cards, &deepseek_cfg()).unwrap();
        let pp = plan.pp_stages.expect("pipeline plan");
        assert_eq!(pp.layer_counts(), vec![even; stages]);
        assert!(
            plan.vram.num_kv_blocks >= blocks_before,
            "{} < {blocks_before}",
            plan.vram.num_kv_blocks
        );
        assert_eq!(plan.vram.num_kv_blocks, pp.num_kv_blocks());
    }
}

#[test]
fn glm_kv_and_state_bytes_follow_the_cache_layouts() {
    let cfg = glm_cfg();
    // Latent 512 x FP16 per token, plus one 128-wide FP16 pooled key per 4 tokens (64 B / token).
    assert_eq!(
        glm_budget::mla_kv_bytes_per_block(&cfg, 16),
        16 * 512 * 2 + 4 * 128 * 2
    );
    // Key and gate ring of the indexer: (pool 4 + k) rounded up to a multiple of 4 tokens.
    assert_eq!(glm_budget::mla_slot_bytes(&cfg, 0), 2 * 4 * 128 * 2);
    assert_eq!(glm_budget::mla_slot_bytes(&cfg, 5), 2 * 12 * 128 * 2);
    // KDA: conv history 3 x (64 x 128) x 3 columns FP16, delta-rule matrices 64 x 128 x 128 FP32.
    assert_eq!(
        glm_budget::kda_slot_bytes(&cfg),
        3 * 64 * 128 * 3 * 2 + 64 * 128 * 128 * 4
    );
}

#[test]
fn glm_pp5_on_three_v100_then_two_rtx_balances_layers_by_card_memory() {
    // Peuqui's order: the three 32 GiB V100 are stages 0..3, the two 48 GiB RTX stages 3 and 4.
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        ..pp_config(&cards)
    };
    let plan = SM70ExecutionPlan::resolve(&config, &cards, &glm_cfg()).unwrap();
    let pp = plan.pp_stages.as_ref().expect("pipeline plan");
    // The split maximises the smallest block count; the 48 GiB cards take the most layers.
    assert_eq!(pp.layer_counts(), vec![9, 7, 7, 11, 11]);
    assert_eq!(pp.bottleneck_stage, 4);
    assert_eq!(pp.num_kv_blocks(), 12_172);
    assert_eq!(plan.vram.num_kv_blocks, pp.num_kv_blocks());
    assert_eq!(pp.stages[4].num_kv_blocks, Some(pp.num_kv_blocks()));
    // The stage cards follow the device list order.
    let devices: Vec<i32> = pp.stages.iter().map(|s| s.device_id).collect();
    assert_eq!(devices, vec![1, 3, 4, 0, 2]);
    // No stage may beat a neighbour holding the same layers on a smaller card.
    assert!(
        pp.stages
            .iter()
            .all(|s| s.num_kv_blocks.is_some_and(|b| b >= 12_172))
    );
    assert!(plan.to_string().contains("s4=GPU2 layers 34..45"));
    assert!(plan.to_string().contains("<- bottleneck"));
}

#[test]
fn glm_stage_without_mla_layer_never_limits_the_block_pool() {
    let cfg = glm_cfg();
    let config = EngineConfig {
        max_concurrency: 4,
        ..pp_config(&[v100(0), v100(1)])
    };
    let budget = glm_budget::glm_stage_budget(
        &config,
        &cfg,
        (crate::accel::SpecAccelPolicy::None, 0),
        1,
        4096,
        StageShare {
            first_layer: 0,
            num_layers: 3,
            is_first: true,
            is_last: false,
        },
        32768 * MIB,
        32495 * MIB,
    );
    // Layers 0..3 are KDA only.
    assert_eq!(budget.kv_block_bytes, 0);
    assert_eq!(budget.num_kv_blocks, usize::MAX);
}
