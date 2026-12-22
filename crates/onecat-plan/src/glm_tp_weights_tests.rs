// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — The GLM tensor list of one rank of a tensor-parallel stage, tensor by tensor:
// which tensors a stage divides, along which axis, and the bytes a rank holds of each.

use crate::fixtures::glm_config;
use crate::glm_tp::GlmTpDims;
use crate::glm_weights::{GlmPackedTensor, GlmWeightLayout, glm_layer_tensors};
use crate::model_config::ModelConfig;
use crate::pp_stages::StageShare;
use crate::stage_layout::{StageLayout, VALID_TP_WIDTHS};
use crate::tp_split::TpSplit;

/// Layers of every kind: KDA with a dense MLP (0), sparse MLA with experts (3), KDA with experts
/// (10).
const KINDS: [usize; 3] = [0, 3, 10];

fn layer_at(cfg: &ModelConfig, width: usize, layer: usize) -> Vec<GlmPackedTensor> {
    let tp = GlmTpDims::new(cfg, width).unwrap();
    glm_layer_tensors(cfg, &tp, layer).unwrap()
}

fn tensor<'a>(tensors: &'a [GlmPackedTensor], name: &str) -> &'a GlmPackedTensor {
    tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("no tensor {name}"))
}

/// Bytes a rank of a stage of `width` cards holds of a tensor of `whole` bytes and split `split`.
/// A divided tensor is exactly its share, with two exceptions the formats cause: the fused
/// `b | f_a | g_a` projection keeps its 2 x 128 gate rows whole, and the six-bit scale planes of
/// the column-divided expert matrix `w2` keep one byte per row whatever the columns
/// (`rows * (1 + 3 * groups / 4)` per expert, 128 groups on one card).
fn rank_bytes(name: &str, split: TpSplit, whole: u64, width: u64) -> u64 {
    match split {
        TpSplit::Replicated => whole,
        TpSplit::RowsThenReplicated { .. } => (64 / width + 2 * 128) * 4096 * 2,
        TpSplit::Rows | TpSplit::Cols if name.ends_with("experts.w2.weight_scale") => {
            288 * 4096 * (1 + 3 * (128 / width) / 4)
        }
        TpSplit::Rows | TpSplit::Cols => {
            assert_eq!(whole % width, 0, "{name}");
            whole / width
        }
    }
}

#[test]
fn a_rank_holds_its_share_of_every_divided_tensor_and_all_of_a_replicated_one() {
    let cfg = glm_config().unwrap();
    for layer in KINDS {
        let whole = layer_at(&cfg, 1, layer);
        for width in [2usize, 4, 8] {
            let rank = layer_at(&cfg, width, layer);
            assert_eq!(whole.len(), rank.len(), "layer {layer} width {width}");
            for (w, r) in whole.iter().zip(&rank) {
                assert_eq!(w.name, r.name);
                assert_eq!(w.split, r.split, "{}", w.name);
                assert_eq!(
                    r.nbytes,
                    rank_bytes(&w.name, w.split, w.nbytes, width as u64),
                    "{} at width {width}",
                    w.name
                );
            }
        }
    }
}

#[test]
fn a_stage_divides_heads_and_intermediate_widths_and_replicates_the_rest() {
    let cfg = glm_config().unwrap();
    let gate_rows = TpSplit::RowsThenReplicated {
        replicated_rows: 2 * 128,
    };
    let expected: [(usize, &[(&str, TpSplit)]); 3] = [
        (
            0,
            &[
                ("self_attn.in_proj_qkv.weight", TpSplit::Rows),
                ("self_attn.in_proj_qkv.weight_scale_inv", TpSplit::Rows),
                ("self_attn.o_proj.weight", TpSplit::Cols),
                ("self_attn.in_proj_bfg_a.weight", gate_rows),
                ("self_attn.qkv_conv1d.weight", TpSplit::Rows),
                ("self_attn.f_b_proj.weight", TpSplit::Rows),
                ("self_attn.g_b_proj.weight", TpSplit::Rows),
                ("self_attn.A_log", TpSplit::Rows),
                ("self_attn.dt_bias", TpSplit::Rows),
                ("self_attn.o_norm.weight", TpSplit::Replicated),
                ("mlp.gate_up_proj.weight", TpSplit::Rows),
                ("mlp.down_proj.weight", TpSplit::Cols),
                ("input_layernorm.weight", TpSplit::Replicated),
                ("hc_attn_fn", TpSplit::Replicated),
            ],
        ),
        (
            3,
            &[
                ("self_attn.q_a_proj.weight", TpSplit::Replicated),
                ("self_attn.q_b_proj.weight", TpSplit::Rows),
                ("self_attn.kv_a_proj_with_mqa.weight", TpSplit::Replicated),
                ("self_attn.o_proj.weight", TpSplit::Cols),
                ("self_attn.kv_b_proj_uk.weight", TpSplit::Rows),
                ("self_attn.kv_b_proj_uv.weight", TpSplit::Rows),
                ("self_attn.indexer.wq_b.weight", TpSplit::Replicated),
                ("self_attn.q_a_layernorm.weight", TpSplit::Replicated),
            ],
        ),
        (
            10,
            &[
                ("mlp.shared_experts.gate_up_proj.weight", TpSplit::Rows),
                ("mlp.shared_experts.down_proj.weight", TpSplit::Cols),
                ("mlp.gate.weight", TpSplit::Replicated),
                ("mlp.gate.e_score_correction_bias", TpSplit::Replicated),
                ("mlp.experts.w13.weight_packed", TpSplit::Rows),
                ("mlp.experts.w13.weight_scale", TpSplit::Rows),
                ("mlp.experts.w13.weight_scale_2", TpSplit::Replicated),
                ("mlp.experts.w2.weight_packed", TpSplit::Cols),
                ("mlp.experts.w2.weight_scale", TpSplit::Cols),
                ("mlp.experts.w2.weight_scale_2", TpSplit::Replicated),
            ],
        ),
    ];
    for (layer, splits) in expected {
        let tensors = layer_at(&cfg, 2, layer);
        for (name, split) in splits {
            let full = format!("layers.{layer}.{name}");
            assert_eq!(tensor(&tensors, &full).split, *split, "{full}");
        }
    }
}

#[test]
fn the_bytes_of_a_rank_of_two_are_those_of_its_slices() {
    let cfg = glm_config().unwrap();
    let kda = layer_at(&cfg, 2, 10);
    let size = |tensors: &[GlmPackedTensor], name: &str| tensor(tensors, name).nbytes;
    // 32 of 64 value heads of 128: q, k and v rows of 4096, MXFP8 with a scale byte per 32.
    assert_eq!(
        size(&kda, "layers.10.self_attn.in_proj_qkv.weight"),
        3 * 4096 * 4096
    );
    assert_eq!(
        size(&kda, "layers.10.self_attn.in_proj_qkv.weight_scale_inv"),
        3 * 4096 * 128
    );
    assert_eq!(size(&kda, "layers.10.self_attn.o_proj.weight"), 4096 * 4096);
    // 32 beta rows, then both gate branches whole.
    assert_eq!(
        size(&kda, "layers.10.self_attn.in_proj_bfg_a.weight"),
        (32 + 2 * 128) * 4096 * 2
    );
    assert_eq!(
        size(&kda, "layers.10.self_attn.qkv_conv1d.weight"),
        3 * 4096 * 4 * 2
    );
    assert_eq!(size(&kda, "layers.10.self_attn.A_log"), 32 * 4);
    assert_eq!(size(&kda, "layers.10.self_attn.dt_bias"), 4096 * 4);
    // The shared expert at half its width of 2048: block-128 FP8, an FP32 scale per block.
    assert_eq!(
        size(&kda, "layers.10.mlp.shared_experts.gate_up_proj.weight"),
        2 * 1024 * 4096
    );
    assert_eq!(
        size(
            &kda,
            "layers.10.mlp.shared_experts.gate_up_proj.weight_scale_inv"
        ),
        16 * 32 * 4
    );
    assert_eq!(
        size(&kda, "layers.10.mlp.shared_experts.down_proj.weight"),
        4096 * 1024
    );
    // 288 routed experts at half their width of 2048: w13 loses rows, w2 columns.
    assert_eq!(
        size(&kda, "layers.10.mlp.experts.w13.weight_packed"),
        288 * 2048 * 2048
    );
    assert_eq!(
        size(&kda, "layers.10.mlp.experts.w13.weight_scale"),
        288 * 2048 * (1 + 3 * 256 / 4)
    );
    assert_eq!(
        size(&kda, "layers.10.mlp.experts.w2.weight_packed"),
        288 * 4096 * 512
    );
    assert_eq!(
        size(&kda, "layers.10.mlp.experts.w2.weight_scale"),
        288 * 4096 * (1 + 3 * 64 / 4)
    );
    // The router is whole on every rank.
    assert_eq!(size(&kda, "layers.10.mlp.gate.weight"), 288 * 4096 * 2);

    let mla = layer_at(&cfg, 2, 3);
    // 32 of 64 heads: q_b rows and o columns of 32 x 256, the absorbed up-projections per head.
    assert_eq!(
        size(&mla, "layers.3.self_attn.q_b_proj.weight"),
        32 * 256 * 1536
    );
    assert_eq!(
        size(&mla, "layers.3.self_attn.o_proj.weight"),
        4096 * 32 * 256
    );
    assert_eq!(
        size(&mla, "layers.3.self_attn.kv_b_proj_uk.weight"),
        32 * 256 * 512 * 2
    );
    assert_eq!(
        size(&mla, "layers.3.self_attn.kv_b_proj_uv.weight"),
        32 * 512 * 256 * 2
    );
    // The low-rank q_a, the latent projection and the indexer feed every head.
    assert_eq!(
        size(&mla, "layers.3.self_attn.q_a_proj.weight"),
        1536 * 4096
    );
    assert_eq!(
        size(&mla, "layers.3.self_attn.kv_a_proj_with_mqa.weight"),
        512 * 4096
    );
    assert_eq!(
        size(&mla, "layers.3.self_attn.indexer.wq_b.weight"),
        4096 * 1536 * 2
    );

    let dense = layer_at(&cfg, 2, 0);
    assert_eq!(
        size(&dense, "layers.0.mlp.gate_up_proj.weight"),
        2 * 6144 * 4096
    );
    assert_eq!(size(&dense, "layers.0.mlp.down_proj.weight"), 4096 * 6144);
}

#[test]
fn every_valid_width_divides_the_model_and_shrinks_every_layer() {
    let cfg = glm_config().unwrap();
    let share = |layer| StageShare {
        first_layer: layer,
        num_layers: 1,
        is_first: false,
        is_last: false,
    };
    for layer in KINDS {
        let bytes: Vec<u64> = VALID_TP_WIDTHS
            .iter()
            .map(|&width| {
                GlmWeightLayout::new(&cfg, width)
                    .unwrap()
                    .stage_vram_bytes(share(layer), false)
            })
            .collect();
        assert!(bytes.windows(2).all(|pair| pair[1] < pair[0]), "{bytes:?}");
    }
}

#[test]
fn the_embedding_is_whole_on_every_rank_and_the_head_is_cut_by_rows() {
    let cfg = glm_config().unwrap();
    let ends = |width, is_first, is_last| {
        let layout = GlmWeightLayout::new(&cfg, width).unwrap();
        let share = StageShare {
            first_layer: 10,
            num_layers: 1,
            is_first,
            is_last,
        };
        layout.stage_vram_bytes(share, false)
            - layout.stage_vram_bytes(
                StageShare {
                    is_first: false,
                    is_last: false,
                    ..share
                },
                false,
            )
    };
    // 154880 x 4096 FP16 embedding; MXFP8 head with a scale byte per 32 and the FP16 final norm.
    let embedding = 154_880 * 4096 * 2;
    assert_eq!(ends(1, true, false), embedding);
    assert_eq!(ends(2, true, false), embedding);
    assert!(ends(1, false, true) >= 154_880 * (4096 + 128));
    // The head's rows divide over the ranks; the FP16 final norm stays whole.
    let norm = 4096 * 2;
    assert_eq!(
        ends(2, false, true),
        (ends(1, false, true) - norm) / 2 + norm
    );
}

#[test]
fn each_stage_is_listed_for_its_own_width() {
    let cfg = glm_config().unwrap();
    let layout = StageLayout::parse("1,2,2").unwrap();
    let stages = GlmWeightLayout::per_stage(&cfg, &layout).unwrap();
    let widths: Vec<usize> = stages.iter().map(|stage| stage.tp().width).collect();
    assert_eq!(widths, [1, 2, 2]);
    assert_eq!(stages[1].tp().kda_heads, 32);
    let share = StageShare {
        first_layer: 10,
        num_layers: 4,
        is_first: false,
        is_last: false,
    };
    let by_width = |width| {
        GlmWeightLayout::new(&cfg, width)
            .unwrap()
            .stage_vram_bytes(share, false)
    };
    assert_eq!(stages[0].stage_vram_bytes(share, false), by_width(1));
    assert_eq!(stages[1].stage_vram_bytes(share, false), by_width(2));
    assert_eq!(stages[2].stage_vram_bytes(share, false), by_width(2));
    assert!(by_width(2) < by_width(1));
}

#[test]
fn a_stage_the_model_does_not_divide_into_is_named_with_the_dimension() {
    let mut cfg = glm_config().unwrap();
    cfg.num_attention_heads = 63;
    let err = GlmWeightLayout::per_stage(&cfg, &StageLayout::parse("1,2,2").unwrap())
        .unwrap_err()
        .to_string();
    assert_eq!(
        err,
        "pipeline stage 1: TP2: attention heads 63 do not divide into 2 equal slices"
    );
    // One card per stage holds any model whole.
    assert!(GlmWeightLayout::per_stage(&cfg, &StageLayout::parse("1,1,1").unwrap()).is_ok());
}

#[test]
fn a_slice_that_does_not_tile_the_scale_blocks_is_refused_and_names_the_tensor() {
    // A shared expert of 384 = 3 x 128 holds whole 128-blocks on one card; half of it, 192, does
    // not.
    let mut cfg = glm_config().unwrap();
    cfg.shared_expert_intermediate_size = 384;
    let whole = GlmTpDims::new(&cfg, 1).unwrap();
    assert!(glm_layer_tensors(&cfg, &whole, 10).is_ok());
    let half = GlmTpDims::new(&cfg, 2).unwrap();
    let err = glm_layer_tensors(&cfg, &half, 10).unwrap_err().to_string();
    let shared_expert = err;
    // Routed experts of 48 = 3 x 16 values: a rank's 24 columns of `w2` are no whole scale groups.
    let mut cfg = glm_config().unwrap();
    cfg.moe_intermediate_size = 48;
    let half = GlmTpDims::new(&cfg, 2).unwrap();
    let err = glm_layer_tensors(&cfg, &half, 10).unwrap_err().to_string();
    assert_eq!(
        shared_expert,
        "'mlp.shared_experts.down_proj' of layers.10: Fp8Block128 cannot hold a [4096, 192] FP8 \
         weight (needs MXFP8 with K a multiple of 32 or block-128 FP8 with both dimensions a \
         multiple of 128)"
    );
    assert_eq!(
        err,
        "'mlp.experts.w2' of layers.10: a rank's 24 columns are no whole NVFP4 scale groups of 16"
    );
}
