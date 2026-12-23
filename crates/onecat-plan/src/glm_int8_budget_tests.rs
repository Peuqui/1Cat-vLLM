// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — The GLM-5.3 planner with its INT8 KV cache: block bytes, the codec the family
// fixes, the indexer scratch and the block count of the PP5 plan on three V100 and two RTX 8000, as
// fixed numbers.

use crate::capabilities::ModelCapabilities;
use crate::config::{EngineConfig, KvCodecKind};
use crate::fixtures::{glm_config, pp_config, rtx8000, v100};
use crate::glm_budget;
use crate::glm_scratch::{
    GLM_PHASE_MLA, GlmScratchDims, GlmStageLayers, IndexerOwned, glm_stage_scratch_bytes,
};
use crate::glm_tp::GlmTpDims;
use crate::model_config::ModelFamily;
use crate::plan::SM70ExecutionPlan;
use crate::scratch_layout::ScratchLife;

const PP5_SPLIT: [usize; 5] = [9, 7, 7, 11, 11];
const PP5_BOTTLENECK: usize = 4;
const PP5_BLOCKS_1024: usize = 71_120;
const PP5_BLOCKS_512: usize = 73_542;

#[test]
fn block_bytes_per_mla_layer_are_9248() {
    let cfg = glm_config().unwrap();
    // 16 tokens: latent 16 x (512 + 8 x 4) = 8 704 B plus 4 pooled keys x (128 + 2 x 4) = 544 B.
    assert_eq!(glm_budget::mla_kv_bytes_per_block(&cfg, 16), 9_248);
    assert_eq!(
        glm_budget::glm_kv_value_bytes(16, 512) + glm_budget::glm_kv_scale_bytes(16, 512),
        8_704
    );
    assert_eq!(
        glm_budget::glm_kv_value_bytes(4, 128) + glm_budget::glm_kv_scale_bytes(4, 128),
        544
    );
    // Stage 0 of the PP5 plan holds two MLA layers.
    assert_eq!(2 * glm_budget::mla_kv_bytes_per_block(&cfg, 16), 18_496);
}

#[test]
fn glm_stores_int8_and_rejects_every_other_codec() {
    let glm = ModelFamily::Glm5Next;
    assert_eq!(glm.fixed_kv_codec(), Some(KvCodecKind::Int8PerTokenHead));
    assert_eq!(
        glm.resolve_kv_codec(KvCodecKind::Fp16).unwrap(),
        KvCodecKind::Int8PerTokenHead
    );
    for codec in [
        KvCodecKind::Fp8E4m3,
        KvCodecKind::Nvfp4Planar,
        KvCodecKind::Tq4Nc,
    ] {
        assert!(glm.resolve_kv_codec(codec).is_err(), "{}", codec.as_str());
    }
    let _: ModelCapabilities = glm.capabilities();
}

#[test]
fn scores_are_fp16_and_fit_twice_the_rows_of_fp32() {
    let budget = glm_budget::INDEXER_SCORES_BUDGET_BYTES;
    // 480k context: 120 000 pools of 2 B per row; the FP32 scores held 131 rows at 511k.
    assert_eq!(glm_budget::indexer_score_rows(4096, 120_000, budget), 279);
    assert_eq!(
        glm_budget::indexer_score_rows(4096, 511_088 / 4, budget),
        262
    );
}

/// The owned-block lists of the indexer sit in the MLA phase, so they share memory with the rest
/// of the MLA scratch instead of adding to the stage's persistent bytes.
#[test]
fn owned_block_lists_live_in_the_mla_phase() {
    let cfg = glm_config().unwrap();
    let dims = GlmScratchDims::from_model_config(&cfg, &GlmTpDims::new(&cfg, 1).unwrap());
    let layers = GlmStageLayers::from_model_config(&cfg, 3, 4, false).unwrap();
    let owned = glm_budget::glm_indexer_owned(4, 480_000, 16);
    assert_eq!(
        owned,
        IndexerOwned {
            seqs: 4,
            blocks_per_seq: 30_001
        }
    );
    let none = IndexerOwned {
        seqs: 0,
        blocks_per_seq: 0,
    };
    let without = glm_stage_scratch_bytes(&dims, &layers, 1024, 1 << 20, none);
    let with = glm_stage_scratch_bytes(&dims, &layers, 1024, 1 << 20, owned);
    assert_eq!(with.mla.indexer.owned_lb, 4 * 30_001 * 4);
    assert_eq!(with.mla.indexer.owned_counts, 16);
    let (a, b) = (without.layout(), with.layout());
    assert_eq!(a.layout.persistent_bytes(), b.layout.persistent_bytes());
    for name in ["idx.owned_lb", "idx.owned_counts"] {
        let placed = b
            .layout
            .placements()
            .iter()
            .find(|p| p.name == name)
            .unwrap();
        assert_eq!(placed.life, ScratchLife::Phase(GLM_PHASE_MLA));
    }
}

/// The PP5 plan of three V100 and two RTX 8000 without prefix cache at the chunks 1024 and
/// 512, requested explicitly (the chunk the planner keeps by itself is `pp_stages_glm_tests.rs`).
/// The bottleneck stage holds three MLA layers, 27 744 B per block; stage 0 holds two, 18 496 B.
#[test]
fn glm_pp5_block_counts_on_three_v100_and_two_rtx_cards() {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let cfg = glm_config().unwrap();
    let resolve = |prefill_chunk| {
        let config = EngineConfig {
            max_concurrency: 4,
            gpu_memory_util: 0.97,
            prefill_chunk,
            enable_prefix_cache: false,
            // One planner prices the V100 and the RTX stages, which no single backend library serves.
            strict_plan: false,
            ..pp_config(&cards).unwrap()
        };
        SM70ExecutionPlan::resolve(&config, &cards, &cfg).unwrap()
    };
    let plan = resolve(1024);
    let pp = plan.pp_stages.as_ref().unwrap();
    assert_eq!(plan.kv_codec, KvCodecKind::Int8PerTokenHead);
    assert_eq!(pp.layer_counts(), PP5_SPLIT.to_vec());
    assert_eq!(pp.bottleneck_stage, PP5_BOTTLENECK);
    // 2, 2, 1, 3 and 3 MLA layers per stage.
    let block_bytes: Vec<u64> = pp
        .stages
        .iter()
        .map(|s| s.kv_layers as u64 * glm_budget::mla_kv_bytes_per_block(&cfg, 16))
        .collect();
    assert_eq!(block_bytes, vec![18_496, 18_496, 9_248, 27_744, 27_744]);
    assert_eq!(plan.prefill_chunk, 1024);
    assert_eq!(pp.num_kv_blocks(), PP5_BLOCKS_1024);
    assert_eq!(plan.vram.num_kv_blocks, pp.num_kv_blocks());
    assert_eq!(
        resolve(512).pp_stages.as_ref().unwrap().num_kv_blocks(),
        PP5_BLOCKS_512
    );
}

/// A latent or pooled-key width the 64-value scale groups do not tile is refused, not sized with
/// the partial group dropped.
#[test]
fn widths_the_scale_groups_do_not_tile_are_refused() {
    let cfg = glm_config().unwrap();
    glm_budget::validate_glm_geometry(&cfg, 16).unwrap();
    let mut wide_latent = cfg.clone();
    wide_latent.mla_kv_lora_rank = 480;
    let err = glm_budget::validate_glm_geometry(&wide_latent, 16).unwrap_err();
    assert!(err.to_string().contains("latent"), "{err}");
    let mut odd_key = cfg;
    odd_key.index_head_dim = 130;
    let err = glm_budget::validate_glm_geometry(&odd_key, 16).unwrap_err();
    assert!(err.to_string().contains("pooled indexer key"), "{err}");
    assert!(glm_budget::check_kv_scale_width("width", 192).is_ok());
    assert!(glm_budget::check_kv_scale_width("width", 100).is_err());
}

/// A KDA geometry with a zero is refused by name: `kda_slot_bytes` subtracts one from the kernel
/// size of the short convolution and must never see a zero.
#[test]
fn a_kda_geometry_with_a_zero_is_refused() {
    let cfg = glm_config().unwrap();
    assert_eq!(cfg.linear_conv_kernel_dim, 4);
    let zeroed: [fn(&mut crate::ModelConfig); 3] = [
        |c| c.linear_conv_kernel_dim = 0,
        |c| c.linear_num_value_heads = 0,
        |c| c.linear_value_head_dim = 0,
    ];
    for zero in zeroed {
        let mut broken = cfg.clone();
        zero(&mut broken);
        let err = glm_budget::validate_glm_geometry(&broken, 16).unwrap_err();
        assert!(err.to_string().contains("KDA geometry"), "{err}");
    }
}

/// The ranks of a stage share the indexer rows of a big step only: a prefill chunk, not decode or
/// the verify step, and not on one card.
#[test]
fn the_indexer_rows_are_shared_by_big_steps_of_a_stage_of_two_cards() {
    let split = glm_budget::indexer_rows_split;
    assert!(split(2048, 959_504, 2));
    assert!(split(1024, 16_384, 2));
    assert!(split(glm_budget::INDEXER_SPLIT_MIN_ROWS, 2048, 2));
    assert!(!split(glm_budget::INDEXER_SPLIT_MIN_ROWS - 1, 959_504, 2));
    assert!(!split(1, 959_504, 2), "decode stays whole");
    assert!(!split(8, 959_504, 2), "a verify step stays whole");
    assert!(
        !split(2048, 959_504, 1),
        "one card has nobody to share with"
    );
    assert!(!split(
        2048,
        glm_budget::INDEXER_SPLIT_MIN_CONTEXT_TOKENS - 1,
        2
    ));
}

/// The parallelism of the plan is one function of its concurrency: at least one sequence.
#[test]
fn max_batch_is_the_concurrency_with_a_floor_of_one() {
    assert_eq!(glm_budget::glm_max_batch(0), 1);
    assert_eq!(glm_budget::glm_max_batch(16), 16);
}
