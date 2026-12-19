// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — The GLM-5.3 planner with its INT8 KV cache: block bytes, the codec the family
// fixes, the indexer scratch and the block count of the PP5 plan on the mini's cards, as fixed
// numbers. The FP16 cache GLM had before held 17 408 B per block and MLA layer.

use crate::capabilities::ModelCapabilities;
use crate::config::{EngineConfig, KvCodecKind};
use crate::fixtures::{glm_config, pp_config, rtx8000, v100};
use crate::glm_budget;
use crate::glm_scratch::{
    GLM_PHASE_MLA, GlmScratchDims, GlmStageLayers, IndexerOwned, glm_stage_scratch_bytes,
};
use crate::model_config::ModelFamily;
use crate::plan::SM70ExecutionPlan;
use crate::scratch_layout::ScratchLife;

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
    let dims = GlmScratchDims::from_model_config(&cfg);
    let layers = GlmStageLayers::from_model_config(&cfg, 3, 4, false);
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

/// The PP5 plan of the mini (three V100, two RTX 8000) without prefix cache (the snapshot slots take
/// their share of the blocks, see `pp_stages_prefix_tests.rs`) at the chunks 1024 and 512, requested
/// explicitly (the chunk the planner keeps by itself is `pp_stages_tests.rs`). The layer split of the
/// FP16 cache stays; the bottleneck stage (three MLA layers) holds 27 744 B per block instead of
/// 52 224 B. It kept 404.4 MiB for KV at chunk 1024 (46 951.9 MiB usable, 45 234.0 MiB of MXFP8
/// weights, 1 313.5 MiB of scratch and state) and 557.5 MiB at chunk 512: 15 280 blocks against
/// 8 118 of the FP16 cache at chunk 1024, 21 069 against 11 193 at chunk 512. The FP16 cache had 5 052
/// and 8 127 blocks with the float block scales (weights 45 386.8 MiB), which the MXFP8 byte scales
/// shrank by 152.8 MiB.
///
/// The six-bit expert scales (`GLM_EXPERT_SCALES`) take 105.75 MiB less per MoE layer: 342 097 920 B
/// of scale planes against 452 984 832 B of FP8 raster (288 experts x 4096 rows x (1 + 3 x 256 / 4) B
/// for w13 and x (1 + 3 x 128 / 4) B for w2, against 1 B per 16 values). The split 9,7,7,11,11 holds
/// 6, 7, 7, 11 and 11 MoE layers, so the stages lose 634.5, 740.25, 740.25, 1 163.25 and 1 163.25
/// MiB of weights. The bottleneck stage 4 (27 744 B per block) gains 1 163.25 MiB / 27 744 B =
/// 43 965.2 blocks: 15 280 + 43 965 = 59 245 at chunk 1024 and 65 033 at chunk 512 (21 069 + 43 965
/// is one more: the counts are floors of different remainders). Stage 0 (18 496 B per block) gains
/// 634.5 MiB / 18 496 B = 35 971 blocks.
///
/// The stage scratch since then shares memory by the steps of the kernels that use it and keeps
/// its GEMM workspaces in their phases (`glm_scratch_steps.rs`): at chunk 1024 the bottleneck stage
/// gives 64 398 blocks (59 245 before) and 68 973 at chunk 512 (65 033), stage 0 260 181
/// (251 997).
#[test]
fn glm_pp5_holds_about_twice_the_blocks_of_the_fp16_cache() {
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let cfg = glm_config().unwrap();
    let resolve = |prefill_chunk| {
        let config = EngineConfig {
            max_concurrency: 4,
            gpu_memory_util: 0.97,
            prefill_chunk,
            enable_prefix_cache: false,
            ..pp_config(&cards)
        };
        SM70ExecutionPlan::resolve(&config, &cards, &cfg).unwrap()
    };
    let plan = resolve(1024);
    let pp = plan.pp_stages.as_ref().unwrap();
    assert_eq!(plan.kv_codec, KvCodecKind::Int8PerTokenHead);
    assert_eq!(pp.layer_counts(), vec![9, 7, 7, 11, 11]);
    assert_eq!(pp.bottleneck_stage, 4);
    // 2, 2, 1, 3 and 3 MLA layers per stage.
    let block_bytes: Vec<u64> = pp.stages.iter().map(|s| s.kv_block_bytes).collect();
    assert_eq!(block_bytes, vec![18_496, 18_496, 9_248, 27_744, 27_744]);
    assert_eq!(plan.prefill_chunk, 1024);
    assert_eq!(pp.num_kv_blocks(), 64_398);
    assert_eq!(plan.vram.num_kv_blocks, pp.num_kv_blocks());
    assert_eq!(
        resolve(512).pp_stages.as_ref().unwrap().num_kv_blocks(),
        68_973
    );
    // The first stage has the room: 18 496 B blocks in the bytes 34 816 B blocks had.
    assert_eq!(pp.stages[0].num_kv_blocks, Some(260_181));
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

/// The parallelism of the plan is one function of its concurrency: at least one sequence.
#[test]
fn max_batch_is_the_concurrency_with_a_floor_of_one() {
    assert_eq!(glm_budget::glm_max_batch(0), 1);
    assert_eq!(glm_budget::glm_max_batch(16), 16);
}
