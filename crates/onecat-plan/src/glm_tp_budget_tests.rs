// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The GLM stage budget of one rank of a tensor-parallel stage: weights, recurrent
// state and scratch follow the heads and widths the rank holds, the KV cache does not.

use crate::accel::SpecAccelPolicy;
use crate::capacity::VramBudget;
use crate::config::{EngineConfig, KvCodecKind};
use crate::fixtures::{glm_config, pp_config, v100};
use crate::glm_budget::{
    self, INDEXER_SCORES_BUDGET_BYTES, glm_indexer_owned, glm_step_tokens, kda_replay_slot_bytes,
    kda_slot_bytes, mla_kv_bytes_per_block, mla_slot_bytes,
};
use crate::glm_head_scratch::glm_head_scratch_bytes;
use crate::glm_scratch::{GlmScratchDims, GlmStageLayers, glm_stage_scratch_bytes};
use crate::glm_tp::GlmTpDims;
use crate::glm_weights::{GlmPackedTensor, GlmWeightLayout, glm_arena_bytes, glm_layer_tensors};
use crate::pp_stages::StageShare;
use crate::stage_layout::StageLayout;
use crate::state_pool_budget::estimate_prefix_state_slot_bytes;
use crate::tp_split::TpSplit;

const MIB: u64 = 1024 * 1024;
const TOTAL: u64 = 49152 * MIB;
const PREFILL_CHUNK: usize = 2048;
const MAX_CONTEXT: usize = 262_144;

/// A stage of `width` cards as the pipeline planner prices it: the stage's own engine config.
fn stage_config(width: usize) -> EngineConfig {
    EngineConfig {
        max_concurrency: 4,
        max_context: MAX_CONTEXT,
        stage_layout: StageLayout::uniform(width, 2).unwrap(),
        ..pp_config(&[v100(0), v100(1)]).unwrap()
    }
}

fn rank_budget(width: usize, share: StageShare, mtp_steps: usize) -> VramBudget {
    let cfg = glm_config().unwrap();
    glm_budget::glm_stage_budget(
        &stage_config(width),
        &cfg,
        &GlmWeightLayout::new(&cfg, width).unwrap(),
        (SpecAccelPolicy::None, mtp_steps),
        None,
        1,
        PREFILL_CHUNK,
        0,
        share,
        TOTAL,
        TOTAL,
    )
}

/// The first three layers: KDA with a dense MLP, no cache.
const KDA_DENSE: StageShare = StageShare {
    first_layer: 0,
    num_layers: 3,
    is_first: false,
    is_last: false,
};

/// Layers 10..17: five KDA and two MLA layers (11, 15), all with experts; they fit a 48 GiB
/// card whole.
const MIXED: StageShare = StageShare {
    first_layer: 10,
    num_layers: 7,
    is_first: false,
    is_last: false,
};
const MIXED_KDA: u64 = 5;
const MIXED_MLA: u64 = 2;

/// The last seven layers with the head: five KDA and two MLA layers (39, 43).
const LAST: StageShare = StageShare {
    first_layer: 38,
    num_layers: 7,
    is_first: false,
    is_last: true,
};

#[test]
fn a_rank_of_two_holds_the_kda_state_of_its_32_heads() {
    let cfg = glm_config().unwrap();
    // Conv history 3 x (32 x 128) x 3 columns FP16, delta-rule matrices 32 x 128 x 128 FP32.
    assert_eq!(
        kda_slot_bytes(&cfg, 32),
        3 * 32 * 128 * 3 * 2 + 32 * 128 * 128 * 4
    );
    assert_eq!(kda_slot_bytes(&cfg, 32) * 2, kda_slot_bytes(&cfg, 64));
    // Verify recordings of 1 + 6 tokens for the rank's 4096 channels and 32 heads. The kernel
    // rounds the delta-rule recording of a slot up to 256 bytes: 287 616 become 287 744.
    let delta_rule: u64 = (2 * 7 * (2 * 4096 + 32) + 7 * 4096) * 2;
    assert_eq!(delta_rule, 287_616);
    assert_eq!(
        kda_replay_slot_bytes(&cfg, 32, 6),
        delta_rule.next_multiple_of(256) + 7 * 3 * 4096 * 2
    );
    assert_eq!(kda_replay_slot_bytes(&cfg, 32, 0), 0);
}

#[test]
fn the_state_of_a_rank_is_its_kda_heads_and_the_whole_indexer_rings() {
    let cfg = glm_config().unwrap();
    assert_eq!(glm_budget::glm_state_slots(4), 5);
    for mtp_steps in [0, 6] {
        let state = |width: usize, heads: usize| {
            let kda = kda_slot_bytes(&cfg, heads) + kda_replay_slot_bytes(&cfg, heads, mtp_steps);
            let slot = MIXED_MLA * mla_slot_bytes(&cfg, mtp_steps) + MIXED_KDA * kda;
            assert_eq!(
                rank_budget(width, MIXED, mtp_steps).gdn_state_bytes,
                5 * slot,
                "width {width}, {mtp_steps} drafts"
            );
            5 * slot
        };
        let (whole, half) = (state(1, 64), state(2, 32));
        // The indexer rings are whole on every rank, so more than half remains; with drafts the
        // kernel also rounds each rank's verify recording up by 128 bytes (to 256).
        let rounding = if mtp_steps > 0 {
            5 * MIXED_KDA * 2 * 128
        } else {
            0
        };
        assert_eq!(
            2 * half - whole,
            5 * MIXED_MLA * mla_slot_bytes(&cfg, mtp_steps) + rounding
        );
    }
}

#[test]
fn the_weights_of_a_rank_are_the_arena_of_its_slices() {
    let cfg = glm_config().unwrap();
    let arena = |width: usize, share: StageShare| -> u64 {
        let tp = GlmTpDims::new(&cfg, width).unwrap();
        (share.first_layer..share.first_layer + share.num_layers)
            .map(|layer| glm_arena_bytes(&glm_layer_tensors(&cfg, &tp, layer).unwrap()))
            .sum()
    };
    for share in [KDA_DENSE, MIXED] {
        let whole = rank_budget(1, share, 0).estimated_weights_bytes;
        let half = rank_budget(2, share, 0).estimated_weights_bytes;
        assert_eq!(whole, arena(1, share));
        assert_eq!(half, arena(2, share));
        // Less than the whole, more than half: norms, mHC mixes, the indexer, the router and the
        // low-rank projections are whole on every rank.
        assert!(half < whole && 2 * half > whole, "{half} of {whole}");
    }
    // The routed experts dominate a layer and divide: a rank of two holds 50 to 51 % of it.
    let (whole, half) = (arena(1, MIXED), arena(2, MIXED));
    assert!(200 * half < 102 * whole, "{half} of {whole}");
}

#[test]
fn every_rank_holds_the_whole_latent_cache_of_its_stage() {
    let cfg = glm_config().unwrap();
    let block = MIXED_MLA * mla_kv_bytes_per_block(&cfg, 16);
    assert_eq!(block, 2 * (16 * (512 + 8 * 4) + 4 * (128 + 2 * 4)));
    assert_eq!(rank_budget(1, MIXED, 0).kv_block_bytes, block);
    assert_eq!(rank_budget(2, MIXED, 0).kv_block_bytes, block);
    assert_eq!(rank_budget(2, KDA_DENSE, 0).kv_block_bytes, 0);
    assert_eq!(rank_budget(2, KDA_DENSE, 0).num_kv_blocks, usize::MAX);
}

/// The workspace the budget reserves for `share` on a rank of `width`: the scratch of the rank's
/// dimensions, the head's on the last stage, the transfer rings and the reserve.
fn workspace(width: usize, share: StageShare) -> u64 {
    let cfg = glm_config().unwrap();
    let dims = GlmScratchDims::from_model_config(&cfg, &GlmTpDims::new(&cfg, width).unwrap());
    let layers = GlmStageLayers::from_model_config(
        &cfg,
        share.first_layer,
        share.num_layers,
        share.is_first,
    )
    .unwrap();
    let scratch = glm_stage_scratch_bytes(
        &dims,
        &layers,
        glm_step_tokens(PREFILL_CHUNK, 4, 0),
        INDEXER_SCORES_BUDGET_BYTES as usize,
        glm_indexer_owned(4, MAX_CONTEXT, 16),
    );
    let head = if share.is_last {
        let tp = GlmTpDims::new(&cfg, width).unwrap();
        glm_head_scratch_bytes(4, cfg.hidden_size, cfg.vocab_size, &tp).total()
    } else {
        0
    };
    (scratch.total() + head) as u64 + ring_bytes(share) + reserve_bytes(share)
}

/// The reserve of a stage: 128 MiB, and a page of 2 MiB for each of the four KV buffers of an MLA
/// layer (every fourth layer from 3 on).
fn reserve_bytes(share: StageShare) -> u64 {
    let layers = share.first_layer..share.first_layer + share.num_layers;
    let mla_layers = layers.filter(|layer| layer % 4 == 3).count() as u64;
    (128 + 4 * 2 * mla_layers) * MIB
}

/// The transfer rings of rank 0 of `share` without a drafter: two slots of a step of 2048 tokens
/// of four FP32 streams of 4096 values towards each neighbour.
fn ring_bytes(share: StageShare) -> u64 {
    let neighbours = u64::from(!share.is_first) + u64::from(!share.is_last);
    neighbours * 256 * MIB
}

/// The rings of GLM-5.3-Flash as C1 cuts it (10, 14 and 21 layers, steps of 2048 tokens, taps after
/// layers 5, 14, 24, 33 and 42): each of two slots holds 128 MiB of streams and 16 MiB
/// per tap before its boundary.
#[test]
fn rank_zero_of_a_stage_holds_a_ring_towards_each_neighbour() {
    let share = |first_layer, num_layers| StageShare {
        first_layer,
        num_layers,
        is_first: first_layer == 0,
        is_last: first_layer + num_layers == 45,
    };
    let rings =
        |share, step| glm_budget::glm_handover_ring_bytes(share, &[5, 14, 24, 33, 42], step, 4096);
    assert_eq!(rings(share(0, 10), 2048), 288 * MIB);
    assert_eq!(rings(share(10, 14), 2048), (288 + 320) * MIB);
    assert_eq!(rings(share(24, 21), 2048), 320 * MIB);
    // A step longer than an asynchronous micro-batch keeps slots of one micro-batch.
    assert_eq!(rings(share(0, 10), 8192), 2 * rings(share(0, 10), 2048));
    // A model that is one stage hands nothing over.
    assert_eq!(rings(share(0, 45), 2048), 0);
}

#[test]
fn the_scratch_of_a_rank_counts_its_heads_and_widths() {
    let cfg = glm_config().unwrap();
    let counts = |width: usize| {
        let dims = GlmScratchDims::from_model_config(&cfg, &GlmTpDims::new(&cfg, width).unwrap());
        (
            dims.kda_heads,
            dims.mla.heads,
            dims.shared_inter,
            dims.dense_inter,
        )
    };
    assert_eq!(counts(1), (64, 64, 2048, 12_288));
    assert_eq!(counts(2), (32, 32, 1024, 6144));
    assert_eq!(counts(4), (16, 16, 512, 3072));
    // What the cut leaves whole: the residual stream, the latent, the indexer and the router.
    let half = GlmScratchDims::from_model_config(&cfg, &GlmTpDims::new(&cfg, 2).unwrap());
    assert_eq!(
        (
            half.hidden,
            half.kda_head_dim,
            half.mla.latent,
            half.mla.q_lora_rank
        ),
        (4096, 128, 512, 1536)
    );
    assert_eq!(
        (half.indexer.heads, half.num_experts, half.top_k),
        (cfg.index_n_heads, 288, cfg.num_experts_per_tok)
    );
}

#[test]
fn the_workspace_of_a_rank_is_the_scratch_of_its_dimensions() {
    for share in [KDA_DENSE, MIXED, LAST] {
        for width in [1, 2, 4] {
            assert_eq!(
                rank_budget(width, share, 0).activation_workspace_bytes,
                workspace(width, share),
                "width {width}, layers from {}",
                share.first_layer
            );
        }
        // The activations of the divided heads and widths shrink; the indexer's scores, the router
        // and the kernels' workspaces do not, so more than half remains.
        let (whole, half) = (workspace(1, share), workspace(2, share));
        assert!(half < whole && 2 * half > whole, "{half} of {whole}");
    }
}

const NOT_LAST: StageShare = StageShare {
    is_last: false,
    ..LAST
};

/// What the head adds to the workspace of a rank: its scratch for the rows of a verify step, sized
/// for the rank's slice of the vocabulary.
#[test]
fn the_head_scratch_of_the_last_stage_is_that_of_the_rank_s_slice() {
    let cfg = glm_config().unwrap();
    for width in [1, 2] {
        let tp = GlmTpDims::new(&cfg, width).unwrap();
        let head = glm_head_scratch_bytes(4, cfg.hidden_size, cfg.vocab_size, &tp).total() as u64;
        assert_eq!(
            workspace(width, LAST)
                - ring_bytes(LAST)
                - (workspace(width, NOT_LAST) - ring_bytes(NOT_LAST)),
            head,
            "width {width}"
        );
    }
}

#[test]
fn the_scratch_of_a_divided_head_has_logits_of_one_slice_and_a_buffer_for_the_full_rows() {
    let cfg = glm_config().unwrap();
    let rows = 7;
    let scratch = |width| {
        glm_head_scratch_bytes(
            rows,
            cfg.hidden_size,
            cfg.vocab_size,
            &GlmTpDims::new(&cfg, width).unwrap(),
        )
    };
    let (hidden, vocab) = (cfg.hidden_size, cfg.vocab_size);
    // One card: hidden rows, FP16 logits of the vocabulary, four argmax buffers.
    assert_eq!(
        scratch(1).lm_head,
        rows * hidden * 2 + rows * vocab * 2 + 4 * rows * 4
    );
    // Two cards: logits of half the vocabulary, the gather buffer of the full rows and the local and
    // gathered argmax buffers of both ranks.
    assert_eq!(
        scratch(2).lm_head,
        rows * hidden * 2 + rows * vocab / 2 * 2 + rows * vocab * 2 + 6 * rows * 4
    );
    // The rest of the head scratch does not depend on the width.
    assert_eq!(scratch(1).picked, scratch(2).picked);
}

/// Weights the head adds to a rank of a stage of `width` cards.
fn head_weight_bytes(width: usize) -> u64 {
    let layout = GlmWeightLayout::new(&glm_config().unwrap(), width).unwrap();
    layout.stage_vram_bytes(LAST, true) - layout.stage_vram_bytes(NOT_LAST, true)
}

fn tensor(nbytes: u64, split: TpSplit) -> GlmPackedTensor {
    GlmPackedTensor {
        name: "t".to_string(),
        nbytes,
        split,
    }
}

#[test]
fn a_rank_of_a_width_two_last_stage_holds_half_of_the_vocabulary() {
    // MXFP8: one byte per weight, one scale byte per 32 inputs; the norm stays whole.
    let weight = 154_880 * 4096;
    let scales = 154_880 * 4096 / 32;
    let norm = 4096 * 2;
    let arena = |weight, scales| {
        glm_arena_bytes(&[
            tensor(norm, TpSplit::Replicated),
            tensor(weight, TpSplit::Rows),
            tensor(scales, TpSplit::Rows),
        ])
    };
    assert_eq!(head_weight_bytes(1), arena(weight, scales));
    assert_eq!(head_weight_bytes(2), arena(weight / 2, scales / 2));
    assert_eq!(head_weight_bytes(4), arena(weight / 4, scales / 4));
    // The second card spares half of (634 388 480 bytes of weights + 19 824 640 bytes of scales),
    // which go to the cache of the stage: blocks of 9 248 bytes for each of its two MLA layers.
    let saved = head_weight_bytes(1) - head_weight_bytes(2);
    let block = rank_budget(2, LAST, 0).kv_block_bytes;
    assert_eq!(
        (saved, block, saved / block),
        (327_106_560, 2 * 9_248, 17_685)
    );
}

#[test]
fn the_cache_of_a_width_two_last_stage_grows_by_what_the_head_no_longer_takes() {
    let (with_head, without_head) = (rank_budget(2, LAST, 0), rank_budget(2, NOT_LAST, 0));
    // The head adds its half and its scratch to the rank; nothing else differs between the shares.
    assert_eq!(
        with_head.estimated_weights_bytes - without_head.estimated_weights_bytes,
        head_weight_bytes(2)
    );
    let cfg = glm_config().unwrap();
    let tp = GlmTpDims::new(&cfg, 2).unwrap();
    let rows = crate::generic_budget::verify_step_tokens(glm_budget::glm_max_batch(4), 0);
    assert_eq!(
        with_head.activation_workspace_bytes + ring_bytes(NOT_LAST)
            - ring_bytes(LAST)
            - without_head.activation_workspace_bytes,
        glm_head_scratch_bytes(rows, cfg.hidden_size, cfg.vocab_size, &tp).total() as u64
    );
}

#[test]
fn what_a_rank_saves_goes_to_the_blocks_of_its_stage() {
    for share in [MIXED, LAST] {
        let blocks = |width: usize| {
            let budget = rank_budget(width, share, 0);
            let left = budget.usable_vram_bytes
                - budget.estimated_weights_bytes
                - budget.activation_workspace_bytes
                - budget.gdn_state_bytes;
            assert_eq!(
                budget.num_kv_blocks as u64,
                left / budget.kv_block_bytes,
                "width {width}"
            );
            assert_eq!(budget.kv_capacity_tokens, (budget.num_kv_blocks - 1) * 16);
            (budget.num_kv_blocks, budget.usable_vram_bytes)
        };
        let ((whole, usable), (half, usable_half)) = (blocks(1), blocks(2));
        // Both ranks sit on the same card: the same usable bytes, more blocks on the rank of two.
        assert_eq!(usable, usable_half);
        assert!(
            half > whole,
            "{half} blocks on a rank of two, {whole} on one card"
        );
    }
}

/// The snapshot slot the plan reports for a stage process is that of its own rank: the 34 KDA
/// layers over three stages (12 a stage, rounded up) with the value heads the rank holds.
#[test]
fn the_reported_snapshot_slot_is_that_of_the_own_rank() {
    let cfg = glm_config().unwrap();
    assert_eq!(cfg.num_kda_layers(), 34);
    let config = EngineConfig {
        stage_layout: StageLayout::parse("1,2,2").unwrap(),
        ..EngineConfig::default()
    };
    for (stage, heads) in [(0, 64), (1, 32), (2, 32)] {
        let (_, on_card, on_host) = estimate_prefix_state_slot_bytes(
            &cfg,
            &config.for_stage(stage).unwrap(),
            KvCodecKind::Int8PerTokenHead,
            0,
        )
        .unwrap();
        assert_eq!(on_card, 12 * kda_slot_bytes(&cfg, heads), "stage {stage}");
        assert_eq!(on_host, 0);
    }
}

/// The slot follows the heads `GlmTpDims` gives a rank: value heads the stage's cards do not
/// divide are refused with its message and not counted with a rounded share.
#[test]
fn a_snapshot_slot_of_value_heads_the_cards_do_not_divide_is_refused() {
    let mut cfg = glm_config().unwrap();
    cfg.linear_num_value_heads = 63;
    let config = EngineConfig {
        stage_layout: StageLayout::parse("1,2,2").unwrap(),
        ..EngineConfig::default()
    };
    let slot = |stage: usize| {
        estimate_prefix_state_slot_bytes(
            &cfg,
            &config.for_stage(stage).unwrap(),
            KvCodecKind::Int8PerTokenHead,
            0,
        )
    };
    assert_eq!(slot(0).unwrap().1, 12 * kda_slot_bytes(&cfg, 63));
    assert_eq!(
        slot(1).unwrap_err().to_string(),
        "TP2: KDA value heads 63 do not divide into 2 equal slices"
    );
}
