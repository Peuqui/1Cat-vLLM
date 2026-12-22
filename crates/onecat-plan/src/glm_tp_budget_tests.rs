// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — The GLM stage budget of one rank of a tensor-parallel stage: weights, recurrent
// state and scratch follow the heads and widths the rank holds, the KV cache does not.

use crate::accel::SpecAccelPolicy;
use crate::capacity::VramBudget;
use crate::config::{EngineConfig, KvCodecKind};
use crate::fixtures::{glm_config, pp_config, v100};
use crate::generic_budget::CUDA_RUNTIME_OVERHEAD_BYTES;
use crate::glm_budget::{
    self, INDEXER_SCORES_BUDGET_BYTES, glm_indexer_owned, glm_step_tokens, kda_replay_slot_bytes,
    kda_slot_bytes, mla_kv_bytes_per_block, mla_slot_bytes,
};
use crate::glm_scratch::{
    GlmScratchDims, GlmStageLayers, glm_head_scratch_bytes, glm_stage_scratch_bytes,
};
use crate::glm_tp::GlmTpDims;
use crate::glm_weights::{GlmWeightLayout, glm_arena_bytes, glm_layer_tensors};
use crate::pp_stages::StageShare;
use crate::spec_drafter::SpecBudget;
use crate::stage_layout::StageLayout;
use crate::state_pool_budget::estimate_prefix_state_slot_bytes;

const MIB: u64 = 1024 * 1024;
const TOTAL: u64 = 49152 * MIB;
const PREFILL_CHUNK: usize = 2048;
const MAX_CONTEXT: usize = 262_144;
const PREFIX_SLOTS: usize = 6;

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
        SpecBudget::new(SpecAccelPolicy::None, mtp_steps),
        1,
        PREFILL_CHUNK,
        PREFIX_SLOTS,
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
            // Snapshots hold the KDA state alone.
            let snapshots = PREFIX_SLOTS as u64 * MIXED_KDA * kda_slot_bytes(&cfg, heads);
            assert_eq!(
                rank_budget(width, MIXED, mtp_steps).gdn_state_bytes,
                5 * slot + snapshots,
                "width {width}, {mtp_steps} drafts"
            );
            5 * slot + snapshots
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
/// dimensions, the head's on the last stage and the CUDA runtime overhead.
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
        glm_head_scratch_bytes(4, cfg.hidden_size, cfg.vocab_size).total()
    } else {
        0
    };
    (scratch.total() + head) as u64 + CUDA_RUNTIME_OVERHEAD_BYTES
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
        for width in [1, 2] {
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

#[test]
fn the_head_scratch_of_the_last_stage_is_whole_on_every_rank() {
    let cfg = glm_config().unwrap();
    let head = glm_head_scratch_bytes(4, cfg.hidden_size, cfg.vocab_size).total() as u64;
    let inner = StageShare {
        is_last: false,
        ..LAST
    };
    for width in [1, 2] {
        assert_eq!(workspace(width, LAST) - workspace(width, inner), head);
    }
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
