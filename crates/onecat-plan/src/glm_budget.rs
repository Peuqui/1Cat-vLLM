// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// VRAM budget of one GLM-5.3 (Glm5Next) pipeline stage: KDA and sparse-MLA
// layers with their weights, recurrent state, latent KV cache and indexer pools.
//
// The byte counts are those of the GLM layers (MLA cache, indexer cache, KDA state).
// `onecat-models` depends on this crate, so the formulas live here: the planner and the GLM runner
// size their allocations with the same ones.

use anyhow::{Result, bail};
use onecat_ops::ssm as ops_ssm;

use crate::accel::SpecAccelPolicy;
use crate::capacity::{VramBudget, blocks_for_context, requested_or_native_context};
use crate::config::EngineConfig;
use crate::generic_budget::{compute_generic_vram_budget, verify_step_tokens};
use crate::glm_head_scratch::{aux_taps_bytes, glm_head_scratch_bytes};
use crate::glm_scratch::{
    GLM_HC_STREAMS, GLM_INDEXER_SCORE_BYTES, GlmScratchDims, GlmStageLayers, IndexerOwned,
    glm_stage_scratch_bytes,
};
use crate::glm_weights::GlmWeightLayout;
use crate::handover_ring::{PP_RING_SLOTS, handover_ring_slot_bytes};
use crate::model_config::{LayerKind, ModelConfig};
use crate::pp_stages::StageShare;
use crate::spec_drafter::RunDrafter;

/// Values per scale of the INT8 GLM cache (latent rows and pooled indexer keys): 64 INT8 values
/// share one FP32 scale, so the 512-wide latent has 8 and the 128-wide pooled key 2.
pub const GLM_KV_SCALE_GROUP: usize = 64;

/// Rejects a config the GLM formulas cannot size (missing MLA / indexer or KDA geometry, a latent
/// or pooled-key width that is no multiple of `GLM_KV_SCALE_GROUP`, a block size that is not a
/// multiple of the pooled-key size).
pub(crate) fn validate_glm_geometry(model_cfg: &ModelConfig, block_size: usize) -> Result<()> {
    // `kda_slot_bytes` sizes the short-convolution history as `kernel - 1` tokens.
    if model_cfg.linear_num_value_heads == 0
        || model_cfg.linear_value_head_dim == 0
        || model_cfg.linear_conv_kernel_dim == 0
    {
        bail!(
            "GLM config lacks the KDA geometry (linear_attn_config: num_heads {}, head_dim {}, short_conv_kernel_size {})",
            model_cfg.linear_num_value_heads,
            model_cfg.linear_value_head_dim,
            model_cfg.linear_conv_kernel_dim
        );
    }
    if model_cfg.mla_kv_lora_rank == 0
        || model_cfg.index_kpool == 0
        || model_cfg.index_head_dim == 0
    {
        bail!(
            "GLM config lacks the MLA / indexer geometry (kv_lora_rank {}, index_kpool {}, index_head_dim {})",
            model_cfg.mla_kv_lora_rank,
            model_cfg.index_kpool,
            model_cfg.index_head_dim
        );
    }
    check_kv_scale_width("latent (kv_lora_rank)", model_cfg.mla_kv_lora_rank)?;
    check_kv_scale_width(
        "pooled indexer key (index_head_dim)",
        model_cfg.index_head_dim,
    )?;
    if !block_size.is_multiple_of(model_cfg.index_kpool) {
        bail!(
            "block size {block_size} must be a multiple of the indexer pool {}",
            model_cfg.index_kpool
        );
    }
    Ok(())
}

/// Rejects a cache row width the INT8 scale groups do not tile: `glm_kv_scale_bytes` would drop
/// the partial group instead of sizing it.
pub fn check_kv_scale_width(what: &str, width: usize) -> Result<()> {
    if !width.is_multiple_of(GLM_KV_SCALE_GROUP) {
        bail!(
            "the {what} width {width} must be a multiple of {GLM_KV_SCALE_GROUP} (INT8 scale group)"
        );
    }
    Ok(())
}

/// Bytes of the INT8 values of `rows` rows of `width` values (the cache stores one byte each).
pub fn glm_kv_value_bytes(rows: usize, width: usize) -> usize {
    rows * width
}

/// Bytes of the FP32 scales of `rows` rows of `width` values, one per `GLM_KV_SCALE_GROUP`; the
/// width must pass `check_kv_scale_width`.
pub fn glm_kv_scale_bytes(rows: usize, width: usize) -> usize {
    rows * (width / GLM_KV_SCALE_GROUP) * 4
}

/// KV bytes of one block of `block_size` tokens in one MLA layer: the INT8 latent rows with their
/// scales plus the pooled indexer keys (one row of `index_head_dim` per `index_kpool` tokens).
/// 16 tokens: 8 704 B of latent and 544 B of pools, 9 248 B.
pub fn mla_kv_bytes_per_block(model_cfg: &ModelConfig, block_size: usize) -> u64 {
    let rows = |rows, width| glm_kv_value_bytes(rows, width) + glm_kv_scale_bytes(rows, width);
    (rows(block_size, model_cfg.mla_kv_lora_rank)
        + rows(block_size / model_cfg.index_kpool, model_cfg.index_head_dim)) as u64
}

/// Tokens per indexer ring, one formula for planner and runner: the
/// unfinished pool before a step (at most `index_kpool - 1` tokens) plus the step's own decode
/// tokens (`1 + mtp_steps`), rounded up to a pool multiple.
pub fn indexer_ring_tokens(model_cfg: &ModelConfig, mtp_steps: usize) -> usize {
    (model_cfg.index_kpool + mtp_steps).next_multiple_of(model_cfg.index_kpool)
}

/// Bytes the indexer may spend on pool scores in one pass. The scores are `rows x max_pools` values
/// of `GLM_INDEXER_SCORE_BYTES` (FP16); unbounded they grow with `max_tokens x max_context` (about
/// 0.97 GiB at 4096 tokens and 511k context with 4-token pools), which the planner never saw. The
/// planner takes this budget off every stage's KV memory, so each MiB here is context on the
/// sizing stage. With 64 MiB a pass scores 262 rows at 511k context, and short contexts still
/// take a whole chunk in one pass.
pub const INDEXER_SCORES_BUDGET_BYTES: u64 = 64 << 20;

/// Rows the indexer scores per pass, the formula `Glm5IndexerScratch` sizes the score buffer with:
/// as many as fit `budget_bytes`, at least one, at most `max_tokens`. The planner reserves the whole
/// budget.
pub fn indexer_score_rows(max_tokens: usize, max_pools: usize, budget_bytes: u64) -> usize {
    let row_bytes = (max_pools * GLM_INDEXER_SCORE_BYTES).max(1) as u64;
    ((budget_bytes / row_bytes) as usize).clamp(1, max_tokens.max(1))
}

/// Fewest rows of a step whose indexer the ranks of a stage share, and the shortest context they
/// share it at; both hold for both architectures. Measured with `split_time_against_whole_time` on
/// a pair of V100 and a pair of Quadro RTX 8000 (indexer time of a step on two cards, split against
/// whole, less is better, V100 pair / RTX pair):
///
///   context        2 048       8 192      16 384      32 768      65 536     497 000
///   512 rows    0.95 / 0.93 0.94 / 1.00 0.87 / 0.99 0.83 / 0.93 0.71 / 0.77 0.53 / 0.54
///   2 048 rows  0.99 / 1.06 0.97 / 1.05 0.88 / 1.03 0.83 / 0.97 0.69 / 0.76 0.52 / 0.54
///
/// Steps of 256 rows are slower split on the RTX pair at 8 192 and 16 384 tokens (1.09 and 1.07) and
/// steps of 128 rows up to 32 768 (1.25 to 1.52 there): the swap of the selected pools does not
/// shrink with the context.
/// Steps below `INDEXER_SPLIT_MIN_ROWS` (decode, verify, the tail of a prompt) stay whole.
pub const INDEXER_SPLIT_MIN_ROWS: usize = 512;
/// Shortest context (block-table width in tokens) at which no measured step of
/// `INDEXER_SPLIT_MIN_ROWS` rows or more is slower split.
pub const INDEXER_SPLIT_MIN_CONTEXT_TOKENS: usize = 32_768;

/// Whether the `width` ranks of a stage share the indexer rows of a step: each scores `1 / width`
/// of them and the ranks swap their selected pools (the result is the one of the whole step on one
/// card, byte for byte), instead of every rank scoring all rows.
pub fn indexer_rows_split(rows: usize, context_tokens: usize, width: usize) -> bool {
    width > 1
        && rows >= INDEXER_SPLIT_MIN_ROWS
        && context_tokens >= INDEXER_SPLIT_MIN_CONTEXT_TOKENS
}

/// Sequences of the largest step, the one source of the parallelism of planner and runner, which size
/// the state slots, the scratch (step tokens, owned-block lists) and the LM-head rows with. The
/// plan's graph buckets never exceed its concurrency, so they add nothing to it.
pub fn glm_max_batch(max_concurrency: usize) -> usize {
    max_concurrency.max(1)
}

/// Tokens of the largest step, one formula for the scratch of planner and runner:
/// the prefill chunk, or the verify step of every sequence (the anchor and `mtp_steps` drafts each;
/// one token per sequence without speculation), whichever is larger.
pub fn glm_step_tokens(prefill_chunk: usize, max_batch: usize, mtp_steps: usize) -> usize {
    prefill_chunk.max(verify_step_tokens(max_batch, mtp_steps))
}

/// Sequence slots of the recurrent state and the indexer rings: one per sequence in flight plus the
/// dummy slot graph replay points idle rows at (`HybridGdnPool` with `max_batch` usable slots). The
/// runner keeps no rollback copies: speculative verify records its inputs per slot instead
/// (`kda_replay_slot_bytes`).
pub fn glm_state_slots(max_batch: usize) -> u64 {
    max_batch as u64 + 1
}

/// Per-sequence-slot bytes of one MLA layer: the key ring and the gate ring of the indexer.
pub fn mla_slot_bytes(model_cfg: &ModelConfig, mtp_steps: usize) -> u64 {
    (2 * indexer_ring_tokens(model_cfg, mtp_steps) * model_cfg.index_head_dim * 2) as u64
}

/// Per-sequence-slot bytes of one KDA layer on a rank that holds `heads` of its value heads
/// (`GlmTpDims::kda_heads`): short-convolution history (FP16) and the delta-rule matrices (FP32),
/// `[heads, head_dim, head_dim]`.
pub fn kda_slot_bytes(model_cfg: &ModelConfig, heads: usize) -> u64 {
    let heads = heads as u64;
    let head_dim = model_cfg.linear_value_head_dim as u64;
    let conv = 3 * heads * head_dim * (model_cfg.linear_conv_kernel_dim as u64 - 1) * 2;
    conv + heads * head_dim * head_dim * 4
}

/// The owned-block lists of the indexer for `max_seqs` sequences of up to `max_context` tokens, the
/// one formula the planner and the runner size them with.
pub fn glm_indexer_owned(max_seqs: usize, max_context: usize, block_size: usize) -> IndexerOwned {
    IndexerOwned {
        seqs: max_seqs,
        blocks_per_seq: blocks_for_context(max_context, block_size),
    }
}

/// Per-sequence-slot bytes one KDA layer records in a speculative verify step: the raw inputs of the
/// `1 + mtp_steps` verify tokens for the short convolution and for the delta rule, which the next
/// step replays for the accepted ones. Zero without
/// speculation. The kernels own the layout, so the bytes come from them. `heads` are the value
/// heads of the rank (`GlmTpDims::kda_heads`).
pub fn kda_replay_slot_bytes(model_cfg: &ModelConfig, heads: usize, mtp_steps: usize) -> u64 {
    if mtp_steps == 0 {
        return 0;
    }
    let heads = heads as i32;
    let channels = 3 * heads * model_cfg.linear_value_head_dim as i32;
    let capacity = (1 + mtp_steps) as i32;
    (ops_ssm::kda_replay_slot_bytes(heads, capacity)
        + ops_ssm::sconv_replay_slot_bytes(channels, capacity)) as u64
}

/// Bytes a stage spends on speculation with `drafter`: `(weights, runtime)`. Every stage that holds
/// taps keeps their `[tokens, hidden]` copies; the last stage also holds the drafter:
/// its pack, the KV ring of every state slot and the engine's scratch, each as one card of that
/// stage holds it (`DrafterPlan::rank`; `resolve_glm_drafter` admits only a pack cut for the
/// stage's cards). What the loader keeps in host RAM is not counted on the card
/// (`DrafterPlan::vram_arena_bytes`): the pack's embedding table with `embed_on_host`, and the
/// FP16 of the projections no round reads. `max_context` bounds the positions the drafter's
/// buffers are sized for.
#[allow(clippy::too_many_arguments)]
fn glm_drafter_bytes(
    drafter: RunDrafter<'_>,
    embed_on_host: bool,
    share: StageShare,
    max_batch: usize,
    step_tokens: usize,
    max_context: usize,
    hidden: usize,
) -> (u64, u64) {
    let RunDrafter {
        plan: drafter,
        ring_bytes,
    } = drafter;
    let end = share.first_layer + share.num_layers;
    let held = drafter
        .tap_layers
        .iter()
        .filter(|&&layer| layer < end)
        .count();
    let taps = aux_taps_bytes(held, step_tokens, hidden) as u64;
    if !share.is_last {
        return (0, taps);
    }
    (
        drafter.vram_arena_bytes(embed_on_host, max_batch),
        taps + ring_bytes
            + drafter
                .engine_bytes(max_batch, step_tokens, max_context)
                .total(),
    )
}

/// Card memory a stage takes beside the buffers this module counts: the pools of its captured
/// graphs, kernels loaded at their first call, the sampler, the short lists of a step, the partial
/// 2 MiB pages of the small buffers, and on rank 0 of a later stage the session its receive thread
/// is bound with (44 MiB).
///
/// The CUDA contexts, the sessions, the collective groups and the link communicators are not in it:
/// they exist before a rank loads its weights, so the recount of a loaded stage
/// (`PpStage::for_loaded_stage`) measures them as part of what is no longer free, and in the plan
/// they lie in the share `gpu_memory_util` leaves: the recount lowers the KV cache only when they
/// exceed that share.
const STAGE_RUNTIME_BYTES: u64 = 128 << 20;

/// Buffers that grow with the KV blocks, per MLA layer: the latent rows, the pooled keys and the
/// scales of both. The driver maps each in pages of `DEVICE_PAGE_BYTES`.
const KV_BUFFERS_PER_MLA_LAYER: u64 = 4;
const DEVICE_PAGE_BYTES: u64 = 2 << 20;

/// The most the KV buffers of `mla_layers` MLA layers take on the card beyond their own bytes.
pub fn glm_kv_page_bytes(mla_layers: u64) -> u64 {
    mla_layers * KV_BUFFERS_PER_MLA_LAYER * DEVICE_PAGE_BYTES
}

/// What the plan of a stage with `mla_layers` MLA layers keeps back beside its counted buffers.
pub(crate) fn glm_stage_reserve_bytes(mla_layers: u64) -> u64 {
    STAGE_RUNTIME_BYTES + glm_kv_page_bytes(mla_layers)
}

/// Bytes of the transfer rings of the handover on rank 0 of the stage `share` (the engine's
/// `StageTransport`; the other ranks hold none): `PP_RING_SLOTS` slots towards each neighbour. A
/// message holds the mHC streams of its tokens and the taps taken before the boundary it crosses.
/// The plan sizes the KV cache of a stage for all its ranks alike, so rank 0 sets it.
pub(crate) fn glm_handover_ring_bytes(
    share: StageShare,
    tap_layers: &[usize],
    step_tokens: usize,
    hidden: usize,
) -> u64 {
    let ring = |boundary: usize| {
        let taps = tap_layers.iter().filter(|&&layer| layer < boundary).count();
        let per_token = GLM_HC_STREAMS * hidden * 4 + aux_taps_bytes(taps, 1, hidden);
        PP_RING_SLOTS * handover_ring_slot_bytes(per_token, step_tokens * per_token)
    };
    let receive = if share.is_first {
        0
    } else {
        ring(share.first_layer)
    };
    let send = if share.is_last {
        0
    } else {
        ring(share.first_layer + share.num_layers)
    };
    (receive + send) as u64
}

/// Budget of the GLM stage `share` on a card with `total` / `free` bytes, with `prefix_slots`
/// snapshot slots of the KDA state. Only the usable bytes come from the generic estimate;
/// weights (the pack's tensor sizes in `weights`), workspace, recurrent state and KV blocks are
/// GLM's.
///
/// The budget is that of ONE rank of the stage, whose width `weights` carries (`GlmTpDims`):
/// weights, KDA state and scratch follow the heads and widths the rank holds, while the KV bytes
/// of a block do not: every rank holds the whole latent cache of its stage.
#[allow(clippy::too_many_arguments)]
pub(crate) fn glm_stage_budget(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    weights: &GlmWeightLayout,
    spec_budget: (SpecAccelPolicy, usize),
    drafter: Option<RunDrafter<'_>>,
    dcp_size: usize,
    prefill_chunk: usize,
    prefix_slots: usize,
    share: StageShare,
    total_vram_bytes: u64,
    free_vram_bytes: u64,
) -> VramBudget {
    let mtp_steps = spec_budget.1;
    let tp = *weights.tp();
    let max_batch = glm_max_batch(config.max_concurrency);
    // Only the usable bytes of the generic estimate are kept, so the prefix ratio has no effect.
    let (generic, _) = compute_generic_vram_budget(
        config,
        model_cfg,
        spec_budget,
        dcp_size,
        prefill_chunk,
        share,
        total_vram_bytes,
        free_vram_bytes,
        None,
        crate::DEFAULT_PREFIX_STATE_VRAM_RATIO,
    );
    let kinds = &model_cfg.layer_types[share.first_layer..share.first_layer + share.num_layers];
    let layers = GlmStageLayers::of_layers(
        model_cfg,
        share.first_layer,
        weights.stage_dense_mlp(share),
        share.is_first,
    );
    let weights = weights.stage_vram_bytes(share, config.host_memory.embed_on_host);

    let mla_layers = kinds
        .iter()
        .filter(|&&k| k == LayerKind::MlaAttention)
        .count() as u64;
    let kda_layers = kinds.len() as u64 - mla_layers;
    let slot_bytes = mla_layers * mla_slot_bytes(model_cfg, mtp_steps)
        + kda_layers
            * (kda_slot_bytes(model_cfg, tp.kda_heads)
                + kda_replay_slot_bytes(model_cfg, tp.kda_heads, mtp_steps));
    // A snapshot is the KDA state of one slot; the indexer rings need none (see
    // `Glm5IndexerCache`: its tail is empty at every block boundary).
    let prefix_bytes = prefix_slots as u64 * kda_layers * kda_slot_bytes(model_cfg, tp.kda_heads);
    let state_bytes = glm_state_slots(max_batch) * slot_bytes + prefix_bytes;

    // The workspace is what a loaded stage allocates (`glm_stage_scratch_bytes`), the LM
    // head on the last stage, the transfer rings and the stage's reserve. The indexer's
    // score buffer is capped by its budget (its real size is smaller only for short contexts, which
    // are unknown here). It sits in `activation_workspace_bytes`, where every post-load recount
    // finds it.
    // An auto context (`max_context == 0`) resolves to at most the model's own, which bounds what
    // is sized for the resolved one: the indexer's block lists.
    let context_bound = requested_or_native_context(config.max_context, model_cfg);
    let step_tokens = glm_step_tokens(prefill_chunk, max_batch, mtp_steps);
    let dims = GlmScratchDims::from_model_config(model_cfg, &tp);
    let owned = glm_indexer_owned(max_batch, context_bound, config.block_size);
    let scores = INDEXER_SCORES_BUDGET_BYTES as usize;
    let mut scratch = glm_stage_scratch_bytes(&dims, &layers, step_tokens, scores, owned);
    if let Some(drafter) = drafter.filter(|_| share.is_last) {
        scratch.drafter = drafter.plan.scratch_bytes(max_batch, step_tokens);
    }
    // A verify step keeps a logit row for every token of every sequence.
    let head_rows = verify_step_tokens(max_batch, mtp_steps);
    let head_bytes = if share.is_last {
        glm_head_scratch_bytes(head_rows, model_cfg.hidden_size, model_cfg.vocab_size, &tp).total()
    } else {
        0
    };
    let tap_layers = drafter.map_or(&[][..], |drafter| &drafter.plan.tap_layers);
    let ring_bytes = glm_handover_ring_bytes(share, tap_layers, step_tokens, model_cfg.hidden_size);
    let mut workspace_bytes =
        (scratch.total() + head_bytes) as u64 + ring_bytes + glm_stage_reserve_bytes(mla_layers);
    if let Some(drafter) = drafter {
        let (weight_bytes, runtime_bytes) = glm_drafter_bytes(
            drafter,
            config.host_memory.embed_on_host,
            share,
            max_batch,
            step_tokens,
            context_bound,
            model_cfg.hidden_size,
        );
        // The drafter's pack loads after the recount of a loaded stage
        // (`PpStage::for_loaded_stage`) and is no part of the stage's arena: its bytes are kept
        // back with what else is allocated then, so that the recount compares the arena with the
        // weights of the stage alone.
        workspace_bytes += weight_bytes + runtime_bytes;
    }
    let kv_available = generic
        .usable_vram_bytes
        .saturating_sub(weights)
        .saturating_sub(workspace_bytes)
        .saturating_sub(state_bytes);
    let kv_block_bytes = mla_layers * mla_kv_bytes_per_block(model_cfg, config.block_size);
    // A stage without MLA layers holds no KV and never limits the shared block count.
    let num_kv_blocks = kv_available
        .checked_div(kv_block_bytes)
        .map_or(usize::MAX, |blocks| blocks as usize);
    VramBudget {
        estimated_weights_bytes: weights,
        activation_workspace_bytes: workspace_bytes,
        gdn_state_bytes: state_bytes,
        kv_cache_bytes: kv_available.min((num_kv_blocks as u64).saturating_mul(kv_block_bytes)),
        kv_block_bytes,
        num_kv_blocks,
        kv_capacity_tokens: num_kv_blocks
            .saturating_sub(1)
            .saturating_mul(config.block_size),
        ..generic
    }
}
