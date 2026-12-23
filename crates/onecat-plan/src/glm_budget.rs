// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — VRAM budget of one GLM-5.3 (Glm5Next) pipeline stage: KDA and sparse-MLA
// layers with their weights, recurrent state, latent KV cache and indexer pools.
//
// The byte counts are what the GLM layers allocate (MLA cache, indexer cache, KDA state).
// `onecat-models` depends on this crate, so the formulas live here and the runner sizes its
// allocations with them.

use anyhow::{Result, bail};
use onecat_ops::ssm as ops_ssm;

use crate::capacity::{VramBudget, blocks_for_context, requested_or_native_context};
use crate::config::EngineConfig;
use crate::generic_budget::{
    CUDA_RUNTIME_OVERHEAD_BYTES, compute_generic_vram_budget, verify_step_tokens,
};
use crate::glm_scratch::{
    GLM_INDEXER_SCORE_BYTES, GlmScratchDims, GlmStageLayers, IndexerOwned, aux_taps_bytes,
    glm_head_scratch_bytes, glm_stage_scratch_bytes,
};
use crate::glm_split_scratch::{GlmScratchBytes, glm_split_rows};
use crate::glm_weights::GlmWeightLayout;
use crate::model_config::{LayerKind, ModelConfig, ModelFamily};
use crate::pp_stages::StageShare;
use crate::prefill_halves::{PARTNER_BUILD_BYTES, PARTNER_SESSION_BYTES, split_stage_bytes};
use crate::spec_drafter::{DrafterPlan, SpecBudget};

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

/// Tokens per indexer ring, the one formula the planner and `Glm5Runner` size it with: the unfinished pool before a step (at most
/// `index_kpool - 1` tokens) plus the step's own decode tokens (`1 + mtp_steps`), rounded up to a
/// pool multiple.
pub fn indexer_ring_tokens(model_cfg: &ModelConfig, mtp_steps: usize) -> usize {
    (model_cfg.index_kpool + mtp_steps).next_multiple_of(model_cfg.index_kpool)
}

/// Bytes the indexer may spend on pool scores in one pass. The scores are `rows x max_pools` values
/// of `GLM_INDEXER_SCORE_BYTES` (FP16); unbounded they grow with `max_tokens x max_context` (about
/// 0.97 GiB at 4096 tokens and 511k context with 4-token pools), which the planner never saw. The
/// planner takes this budget off every stage's KV memory, so each MiB here is context on the
/// bottleneck stage. 64 MiB is the logits cap V1 ran its sparse indexers with on the same cards; at
/// 511k context it scores 262 rows per pass, and short contexts still take a whole chunk in one pass.
pub const INDEXER_SCORES_BUDGET_BYTES: u64 = 64 << 20;

/// Rows the indexer scores per pass, the one formula the planner and `Glm5IndexerScratch` size the
/// score buffer with: as many as fit `budget_bytes`, at least one, at most `max_tokens`.
pub fn indexer_score_rows(max_tokens: usize, max_pools: usize, budget_bytes: u64) -> usize {
    let row_bytes = (max_pools * GLM_INDEXER_SCORE_BYTES).max(1) as u64;
    ((budget_bytes / row_bytes) as usize).clamp(1, max_tokens.max(1))
}

/// Fewest rows of a step whose indexer the ranks of a stage share. Measured on int7 (21.12.) with
/// `split_time_against_whole_time` (indexer time of a step on two cards, split against whole, less
/// is better): a step of 512 rows takes 0.92 (V100 pair) and 0.82 (RTX pair) of the whole time at
/// 2 048 tokens of context, 0.54 and 0.52 at 497 000; a step of 256 rows is slower split on the
/// V100 pair below 131 072 tokens of context (2.1 at 2 048) and on the RTX pair below 32 768 (1.5
/// at 2 048), because the swap of the selected pools costs 0.06 to 0.6 ms for such steps and does
/// not shrink with the context. Steps of fewer rows (decode, verify, the tail of a prompt) stay
/// whole.
pub const INDEXER_SPLIT_MIN_ROWS: usize = 512;
/// Shortest context (block-table width in tokens) the split was measured at: the time of a
/// 512-row step does not fall with a shorter context (it is set by the rows), the swap does not
/// either.
pub const INDEXER_SPLIT_MIN_CONTEXT_TOKENS: usize = 2048;

/// Whether the `width` ranks of a stage share the indexer rows of a step: each scores `1 / width`
/// of them and the ranks swap their selected pools (the result is the one of the whole step on one
/// card, byte for byte), instead of every rank scoring all rows.
pub fn indexer_rows_split(rows: usize, context_tokens: usize, width: usize) -> bool {
    width > 1
        && rows >= INDEXER_SPLIT_MIN_ROWS
        && context_tokens >= INDEXER_SPLIT_MIN_CONTEXT_TOKENS
}

/// Sequences of the largest step, the one source of the parallelism the planner and the runner size
/// the state slots, the scratch (step tokens, owned-block lists) and the LM-head rows with. The
/// plan's graph buckets never exceed its concurrency, so they add nothing to it.
pub fn glm_max_batch(max_concurrency: usize) -> usize {
    max_concurrency.max(1)
}

/// Tokens of the largest step, the one formula the planner and the runner size the scratch with:
/// the prefill chunk, or the verify step of every sequence (the anchor and `mtp_steps` drafts each;
/// one token per sequence without speculation), whichever is larger.
pub fn glm_step_tokens(prefill_chunk: usize, max_batch: usize, mtp_steps: usize) -> usize {
    prefill_chunk.max(verify_step_tokens(max_batch, mtp_steps))
}

/// Sequence slots of the recurrent state and the indexer rings: one per sequence in flight plus the
/// dummy slot graph replay points idle rows at (`HybridGdnPool` with `max_batch` usable slots). The
/// runner keeps no rollback copies: speculative verify records its inputs per slot instead
/// (`kda_replay_slot_bytes`). The prefix snapshots are more slots of the KDA state alone
/// (`PrefixStateBudget::l1_gpu_slots`, at least one per sequence).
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
/// step replays for the accepted ones (`Glm5KdaReplay` in `onecat-models`). Zero without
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
/// taps keeps their `[tokens, hidden]` copies (`AuxTaps`); the last stage also holds the drafter:
/// its pack, the KV ring of every state slot and the engine's scratch, each as one card of that
/// stage holds it (`DrafterPlan::rank`; `resolve_glm_drafter` admits only a pack cut for the
/// stage's cards). What the loader keeps in host RAM is not counted on the card
/// (`DrafterPlan::host_resident_tensors`): the pack's embedding table with `embed_on_host`, and
/// the FP16 of the projections no round reads. `max_context` bounds the positions the drafter's
/// buffers are sized for.
#[allow(clippy::too_many_arguments)]
fn glm_drafter_bytes(
    drafter: &DrafterPlan,
    embed_on_host: bool,
    share: StageShare,
    max_batch: usize,
    mtp_steps: usize,
    step_tokens: usize,
    max_context: usize,
    hidden: usize,
) -> (u64, u64) {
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
    // The planner refused a window or a round the ring cannot hold (`DrafterPlan::check_rounds`).
    // What is left is a ring of more than `i32::MAX` token rows: it counts as more than any card.
    let ring = drafter
        .ring_kv_bytes(glm_state_slots(max_batch) as usize, 1 + mtp_steps)
        .unwrap_or(u64::MAX);
    (
        drafter.vram_arena_bytes(embed_on_host, max_batch),
        taps + ring
            + drafter
                .engine_bytes(
                    max_batch,
                    step_tokens,
                    max_context,
                    ModelFamily::Glm5Next.dflash2_rope_rows_per_step(),
                )
                .total(),
    )
}

/// Budget of the GLM stage `share` on a card with `total` / `free` bytes, with `prefix_slots`
/// snapshot slots of the KDA state; `prefill_overlap` says that long prefill steps are split in two
/// halves, which a stage of two or more cards pays for. Activations and workspaces come from the generic estimate;
/// weights (the pack's tensor sizes in `weights`), recurrent state and KV blocks are GLM's.
///
/// The budget is that of ONE rank of the stage, whose width `weights` carries (`GlmTpDims`):
/// weights, KDA state and scratch follow the heads and widths the rank holds, while the KV bytes
/// of a block do not: every rank holds the whole latent cache of its stage.
#[allow(clippy::too_many_arguments)]
pub(crate) fn glm_stage_budget(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    weights: &GlmWeightLayout,
    spec_budget: SpecBudget<'_>,
    dcp_size: usize,
    prefill_chunk: usize,
    prefill_overlap: bool,
    prefix_slots: usize,
    share: StageShare,
    total_vram_bytes: u64,
    free_vram_bytes: u64,
) -> VramBudget {
    let mtp_steps = spec_budget.mtp_steps;
    let tp = *weights.tp();
    let max_batch = glm_max_batch(config.max_concurrency);
    // Only the usable bytes of the generic estimate are kept; it plans no prefix-state slots for
    // this family, so the ratio has no effect here.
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
    let mut weights = weights.stage_vram_bytes(share, config.host_memory.embed_on_host);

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

    // The workspace is what the runner allocates for the stage (`glm_stage_scratch_bytes`), the LM
    // head on the last stage, and the CUDA runtime overhead every family reserves. The indexer's
    // score buffer is capped by its budget (its real size is smaller only for short contexts, which
    // are unknown here). It sits in `activation_workspace_bytes`, where every post-load recount
    // finds it.
    // An auto context (`max_context == 0`) resolves to at most the model's own, which bounds what
    // the runner sizes for the resolved one: the indexer's block lists and the drafter's tables.
    let context_bound = requested_or_native_context(config.max_context, model_cfg);
    let step_tokens = glm_step_tokens(prefill_chunk, max_batch, mtp_steps);
    let dims = GlmScratchDims::from_model_config(model_cfg, &tp);
    let owned = glm_indexer_owned(max_batch, context_bound, config.block_size);
    let scratch_of = |layers: &GlmStageLayers, rows| {
        let scores = INDEXER_SCORES_BUDGET_BYTES as usize;
        glm_stage_scratch_bytes(&dims, layers, rows, scores, owned)
    };
    let split_rows = glm_split_rows(prefill_overlap, tp.width, step_tokens);
    let scratch = GlmScratchBytes::of_stage(&layers, step_tokens, split_rows, scratch_of);
    // What a split takes besides the scratch: the copy-path stages of both communicators, the
    // session of half B and what the build takes beside it. The buffers of its group are pinned host
    // memory: half B reduces on the copy path, which only a host-mapped group has
    // (`onecat_comm_set_copy_path`).
    let split_bytes = split_rows.map_or(0, |_| {
        split_stage_bytes(tp.width, step_tokens, model_cfg.hidden_size)
            + PARTNER_SESSION_BYTES
            + PARTNER_BUILD_BYTES
    }) as u64;
    // A verify step keeps a logit row for every token of every sequence.
    let head_rows = verify_step_tokens(max_batch, mtp_steps);
    let head_bytes = if share.is_last {
        glm_head_scratch_bytes(head_rows, model_cfg.hidden_size, model_cfg.vocab_size, &tp).total()
    } else {
        0
    };
    // Every rank of a stage of two or more cards also holds the buffers of the stage's collective
    // group. Whether they end up in device memory is known only once the group has probed its
    // cards, so the plan reserves them; the group's allocation is the one source of their size.
    let collective_bytes = onecat_ops::comm::group_rank_bytes(tp.width) as u64;
    let mut workspace_bytes = (scratch.total() + head_bytes) as u64
        + split_bytes
        + collective_bytes
        + CUDA_RUNTIME_OVERHEAD_BYTES;
    if let Some(drafter) = spec_budget.drafter {
        let (weight_bytes, runtime_bytes) = glm_drafter_bytes(
            drafter,
            config.host_memory.embed_on_host,
            share,
            max_batch,
            mtp_steps,
            step_tokens,
            context_bound,
            model_cfg.hidden_size,
        );
        weights += weight_bytes;
        workspace_bytes += runtime_bytes;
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
