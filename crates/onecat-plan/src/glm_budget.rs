// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — VRAM budget of one GLM-5.3 (Glm5Next) pipeline stage: KDA and sparse-MLA
// layers with their weights, recurrent state, latent KV cache and indexer pools.
//
// The byte counts mirror what `onecat-models/src/glm5` allocates (`Glm5MlaCache::new`,
// `Glm5IndexerCache::new`, `Glm5KdaState::new`). `onecat-models` depends on this crate, so the
// formulas live here and a cross-crate test compares them with the allocations.

use anyhow::{Result, bail};

use crate::accel::{OnecwPackProbe, SpecAccelPolicy};
use crate::capacity::VramBudget;
use crate::config::EngineConfig;
use crate::generic_budget::{
    compute_generic_vram_budget, mlp_params_of_layer, prefix_snapshot_slots, recurrent_slot_count,
    stage_embed_head_bytes,
};
use crate::model_config::{LayerKind, ModelConfig};
use crate::pp_stages::StageShare;
use crate::vram_budget::bytes_per_linear_param;

/// Low-rank width of the KDA gate branches (`GATE_RANK` in `glm5/kda.rs`).
const KDA_GATE_RANK: u64 = 128;

/// Rejects a config the GLM formulas cannot size (missing MLA / indexer geometry, a block size
/// that is not a multiple of the pooled-key size).
pub(crate) fn validate_glm_geometry(model_cfg: &ModelConfig, block_size: usize) -> Result<()> {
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
    if !block_size.is_multiple_of(model_cfg.index_kpool) {
        bail!(
            "block size {block_size} must be a multiple of the indexer pool {}",
            model_cfg.index_kpool
        );
    }
    Ok(())
}

/// KV bytes of one block of `block_size` tokens in one MLA layer: the FP16 latent rows plus the
/// pooled indexer keys (one FP16 row of `index_head_dim` per `index_kpool` tokens).
pub fn mla_kv_bytes_per_block(model_cfg: &ModelConfig, block_size: usize) -> u64 {
    let latent = (block_size * model_cfg.mla_kv_lora_rank * 2) as u64;
    let pools = (block_size / model_cfg.index_kpool * model_cfg.index_head_dim * 2) as u64;
    latent + pools
}

/// Tokens per indexer ring, the one formula the planner and `Glm5Runner` size it with: the unfinished pool before a step (at most
/// `index_kpool - 1` tokens) plus the step's own decode tokens (`1 + mtp_steps`), rounded up to a
/// pool multiple.
pub fn indexer_ring_tokens(model_cfg: &ModelConfig, mtp_steps: usize) -> usize {
    (model_cfg.index_kpool + mtp_steps).next_multiple_of(model_cfg.index_kpool)
}

/// Bytes the indexer may spend on pool scores in one pass. The scores are `rows x max_pools` FP32;
/// unbounded they grow with `max_tokens x max_context` (1.95 GiB at 4096 tokens and 511k context),
/// which the planner never saw. The planner takes this budget off every stage's KV memory, so each
/// MiB here is context on the bottleneck stage (256 MiB cost about 120k tokens on GLM PP5). 64 MiB
/// is the logits cap V1 ran its sparse indexers with on the same cards; at 511k context it scores
/// 131 rows per pass, and short contexts still take a whole chunk in one pass.
pub const INDEXER_SCORES_BUDGET_BYTES: u64 = 64 << 20;

/// Rows the indexer scores per pass, the one formula the planner and `Glm5IndexerScratch` size the
/// score buffer with: as many as fit `budget_bytes`, at least one, at most `max_tokens`.
pub fn indexer_score_rows(max_tokens: usize, max_pools: usize, budget_bytes: u64) -> usize {
    let row_bytes = (max_pools * 4).max(1) as u64;
    ((budget_bytes / row_bytes) as usize).clamp(1, max_tokens.max(1))
}

/// Per-sequence-slot bytes of one MLA layer: the key ring and the gate ring of the indexer.
pub fn mla_slot_bytes(model_cfg: &ModelConfig, mtp_steps: usize) -> u64 {
    (2 * indexer_ring_tokens(model_cfg, mtp_steps) * model_cfg.index_head_dim * 2) as u64
}

/// Per-sequence-slot bytes of one KDA layer: short-convolution history (FP16) and the delta-rule
/// matrices (FP32), `[heads, head_dim, head_dim]`.
pub fn kda_slot_bytes(model_cfg: &ModelConfig) -> u64 {
    let heads = model_cfg.linear_num_value_heads as u64;
    let head_dim = model_cfg.linear_value_head_dim as u64;
    let conv = 3 * heads * head_dim * (model_cfg.linear_conv_kernel_dim as u64 - 1) * 2;
    conv + heads * head_dim * head_dim * 4
}

/// Weight bytes of one layer (attention block plus feed-forward), sharded over `tp`.
fn layer_weight_bytes(model_cfg: &ModelConfig, layer: usize, bpe: f64, tp: f64) -> f64 {
    let h = model_cfg.hidden_size as f64;
    let (quantized_params, fp16_params) = match model_cfg.layer_types[layer] {
        LayerKind::MlaAttention => {
            let heads = model_cfg.num_attention_heads as f64;
            let (qr, latent) = (
                model_cfg.mla_q_lora_rank as f64,
                model_cfg.mla_kv_lora_rank as f64,
            );
            let (nope, v) = (
                model_cfg.mla_qk_nope_head_dim as f64,
                model_cfg.mla_v_head_dim as f64,
            );
            let (ih, id) = (
                model_cfg.index_n_heads as f64,
                model_cfg.index_head_dim as f64,
            );
            let linear = h * qr + qr * heads * nope + h * latent + heads * v * h;
            let indexer = qr * ih * id + 2.0 * h * id + h * ih;
            // The absorbed key / value up-projections are FP16 tensors in the pack.
            (linear + indexer, heads * nope * latent + heads * latent * v)
        }
        _ => {
            let inner = (model_cfg.linear_num_value_heads * model_cfg.linear_value_head_dim) as f64;
            let gate = KDA_GATE_RANK as f64;
            let heads = model_cfg.linear_num_value_heads as f64;
            (
                3.0 * inner * h + (heads + 2.0 * gate) * h + 2.0 * inner * gate + h * inner,
                0.0,
            )
        }
    };
    (quantized_params + mlp_params_of_layer(model_cfg, layer)) * bpe / tp + fp16_params * 2.0 / tp
}

/// Budget of the GLM stage `share` on a card with `total` / `free` bytes. Activations and
/// workspaces come from the generic estimate; weights, recurrent state and KV blocks are GLM's.
#[allow(clippy::too_many_arguments)]
pub(crate) fn glm_stage_budget(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    spec_budget: (SpecAccelPolicy, usize),
    dcp_size: usize,
    prefill_chunk: usize,
    share: StageShare,
    total_vram_bytes: u64,
    free_vram_bytes: u64,
) -> VramBudget {
    let mtp_steps = spec_budget.1;
    let generic = compute_generic_vram_budget(
        config,
        model_cfg,
        spec_budget,
        dcp_size,
        prefill_chunk,
        share,
        total_vram_bytes,
        free_vram_bytes,
        None::<OnecwPackProbe>,
    );
    let kinds = &model_cfg.layer_types[share.first_layer..share.first_layer + share.num_layers];
    let bpe = bytes_per_linear_param(model_cfg);
    let tp = config.tp_size as f64;
    let layer_bytes: f64 = (share.first_layer..share.first_layer + share.num_layers)
        .map(|layer| layer_weight_bytes(model_cfg, layer, bpe, tp))
        .sum();
    // No safety factor: the formula lands within 1% of the 164.6 GiB checkpoint (all 45 layers plus
    // embedding and head), and memory not spent on weights is context.
    let embed_head = stage_embed_head_bytes(
        model_cfg,
        config.tp_size,
        share,
        config.host_memory.embed_on_host,
    );
    let weights = (embed_head + layer_bytes).ceil() as u64;

    let mla_layers = kinds
        .iter()
        .filter(|&&k| k == LayerKind::MlaAttention)
        .count() as u64;
    let kda_layers = kinds.len() as u64 - mla_layers;
    let slot_bytes =
        mla_layers * mla_slot_bytes(model_cfg, mtp_steps) + kda_layers * kda_slot_bytes(model_cfg);
    let slots = recurrent_slot_count(config, model_cfg, mtp_steps)
        + prefix_snapshot_slots(config, slot_bytes);
    let state_bytes = slots * slot_bytes;

    // The runner allocates one indexer score buffer per stage; its size is capped by the budget
    // (the real size is smaller only for short contexts, which are unknown here). It is workspace,
    // so it sits in `activation_workspace_bytes`, where every post-load recount finds it.
    let workspace_bytes = generic.activation_workspace_bytes + INDEXER_SCORES_BUDGET_BYTES;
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
