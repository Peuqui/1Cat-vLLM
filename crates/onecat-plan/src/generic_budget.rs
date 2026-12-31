// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Per-rank VRAM budget of the non-Qwen4 model families (pure Rust).

use crate::accel::OnecwPackProbe;
use crate::accel::SpecAccelPolicy;
use crate::capacity::{VramBudget, extra_mtp_kv_layers};
use crate::config::EngineConfig;
use crate::model_config::{ModelConfig, ModelFamily};
use crate::pp_stages::{StageShare, deepseek_v41_comp_rows_per_block};
use crate::vram_budget::{
    GIB, MIB, bytes_per_linear_param, estimate_dcp_scratch_bytes, gdn_slot_bytes_per_rank,
    target_min_kv_bytes,
};

impl ModelConfig {
    /// Bytes of the FP16 token embedding table, `[vocab_size, hidden_size]`.
    pub fn embedding_bytes(&self) -> u64 {
        (self.vocab_size * self.hidden_size * 2) as u64
    }
}

/// Tokens of one speculative verify step over `sequences` sequences: each carries its anchor token
/// and `mtp_steps` drafts. The one formula the planners and the runners size the step scratch and
/// the logit rows with.
pub fn verify_step_tokens(sequences: usize, mtp_steps: usize) -> usize {
    sequences * (1 + mtp_steps)
}

/// Most snapshot slots of the recurrent state the GDN estimates (here and for Qwen4) and GLM (up
/// to its floor of one slot per sequence) plan for the prefix cache. Each slot anchors one
/// conversation's replay point or one shared prefix (a system prompt), so the useful count follows
/// the conversations that alternate, a handful, not the memory left over. The states sized by
/// `compute_unified_prefix_state_slots` have their own ceilings.
pub(crate) const MAX_PREFIX_SNAPSHOT_SLOTS: usize = 16;

/// Most snapshot slots a `HybridGdnPool` holds, the hard limit of its slot count whatever budget it
/// is given. The planner's own cap above is a default and only the GLM floor of one slot per
/// sequence may exceed it, so that floor has to stay within this limit.
pub const MAX_PREFIX_POOL_SLOTS: usize = 256;

const _: () = assert!(MAX_PREFIX_SNAPSHOT_SLOTS <= MAX_PREFIX_POOL_SLOTS);

/// Preserved deterministic VRAM budget for non-Qwen4 model families (`Qwen35Dense`,
/// `DeepseekV41`, `Inkling2`, `Gemma4`, `Llama/Qwen2/Qwen3`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_generic_vram_budget(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    spec_budget: (SpecAccelPolicy, usize),
    dcp_size: usize,
    prefill_chunk: usize,
    share: StageShare,
    total_vram_bytes: u64,
    free_vram_bytes: u64,
    pack_probe: Option<OnecwPackProbe>,
    prefix_ratio: f32,
) -> (VramBudget, usize) {
    let (_spec_policy, mtp_steps) = spec_budget;
    let requested_bytes = ((total_vram_bytes as f64) * f64::from(config.gpu_memory_util)) as u64;
    let usable_vram_bytes = requested_bytes.min(free_vram_bytes);
    let bpe = bytes_per_linear_param(model_cfg);

    let tp = config.tp_size() as f64;
    let h = model_cfg.hidden_size as f64;
    let embed_and_lm_bytes = stage_embed_head_bytes(
        model_cfg,
        config.tp_size(),
        share,
        config.host_memory.embed_on_host,
    );

    let n_gdn = model_cfg.num_gdn_layers() as f64;
    let n_full = model_cfg.num_full_attention_layers() as f64;
    let gdn_params_per_layer = h
        * ((model_cfg.gdn_qkv_dim()
            + model_cfg.gdn_v_dim()
            + 2 * model_cfg.linear_num_value_heads
            + model_cfg.gdn_v_dim()) as f64);
    let q_mult = if model_cfg.attn_output_gate { 2.0 } else { 1.0 };
    let full_q_dim = (model_cfg.num_attention_heads * model_cfg.head_dim) as f64;
    let full_kv_dim = (model_cfg.num_key_value_heads * model_cfg.head_dim) as f64;
    let full_params_per_layer = h * (q_mult * full_q_dim + 2.0 * full_kv_dim + full_q_dim);
    let mlp_params_per_layer = if model_cfg.num_experts > 0 {
        (model_cfg.num_experts as f64) * 3.0 * h * (model_cfg.moe_intermediate_size as f64)
            + 3.0 * h * (model_cfg.shared_expert_intermediate_size as f64)
    } else {
        3.0 * h * (model_cfg.intermediate_size as f64)
    };
    let total_linear_params = n_gdn * gdn_params_per_layer
        + n_full * full_params_per_layer
        + (model_cfg.num_hidden_layers as f64) * mlp_params_per_layer;
    let layer_fraction = share.num_layers as f64 / model_cfg.num_hidden_layers as f64;
    let sharded_linear_bytes = (total_linear_params * layer_fraction / tp) * bpe;

    // Only the last stage loads the drafter.
    let mtp_weight_bytes = if mtp_steps > 0 && share.is_last {
        if model_cfg.family == ModelFamily::DeepseekV41 {
            2.0 * (GIB as f64)
        } else if model_cfg.family == ModelFamily::Inkling2 {
            let n_mtp = model_cfg.mtp_num_hidden_layers.max(1) as f64;
            let dense_mlp =
                3.0 * h * (model_cfg.intermediate_size.max(model_cfg.hidden_size * 4) as f64);
            ((n_mtp * (full_params_per_layer + dense_mlp) / tp) * 2.0) + (0.6 * (GIB as f64))
        } else {
            let mtp_fc_params = 2.0 * h * h;
            ((mtp_fc_params + full_params_per_layer + mlp_params_per_layer) / tp) * 2.0
        }
    } else {
        0.0
    };
    let aux_vision_ple_bytes = if model_cfg.family == ModelFamily::Gemma4 {
        let ple_bytes = if model_cfg.num_experts == 0 && model_cfg.hidden_size <= 2560 {
            (model_cfg.vocab_size as f64) * (model_cfg.num_hidden_layers as f64) * 256.0 * 2.0
        } else {
            0.0
        };
        ple_bytes + (1.5 * (GIB as f64))
    } else if model_cfg.family == ModelFamily::Inkling2 && model_cfg.loop_extra_kv_layers > 0 {
        1.5 * (GIB as f64)
    } else {
        0.0
    };
    let estimated_weights_bytes = if model_cfg.family == ModelFamily::GlmLoop {
        model_cfg
            .glm_loop
            .resolve_stage_weights_bytes(model_cfg, config, pack_probe, mtp_steps > 0)
    } else if let Some(p) = pack_probe.filter(|p| p.matches_pp_stage(config)) {
        let in_host = embedding_in_host(model_cfg, share, config.host_memory.embed_on_host);
        let left_out = if in_host { p.embed_bytes } else { 0 };
        let base = p
            .arena_bytes
            .saturating_sub(left_out)
            .saturating_add(p.vision_sidecar_bytes);
        if p.needs_pp_external_mtp(config, mtp_steps) {
            base.saturating_add(mtp_weight_bytes.ceil() as u64)
        } else {
            base
        }
    } else {
        ((embed_and_lm_bytes + sharded_linear_bytes + mtp_weight_bytes + aux_vision_ple_bytes)
            * 1.03)
            .ceil() as u64
    };

    let max_tokens = prefill_chunk.max(config.max_concurrency).max(256) as u64;
    let inter_local = (model_cfg.intermediate_size / config.tp_size()).max(1024) as u64;
    let h_u64 = model_cfg.hidden_size as u64;
    let act_buffers = max_tokens * (8 * h_u64 + 4 * inter_local) * 2;
    let logits_bytes = (config.max_concurrency.max(16) as u64) * (model_cfg.vocab_size as u64) * 4;
    let largest_w_fp16 = (2 * inter_local).max(h_u64) * h_u64 * 2;
    let prefill_fused_gu_ws = largest_w_fp16
        .saturating_add(max_tokens * (2 * inter_local) * 2)
        .min(256 * MIB);
    let gdn_wy_ws = if model_cfg.num_gdn_layers() > 0 {
        let k_h = (model_cfg.linear_num_key_heads / config.tp_size()).max(1) as u64;
        let v_h = (model_cfg.linear_num_value_heads / config.tp_size()).max(1) as u64;
        max_tokens.saturating_mul(k_h * 512 + v_h * 1160)
    } else {
        0
    };
    let dequant_workspace: u64 = (256 * MIB).max(
        prefill_fused_gu_ws
            .max(gdn_wy_ws)
            .max(largest_w_fp16 / 2)
            .saturating_add(4 * MIB),
    );
    let cuda_runtime_overhead: u64 = match model_cfg.family {
        ModelFamily::MuseGlimmer if mtp_steps > 0 && config.enable_cudagraph => 384 * MIB,
        ModelFamily::MuseGlimmer => 256 * MIB,
        _ => 512 * MIB,
    };
    let local_q = (model_cfg.num_attention_heads / config.tp_size()).max(1);
    let dcp_scratch_bytes = estimate_dcp_scratch_bytes(
        config.tp_size(),
        dcp_size,
        max_tokens as usize,
        local_q,
        model_cfg.head_dim,
    );
    let native_ctx = crate::capacity::native_context_tokens(model_cfg);
    let family_aux_bytes = |ctx_tokens: usize| -> u64 {
        crate::glimmer_budget::family_aux_headroom_bytes(
            model_cfg, config, pack_probe, mtp_steps, max_tokens, ctx_tokens,
        )
    };
    let ctx_est0 = 4096usize;
    let base_act_bytes = if model_cfg.family == ModelFamily::GlmLoop {
        model_cfg
            .glm_loop
            .estimate_scratch_bytes(model_cfg, config, dcp_size, max_tokens, mtp_steps)
    } else {
        act_buffers + logits_bytes + dequant_workspace + cuda_runtime_overhead + dcp_scratch_bytes
    };
    let activation_workspace_bytes = base_act_bytes.saturating_add(family_aux_bytes(ctx_est0));

    let gdn_replay = mtp_steps > 0
        && mtp_steps < 8
        && model_cfg.linear_key_head_dim == 128
        && model_cfg.linear_value_head_dim == 128
        && model_cfg.linear_conv_kernel_dim == 4;
    let mtp_gdn_slots = if mtp_steps > 0 && !gdn_replay {
        (config.max_concurrency.clamp(1, 16) * (mtp_steps + 2) + 4) as u64
    } else {
        0
    };
    let gdn_slots = ((config.max_concurrency + 4) as u64).max(mtp_gdn_slots) + 1;
    let local_qkv = (model_cfg.gdn_qkv_dim() / config.tp_size()) as u64;
    let local_k_heads = (model_cfg.linear_num_key_heads / config.tp_size()) as u64;
    let local_v_heads = (model_cfg.linear_num_value_heads / config.tp_size()) as u64;
    let gdn_slot_bytes = gdn_slot_bytes_per_rank(model_cfg, config.tp_size());
    let gdn_prefix_slots = if config.enable_prefix_cache && gdn_slot_bytes > 0 {
        ((384 * MIB) / gdn_slot_bytes).min(MAX_PREFIX_SNAPSHOT_SLOTS as u64)
    } else {
        0
    };
    let gdn_replay_bytes = if gdn_replay && model_cfg.num_gdn_layers() > 0 {
        let spec_b = config.max_concurrency.clamp(1, 16) as u64;
        let per_layer =
            2 * spec_b * 8 * (local_k_heads * 512 + local_v_heads * 520 + local_qkv * 2);
        (model_cfg.num_gdn_layers() as u64) * per_layer
    } else {
        0
    };
    let gdn_state_bytes = (gdn_slots + gdn_prefix_slots) * gdn_slot_bytes + gdn_replay_bytes;

    let reserved = estimated_weights_bytes
        .saturating_add(activation_workspace_bytes)
        .saturating_add(gdn_state_bytes);
    let kv_cache_bytes = usable_vram_bytes.saturating_sub(reserved);

    let df_kv = pack_probe.and_then(|p| p.df_kv_geom);
    let mtp_kv_layers = extra_mtp_kv_layers(model_cfg, mtp_steps, config.tp_size(), df_kv);
    let local_full_layers = share.kv_layers(model_cfg);
    let full_layers = (local_full_layers as u64 + mtp_kv_layers).max(1);
    let local_kv_heads = (model_cfg.num_key_value_heads / config.tp_size()).max(1) as u64;
    let head_dim = model_cfg.head_dim as u64;
    let block_size = config.block_size as u64;
    let kv_block_bytes_per_layer = config.kv_codec.bytes_per_block(
        block_size as usize,
        local_kv_heads as usize,
        head_dim as usize,
    ) as u64;
    let dcp_div = dcp_size.max(1) as u64;
    let (eff_kv_bytes, swa_fixed_bytes, kv_block_bytes, non_gdn_prefix_slots) = if matches!(
        model_cfg.family,
        ModelFamily::DeepseekV41 | ModelFamily::GlmLoop
    ) {
        let (bpb, slot_bytes) = if model_cfg.family == ModelFamily::GlmLoop {
            model_cfg.glm_loop.kv_budget_terms(
                model_cfg.num_hidden_layers,
                config.pp_size(),
                block_size,
                dcp_div,
            )
        } else {
            // Per-64-group symmetric INT8 compressed KV (512B + 32B scales = 544B/row) +
            // INT8 indexer K (128B + 8B scales = 136B/row) = 680B/comp_row, sharded across DCP.
            // The 128-token FP16 sliding window lives in a fixed ~185 MiB ring (0
            // bytes/KV-block). A stage owns the compressed caches of the KV sources inside its
            // layers plus the one its first layer imports; a single stage holds 2.5
            // comp_rows/token (3x ratio-2 + 1x ratio-1).
            let comp_rows_per_block = deepseek_v41_comp_rows_per_block(share, block_size);
            (
                (comp_rows_per_block * 680).div_ceil(dcp_div),
                (share.num_layers as u64).saturating_mul(144 * 512 * 2 + 2 * 512 * 4),
            )
        };
        let min_kv = target_min_kv_bytes(config, model_cfg, bpb, kv_cache_bytes);
        let (slots, _) = crate::state_pool_budget::compute_unified_prefix_state_slots(
            config.enable_prefix_cache,
            slot_bytes,
            kv_cache_bytes,
            config.max_concurrency.clamp(1, 64),
            min_kv,
            prefix_ratio,
        );
        (kv_cache_bytes, 0u64, bpb, slots)
    } else if model_cfg.family == ModelFamily::Inkling2 && local_full_layers > 8 {
        let global_main = (local_full_layers / 6).max(1);
        let swa_main = local_full_layers.saturating_sub(global_main);
        let global_mtp = usize::from(mtp_steps > 0);
        let swa_mtp = if mtp_steps > 0 {
            (mtp_kv_layers as usize).saturating_sub(1)
        } else {
            0
        };
        let max_swa_window = if mtp_steps > 0 { 1032 } else { 1024 };
        let max_batch = config.max_concurrency.clamp(1, 64);
        let chunk_eff = prefill_chunk.max(mtp_steps + 1);
        let base_layout = crate::Inkling2CacheLayout::resolve(
            global_main,
            swa_main,
            global_mtp,
            swa_mtp,
            config.kv_codec,
            config.block_size,
            local_kv_heads as usize,
            head_dim as usize,
            max_swa_window,
            chunk_eff,
            max_batch,
            0,
        );
        let extra_scratch = (if mtp_steps > 0 { 640 } else { 256 }
            + if model_cfg.loop_extra_kv_layers > 0 {
                192
            } else {
                0
            })
            * MIB;
        let free_after_rings = kv_cache_bytes.saturating_sub(
            (base_layout.total_swa_fixed_bytes as u64).saturating_add(extra_scratch),
        );
        let global_bpb = (base_layout.total_global_bytes_per_block as u64).max(1);
        let min_kv = target_min_kv_bytes(config, model_cfg, global_bpb, free_after_rings);
        let aux_bpb = crate::Inkling2CacheLayout::bytes_per_block_per_visit(
            config.block_size,
            local_kv_heads as usize,
            head_dim as usize,
            base_layout.aux_codec,
        ) as u64;
        let slot_bytes = ((swa_main + swa_mtp) as u64)
            .saturating_mul(base_layout.tail_blocks as u64)
            .saturating_mul(aux_bpb)
            .saturating_add(4 * MIB);
        let (num_prefix_slots, _) = crate::state_pool_budget::compute_unified_prefix_state_slots(
            config.enable_prefix_cache,
            slot_bytes,
            free_after_rings,
            max_batch,
            min_kv,
            prefix_ratio,
        );
        let layout = crate::Inkling2CacheLayout::resolve(
            global_main,
            swa_main,
            global_mtp,
            swa_mtp,
            config.kv_codec,
            config.block_size,
            local_kv_heads as usize,
            head_dim as usize,
            max_swa_window,
            chunk_eff,
            max_batch,
            num_prefix_slots,
        );
        let swa_fixed = layout.total_swa_fixed_bytes as u64;
        let fixed_reserve = swa_fixed.saturating_add(extra_scratch);
        (
            kv_cache_bytes.saturating_sub(fixed_reserve),
            fixed_reserve,
            (layout.total_global_bytes_per_block as u64).max(1),
            num_prefix_slots,
        )
    } else if let Some(split) = crate::glimmer_budget::ring_split(
        model_cfg,
        config,
        mtp_kv_layers,
        prefill_chunk.max(mtp_steps + 1),
        kv_cache_bytes,
        prefix_ratio,
    ) {
        (
            split.eff_kv_bytes,
            split.swa_fixed_bytes,
            split.kv_block_bytes,
            split.prefix_slots,
        )
    } else {
        (
            kv_cache_bytes,
            0u64,
            full_layers * kv_block_bytes_per_layer,
            0usize,
        )
    };
    // Monotonic fixed-point on context-proportional RoPE tables: compute the physically
    // achievable ceiling `c_lo = kv_cap(c_hi)` independent of `config.max_context` (bounded by
    // `max_rope_ctx = native_ctx.max(1_048_576)` so huge `--max-context` requests still reach
    // `validate_requested_max_context`, and `cap` vs `cap + 1` stays strictly monotonic across
    // `strict_plan` and `--no-strict`).
    let kv_blocks_for_ctx = |ctx: usize| -> (usize, u64) {
        let extra = family_aux_bytes(ctx).saturating_sub(family_aux_bytes(ctx_est0));
        let blks = eff_kv_bytes
            .saturating_sub(extra)
            .checked_div(kv_block_bytes)
            .unwrap_or(0) as usize;
        (blks, extra)
    };
    let cap_of = |blks: usize| blks.saturating_sub(1).saturating_mul(config.block_size);
    let c_hi = cap_of(kv_blocks_for_ctx(ctx_est0).0)
        .min(native_ctx.max(1_048_576))
        .max(config.block_size);
    let c_lo = cap_of(kv_blocks_for_ctx(c_hi).0);
    // A pipeline stage holds few KV rows per token for the size of its RoPE table, so the fixed point
    // above can land on a table it cannot hold although a smaller one fits. A stage therefore sizes
    // its table for the request when that fits, and otherwise for the largest context that fits
    // next to its own table, below the request. The whole model keeps the fixed point.
    let whole_model = share.num_layers == model_cfg.num_hidden_layers;
    let fits = |ctx: usize| cap_of(kv_blocks_for_ctx(ctx).0) >= ctx;
    let refused = !whole_model && config.max_context > 0 && !fits(config.max_context);
    // A longer table never leaves more KV, so `fits` holds up to one context and fails beyond it.
    let largest_fitting = |limit: usize| {
        let (mut low, mut high) = (0, limit / config.block_size);
        while low < high {
            let mid = (low + high).div_ceil(2);
            if fits(mid * config.block_size) {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        low * config.block_size
    };
    let fitted = !whole_model && (config.max_context == 0 || refused);
    let fit_limit = native_ctx.min(c_hi);
    let rope_ctx = if fitted {
        largest_fitting(fit_limit)
    } else if !whole_model {
        config.max_context
    } else {
        match config.max_context {
            0 => native_ctx.min(c_hi),
            req if req <= c_lo => req,
            _ => c_hi,
        }
    }
    .max(config.block_size);
    let (blocks, extra_rope) = kv_blocks_for_ctx(rope_ctx);
    // Where the table bounds the context, the pool counts no more than that context: the plan
    // reports its capacity as the context, and a request for exactly that context must fit again.
    let num_kv_blocks = if fitted && rope_ctx < fit_limit {
        blocks.min(rope_ctx / config.block_size + 1)
    } else if refused {
        blocks.min((config.max_context - 1) / config.block_size + 1)
    } else {
        blocks
    };
    let kv_capacity_tokens = cap_of(num_kv_blocks);
    let final_act_bytes = activation_workspace_bytes.saturating_add(extra_rope);

    (
        VramBudget {
            total_vram_bytes,
            usable_vram_bytes,
            estimated_weights_bytes,
            activation_workspace_bytes: final_act_bytes,
            gdn_state_bytes,
            kv_cache_bytes: (num_kv_blocks as u64)
                .saturating_mul(kv_block_bytes)
                .saturating_add(swa_fixed_bytes),
            kv_block_bytes,
            num_kv_blocks,
            kv_capacity_tokens,
        },
        non_gdn_prefix_slots,
    )
}

/// Whether the embedding table of this stage sits in host RAM: the first stage's with
/// `embed_on_host`, unless the stage also holds the tied head, which reads it every step.
fn embedding_in_host(model_cfg: &ModelConfig, share: StageShare, embed_on_host: bool) -> bool {
    embed_on_host && share.is_first && !(model_cfg.tie_word_embeddings && share.is_last)
}

/// Embedding and LM head VRAM bytes a stage holds. The embedding sits on the first stage and the
/// head on the last; a tied head is the embedding matrix again, so a last stage that is not also
/// the first pays for its own copy. With `embed_on_host` the first stage's embedding lives in host
/// RAM and costs no VRAM ([`embedding_in_host`]).
pub(crate) fn stage_embed_head_bytes(
    model_cfg: &ModelConfig,
    tp_size: usize,
    share: StageShare,
    embed_on_host: bool,
) -> f64 {
    let vocab_bytes = model_cfg.embedding_bytes() as f64;
    let lm_head_bytes = if model_cfg.tie_word_embeddings {
        0.0
    } else if tp_size > 1 && model_cfg.vocab_size.is_multiple_of(tp_size) {
        vocab_bytes / tp_size as f64
    } else {
        vocab_bytes
    };
    let embed = if share.is_first && !embedding_in_host(model_cfg, share, embed_on_host) {
        vocab_bytes
    } else {
        0.0
    };
    let head = match (model_cfg.tie_word_embeddings, share.is_first, share.is_last) {
        (_, _, false) | (true, true, true) => 0.0,
        (true, false, true) => vocab_bytes,
        (false, _, true) => lm_head_bytes,
    };
    embed + head
}
