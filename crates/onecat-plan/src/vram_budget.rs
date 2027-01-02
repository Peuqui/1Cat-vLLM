// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Exact pre-load VRAM budgeting, VRAM-aware default concurrency, and
// tight-capacity startup diagnostics (pure Rust, zero FFI, zero unsafe).

use anyhow::{Context, Result, bail};
use onecat_ops::DeviceInfo;
use tracing::info;

use crate::accel::{OnecwPackProbe, SpecAccelPolicy, probe_onecw_pack, resolve_glm_drafter};
use crate::capacity::{
    VramBudget, blocks_for_context, native_context_tokens, requested_or_native_context,
};
use crate::config::{EngineConfig, KvCodecKind};
use crate::generic_budget::compute_generic_vram_budget;
use crate::glm_budget::{glm_max_batch, validate_glm_geometry};
use crate::lane::PrefillLanePlan;
use crate::lane_policy::LanePolicy;
use crate::mistral5_config::evaluate_mistral5_single;
use crate::model_config::{ModelConfig, ModelFamily, QuantScheme};
use crate::pp_stages::{PpStagePlan, StageCard, StageShare, plan_pp_stages};
use crate::qsa_index::QsaIndexMode;
use crate::qwen4_budget::evaluate_qwen4_single;

pub const DEFAULT_AUTO_MAX_CONCURRENCY: usize = 64;
const AUTO_CONCURRENCY_TIERS: [usize; 7] = [64, 32, 16, 8, 4, 2, 1];
pub(crate) const GIB: u64 = 1024 * 1024 * 1024;
pub(crate) const MIB: u64 = 1024 * 1024;
pub(crate) const TIGHT_POST_BASE_BYTES: u64 = 6 * GIB;
const MIN_128K_CTX: usize = 131_072;
/// Fewest KV blocks a plan accepts (`SM70ExecutionPlan::resolve` fails below it).
pub(crate) const MIN_PLANNED_KV_BLOCKS: usize = 16;

/// Prefix-state VRAM ratio and storage of the QSA index.
pub(crate) type CachePolicy = (f32, QsaIndexMode);

pub(crate) struct BudgetResolution {
    pub(crate) max_concurrency: usize,
    pub(crate) prefill_chunk: usize,
    pub(crate) vram: VramBudget,
    pub(crate) prefill_lane: PrefillLanePlan,
    pub(crate) prefix_gdn_slots_est: usize,
    pub(crate) auto_concurrency: bool,
    pub(crate) pp_stages: Option<PpStagePlan>,
}

#[derive(Clone)]
pub(crate) struct CandidateEval {
    pub(crate) max_concurrency: usize,
    pub(crate) prefill_chunk: usize,
    pub(crate) vram: VramBudget,
    pub(crate) prefill_lane: PrefillLanePlan,
    pub(crate) effective_kv_tokens: usize,
    pub(crate) prefix_gdn_slots: usize,
    pub(crate) pp_stages: Option<PpStagePlan>,
}

use crate::prefix_budget::compute_dynamic_prefix_gdn_slots_plan;

/// Resolves exact per-rank VRAM budget, Prefill Lane plan, `prefill_chunk`, and (when
/// `config.max_concurrency == 0`) a VRAM-aware default `max_concurrency`.
///
/// Explicit `config.max_concurrency > 0` is always honored verbatim; KV precision (`kv_codec`),
/// TP size, model context ceiling, and speculative draft mechanism are never silently altered.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_budget_and_concurrency(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    first_gpu: &DeviceInfo,
    lane_policy: LanePolicy,
    spec_budget: (SpecAccelPolicy, usize),
    cache_policy: CachePolicy,
    dcp_size: usize,
    total_vram_bytes: u64,
    free_vram_bytes: u64,
    stage_cards: &[StageCard],
) -> Result<BudgetResolution> {
    let pack_dir = if !config.pack_dir.as_os_str().is_empty() {
        config.pack_dir.as_path()
    } else {
        model_cfg.sources.pack_dir.as_path()
    };
    let pack_probe = probe_onecw_pack(pack_dir);
    if config.pp_size() > 1 {
        validate_pp_inputs(config, model_cfg, stage_cards)?;
    }

    if config.max_concurrency > 0 {
        let eval = evaluate_for_concurrency(
            config,
            model_cfg,
            first_gpu,
            lane_policy,
            spec_budget,
            cache_policy,
            dcp_size,
            total_vram_bytes,
            free_vram_bytes,
            pack_probe,
            stage_cards,
            config.max_concurrency,
        )?;
        return Ok(BudgetResolution {
            max_concurrency: eval.max_concurrency,
            prefill_chunk: eval.prefill_chunk,
            vram: eval.vram,
            prefill_lane: eval.prefill_lane,
            prefix_gdn_slots_est: eval.prefix_gdn_slots,
            auto_concurrency: false,
            pp_stages: eval.pp_stages,
        });
    }

    // Auto concurrency (`config.max_concurrency == 0`): probe reference `C=4` first to establish
    // the achievable context, GDN prefix snapshot, and Mini-PD tier on this host + kv_codec.
    let ref4 = evaluate_for_concurrency(
        config,
        model_cfg,
        first_gpu,
        lane_policy,
        spec_budget,
        cache_policy,
        dcp_size,
        total_vram_bytes,
        free_vram_bytes,
        pack_probe,
        stage_cards,
        4,
    )?;
    let native_ctx = requested_or_native_context(config.max_context, model_cfg);
    let target_ctx = if config.max_context > 0 {
        config.max_context
    } else if ref4.effective_kv_tokens >= native_ctx {
        native_ctx
    } else if ref4.effective_kv_tokens >= MIN_128K_CTX {
        MIN_128K_CTX
    } else {
        (ref4.effective_kv_tokens * 3) / 4
    };
    let is_hybrid_prefix = model_cfg.num_gdn_layers() > 0 && config.enable_prefix_cache;

    let mut chosen: Option<CandidateEval> = None;
    let mut best_fallback = ref4.clone();
    for &cand in &AUTO_CONCURRENCY_TIERS {
        let eval = if cand == 4 {
            ref4.clone()
        } else {
            evaluate_for_concurrency(
                config,
                model_cfg,
                first_gpu,
                lane_policy,
                spec_budget,
                cache_policy,
                dcp_size,
                total_vram_bytes,
                free_vram_bytes,
                pack_probe,
                stage_cards,
                cand,
            )?
        };
        if eval.vram.num_kv_blocks >= MIN_PLANNED_KV_BLOCKS
            && (best_fallback.vram.num_kv_blocks < MIN_PLANNED_KV_BLOCKS
                || eval.effective_kv_tokens > best_fallback.effective_kv_tokens
                || (eval.effective_kv_tokens == best_fallback.effective_kv_tokens
                    && eval.prefix_gdn_slots > best_fallback.prefix_gdn_slots))
        {
            best_fallback = eval.clone();
        }
        let ctx_ok = eval.vram.num_kv_blocks >= MIN_PLANNED_KV_BLOCKS
            && eval.effective_kv_tokens >= target_ctx;
        let prefix_ok = if !is_hybrid_prefix || ref4.prefix_gdn_slots == 0 {
            true
        } else {
            let min_prefix = if ref4.prefix_gdn_slots >= 4 {
                cand.clamp(4, 16)
            } else {
                ref4.prefix_gdn_slots
            };
            eval.prefix_gdn_slots >= min_prefix
        };
        let lane_ok = if cand > 16 && ref4.prefill_lane.enabled {
            let need_chunk_parity = model_cfg.num_experts >= 512;
            eval.prefill_lane.enabled
                && (!need_chunk_parity
                    || eval.prefill_lane.chunk_full >= ref4.prefill_lane.chunk_full)
        } else {
            true
        };
        let chunk_ok = cand <= 16 || eval.prefill_chunk >= ref4.prefill_chunk;
        if ctx_ok && prefix_ok && lane_ok && chunk_ok {
            chosen = Some(eval);
            break;
        }
    }
    let picked = chosen.unwrap_or(best_fallback);
    if picked.max_concurrency < DEFAULT_AUTO_MAX_CONCURRENCY {
        info!(
            resolved_max_concurrency = picked.max_concurrency,
            default_ceiling = DEFAULT_AUTO_MAX_CONCURRENCY,
            est_kv_tokens = picked.effective_kv_tokens,
            est_prefix_gdn_slots = picked.prefix_gdn_slots,
            kv_codec = config.kv_codec.as_str(),
            "auto-sized max_concurrency for host VRAM to preserve context and prefix snapshots (pass explicit --max-concurrency N to override)"
        );
    }
    Ok(BudgetResolution {
        max_concurrency: picked.max_concurrency,
        prefill_chunk: picked.prefill_chunk,
        vram: picked.vram,
        prefill_lane: picked.prefill_lane,
        prefix_gdn_slots_est: picked.prefix_gdn_slots,
        auto_concurrency: true,
        pp_stages: picked.pp_stages,
    })
}

#[allow(clippy::too_many_arguments)]
fn evaluate_for_concurrency(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    first_gpu: &DeviceInfo,
    lane_policy: LanePolicy,
    spec_budget: (SpecAccelPolicy, usize),
    cache_policy: CachePolicy,
    dcp_size: usize,
    total_vram_bytes: u64,
    free_vram_bytes: u64,
    pack_probe: Option<OnecwPackProbe>,
    stage_cards: &[StageCard],
    max_concurrency: usize,
) -> Result<CandidateEval> {
    let mut cfg = config.clone();
    cfg.max_concurrency = max_concurrency.max(1);
    let min_kv_blocks = if cfg.max_context > 0 {
        blocks_for_context(cfg.max_context, cfg.block_size)
    } else {
        512
    };
    let evaluate = |chunk: usize| {
        evaluate_single(
            &cfg,
            model_cfg,
            first_gpu,
            lane_policy,
            spec_budget,
            cache_policy,
            dcp_size,
            chunk,
            total_vram_bytes,
            free_vram_bytes,
            pack_probe,
            stage_cards,
        )
    };
    let mut resolved_chunk = cfg.prefill_chunk.max(1);
    let mut cur = evaluate(resolved_chunk)?;
    while cur.vram.num_kv_blocks < min_kv_blocks && resolved_chunk > 512 {
        let next_chunk = (resolved_chunk / 2).max(512);
        let cand = evaluate(next_chunk)?;
        // The heaviest pipeline stage can leave no context at two chunk sizes in a row and still
        // fit one at the next, so that does not end its ladder.
        let still_no_context = cfg.plans_by_stage(model_cfg.family)
            && cur.vram.num_kv_blocks < MIN_PLANNED_KV_BLOCKS
            && cand.vram.num_kv_blocks == cur.vram.num_kv_blocks;
        if cand.vram.num_kv_blocks > cur.vram.num_kv_blocks || still_no_context {
            resolved_chunk = next_chunk;
            cur = cand;
        } else {
            break;
        }
    }
    if cfg.plans_by_stage(model_cfg.family) && cfg.max_context == 0 {
        let native_ctx = native_context_tokens(model_cfg);
        cur = halve_chunk_for_stage_context(cur, resolved_chunk, native_ctx, evaluate)?;
    }
    Ok(cur)
}

/// A pipeline stage with an automatic context halves the prefill chunk on from `chunk`, where
/// `cur` was evaluated, while the context is below `native_ctx` and a halving adds at least 5 % to
/// it: context comes before prefill throughput, but not for a step that adds next to nothing.
fn halve_chunk_for_stage_context(
    mut cur: CandidateEval,
    mut chunk: usize,
    native_ctx: usize,
    evaluate: impl Fn(usize) -> Result<CandidateEval>,
) -> Result<CandidateEval> {
    let context = |eval: &CandidateEval| {
        if eval.vram.num_kv_blocks < MIN_PLANNED_KV_BLOCKS {
            0
        } else {
            eval.vram.kv_capacity_tokens.min(native_ctx)
        }
    };
    while context(&cur) > 0 && context(&cur) < native_ctx && chunk > 512 {
        chunk = (chunk / 2).max(512);
        let cand = evaluate(chunk)?;
        if context(&cand) * 20 < context(&cur) * 21 {
            break;
        }
        cur = cand;
    }
    Ok(cur)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_single(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    first_gpu: &DeviceInfo,
    lane_policy: LanePolicy,
    spec_budget: (SpecAccelPolicy, usize),
    cache_policy: CachePolicy,
    dcp_size: usize,
    prefill_chunk: usize,
    total_vram_bytes: u64,
    free_vram_bytes: u64,
    pack_probe: Option<OnecwPackProbe>,
    stage_cards: &[StageCard],
) -> Result<CandidateEval> {
    if model_cfg.family == ModelFamily::Qwen4Moe {
        return Ok(evaluate_qwen4_single(
            config,
            model_cfg,
            first_gpu,
            lane_policy,
            spec_budget,
            cache_policy,
            dcp_size,
            prefill_chunk,
            total_vram_bytes,
            free_vram_bytes,
            pack_probe,
        ));
    }
    if model_cfg.family == ModelFamily::Mistral5 {
        let hw = (first_gpu, lane_policy, total_vram_bytes, free_vram_bytes);
        let args = (spec_budget.0, spec_budget.1, dcp_size, prefill_chunk);
        return Ok(evaluate_mistral5_single(
            config,
            model_cfg,
            hw,
            args,
            pack_probe,
            cache_policy.0,
        ));
    }
    // GLM-5.3 has one budget, the one of its pipeline stages; the generic estimate below knows
    // none of its layers and would answer with numbers that mean nothing.
    if model_cfg.family == ModelFamily::Glm5Next && config.pp_size() <= 1 {
        bail!(
            "GLM-5.3 is planned as pipeline stages (--pp N, or --stage-tp with the cards of every \
             stage); a plan without stages has no GLM budget"
        );
    }
    let (prefix_ratio, _) = cache_policy;
    let (vram, non_gdn_prefix_slots, pp_stages) = if config.plans_by_stage(model_cfg.family) {
        // The drafter of a speculating GLM run: the planner budgets it on the stages it touches,
        // and plans no speculation it cannot budget.
        let drafter = (model_cfg.family == ModelFamily::Glm5Next && spec_budget.1 > 0)
            .then(|| {
                resolve_glm_drafter(config, model_cfg)?.with_context(|| {
                    format!(
                        "speculation is on ({} draft tokens) but there is no GLM-5.3 drafter pack \
                         with a complete DFlash2 geometry to budget: a stage takes it from \
                         --dflash2-dir, from the `dflash2` sidecar inside or beside its pack, or \
                         from ONECAT_DSPARK_DIR. Give one of them, or pass --mtp-steps 0",
                        spec_budget.1
                    )
                })
            })
            .transpose()?;
        let run_drafter = drafter
            .as_ref()
            .map(|drafter| drafter.for_run(glm_max_batch(config.max_concurrency), spec_budget.1))
            .transpose()?;
        let (plan, sizing, prefix_slots) = plan_pp_stages(
            config,
            model_cfg,
            spec_budget,
            run_drafter,
            dcp_size,
            prefill_chunk,
            prefix_ratio,
            pack_probe,
            stage_cards,
        )?;
        (sizing, prefix_slots, Some(plan))
    } else {
        let (vram, prefix_slots) = compute_generic_vram_budget(
            config,
            model_cfg,
            spec_budget,
            dcp_size,
            prefill_chunk,
            StageShare::whole(model_cfg),
            total_vram_bytes,
            free_vram_bytes,
            pack_probe,
            prefix_ratio,
        );
        (vram, prefix_slots, None)
    };
    let prefill_lane = lane_policy.resolve(
        config,
        first_gpu,
        model_cfg,
        prefill_chunk,
        vram.kv_cache_bytes,
    );
    // For Qwen35Dense hybrid models, `Qwen35DenseRank` deducts `prefill_lane` and dynamic prefix
    // GDN slots from `plan.vram.kv_cache_bytes` at load time. Mirror that deduction ONLY in the
    // internal feasibility metrics without double-subtracting from `VramBudget.kv_cache_bytes`.
    let (effective_kv_tokens, prefix_gdn_slots) = if model_cfg.num_gdn_layers() > 0 {
        let lane_res = if prefill_lane.enabled {
            prefill_lane.estimated_vram_reserve_bytes as u64
        } else {
            0
        };
        let gdn_slot = gdn_slot_bytes_per_rank(model_cfg, config.tp_size());
        let lane_extra_gdn = if prefill_lane.enabled {
            (prefill_lane.max_concurrent_jobs as u64).saturating_mul(gdn_slot)
        } else {
            0
        };
        let free_after_lane = vram
            .kv_cache_bytes
            .saturating_sub(lane_res.saturating_add(lane_extra_gdn));
        let min_kv = target_min_kv_bytes(config, model_cfg, vram.kv_block_bytes, free_after_lane);
        let (slots, prefix_bytes) = compute_dynamic_prefix_gdn_slots_plan(
            config.enable_prefix_cache,
            model_cfg.num_gdn_layers(),
            gdn_slot,
            free_after_lane,
            config.max_concurrency,
            min_kv,
            prefix_ratio,
        );
        let avail_kv = free_after_lane.saturating_sub(prefix_bytes);
        let blks = avail_kv.checked_div(vram.kv_block_bytes).unwrap_or(0) as usize;
        (
            blks.saturating_sub(1).saturating_mul(config.block_size),
            slots,
        )
    } else {
        (vram.kv_capacity_tokens, non_gdn_prefix_slots)
    };
    Ok(CandidateEval {
        max_concurrency: config.max_concurrency,
        prefill_chunk,
        vram,
        prefill_lane,
        effective_kv_tokens,
        prefix_gdn_slots,
        pp_stages,
    })
}

/// A pipeline plan needs one card per stage and at least one layer per stage.
fn validate_pp_inputs(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    stage_cards: &[StageCard],
) -> Result<()> {
    if stage_cards.len() != config.pp_size() {
        bail!(
            "pipeline plan needs one card per stage ({}), got {}",
            config.pp_size(),
            stage_cards.len()
        );
    }
    if model_cfg.num_hidden_layers < config.pp_size() {
        bail!(
            "{} layers cannot fill {} pipeline stages",
            model_cfg.num_hidden_layers,
            config.pp_size()
        );
    }
    if model_cfg.family == ModelFamily::Glm5Next {
        validate_glm_geometry(model_cfg, config.block_size)?;
    }
    Ok(())
}

pub(crate) fn target_min_kv_bytes(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    kv_block_bytes: u64,
    free_after_base: u64,
) -> u64 {
    let blk = config.block_size.max(1);
    let native_ctx = requested_or_native_context(config.max_context, model_cfg);
    let min_native = (blocks_for_context(native_ctx, blk) as u64).saturating_mul(kv_block_bytes);
    if config.max_context > 0 || free_after_base >= min_native {
        return min_native;
    }
    let min_128k = (blocks_for_context(MIN_128K_CTX, blk) as u64).saturating_mul(kv_block_bytes);
    if free_after_base >= min_128k {
        min_128k
    } else {
        min_native
    }
}

pub(crate) fn gdn_slot_bytes_per_rank(model_cfg: &ModelConfig, tp_size: usize) -> u64 {
    let tp = tp_size.max(1) as u64;
    let local_qkv = (model_cfg.gdn_qkv_dim() as u64) / tp;
    let local_v_heads = (model_cfg.linear_num_value_heads as u64) / tp;
    let conv_per_slot = local_qkv * (model_cfg.linear_conv_kernel_dim.saturating_sub(1) as u64) * 2;
    let ssm_per_slot = local_v_heads
        * (model_cfg.linear_key_head_dim as u64)
        * (model_cfg.linear_value_head_dim as u64)
        * 4;
    (model_cfg.num_gdn_layers() as u64).saturating_mul(conv_per_slot + ssm_per_slot)
}

pub(crate) fn estimate_dcp_scratch_bytes(
    tp_size: usize,
    dcp_size: usize,
    max_tokens: usize,
    local_q: usize,
    head_dim: usize,
) -> u64 {
    if dcp_size <= 1 {
        return 0;
    }
    let mt = max_tokens as u64;
    let lq = local_q as u64;
    let q_slice = mt * lq * (head_dim as u64) * 2;
    let slot_bytes = (q_slice + mt * lq * 4).next_multiple_of(16);
    let send_bytes = if dcp_size == 2 {
        slot_bytes
    } else {
        (dcp_size as u64) * slot_bytes
    };
    (tp_size as u64) * (q_slice + send_bytes) + (dcp_size as u64) * slot_bytes + mt * 4
}

pub(crate) fn bytes_per_linear_param(model_cfg: &ModelConfig) -> f64 {
    let bits_or = |fallback: f64| {
        if model_cfg.quant_bits_per_weight > 0.0 {
            (model_cfg.quant_bits_per_weight as f64) / 8.0
        } else {
            fallback
        }
    };
    match model_cfg.quant_scheme {
        QuantScheme::Nvfp4 | QuantScheme::Mxfp4 => 0.5625_f64,
        QuantScheme::Awq | QuantScheme::Gptq | QuantScheme::W4A16 | QuantScheme::GgufNative => {
            bits_or(0.5625_f64)
        }
        QuantScheme::W8A16 => bits_or(1.03125_f64),
        QuantScheme::Fp8Block => 1.02_f64,
        QuantScheme::Fp16 => 2.0_f64,
    }
}

/// Formats an actionable startup warning when a tight VRAM configuration leaves zero GDN prefix
/// snapshot slots, clamps `effective_max_context` below the model's native limit, or restricts
/// `warm_prefix_streams` below an explicit `--max-concurrency`.
#[allow(clippy::too_many_arguments)]
pub fn format_tight_capacity_warning(
    has_gdn: bool,
    enable_prefix_cache: bool,
    explicit_max_concurrency: bool,
    configured_max_concurrency: usize,
    requested_max_context: usize,
    native_max_context: usize,
    effective_max_context: usize,
    prefix_gdn_slots: usize,
    kv_codec: KvCodecKind,
) -> Option<String> {
    let kv_hint = if kv_codec == KvCodecKind::Fp16 {
        " or `--kv-codec int8`"
    } else {
        ""
    };
    let conc_hint = if configured_max_concurrency > 16 {
        "omit `--max-concurrency` for VRAM-aware auto, pass `--max-concurrency 16` (or `4`)"
    } else if configured_max_concurrency > 4 {
        "pass `--max-concurrency 4`"
    } else {
        "lower `--max-context`"
    };
    if has_gdn && enable_prefix_cache && prefix_gdn_slots == 0 {
        return Some(format!(
            "tight VRAM at max_concurrency={configured_max_concurrency} (kv_codec={}) left 0 GDN prefix snapshot slots (effective_max_ctx={effective_max_context}/{native_max_context}); same-document prefix cache hits will be 0. Fix: {conc_hint}{kv_hint}.",
            kv_codec.as_str(),
        ));
    }
    if requested_max_context == 0
        && native_max_context > 0
        && effective_max_context < native_max_context
    {
        return Some(format!(
            "effective_max_context={effective_max_context} is clamped below model native {native_max_context} at max_concurrency={configured_max_concurrency} (kv_codec={}). Fix: {conc_hint}{kv_hint}.",
            kv_codec.as_str(),
        ));
    }
    if has_gdn
        && enable_prefix_cache
        && explicit_max_concurrency
        && prefix_gdn_slots < configured_max_concurrency
    {
        return Some(format!(
            "warm_prefix_streams={prefix_gdn_slots} is below explicit --max-concurrency {configured_max_concurrency} (limited by GDN prefix snapshot VRAM, kv_codec={}). For full warm-stream coverage: {conc_hint}{kv_hint}.",
            kv_codec.as_str(),
        ));
    }
    None
}

#[cfg(test)]
#[path = "vram_budget_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "vram_budget_chunk_tests.rs"]
mod chunk_tests;
