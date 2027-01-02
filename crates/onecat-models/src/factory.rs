// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Model runner factory and load-time tensor hooks.

use std::path::Path;

use anyhow::{Result, bail};
use onecat_ops::Session;
use onecat_plan::{ModelConfig, ModelFamily, SM70ExecutionPlan};
use onecat_weights::WeightArena;

use crate::{
    DeepseekV41Rank, Gemma4Rank, GlmLoopRank, Inkling2Rank, LlamaQwenRank, Mistral5Rank,
    ModelRunner, MuseGlimmerRank, Qwen4MoeRank, Qwen35DenseRank, mistral5, qwen4_moe,
};

/// Starts optional rank-local sidecar prefetch (e.g., PLE n-gram page-cache warm-up)
/// prior to `WeightArena::load_rank` so host I/O overlaps with `.1cw` H2D loading.
/// `pinned_later`: host RAM the engine pins after the weights (`HostKvPlan::total_host_ram_bytes`).
pub fn start_rank_sidecar_prefetch(
    model_cfg: &ModelConfig,
    pack_dir: &Path,
    rank: usize,
    pinned_later: u64,
) {
    if rank == 0 && model_cfg.family == ModelFamily::Qwen4Moe {
        qwen4_moe::start_ple_prefetch_for_pack_dir(pack_dir, pinned_later);
    }
}

/// Which tensors of the weight arena the model copies while it loads and then gives back.
pub fn tensors_freed_after_load(model_cfg: &ModelConfig) -> fn(&str) -> bool {
    match model_cfg.family {
        ModelFamily::Mistral5 => mistral5::is_fused_at_load,
        _ => |_| false,
    }
}

/// Which replicated tensors the ranks may keep one copy of together: the blocks of a picture encoder
/// that copies each of them before it runs (`onecat_vision::VisionTower`).
pub fn tensors_kept_once(model_cfg: &ModelConfig) -> fn(&str) -> bool {
    match model_cfg.family {
        ModelFamily::Qwen4Moe | ModelFamily::Qwen35Dense => onecat_vision::is_tower_block_tensor,
        _ => |_| false,
    }
}

/// Instantiates the right rank model runner for the resolved `SM70ExecutionPlan`.
pub fn build_model_runner(
    sess: &Session,
    arena: WeightArena,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    rank: usize,
) -> Result<Box<dyn ModelRunner>> {
    match model_cfg.family {
        ModelFamily::Qwen35Dense => {
            if model_cfg.num_gdn_layers() == 0 {
                let runner = LlamaQwenRank::new(sess, arena, model_cfg, plan, rank)?;
                Ok(Box::new(runner))
            } else {
                let runner = Qwen35DenseRank::new(sess, arena, model_cfg, plan, rank)?;
                Ok(Box::new(runner))
            }
        }
        ModelFamily::Inkling2 => {
            let runner = Inkling2Rank::new(sess, arena, model_cfg, plan, rank)?;
            Ok(Box::new(runner))
        }
        ModelFamily::Qwen4Moe => {
            let runner = Qwen4MoeRank::new(sess, arena, model_cfg, plan, rank)?;
            Ok(Box::new(runner))
        }
        ModelFamily::DeepseekV41 => {
            let runner = DeepseekV41Rank::new(sess, arena, model_cfg, plan, rank)?;
            Ok(Box::new(runner))
        }
        ModelFamily::GlmLoop => {
            let runner = GlmLoopRank::new_with_pp(sess, arena, model_cfg, plan, rank, None)?;
            Ok(Box::new(runner))
        }
        ModelFamily::Glm5Next => {
            bail!("Glm5Next runs only as a pipeline stage (`--pp`), not as a single-process rank")
        }
        ModelFamily::Gemma4 => {
            let runner = Gemma4Rank::new(sess, arena, model_cfg, plan, rank)?;
            Ok(Box::new(runner))
        }
        ModelFamily::Mistral5 => {
            let runner = Mistral5Rank::new(sess, arena, model_cfg, plan, rank)?;
            Ok(Box::new(runner))
        }
        ModelFamily::MuseGlimmer => {
            let runner = MuseGlimmerRank::new(sess, arena, model_cfg, plan, rank)?;
            Ok(Box::new(runner))
        }
    }
}
