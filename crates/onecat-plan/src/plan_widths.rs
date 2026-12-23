// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Whether the model divides over the cards of every pipeline stage.

use anyhow::{Result, anyhow, bail};

use crate::config::EngineConfig;
use crate::model_config::ModelConfig;

/// Fails unless every stage width can shard the model. For stages of different widths the error
/// names the first stage that cannot.
pub(super) fn check_stage_widths(config: &EngineConfig, model_cfg: &ModelConfig) -> Result<()> {
    if let Some(tp) = config.stage_layout.uniform_width() {
        return check_tp_width(model_cfg, tp);
    }
    for (stage, &tp) in config.stage_layout.widths().iter().enumerate() {
        check_tp_width(model_cfg, tp)
            .map_err(|err| anyhow!("pipeline stage {stage} (TP{tp}): {err}"))?;
    }
    Ok(())
}

/// Fails unless a stage of `tp` cards can shard the model: attention heads, KV heads (or their
/// replication), GDN heads and the dense intermediate size must divide by `tp`.
fn check_tp_width(model_cfg: &ModelConfig, tp: usize) -> Result<()> {
    if !model_cfg.num_attention_heads.is_multiple_of(tp) {
        bail!(
            "num_attention_heads ({}) not divisible by tp_size ({tp})",
            model_cfg.num_attention_heads
        );
    }
    if model_cfg.num_key_value_heads >= tp {
        if !model_cfg.num_key_value_heads.is_multiple_of(tp) {
            bail!(
                "num_key_value_heads ({}) not divisible by tp_size ({tp})",
                model_cfg.num_key_value_heads
            );
        }
    } else if !tp.is_multiple_of(model_cfg.num_key_value_heads) {
        bail!(
            "tp_size ({tp}) not divisible by num_key_value_heads ({})",
            model_cfg.num_key_value_heads
        );
    }
    if model_cfg.num_gdn_layers() > 0
        && (!model_cfg.linear_num_key_heads.is_multiple_of(tp)
            || !model_cfg.linear_num_value_heads.is_multiple_of(tp))
    {
        bail!(
            "GDN heads (k={}, v={}) not divisible by tp_size ({tp})",
            model_cfg.linear_num_key_heads,
            model_cfg.linear_num_value_heads
        );
    }
    if model_cfg.num_experts == 0 && !model_cfg.intermediate_size.is_multiple_of(tp) {
        bail!(
            "intermediate_size ({}) not divisible by tp_size ({tp})",
            model_cfg.intermediate_size
        );
    }
    Ok(())
}
