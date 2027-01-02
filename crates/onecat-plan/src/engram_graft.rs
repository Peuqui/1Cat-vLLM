// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Engram Graft Layer-1 host configuration.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Result, bail};

use crate::ModelConfig;
use crate::model_config::ModelSources;

/// Engram Graft (Layer-1) host configuration. Carried on `ModelSources` so no
/// field needs to be added to the 25-field `EngineConfig`.
#[derive(Debug, Clone, PartialEq)]
pub struct EngramGraftConfig {
    pub adapter_path: PathBuf,
    pub tables_dir: PathBuf,
    pub alpha: f32,
}

impl EngramGraftConfig {
    /// Width of a donor row after joining all 24 heads.
    pub const WIDTH: usize = 24 * 256;

    /// Per rank, both projections and all three norms are replicated.
    pub(crate) fn device_bytes(hidden: u64, tokens: u64) -> u64 {
        let width = Self::WIDTH as u64;
        let weights = hidden
            .saturating_mul(4 * width + 4)
            .saturating_add(2 * width);
        // FP16 raw/normalized donor rows and K/V projections, plus a byte mask.
        let row = hidden.saturating_mul(4).saturating_add(4 * width + 1);
        weights.saturating_add(tokens.saturating_mul(row))
    }

    /// Validates paired `--engram-graft` / `--engram-tables` and finite non-negative `alpha`.
    pub fn from_cli_opt(
        adapter_path: Option<PathBuf>,
        tables_dir: Option<PathBuf>,
        alpha: f32,
    ) -> Result<Option<Self>> {
        if adapter_path.is_some() != tables_dir.is_some() {
            bail!("--engram-graft and --engram-tables must be given together");
        }
        if !alpha.is_finite() || alpha < 0.0 {
            bail!("--engram-graft-alpha must be finite and >= 0.0, got {alpha}");
        }
        Ok(match (adapter_path, tables_dir) {
            (Some(adapter_path), Some(tables_dir)) => Some(Self {
                adapter_path,
                tables_dir,
                alpha,
            }),
            _ => None,
        })
    }
}

impl ModelConfig {
    /// Attaches an Engram Graft config, preserving existing source dirs.
    pub fn with_engram_graft(&mut self, cfg: EngramGraftConfig) {
        self.sources = Arc::new(ModelSources {
            model_dir: self.sources.model_dir.clone(),
            pack_dir: self.sources.pack_dir.clone(),
            engram_graft: Some(cfg),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EngineConfig, SM70ExecutionPlan, SchedulerPolicyConfig, StageLayout};
    use onecat_ops::DeviceInfo;

    fn graft() -> EngramGraftConfig {
        EngramGraftConfig {
            adapter_path: "adapter.safetensors".into(),
            tables_dir: "tables".into(),
            alpha: 1.0,
        }
    }

    #[test]
    fn engram_rejects_other_families_before_device_selection() -> Result<()> {
        let mut model = crate::fixtures::deepseek_config()?;
        let cfg = EngineConfig::default();
        let policy = SchedulerPolicyConfig {
            engram_graft: Some(graft()),
            ..Default::default()
        };
        let err =
            SM70ExecutionPlan::resolve_with_scheduler_config(&cfg, &[], &model, false, policy)
                .unwrap_err();
        assert!(
            err.to_string()
                .contains("--engram-graft requires MuseGlimmer")
        );
        model.with_engram_graft(graft());
        let err = SM70ExecutionPlan::resolve(&cfg, &[], &model).unwrap_err();
        assert!(
            err.to_string()
                .contains("--engram-graft requires MuseGlimmer")
        );
        Ok(())
    }

    #[test]
    fn engram_preflight_charges_replicated_weights_and_step_buffers() -> Result<()> {
        let model = ModelConfig::from_json_value(&serde_json::json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "quantization_config": {"quant_method":"compressed-tensors","format":"nvfp4-pack-quantized"},
            "text_config": {
                "vocab_size": 202048, "hidden_size": 6656, "intermediate_size": 19968,
                "num_hidden_layers": 52, "num_attention_heads": 32,
                "num_key_value_heads": 2, "head_dim": 128
            }
        }))?;
        let hw: Vec<_> = (0..2)
            .map(|device_id| DeviceInfo {
                device_id,
                sm_major: 7,
                sm_minor: 0,
                sm_count: 80,
                sm_clock_mhz: 1530,
                mem_clock_mhz: 877,
                total_vram_bytes: 32 << 30,
                free_vram_bytes: Some(31 << 30),
                nvlink_peers_mask: 3 & !(1 << device_id),
                ecc_uncorrected: 0,
                name: "Tesla V100-SXM2-32GB".into(),
            })
            .collect();
        let cfg = EngineConfig {
            stage_layout: StageLayout::uniform(2, 1)?,
            max_concurrency: 4,
            mtp_steps: 0,
            enable_prefix_cache: false,
            ..EngineConfig::default()
        };
        let plain = SM70ExecutionPlan::resolve(&cfg, &hw, &model)?;
        let policy = SchedulerPolicyConfig {
            engram_graft: Some(graft()),
            ..Default::default()
        };
        let with =
            SM70ExecutionPlan::resolve_with_scheduler_config(&cfg, &hw, &model, false, policy)?;
        assert_eq!((plain.prefill_chunk, with.prefill_chunk), (4096, 4096));
        let norms = 2 * (6144 + 2 * 6656);
        let bytes = (156 + 200) * 1024 * 1024 + norms + 4096;
        assert_eq!(
            with.vram.activation_workspace_bytes - plain.vram.activation_workspace_bytes,
            bytes
        );
        assert!(with.vram.num_kv_blocks < plain.vram.num_kv_blocks);
        assert!(model.sources.engram_graft.is_none());
        Ok(())
    }
}
