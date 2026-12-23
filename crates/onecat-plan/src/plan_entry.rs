// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — SM70ExecutionPlan entry points: the resolve wrappers and small plan accessors.

use anyhow::{Result, bail};
use onecat_ops::DeviceInfo;

use super::SM70ExecutionPlan;
use crate::backend::ArchBackend;
use crate::config::EngineConfig;
use crate::model_config::{ModelConfig, ModelFamily};
use crate::scheduler_config::SchedulerPolicyConfig;

impl SM70ExecutionPlan {
    /// Tensor-parallel width of the stage this plan was resolved for.
    pub fn tp_size(&self) -> usize {
        self.stage_layout.own_width()
    }

    /// Number of pipeline stages.
    pub fn pp_size(&self) -> usize {
        self.stage_layout.num_stages()
    }

    /// The `--layer-split` a pack made for this plan needs, `None` where the packer's default is the
    /// plan's split (always without pipeline stages).
    pub fn pack_layer_split(&self, model_cfg: &ModelConfig) -> Result<Option<String>> {
        match &self.pp_stages {
            Some(stages) => stages.pack_layer_split(model_cfg),
            None => Ok(None),
        }
    }

    /// Resolves default Decode Context Parallelism (`dcp_size`) for MoE/MLA models whose
    /// `num_key_value_heads < tp_size` (e.g. Qwen4-35B with 2 KV heads on TP=4 -> `dcp_size = 2`;
    /// DeepSeek-V4.1 MLA on TP=4 -> `dcp_size = 4`, TP=8 dual-island -> intra-island `dcp_size = 4`;
    /// Mistral 5 MQA-1 on TP=4 -> `dcp_size = 4`).
    pub fn resolve_default_dcp_size(model_cfg: &ModelConfig, tp_size: usize) -> usize {
        if model_cfg.family == ModelFamily::DeepseekV41
            && tp_size > 1
            && tp_size.is_power_of_two()
            && tp_size <= 8
        {
            return tp_size.min(4);
        }
        if model_cfg.family == ModelFamily::Mistral5
            && model_cfg.num_key_value_heads == 1
            && tp_size > 1
            && tp_size.is_power_of_two()
            && tp_size <= 8
        {
            return tp_size;
        }
        if matches!(
            model_cfg.family,
            ModelFamily::Qwen4Moe | ModelFamily::Mistral5
        ) && model_cfg.num_experts > 0
            && model_cfg.num_key_value_heads > 0
            && model_cfg.num_key_value_heads < tp_size
            && tp_size.is_multiple_of(model_cfg.num_key_value_heads)
        {
            let ratio = tp_size / model_cfg.num_key_value_heads;
            if ratio.is_power_of_two() && ratio <= 8 {
                return ratio;
            }
        }
        1
    }

    /// The decode-context-parallel size of the plan: one value for the whole pipeline, so every
    /// stage has to resolve to the same one (it follows the stage's width for some families).
    pub(super) fn stage_dcp_size(config: &EngineConfig, model_cfg: &ModelConfig) -> Result<usize> {
        let widths = config.stage_layout.widths();
        let first = Self::resolve_default_dcp_size(model_cfg, widths[0]);
        for (stage, &tp) in widths.iter().enumerate().skip(1) {
            let dcp = Self::resolve_default_dcp_size(model_cfg, tp);
            if dcp != first {
                bail!(
                    "pipeline stage {stage} (TP{tp}) needs decode context parallelism {dcp} but \
                     stage 0 (TP{}) needs {first}: the plan has one DCP size, so stages of \
                     different widths cannot be combined for this model",
                    widths[0]
                );
            }
        }
        Ok(first)
    }

    /// Returns this rank's DCP shard index (`rank % dcp_size`, or `0` when DCP is disabled).
    #[inline]
    pub fn dcp_rank(&self, rank: usize) -> usize {
        if self.dcp_size > 1 {
            rank % self.dcp_size
        } else {
            0
        }
    }

    /// Pure deterministic planner: resolves exact SM70 kernels and VRAM budgets from
    /// strongly-typed config, probed GPU info, and model config.
    ///
    /// Keeps Decode Context Parallelism (`dcp_size > 1`) enabled by default for MoE models
    /// whose `num_key_value_heads < tp_size` (e.g., Qwen4-35B / Qwen3.5-35B-MoE with 2 KV heads
    /// on TP=4 -> `DCP=2`): on 4×32GB V100 at C=32, `DCP=2` boosts KV/prefix-cache capacity by
    /// +61% (1.48M–1.71M tokens vs 916K < 1M unsharded) and halves KV HBM read traffic.
    pub fn resolve(
        config: &EngineConfig,
        hw_infos: &[DeviceInfo],
        model_cfg: &ModelConfig,
    ) -> Result<Self> {
        Self::resolve_with_dcp(config, hw_infos, model_cfg, model_cfg.dcp_enabled)
    }

    /// [`Self::resolve`] for the backend library of `arch`, instead of the loaded one.
    pub fn resolve_for_arch(
        arch: ArchBackend,
        config: &EngineConfig,
        hw_infos: &[DeviceInfo],
        model_cfg: &ModelConfig,
    ) -> Result<Self> {
        Self::resolve_for_arch_with_dcp(arch, config, hw_infos, model_cfg, model_cfg.dcp_enabled)
    }

    /// [`Self::resolve_with_dcp`] for the backend library of `arch`.
    pub fn resolve_for_arch_with_dcp(
        arch: ArchBackend,
        config: &EngineConfig,
        hw_infos: &[DeviceInfo],
        model_cfg: &ModelConfig,
        enable_dcp: bool,
    ) -> Result<Self> {
        Self::resolve_for_backend(
            config,
            hw_infos,
            model_cfg,
            enable_dcp,
            SchedulerPolicyConfig::default(),
            &arch.backend_info(),
        )
    }

    /// Same as [`Self::resolve`], with an explicit override for Decode Context Parallelism.
    pub fn resolve_with_dcp(
        config: &EngineConfig,
        hw_infos: &[DeviceInfo],
        model_cfg: &ModelConfig,
        enable_dcp: bool,
    ) -> Result<Self> {
        Self::resolve_with_scheduler_config(
            config,
            hw_infos,
            model_cfg,
            enable_dcp,
            SchedulerPolicyConfig::default(),
        )
    }

    /// Resolves an execution plan with explicit DCP override and SGLang-aligned scheduler/cache policy.
    pub fn resolve_with_scheduler_config(
        config: &EngineConfig,
        hw_infos: &[DeviceInfo],
        model_cfg: &ModelConfig,
        enable_dcp: bool,
        scheduler: SchedulerPolicyConfig,
    ) -> Result<Self> {
        let backend = onecat_ops::query_backend_info()?;
        Self::resolve_for_backend(config, hw_infos, model_cfg, enable_dcp, scheduler, &backend)
    }
}
