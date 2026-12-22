// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The execution plan a process boots with.

use anyhow::Result;
use onecat_ops::SmPartition;
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan, SchedulerPolicyConfig};
use tracing::warn;

/// This process's plan from `config`, fitted to the free host RAM and the driver. A pipeline master
/// resolves it once more with the values all stages agreed on.
pub(super) fn resolve_plan(
    config: &EngineConfig,
    hw_infos: &[onecat_ops::DeviceInfo],
    model_cfg: &ModelConfig,
    scheduler_policy: SchedulerPolicyConfig,
) -> Result<SM70ExecutionPlan> {
    let mut plan = SM70ExecutionPlan::resolve_with_scheduler_config(
        config,
        hw_infos,
        model_cfg,
        model_cfg.dcp_enabled,
        scheduler_policy,
    )?;
    if plan.hicache_cpu_gb > 0.0
        && let Some(avail_ram) = onecat_ops::host::available_host_ram_bytes()
    {
        let pack_dir = if !config.pack_dir.as_os_str().is_empty() {
            config.pack_dir.as_path()
        } else {
            model_cfg.sources.pack_dir.as_path()
        };
        if let Some(msg) = plan.clamp_host_kv_to_available_ram(model_cfg, pack_dir, avail_ram) {
            warn!("{msg}");
        }
    }
    if plan.prefill_lane.enabled {
        let all_supported = plan.devices.iter().all(|&dev| {
            SmPartition::supported(dev)
                .map(|s| s.supported)
                .unwrap_or(false)
        });
        plan.prefill_lane.apply_driver_support(all_supported);
    }
    Ok(plan)
}
