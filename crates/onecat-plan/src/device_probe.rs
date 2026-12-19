// SPDX-License-Identifier: Apache-2.0
// The cards a process probes before it plans, and the context each probe costs.

use anyhow::Result;
use onecat_ops::DeviceInfo;

use crate::config::EngineConfig;
use crate::plan::SM70ExecutionPlan;

impl SM70ExecutionPlan {
    /// Probes the cards for `resolve`. Static properties come from every card without a CUDA
    /// context; free VRAM is measured (which creates a context) only on the cards this process
    /// runs on, and only when the plan uses it (`EngineConfig::plans_from_total_vram`).
    pub fn probe_devices(config: &EngineConfig) -> Result<Vec<DeviceInfo>> {
        let mut hw = onecat_ops::probe_all_devices()?;
        if !config.plans_from_total_vram() {
            let own = config.resolved_devices();
            for info in hw.iter_mut().filter(|i| own.contains(&i.device_id)) {
                info.measure_free()?;
            }
        }
        Ok(hw)
    }
}

/// Returns `true` when `selected_hw` forms either a full-mesh NVLink clique or an 8-GPU
/// 2x4 Dual-Island NVLink bridge (`0..4` and `4..8` full-mesh + direct `i <-> i ^ 4` bridges).
pub(crate) fn has_nvlink_p2p_topology(selected_hw: &[&DeviceInfo], selected_ids: &[i32]) -> bool {
    let has_link = |info: &DeviceInfo, peer_id: i32| -> bool {
        peer_id == info.device_id
            || (info.nvlink_peers_mask & 1u32.checked_shl(peer_id as u32).unwrap_or(0)) != 0
    };
    if selected_hw.len() < selected_ids.len() {
        return false;
    }
    if selected_hw
        .iter()
        .all(|info| selected_ids.iter().all(|&p| has_link(info, p)))
    {
        return true;
    }
    selected_ids.len() == 8
        && selected_hw.iter().enumerate().all(|(i, info)| {
            let island = i & !3;
            (0..4).all(|j| has_link(info, selected_ids[island + j]))
                && has_link(info, selected_ids[i ^ 4])
        })
}
