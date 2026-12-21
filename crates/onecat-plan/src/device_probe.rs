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
