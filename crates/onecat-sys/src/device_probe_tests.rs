// SPDX-License-Identifier: Apache-2.0
// The device probe must not create a CUDA context: a pipeline stage that probes every card would
// otherwise put a context (and its VRAM) on cards that belong to other stages.

use std::process::Command;

use super::*;

/// Cards (PCI bus ids) on which `nvidia-smi` lists this process as a compute process.
fn cards_holding_a_context_of_this_process() -> Vec<String> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,gpu_bus_id",
            "--format=csv,noheader",
        ])
        .output()
        .expect("nvidia-smi must run for this test");
    let pid = std::process::id().to_string();
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|line| {
            let (app_pid, bus) = line.split_once(',')?;
            (app_pid.trim() == pid).then(|| bus.trim().to_string())
        })
        .collect()
}

#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn probing_devices_creates_no_context_until_free_vram_is_measured() -> Result<()> {
    let mut devices = probe_all_devices()?;
    assert!(
        cards_holding_a_context_of_this_process().is_empty(),
        "probe_all_devices created a CUDA context"
    );
    let first = devices.first_mut().expect("at least one visible GPU");
    let free = first.measure_free()?;
    assert!(free <= first.total_vram_bytes);
    assert_eq!(
        cards_holding_a_context_of_this_process().len(),
        1,
        "measuring one card must create exactly one context"
    );
    Ok(())
}
