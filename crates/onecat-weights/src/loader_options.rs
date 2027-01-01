// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! What a load is told (`LoadOptions`) and what it reports (`LoadTimings`).

use std::sync::Arc;

use crate::host_shared::SharedHostTensors;

#[derive(Debug, Clone, Default)]
pub struct LoadTimings {
    pub header_s: f64,
    pub pread_h2d_s: f64,
    pub broadcast_s: f64,
    pub repack_s: f64,
    pub total_load_s: f64,
    pub file_bytes_read: u64,
    pub arena_bytes: u64,
    pub replicated_bytes: u64,
    pub repacked_tensors: usize,
}

impl LoadTimings {
    pub fn gb_per_s(&self) -> f64 {
        if self.pread_h2d_s > 0.0 {
            (self.file_bytes_read as f64) / 1e9 / self.pread_h2d_s
        } else {
            0.0
        }
    }
}

pub struct LoadOptions {
    pub loader_threads: usize,
    pub ring_slots: u32,
    pub chunk_bytes: usize,
    pub repack_qpn2: bool,
    pub strict_plan: bool,
    /// Tensors the model may give back once loaded (`WeightArena::release`).
    pub releasable: fn(&str) -> bool,
    /// Tensors (from `SM70ExecutionPlan::host_resident_tensors`) that stay in mapped host RAM
    /// instead of the VRAM arena; `WeightArena::get` returns their device-visible address.
    pub host_resident: Vec<String>,
    /// Shared by the ranks of one process: a host-resident tensor that every rank holds alike is
    /// pinned and read once for all of them. A load without other ranks can keep the default.
    pub host_shared: Arc<SharedHostTensors>,
    /// Takes the pack's vision tensors (`loader_vision`), by default as `ONECAT_VISION` says. The
    /// planner and Muse-Glimmer's sidecar follow the switch, not this: another value mismatches them.
    pub load_vision: bool,
    /// Tensors the ranks may share one copy of: the model copies them before use (`is_shared`).
    pub shareable: fn(&str) -> bool,
    /// Takes the pack's vision tensors (`loader_vision`), by default as `ONECAT_VISION` says. The
    /// planner and Muse-Glimmer's sidecar follow the switch, not this: another value mismatches them.
    pub load_vision: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            loader_threads: 2,
            ring_slots: 4,
            chunk_bytes: 16 * 1024 * 1024, // 16 MiB per pinned ring slot
            repack_qpn2: true,
            strict_plan: true,
            releasable: |_| false,
            host_resident: Vec::new(),
            host_shared: Arc::default(),
            load_vision: crate::loader_vision::vision_switched_on(),
            shareable: |_| false,
            load_vision: crate::loader_vision::vision_switched_on(),
        }
    }
}
