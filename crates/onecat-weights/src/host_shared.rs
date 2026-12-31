// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Host buffers the ranks of one process share.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use anyhow::{Result, bail};
use onecat_ops::PinnedBuf;

/// The mapped host buffers of tensors that are identical on every rank (the replicated prefix of
/// a pack). The ranks of one process load on their own threads; a `PinnedBuf` is allocated
/// `cudaHostAllocPortable | cudaHostAllocMapped`, so every rank's device reads the same pages. One
/// rank allocates and reads the tensor, the others take the same buffer instead of pinning and
/// reading their own copy.
///
/// The registry holds weak references: the buffer lives as long as some rank's arena uses it, and a
/// reload after the arenas were dropped reads it again.
///
/// Tensors are keyed by name alone: one registry serves the ranks of one engine (or one stage
/// process), which load exactly one pack. Loads of different packs must not share a registry; the
/// DSpark draft model loads with a registry of its own and no host-resident tensors. Ranks on
/// other cards read the buffer at the same address: under unified virtual addressing (64-bit
/// Linux, every SM70/SM75 card) the device address of mapped pinned memory equals its host
/// address, which is what `PinnedBuf::as_device_ptr` hands out.
#[derive(Default)]
pub struct SharedHostTensors {
    buffers: Mutex<HashMap<String, Weak<PinnedBuf<u8>>>>,
}

impl SharedHostTensors {
    /// Returns the buffer of `name`. If no rank holds it, allocates `nbytes` and runs `fill` on
    /// it. The lock is held during `fill`, so the other ranks wait for that one read.
    pub(crate) fn get_or_fill(
        &self,
        name: &str,
        nbytes: usize,
        fill: impl FnOnce(&PinnedBuf<u8>) -> Result<()>,
    ) -> Result<Arc<PinnedBuf<u8>>> {
        let Ok(mut buffers) = self.buffers.lock() else {
            bail!(
                "the shared host tensor registry is poisoned (a rank panicked while loading '{name}')"
            );
        };
        if let Some(buffer) = buffers.get(name).and_then(Weak::upgrade) {
            if buffer.len() != nbytes {
                bail!(
                    "shared host tensor '{name}' is {} bytes on one rank and {nbytes} on another",
                    buffer.len()
                );
            }
            return Ok(buffer);
        }
        let buffer = PinnedBuf::zeroed(nbytes)?;
        fill(&buffer)?;
        let buffer = Arc::new(buffer);
        buffers.insert(name.to_string(), Arc::downgrade(&buffer));
        Ok(buffer)
    }
}
