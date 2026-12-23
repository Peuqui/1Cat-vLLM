// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Host buffers the ranks of one process share, and what an arena does with the
// host-resident tensors it holds.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use anyhow::{Result, bail};
use onecat_ops::PinnedBuf;

use crate::loader::WeightArena;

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

impl WeightArena {
    /// Whether `name` stays in mapped host RAM (`LoadOptions::host_resident`).
    pub fn is_host_resident(&self, name: &str) -> bool {
        self.host.contains_key(name)
    }

    /// Gives up the host-resident tensor `name`, for a consumer that has turned it into another
    /// form on the card and reads it no more: the arena forgets the tensor, so a later `get` fails
    /// by its name, and its host buffer is freed with the last arena that holds it. The caller
    /// has waited for every kernel that reads the buffer. Fails for a tensor that is not
    /// host-resident.
    pub fn release_host_resident(&mut self, name: &str) -> Result<()> {
        if self.host.remove(name).is_none() {
            bail!("tensor '{name}' is not host-resident and cannot be given up");
        }
        self.tensors.remove(name);
        Ok(())
    }
}
