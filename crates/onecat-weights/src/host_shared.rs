// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Host buffers the ranks of one process share.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};

use anyhow::{Result, bail};
use onecat_ops::PinnedBuf;

/// A tensor of one pack: its directory and its name.
type PackTensor = (PathBuf, String);

/// The mapped host buffers of tensors that are identical on every rank (the replicated prefix of
/// a pack). The ranks of one process load on their own threads; a `PinnedBuf` is allocated
/// `cudaHostAllocPortable | cudaHostAllocMapped`, so every rank's device reads the same pages. One
/// rank allocates and reads the tensor, the others take the same buffer instead of pinning and
/// reading their own copy.
///
/// The registry holds weak references: the buffer lives as long as some rank's arena uses it, and a
/// reload after the arenas were dropped reads it again.
///
/// Tensors are keyed by pack directory and name: one registry serves the ranks of one engine (or
/// one stage process), and a stage and its draft model are different packs, so the same name in
/// both never resolves to the other's buffer. Ranks on other cards read the buffer at the same
/// address: under unified virtual addressing (64-bit Linux, every SM70/SM75 card) the device
/// address of mapped pinned memory equals its host address, which is what
/// `PinnedBuf::as_device_ptr` hands out.
#[derive(Default)]
pub struct SharedHostTensors {
    buffers: Mutex<HashMap<PackTensor, Weak<PinnedBuf<u8>>>>,
}

impl SharedHostTensors {
    /// Returns the buffer of `name` in the pack in `pack_dir`. If no rank holds it, allocates
    /// `nbytes` and runs `fill` on it. The lock is held during `fill`, so the other ranks wait for
    /// that one read.
    pub(crate) fn get_or_fill(
        &self,
        pack_dir: &Path,
        name: &str,
        nbytes: usize,
        fill: impl FnOnce(&PinnedBuf<u8>) -> Result<()>,
    ) -> Result<Arc<PinnedBuf<u8>>> {
        let Ok(mut buffers) = self.buffers.lock() else {
            bail!(
                "the shared host tensor registry is poisoned (a rank panicked while loading '{name}')"
            );
        };
        let key = (pack_dir.to_path_buf(), name.to_string());
        if let Some(buffer) = buffers.get(&key).and_then(Weak::upgrade) {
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
        buffers.insert(key, Arc::downgrade(&buffer));
        Ok(buffer)
    }
}
