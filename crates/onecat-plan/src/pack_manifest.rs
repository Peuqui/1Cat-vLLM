// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The tensor list of a `.1cw` rank file as the planner reads it: from the file's header, or as a
// packer lists what it is going to write.

use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::glm_weights::ONECW_TENSOR_ALIGN;

const ONECW_MAGIC: &[u8; 8] = b"1CW00001";
const ONECW_VERSION: u32 = 1;
const ONECW_HEADER_BYTES: u32 = 80;
const MAX_ONECW_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;

/// Elements of the canonical `dflash2.config_meta` tensor.
pub(crate) const DF_META_ELEMS: usize = 22;

/// The tensor that holds a DFlash2 drafter's geometry; `DF_META_OLD` in older packs.
const DF_META: &str = "dflash2.config_meta";
const DF_META_OLD: &str = "dflash2.meta";

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackTensor {
    pub name: String,
    /// Position in the data region of the file; 0 in a list of what is still to be packed.
    #[serde(default)]
    pub offset: u64,
    #[serde(default)]
    pub nbytes: u64,
    #[serde(default)]
    pub dtype: String,
    #[serde(default)]
    pub layout: String,
    #[serde(default)]
    pub shape: Vec<i64>,
}

/// What the manifest of one rank file says.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackManifest {
    #[serde(default)]
    pub arena_bytes: u64,
    #[serde(default)]
    pub tp_size: usize,
    #[serde(default)]
    pub pp_size: usize,
    #[serde(default)]
    pub pp_stage: usize,
    #[serde(default)]
    pub tensors: Vec<PackTensor>,
    /// The values of the DFlash2 geometry tensor, which lie in the data region; empty without one.
    #[serde(default)]
    pub meta: Vec<i32>,
    /// The directory the list was read from: the pack's, or the source it is going to be packed from.
    #[serde(default)]
    pub source: PathBuf,
}

impl PackManifest {
    /// Appends a tensor as the writer lays it out in the arena.
    pub fn push(&mut self, tensor: PackTensor) {
        self.arena_bytes += tensor.nbytes.next_multiple_of(ONECW_TENSOR_ALIGN);
        self.tensors.push(tensor);
    }

    /// Reads the header, the manifest and the drafter geometry of `rank_file`, without its weights.
    pub fn read(rank_file: &Path) -> Option<Self> {
        let mut file = fs::File::open(rank_file).ok()?;
        let mut header = [0u8; ONECW_HEADER_BYTES as usize];
        file.read_exact(&mut header).ok()?;
        let half =
            |at: usize| u32::from_le_bytes(header[at..at + 4].try_into().unwrap_or_default());
        let word =
            |at: usize| u64::from_le_bytes(header[at..at + 8].try_into().unwrap_or_default());
        if &header[0..8] != ONECW_MAGIC
            || half(8) != ONECW_VERSION
            || half(12) != ONECW_HEADER_BYTES
        {
            return None;
        }
        let (manifest_offset, manifest_bytes, data_offset) = (word(16), word(24), word(32));
        if manifest_bytes == 0 || manifest_bytes > MAX_ONECW_MANIFEST_BYTES {
            return None;
        }
        file.seek(SeekFrom::Start(manifest_offset)).ok()?;
        let mut json = vec![0u8; manifest_bytes as usize];
        file.read_exact(&mut json).ok()?;
        let mut manifest: Self = serde_json::from_slice(&json).ok()?;
        manifest.source = rank_file
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default();

        let geometry = manifest.geometry_tensor().and_then(|tensor| {
            let position = data_offset.checked_add(tensor.offset)?;
            let mut raw = vec![0u8; (tensor.nbytes as usize).min(4 * DF_META_ELEMS)];
            file.seek(SeekFrom::Start(position)).ok()?;
            file.read_exact(&mut raw).ok()?;
            Some(raw)
        });
        manifest.set_meta(&geometry.unwrap_or_default());
        Some(manifest)
    }

    /// Takes the geometry from the bytes of its tensor.
    pub fn set_meta(&mut self, bytes: &[u8]) {
        self.meta = bytes
            .chunks_exact(4)
            .take(DF_META_ELEMS)
            .map(|value| i32::from_le_bytes([value[0], value[1], value[2], value[3]]))
            .collect();
    }

    /// The tensor the geometry is read from: the canonical one, else the older name.
    fn geometry_tensor(&self) -> Option<&PackTensor> {
        let named = |name: &str| {
            self.tensors
                .iter()
                .find(|tensor| tensor.name == name && tensor.nbytes >= 24)
        };
        named(DF_META).or_else(|| named(DF_META_OLD))
    }

    /// Whether `name` is the tensor `set_meta` takes its bytes from.
    pub fn is_geometry_tensor(name: &str) -> bool {
        name == DF_META
    }
}
