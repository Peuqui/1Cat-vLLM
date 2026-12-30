// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Loading the tensors a pack takes from shared files (`stage_info.json`).

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;

use anyhow::{Context, Result, bail};
use onecat_ops::{RegisteredHostMap, Session};

use crate::format::{OnecwTensorMeta, fnv1a_64};
use crate::loader::{LoadedTensor, WeightArena};
use crate::shared_tensor::{SharedTensorRef, read_shared_tensors};

/// The shared tensors of the pack in `pack_dir`, and the names of `host_resident` (the tensors
/// this load reads from host memory) that are tensors of the pack's own `.1cw` files.
///
/// A shared file is only ever mapped read-only on the host. A load that does not read one of the
/// pack's shared tensors from the host would need it in VRAM; it fails here, naming the file and
/// the tensor, instead of copying the file to the card.
pub(crate) fn split_host_names(
    pack_dir: &Path,
    host_resident: &[String],
) -> Result<(Vec<SharedTensorRef>, Vec<String>)> {
    let shared = read_shared_tensors(pack_dir)?;
    if let Some(r) = shared.iter().find(|r| !host_resident.contains(&r.name)) {
        bail!(
            "the pack in '{}' takes '{}' from the shared host file '{}', but this load reads that \
             tensor from VRAM; a shared file is only mapped read-only on the host and never copied \
             to the card: load the tensor host-resident, or use a pack without the shared file",
            pack_dir.display(),
            r.name,
            r.path_in(pack_dir).display()
        );
    }
    let in_pack = host_resident
        .iter()
        .filter(|name| !shared.iter().any(|r| &r.name == *name))
        .cloned()
        .collect();
    Ok((shared, in_pack))
}

/// Maps every shared file `refs` names read-only and page-locks it; its tensor joins `tensors`
/// under its name, with a zero offset (its bytes are not in the arena). A file whose pack recorded
/// its hash is checked against it.
pub(crate) fn map_shared_tensors(
    sess: &Session,
    pack_dir: &Path,
    refs: &[SharedTensorRef],
    tensors: &mut HashMap<String, LoadedTensor>,
) -> Result<HashMap<String, RegisteredHostMap>> {
    let mut maps = HashMap::with_capacity(refs.len());
    for shared in refs {
        if tensors.contains_key(&shared.name) {
            bail!(
                "tensor '{}' is both in the pack's .1cw files and a shared file",
                shared.name
            );
        }
        let path = shared.path_in(pack_dir);
        let nbytes = usize::try_from(shared.nbytes)
            .with_context(|| format!("shared tensor '{}' does not fit in memory", shared.name))?;
        let map = sess
            .map_file_host_readonly(&path, nbytes)
            .with_context(|| format!("failed to map shared tensor '{}'", shared.name))?;
        if shared.fnv64 != 0 {
            let actual = fnv1a_64(map.as_slice());
            if actual != shared.fnv64 {
                bail!(
                    "shared tensor file '{}' does not match its recorded checksum (fnv64 {actual:016x}, recorded {:016x})",
                    path.display(),
                    shared.fnv64
                );
            }
        }
        let meta = OnecwTensorMeta {
            name: shared.name.clone(),
            offset: 0,
            nbytes: shared.nbytes,
            dtype: shared.dtype.clone(),
            layout: "row_major".to_string(),
            shape: shared.shape.clone(),
            replicated: true,
            fnv64: shared.fnv64,
            global_scale: 1.0,
        };
        tensors.insert(
            shared.name.clone(),
            LoadedTensor {
                name: shared.name.clone(),
                offset: 0,
                nbytes: shared.nbytes,
                dtype: meta.parse_dtype()?,
                ggml_type: None,
                layout: meta.parse_layout()?,
                shape: shared.shape.clone(),
                replicated: true,
                global_scale: 1.0,
                quant_group_size: 0,
            },
        );
        maps.insert(shared.name.clone(), map);
    }
    Ok(maps)
}

impl WeightArena {
    /// Device-visible address of a tensor: its arena offset, its host buffer, or its mapped file.
    pub(crate) fn tensor_ptr(&self, meta: &LoadedTensor) -> *const c_void {
        match (self.host.get(&meta.name), self.mapped.get(&meta.name)) {
            (Some(buffer), _) => buffer.as_device_ptr().as_ptr(),
            (None, Some(map)) => map.device_ptr(),
            (None, None) => self.buffer().offset_ptr(meta.offset as usize),
        }
    }
}
