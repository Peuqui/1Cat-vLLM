// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Tensors that several packs of one run read from one file.
//
// When two packs of a run hold the same table and both read it from the host (for example the
// token embedding of the first pipeline stage and of a draft model on the last), the packer
// writes the bytes once, as a file of their own next to the pack directories, named by the hash
// of the bytes. A pack lists the tensors it takes from such files in its `stage_info.json`; the
// loader maps each file read-only and page-locks it, so every pack and every process reads the
// same pages of the page cache.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::format::fnv1a_64;

/// The per-pack record a packer writes next to the rank files.
pub const STAGE_INFO_FILE: &str = "stage_info.json";

/// Key of the `stage_info.json` list naming the tensors a pack takes from shared files.
pub const SHARED_TENSORS_KEY: &str = "shared_tensors";

/// Prefix of the shared files in the directory that holds the packs.
const SHARED_FILE_PREFIX: &str = "shared-";

/// How a pack names that directory in its references.
const SHARED_FILE_PARENT: &str = "../";

/// One tensor a pack reads from a file outside its own `.1cw` files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SharedTensorRef {
    /// Name the tensor is looked up by in the weight arena.
    pub name: String,
    /// File holding the bytes, relative to the pack directory.
    pub file: String,
    pub dtype: String,
    pub shape: Vec<i64>,
    pub nbytes: u64,
    /// FNV-1a 64 of the bytes when the packer recorded checksums, `0` otherwise; the loader checks
    /// a recorded one, like the `fnv64` of a `.1cw` manifest entry.
    pub fnv64: u64,
}

impl SharedTensorRef {
    /// Absolute location of the file for the pack in `pack_dir`.
    pub fn path_in(&self, pack_dir: &Path) -> PathBuf {
        pack_dir.join(&self.file)
    }
}

/// Writes `bytes` as the shared file of a tensor next to `pack_dir` (in its parent directory) and
/// returns the reference a pack records. The file name is the hash of the bytes, so two packs
/// writing the same table write one file, and a file of another table is never reused. With
/// `checksum` the reference records the hash for the loader to check.
pub fn write_shared_tensor(
    pack_dir: &Path,
    name: &str,
    dtype: &str,
    shape: Vec<i64>,
    bytes: &[u8],
    checksum: bool,
) -> Result<SharedTensorRef> {
    if bytes.is_empty() {
        bail!("shared tensor '{name}' is empty");
    }
    let parent = pack_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .with_context(|| {
            format!(
                "'{}' has no parent directory to hold a shared tensor file",
                pack_dir.display()
            )
        })?;
    let hash = fnv1a_64(bytes);
    let file_name = format!("{SHARED_FILE_PREFIX}{hash:016x}.{dtype}");
    let target = parent.join(&file_name);
    // A file under this name only ever appears by the rename below, after its bytes were synced,
    // and the name is the hash of the bytes: one of the right length is complete.
    let complete = fs::metadata(&target).is_ok_and(|m| m.len() == bytes.len() as u64);
    if !complete {
        // Written under a private name and renamed, so a reader never sees half a file.
        let (partial, mut file) = create_partial_file(parent, &file_name)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        fs::rename(&partial, &target)
            .with_context(|| format!("failed to move '{}' into place", target.display()))?;
    }
    Ok(SharedTensorRef {
        name: name.to_string(),
        file: format!("{SHARED_FILE_PARENT}{file_name}"),
        dtype: dtype.to_string(),
        shape,
        nbytes: bytes.len() as u64,
        fnv64: if checksum { hash } else { 0 },
    })
}

/// Creates the file a writer fills before renaming it to `file_name`. The name is new to the
/// directory (`create_new`), so no two writers ever fill one file, whichever thread, process or
/// container (with a PID another one has too) they run in.
fn create_partial_file(parent: &Path, file_name: &str) -> Result<(PathBuf, fs::File)> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    loop {
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = parent.join(format!(".{file_name}.{}-{seq}.partial", std::process::id()));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(file) => return Ok((path, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(e).with_context(|| format!("failed to create '{}'", path.display()));
            }
        }
    }
}

/// Whether `name` is the file a writer left behind while filling a shared file.
fn is_partial_shared_file(name: &str) -> bool {
    name.starts_with(&format!(".{SHARED_FILE_PREFIX}")) && name.ends_with(".partial")
}

/// The shared tensors the pack in `pack_dir` takes from files of their own (none when the
/// pack has no `stage_info.json` or lists none).
pub fn read_shared_tensors(pack_dir: &Path) -> Result<Vec<SharedTensorRef>> {
    let path = pack_dir.join(STAGE_INFO_FILE);
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let info: Value = serde_json::from_slice(
        &fs::read(&path).with_context(|| format!("failed to read '{}'", path.display()))?,
    )
    .with_context(|| format!("'{}' is not valid JSON", path.display()))?;
    let Some(list) = info.get(SHARED_TENSORS_KEY) else {
        return Ok(Vec::new());
    };
    let refs: Vec<SharedTensorRef> = serde_json::from_value(list.clone()).with_context(|| {
        format!(
            "'{}' has a malformed '{SHARED_TENSORS_KEY}'",
            path.display()
        )
    })?;
    for r in &refs {
        // The pack names a file next to it, never one elsewhere.
        let in_parent = r
            .file
            .strip_prefix(SHARED_FILE_PARENT)
            .is_some_and(|file_name| {
                file_name.starts_with(SHARED_FILE_PREFIX) && !file_name.contains('/')
            });
        if !in_parent {
            bail!(
                "shared tensor '{}' in '{}' names the file '{}', not a {SHARED_FILE_PREFIX}* file \
                 next to the pack",
                r.name,
                path.display(),
                r.file
            );
        }
        if r.nbytes == 0 {
            bail!(
                "shared tensor '{}' in '{}' is empty",
                r.name,
                path.display()
            );
        }
    }
    Ok(refs)
}

/// Removes from `root`, the directory that holds the packs, the DSpark sidecar packed for
/// `--embed-on-host` runs, the shared files no remaining pack lists and the partial files a writer
/// that died left behind; returns their bytes. The caller holds the cache's shared-files lock.
pub(crate) fn remove_unlisted_shared_files(root: &Path) -> Result<u64> {
    let mut freed = 0;
    // Its stage packs are cleared with the others; it would keep the shared file alive.
    let sidecar = root.join(onecat_plan::DSPARK_SHARED_EMBED_SIDECAR_DIR);
    if sidecar.is_dir() {
        freed += crate::cache::file_bytes_in(&sidecar)?;
        fs::remove_dir_all(&sidecar)
            .with_context(|| format!("failed to remove '{}'", sidecar.display()))?;
    }
    let mut unlisted = Vec::new();
    let mut referenced = std::collections::HashSet::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let file_type = entry.file_type()?;
        if file_type.is_file()
            && (name.starts_with(SHARED_FILE_PREFIX) || is_partial_shared_file(&name))
        {
            unlisted.push(entry.path());
        } else if file_type.is_dir() && !name.starts_with(crate::cache::STAGING_DIR_PREFIX) {
            // Under the exclusive lock no staging directory belongs to a sharing writer that is
            // alive; one left by a dead writer protects nothing and is not read.
            for tensor in read_shared_tensors(&entry.path())? {
                // A listed file that is already gone needs no protection.
                match tensor.path_in(&entry.path()).canonicalize() {
                    Ok(path) => referenced.insert(path),
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                    Err(e) => return Err(e.into()),
                };
            }
        }
    }
    for file in unlisted {
        if !referenced.contains(&file.canonicalize()?) {
            freed += fs::metadata(&file)?.len();
            fs::remove_file(&file)
                .with_context(|| format!("failed to remove '{}'", file.display()))?;
        }
    }
    Ok(freed)
}

/// Writes the `stage_info.json` of a pack that has no other record than its shared tensors.
pub fn write_shared_only_stage_info(pack_dir: &Path, refs: &[SharedTensorRef]) -> Result<()> {
    let info = serde_json::json!({ SHARED_TENSORS_KEY: refs });
    fs::write(
        pack_dir.join(STAGE_INFO_FILE),
        serde_json::to_vec_pretty(&info)?,
    )?;
    Ok(())
}

#[cfg(test)]
#[path = "shared_tensor_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "shared_tensor_gpu_tests.rs"]
mod gpu_tests;
