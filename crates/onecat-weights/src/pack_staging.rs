// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Packs written into a folder that may already hold a pack: the new files are
// staged in a folder inside it and take the old ones' place only once all are written.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::stage_split::STAGE_INFO_FILE;

/// The one staging folder of a pack folder.
const STAGING_DIR: &str = ".packing";

/// The staging folder of one pack of `out_dir`, removed on drop. Other files and the subfolders
/// of `out_dir` stay as they are.
pub(crate) struct PackStaging {
    out_dir: PathBuf,
    dir: PathBuf,
}

impl PackStaging {
    /// Fails while the staging folder is there: another process packs into `out_dir`, or an
    /// interrupted pack left it behind. Whose it is cannot be told, so it stays as it is.
    pub(crate) fn new(out_dir: &Path) -> Result<Self> {
        fs::create_dir_all(out_dir)
            .with_context(|| format!("failed to create '{}'", out_dir.display()))?;
        let dir = std::path::absolute(out_dir.join(STAGING_DIR))
            .with_context(|| format!("failed to resolve '{}'", out_dir.display()))?;
        match fs::create_dir(&dir) {
            Ok(()) => Ok(Self {
                out_dir: out_dir.to_path_buf(),
                dir,
            }),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => bail!(
                "'{}' already exists: either another process is packing into this folder right \
                 now, or an interrupted pack left it behind; in that case delete it and pack again",
                dir.display()
            ),
            Err(err) => Err(err).with_context(|| format!("failed to create '{}'", dir.display())),
        }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.dir
    }

    /// Moves the staged files into the folder. The old rank files and `stage_info.json` are
    /// removed before the first new file arrives, so the ranks of two packs are never mixed.
    /// `stage_info.json` arrives last: where it is there, the publication was completed. The
    /// loader does not ask for it, so an interruption refuses the folder only while rank files
    /// are missing.
    pub(crate) fn publish(self) -> Result<()> {
        for name in file_names(&self.out_dir)? {
            if name == STAGE_INFO_FILE || (name.starts_with("rank") && name.ends_with(".1cw")) {
                let old = self.out_dir.join(&name);
                fs::remove_file(&old)
                    .with_context(|| format!("failed to remove '{}'", old.display()))?;
            }
        }
        let mut staged = file_names(&self.dir)?;
        staged.sort_by_key(|name| name == STAGE_INFO_FILE);
        for name in staged {
            let target = self.out_dir.join(&name);
            fs::rename(self.dir.join(&name), &target)
                .with_context(|| format!("failed to publish '{}'", target.display()))?;
        }
        Ok(())
    }
}

impl Drop for PackStaging {
    fn drop(&mut self) {
        // Empty after `publish`; after a failure it holds the unpublished files.
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// Names of the files (not folders) in `dir`.
fn file_names(dir: &Path) -> Result<Vec<String>> {
    let mut names = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("failed to scan '{}'", dir.display()))? {
        let entry = entry?;
        if !entry.file_type()?.is_dir() {
            names.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    Ok(names)
}

#[cfg(test)]
#[path = "pack_staging_tests.rs"]
mod tests;
