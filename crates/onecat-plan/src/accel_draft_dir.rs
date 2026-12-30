// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Where the DSpark sidecar drafter pack of a target pack lives.

use std::path::{Path, PathBuf};

use tracing::{info, warn};

use crate::glm_weights::GLM5_DRAFTER_SIDECAR;
use crate::model_config::ModelFamily;

/// Directory of the drafter pack a run of `family` loads next to its target pack: the flat
/// `dflash2` sidecar for GLM-5.3, else the DSpark layouts. The PP stage loader asks it.
pub fn locate_draft_dir(family: ModelFamily, pack_dir: &Path) -> Option<PathBuf> {
    match family {
        ModelFamily::Glm5Next => locate_glm_draft_dir(pack_dir),
        _ => locate_dspark_dir(pack_dir),
    }
}

/// Directory of the drafter pack of a GLM-5.3 target pack: `ONECAT_DSPARK_DIR` when it holds one,
/// else the flat sidecar `dflash2` inside `pack_dir` or beside it. Without a pack directory only
/// `ONECAT_DSPARK_DIR` counts: a relative path would name whatever the working directory holds.
pub(super) fn locate_glm_draft_dir(pack_dir: &Path) -> Option<PathBuf> {
    let explicit = std::env::var_os("ONECAT_DSPARK_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    locate_glm_draft_dir_with(pack_dir, explicit)
}

/// [`locate_glm_draft_dir`] with the explicit directory given instead of read from the environment.
pub(super) fn locate_glm_draft_dir_with(
    pack_dir: &Path,
    explicit: Option<PathBuf>,
) -> Option<PathBuf> {
    let holds_pack = |dir: &Path| dir.join("rank0.1cw").is_file();
    if let Some(dir) = explicit {
        if holds_pack(&dir) {
            return Some(dir);
        }
        warn!(
            dir = %dir.display(),
            "ONECAT_DSPARK_DIR holds no drafter pack; falling back to relative drafter paths"
        );
    }
    if pack_dir.as_os_str().is_empty() {
        return None;
    }
    let beside = pack_dir.parent().map(|p| p.join(GLM5_DRAFTER_SIDECAR));
    std::iter::once(pack_dir.join(GLM5_DRAFTER_SIDECAR))
        .chain(beside)
        .find(|dir| holds_pack(dir))
}

/// The directory with the `rank0.1cw` of a drafter pack given as `dir`: `dir` itself, a nested
/// `stage0/` or a paired `dsv41_dspark/` (#2016).
fn draft_pack_in(dir: &Path) -> Option<PathBuf> {
    [
        dir.to_path_buf(),
        dir.join("stage0"),
        dir.join("dsv41_dspark"),
    ]
    .into_iter()
    .find(|cand| cand.join("rank0.1cw").is_file())
}

/// Directory of the DSpark drafter pack of a target pack: `ONECAT_DSPARK_DIR` when it holds one,
/// else `dspark` or `dsv41_dspark` inside `pack_dir` or beside it. The planner and the pipeline
/// stage loader both ask here, so they look for the sidecar in the same places.
pub fn locate_dspark_dir(pack_dir: &Path) -> Option<PathBuf> {
    let explicit = std::env::var_os("ONECAT_DSPARK_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    locate_dspark_dir_with(pack_dir, explicit)
}

/// [`locate_dspark_dir`] with the explicit directory given instead of read from the environment.
fn locate_dspark_dir_with(pack_dir: &Path, explicit: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(dir) = explicit {
        if let Some(found) = draft_pack_in(&dir) {
            if found != dir {
                info!(
                    configured = %dir.display(),
                    resolved = %found.display(),
                    "auto-resolved nested DSpark5 sidecar layout"
                );
            }
            return Some(found);
        }
        warn!(
            dir = %dir.display(),
            checked_flat = %dir.join("rank0.1cw").display(),
            checked_stage0 = %dir.join("stage0").join("rank0.1cw").display(),
            checked_sidecar = %dir.join("dsv41_dspark").join("rank0.1cw").display(),
            "ONECAT_DSPARK_DIR contains no rank0.1cw (checked root, stage0/, and dsv41_dspark/); \
             pack standalone with `onecat pack --model <dspark_src> --embed-from <main_model> --out <dspark_out> --tp <N>` \
             or point ONECAT_DSPARK_DIR at the packed directory — falling back to relative DSpark paths"
        );
    }
    let mut dirs = vec![pack_dir.join("dspark"), pack_dir.join("dsv41_dspark")];
    if let Some(parent) = pack_dir.parent() {
        dirs.push(parent.join("dspark"));
        dirs.push(parent.join("dsv41_dspark"));
    }
    dirs.into_iter().find_map(|d| draft_pack_in(&d))
}

#[cfg(test)]
#[path = "accel_draft_dir_tests.rs"]
mod tests;
