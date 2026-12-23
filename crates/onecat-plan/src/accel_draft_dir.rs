// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Where the sidecar drafter pack of a target pack lives.

use std::path::{Path, PathBuf};

use tracing::warn;

use crate::glm_weights::GLM5_DRAFTER_SIDECAR;
use crate::model_config::ModelFamily;

/// Directory names a family's sidecar drafter pack goes by.
fn draft_sidecar_names(family: ModelFamily) -> &'static [&'static str] {
    match family {
        ModelFamily::Glm5Next => &[GLM5_DRAFTER_SIDECAR],
        _ => &["dspark", "dsv41_dspark"],
    }
}

pub(super) fn dspark_candidate_has_rank0(dir: &Path) -> bool {
    dir.join("rank0.1cw").is_file()
        || dir.join("stage0").join("rank0.1cw").is_file()
        || dir.join("dsv41_dspark").join("rank0.1cw").is_file()
}

/// Whether `dir` holds the family's drafter pack: GLM's sidecar is a flat pack, the DSpark
/// families also pack one per pipeline stage or nest it.
fn holds_draft_pack(family: ModelFamily, dir: &Path) -> bool {
    match family {
        ModelFamily::Glm5Next => dir.join("rank0.1cw").is_file(),
        _ => dspark_candidate_has_rank0(dir),
    }
}

fn warn_no_draft_pack(family: ModelFamily, dir: &Path) {
    match family {
        ModelFamily::Glm5Next => warn!(
            dir = %dir.display(),
            "ONECAT_DSPARK_DIR holds no drafter pack; falling back to relative drafter paths"
        ),
        _ => warn!(
            configured = %dir.display(),
            checked_flat = %dir.join("rank0.1cw").display(),
            checked_stage0 = %dir.join("stage0").join("rank0.1cw").display(),
            checked_sidecar = %dir.join("dsv41_dspark").join("rank0.1cw").display(),
            "ONECAT_DSPARK_DIR contains no rank0.1cw (checked root, stage0/, and dsv41_dspark/); \
             pack standalone with `onecat pack --model <dspark_src> --embed-from <main_model> --out <dspark_out> --tp <N>` \
             or point ONECAT_DSPARK_DIR at the packed directory — falling back to relative DSpark paths"
        ),
    }
}

/// Directory of the sidecar drafter pack next to a target pack: `ONECAT_DSPARK_DIR` when it holds
/// one, else the family's sidecar name inside `pack_dir` or beside it. The one place that knows
/// where drafter packs live; the plan and the PP stage loader both ask it.
pub fn locate_draft_dir(family: ModelFamily, pack_dir: &Path) -> Option<PathBuf> {
    let explicit = std::env::var_os("ONECAT_DSPARK_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    locate_draft_dir_with(family, pack_dir, explicit)
}

/// [`locate_draft_dir`] with the explicit directory given instead of read from the environment.
pub(super) fn locate_draft_dir_with(
    family: ModelFamily,
    pack_dir: &Path,
    explicit: Option<PathBuf>,
) -> Option<PathBuf> {
    if let Some(dir) = explicit {
        if holds_draft_pack(family, &dir) {
            return Some(dir);
        }
        warn_no_draft_pack(family, &dir);
    }
    let names = draft_sidecar_names(family);
    let mut dirs: Vec<PathBuf> = names.iter().map(|name| pack_dir.join(name)).collect();
    if let Some(parent) = pack_dir.parent() {
        dirs.extend(names.iter().map(|name| parent.join(name)));
    }
    dirs.into_iter().find(|d| holds_draft_pack(family, d))
}
