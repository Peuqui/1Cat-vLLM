// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Where the DSpark sidecar drafter pack of a target pack lives.

use std::path::{Path, PathBuf};

use tracing::{info, warn};

/// Directory, next to the stage packs, of the DSpark sidecar the DeepSeek V4.1 packer writes.
pub const DSPARK_SIDECAR_DIR: &str = "dsv41_dspark";

/// The sidecar packed for an `--embed-on-host` run: its embedding is the shared host file of the
/// first stage. It has a directory of its own, so a run without the flag keeps its own sidecar.
pub const DSPARK_SHARED_EMBED_SIDECAR_DIR: &str = "dsv41_dspark_embed_on_host";

/// The sidecar directory the packer writes for a run with or without `--embed-on-host`.
pub const fn dspark_sidecar_dir_name(embed_on_host: bool) -> &'static str {
    if embed_on_host {
        DSPARK_SHARED_EMBED_SIDECAR_DIR
    } else {
        DSPARK_SIDECAR_DIR
    }
}

/// The directory with the `rank0.1cw` of a drafter pack given as `dir`: `dir` itself, a nested
/// `stage0/` or a paired `dsv41_dspark/` (#2016).
fn draft_pack_in(dir: &Path) -> Option<PathBuf> {
    [
        dir.to_path_buf(),
        dir.join("stage0"),
        dir.join(DSPARK_SIDECAR_DIR),
    ]
    .into_iter()
    .find(|cand| cand.join("rank0.1cw").is_file())
}

/// Directory of the DSpark drafter pack of a target pack: `ONECAT_DSPARK_DIR` when it holds one,
/// else `dspark` or the packer's sidecar directory, inside `pack_dir` first and then beside it. The
/// planner and the pipeline stage loader both ask here, so they look for the sidecar in the same
/// places. A run with `--embed-on-host` takes the sidecar packed for it first; a sidecar that holds
/// its embedding (for example one `onecat pack` wrote) also loads then, its embedding pinned in host
/// memory. A run without the flag never looks at the shared one, which it could not load.
pub fn locate_dspark_dir(pack_dir: &Path, embed_on_host: bool) -> Option<PathBuf> {
    let explicit = std::env::var_os("ONECAT_DSPARK_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    locate_dspark_dir_with(pack_dir, embed_on_host, explicit)
}

/// [`locate_dspark_dir`] with the explicit directory given instead of read from the environment.
fn locate_dspark_dir_with(
    pack_dir: &Path,
    embed_on_host: bool,
    explicit: Option<PathBuf>,
) -> Option<PathBuf> {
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
    let mut names = vec!["dspark"];
    if embed_on_host {
        names.push(DSPARK_SHARED_EMBED_SIDECAR_DIR);
    }
    names.push(DSPARK_SIDECAR_DIR);
    std::iter::once(pack_dir)
        .chain(pack_dir.parent())
        .flat_map(|base| names.iter().map(move |name| base.join(name)))
        .find_map(|dir| draft_pack_in(&dir))
}

#[cfg(test)]
#[path = "accel_draft_dir_tests.rs"]
mod tests;
