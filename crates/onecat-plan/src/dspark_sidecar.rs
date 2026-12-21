// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Where the last pipeline stage finds its DSpark draft sidecar.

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

/// Resolves a DSpark5 sidecar pack directory, accepting flat (`dir/rank0.1cw`) as well as
/// nested `stage0/` (`dir/stage0/rank0.1cw`) and paired `dsv41_dspark/` layouts (#2016).
pub fn resolve_dspark_candidate(dir: &std::path::Path) -> Option<PathBuf> {
    [
        dir.to_path_buf(),
        dir.join("stage0"),
        dir.join("dsv41_dspark"),
    ]
    .into_iter()
    .find(|cand| cand.join("rank0.1cw").is_file())
}

/// The DSpark sidecar of the stage pack in `pack_dir`: `ONECAT_DSPARK_DIR` when it holds a pack,
/// else `dspark` or the packer's sidecar directory, inside the pack directory first and then next
/// to it. A run with `--embed-on-host` takes the sidecar packed for it first; a sidecar that holds
/// its embedding (for example one `onecat pack` wrote) also loads then, its embedding pinned in host
/// memory. A run without the flag never looks at the shared one, which it could not load.
pub fn locate_dspark_sidecar(pack_dir: &Path, embed_on_host: bool) -> Option<PathBuf> {
    let explicit = std::env::var_os("ONECAT_DSPARK_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    if let Some(dir) = explicit {
        if let Some(resolved) = resolve_dspark_candidate(&dir) {
            if resolved != dir {
                info!(
                    configured = %dir.display(),
                    resolved = %resolved.display(),
                    "auto-resolved nested DSpark5 sidecar layout"
                );
            }
            return Some(resolved);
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
    let bases = std::iter::once(pack_dir).chain(pack_dir.parent());
    bases
        .flat_map(|base| names.iter().map(move |name| base.join(name)))
        .find_map(|dir| resolve_dspark_candidate(&dir))
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn a_run_without_the_flag_never_takes_the_sidecar_packed_for_embed_on_host() {
        let root =
            std::env::temp_dir().join(format!("onecat_dspark_locate_{}", std::process::id()));
        let pack = root.join("stage");
        let shared = root.join(DSPARK_SHARED_EMBED_SIDECAR_DIR);
        let plain = root.join(DSPARK_SIDECAR_DIR);
        for dir in [&pack, &shared] {
            fs::create_dir_all(dir).unwrap();
        }
        fs::write(shared.join("rank0.1cw"), b"x").unwrap();
        assert_eq!(locate_dspark_sidecar(&pack, true), Some(shared.clone()));
        assert_eq!(locate_dspark_sidecar(&pack, false), None);
        fs::create_dir_all(&plain).unwrap();
        fs::write(plain.join("rank0.1cw"), b"x").unwrap();
        assert_eq!(locate_dspark_sidecar(&pack, false), Some(plain.clone()));
        assert_eq!(locate_dspark_sidecar(&pack, true), Some(shared.clone()));
        fs::remove_dir_all(&shared).unwrap();
        assert_eq!(locate_dspark_sidecar(&pack, true), Some(plain));
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn resolve_dspark_candidate_accepts_flat_stage0_and_sidecar_layouts() {
        let base =
            std::env::temp_dir().join(format!("onecat_dspark_resolve_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let stage0 = base.join("nested").join("stage0");
        std::fs::create_dir_all(&stage0).expect("mkdir stage0");
        std::fs::write(stage0.join("rank0.1cw"), b"ok").expect("write rank0");
        assert_eq!(
            resolve_dspark_candidate(&base.join("nested")).as_deref(),
            Some(stage0.as_path())
        );

        let sidecar = base.join("paired").join("dsv41_dspark");
        std::fs::create_dir_all(&sidecar).expect("mkdir sidecar");
        std::fs::write(sidecar.join("rank0.1cw"), b"ok").expect("write rank0");
        assert_eq!(
            resolve_dspark_candidate(&base.join("paired")).as_deref(),
            Some(sidecar.as_path())
        );

        let flat = base.join("flat");
        std::fs::create_dir_all(&flat).expect("mkdir flat");
        std::fs::write(flat.join("rank0.1cw"), b"ok").expect("write rank0");
        assert_eq!(
            resolve_dspark_candidate(&flat).as_deref(),
            Some(flat.as_path())
        );

        assert!(resolve_dspark_candidate(&base.join("missing")).is_none());
        let _ = std::fs::remove_dir_all(&base);
    }
}
