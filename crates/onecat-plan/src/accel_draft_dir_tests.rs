// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::{
    DSPARK_SHARED_EMBED_SIDECAR_DIR, DSPARK_SIDECAR_DIR, draft_pack_in, locate_dspark_dir_with,
};

/// An empty directory, removed again when the test ends.
struct Root(PathBuf);

impl Root {
    fn new() -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "onecat_draft_dir_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir root");
        Self(dir)
    }
}

impl Drop for Root {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_rank0(dir: &Path) {
    fs::create_dir_all(dir).expect("mkdir pack");
    fs::write(dir.join("rank0.1cw"), b"ok").expect("write rank0");
}

#[test]
fn a_drafter_pack_is_found_flat_in_stage0_and_in_its_dsv41_directory() {
    let root = Root::new();
    for (given, holds) in [
        ("flat", "flat"),
        ("nested", "nested/stage0"),
        ("paired", "paired/dsv41_dspark"),
    ] {
        write_rank0(&root.0.join(holds));
        assert_eq!(
            draft_pack_in(&root.0.join(given)),
            Some(root.0.join(holds)),
            "{given}"
        );
    }
    assert_eq!(draft_pack_in(&root.0.join("missing")), None);
}

/// Each place is added in front of the ones before it: the more specific one wins.
#[test]
fn the_sidecar_is_looked_up_inside_the_target_pack_before_beside_it() {
    let root = Root::new();
    let pack = root.0.join("pack");
    fs::create_dir_all(&pack).expect("mkdir pack");
    assert_eq!(locate_dspark_dir_with(&pack, false, None), None);
    // A directory without `rank0.1cw` is no pack.
    fs::create_dir_all(root.0.join("dspark")).expect("mkdir empty sidecar");
    assert_eq!(locate_dspark_dir_with(&pack, false, None), None);
    for holds in [
        root.0.join("dsv41_dspark"),
        root.0.join("dspark"),
        pack.join("dsv41_dspark"),
        pack.join("dspark"),
    ] {
        write_rank0(&holds);
        assert_eq!(locate_dspark_dir_with(&pack, false, None), Some(holds));
    }
}

#[test]
fn an_explicit_directory_wins_only_when_it_holds_a_pack() {
    let root = Root::new();
    let pack = root.0.join("pack");
    let explicit = root.0.join("elsewhere");
    write_rank0(&pack.join("dspark"));
    fs::create_dir_all(&explicit).expect("mkdir explicit");
    assert_eq!(
        locate_dspark_dir_with(&pack, false, Some(explicit.clone())),
        Some(pack.join("dspark"))
    );
    write_rank0(&explicit.join("stage0"));
    assert_eq!(
        locate_dspark_dir_with(&pack, false, Some(explicit.clone())),
        Some(explicit.join("stage0"))
    );
}

/// The shared sidecar has no embedding of its own, so a run without `--embed-on-host` could not load
/// it. A run with the flag prefers it, but also loads the plain one.
#[test]
fn only_a_run_with_embed_on_host_takes_the_sidecar_packed_for_it() {
    let root = Root::new();
    let pack = root.0.join("pack");
    let shared = root.0.join(DSPARK_SHARED_EMBED_SIDECAR_DIR);
    let plain = root.0.join(DSPARK_SIDECAR_DIR);
    fs::create_dir_all(&pack).expect("mkdir pack");
    write_rank0(&shared);
    assert_eq!(
        locate_dspark_dir_with(&pack, true, None),
        Some(shared.clone())
    );
    assert_eq!(locate_dspark_dir_with(&pack, false, None), None);
    write_rank0(&plain);
    assert_eq!(
        locate_dspark_dir_with(&pack, false, None),
        Some(plain.clone())
    );
    assert_eq!(
        locate_dspark_dir_with(&pack, true, None),
        Some(shared.clone())
    );
    fs::remove_dir_all(&shared).expect("remove the shared sidecar");
    assert_eq!(locate_dspark_dir_with(&pack, true, None), Some(plain));
}
