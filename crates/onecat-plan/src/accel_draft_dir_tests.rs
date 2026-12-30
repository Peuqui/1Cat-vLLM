// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::{
    draft_pack_in, locate_draft_dir, locate_dspark_dir, locate_dspark_dir_with,
    locate_glm_draft_dir_with,
};
use crate::glm_weights::GLM5_DRAFTER_SIDECAR;
use crate::model_config::ModelFamily;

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
    assert_eq!(locate_dspark_dir_with(&pack, None), None);
    // A directory without `rank0.1cw` is no pack.
    fs::create_dir_all(root.0.join("dspark")).expect("mkdir empty sidecar");
    assert_eq!(locate_dspark_dir_with(&pack, None), None);
    for holds in [
        root.0.join("dsv41_dspark"),
        root.0.join("dspark"),
        pack.join("dsv41_dspark"),
        pack.join("dspark"),
    ] {
        write_rank0(&holds);
        assert_eq!(locate_dspark_dir_with(&pack, None), Some(holds));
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
        locate_dspark_dir_with(&pack, Some(explicit.clone())),
        Some(pack.join("dspark"))
    );
    write_rank0(&explicit.join("stage0"));
    assert_eq!(
        locate_dspark_dir_with(&pack, Some(explicit.clone())),
        Some(explicit.join("stage0"))
    );
}

/// GLM-5.3 keeps its drafter as a flat pack named `dflash2`; the staged and nested layouts of the
/// DSpark families are not looked into.
#[test]
fn the_glm_drafter_is_the_flat_dflash2_sidecar_of_the_target_pack() {
    let tmp = std::env::temp_dir().join(format!("onecat_glm_draft_dir_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let stage = tmp.join("stage2");
    let pack = |dir: &Path| {
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join("rank0.1cw"), b"x").unwrap();
    };
    fs::create_dir_all(&stage).unwrap();
    let find = |explicit: Option<PathBuf>| locate_glm_draft_dir_with(&stage, explicit);
    assert_eq!(find(None), None);
    pack(&stage.join("dspark"));
    pack(&tmp.join("dflash2").join("stage0"));
    assert_eq!(find(None), None, "neither a DSpark name nor a nested pack");
    pack(&tmp.join("dflash2"));
    assert_eq!(find(None), Some(tmp.join("dflash2")));
    pack(&stage.join("dflash2"));
    assert_eq!(find(None), Some(stage.join("dflash2")));
    let explicit = tmp.join("elsewhere");
    assert_eq!(find(Some(explicit.clone())), Some(stage.join("dflash2")));
    pack(&explicit);
    assert_eq!(find(Some(explicit.clone())), Some(explicit));
    let _ = fs::remove_dir_all(&tmp);
}

/// Without a pack directory the sidecar is not looked for: `dflash2` would then name a directory
/// of whatever the process was started in. The working directory is the process's, so the check
/// runs in a process of its own that starts in a directory with such a sidecar.
#[test]
fn without_a_pack_directory_the_working_directory_holds_no_drafter() {
    const CHILD: &str = "ONECAT_TEST_DRAFTER_CWD_CHILD";
    if std::env::var_os(CHILD).is_some() {
        assert!(Path::new("dflash2/rank0.1cw").is_file());
        assert_eq!(locate_glm_draft_dir_with(Path::new(""), None), None);
        return;
    }
    let tmp = std::env::temp_dir().join(format!("onecat_drafter_cwd_{}", std::process::id()));
    write_rank0(&tmp.join("dflash2"));
    let name = "accel::accel_draft_dir::tests::without_a_pack_directory_the_working_directory_holds_no_drafter";
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([name, "--exact"])
        .env(CHILD, "1")
        .current_dir(&tmp)
        .output()
        .unwrap();
    fs::remove_dir_all(&tmp).unwrap();
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && text.contains("1 passed"),
        "{text}"
    );
}

/// The PP stage loader asks for the drafter by family: GLM-5.3 takes its `dflash2` sidecar,
/// DeepSeek the DSpark layout of the same pack directory.
#[test]
fn a_pp_stage_loads_the_drafter_pack_of_its_family() {
    let root = Root::new();
    let pack = root.0.join("pack");
    write_rank0(&pack.join(GLM5_DRAFTER_SIDECAR));
    write_rank0(&pack.join("dsv41_dspark"));
    assert_eq!(
        locate_draft_dir(ModelFamily::Glm5Next, &pack),
        Some(pack.join(GLM5_DRAFTER_SIDECAR))
    );
    assert_eq!(
        locate_draft_dir(ModelFamily::DeepseekV41, &pack),
        locate_dspark_dir(&pack)
    );
    assert_ne!(
        locate_draft_dir(ModelFamily::DeepseekV41, &pack),
        Some(pack.join(GLM5_DRAFTER_SIDECAR))
    );
}
