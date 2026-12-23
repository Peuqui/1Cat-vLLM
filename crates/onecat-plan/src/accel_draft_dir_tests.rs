// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

use super::spec_tests::TempDir;
use crate::ModelFamily;

#[test]
fn locate_draft_dir_finds_the_sidecar_beside_and_inside_the_target_pack() {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "onecat_locate_draft_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let pack = root.join("pack");
    fs::create_dir_all(&pack).unwrap();
    assert_eq!(
        super::accel_draft_dir::locate_draft_dir_with(ModelFamily::DeepseekV41, &pack, None),
        None,
        "no sidecar yet"
    );

    let beside = root.join("dsv41_dspark");
    fs::create_dir_all(&beside).unwrap();
    assert_eq!(
        super::accel_draft_dir::locate_draft_dir_with(ModelFamily::DeepseekV41, &pack, None),
        None,
        "a directory without rank0.1cw is no pack"
    );
    fs::write(beside.join("rank0.1cw"), b"x").unwrap();
    assert_eq!(
        super::accel_draft_dir::locate_draft_dir_with(ModelFamily::DeepseekV41, &pack, None),
        Some(beside)
    );

    let inside = pack.join("dspark");
    fs::create_dir_all(&inside).unwrap();
    fs::write(inside.join("rank0.1cw"), b"x").unwrap();
    assert_eq!(
        super::accel_draft_dir::locate_draft_dir_with(ModelFamily::DeepseekV41, &pack, None),
        Some(inside),
        "the pack's own sidecar wins"
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn locate_draft_dir_prefers_a_valid_explicit_directory() {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "onecat_locate_explicit_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let pack = root.join("pack");
    let explicit = root.join("elsewhere");
    fs::create_dir_all(pack.join("dspark")).unwrap();
    fs::create_dir_all(&explicit).unwrap();
    fs::write(pack.join("dspark").join("rank0.1cw"), b"x").unwrap();
    assert_eq!(
        super::accel_draft_dir::locate_draft_dir_with(
            ModelFamily::DeepseekV41,
            &pack,
            Some(explicit.clone())
        ),
        Some(pack.join("dspark")),
        "an explicit directory without rank0.1cw is skipped"
    );
    fs::write(explicit.join("rank0.1cw"), b"x").unwrap();
    assert_eq!(
        super::accel_draft_dir::locate_draft_dir_with(
            ModelFamily::DeepseekV41,
            &pack,
            Some(explicit.clone())
        ),
        Some(explicit)
    );
    let _ = fs::remove_dir_all(&root);
}

/// A GLM pipeline pack keeps its drafter in `dflash2`; the DeepSeek sidecar names find nothing
/// there and the GLM name finds nothing in a DeepSeek pack.
#[test]
fn locate_draft_dir_uses_the_sidecar_name_of_the_family() {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let root = std::env::temp_dir().join(format!(
        "onecat_locate_glm_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let pack = root.join("glm-pack");
    for name in ["dflash2", "dspark"] {
        fs::create_dir_all(pack.join(name)).unwrap();
        fs::write(pack.join(name).join("rank0.1cw"), b"x").unwrap();
    }
    assert_eq!(
        super::accel_draft_dir::locate_draft_dir_with(ModelFamily::Glm5Next, &pack, None),
        Some(pack.join("dflash2"))
    );
    assert_eq!(
        super::accel_draft_dir::locate_draft_dir_with(ModelFamily::DeepseekV41, &pack, None),
        Some(pack.join("dspark"))
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn dspark_candidate_detects_flat_stage0_and_sidecar_layouts() {
    let root = TempDir::new("plan_dspark_layouts");
    let stage0 = root.0.join("nested").join("stage0");
    fs::create_dir_all(&stage0).expect("mkdir stage0");
    fs::write(stage0.join("rank0.1cw"), b"ok").expect("write rank0");
    assert!(super::accel_draft_dir::dspark_candidate_has_rank0(
        &root.0.join("nested")
    ));
    assert!(!super::accel_draft_dir::dspark_candidate_has_rank0(
        &root.0.join("missing")
    ));
}

/// GLM's sidecar is a flat pack: a staged layout below it does not count for GLM.
#[test]
fn only_the_dspark_families_take_a_staged_drafter_sidecar() {
    let root = TempDir::new("plan_staged_drafter");
    for name in ["dflash2", "dspark"] {
        let stage0 = root.0.join(name).join("stage0");
        fs::create_dir_all(&stage0).expect("mkdir stage0");
        fs::write(stage0.join("rank0.1cw"), b"ok").expect("write rank0");
    }
    let locate = |family| super::accel_draft_dir::locate_draft_dir_with(family, &root.0, None);
    assert_eq!(locate(ModelFamily::Glm5Next), None);
    assert_eq!(
        locate(ModelFamily::DeepseekV41),
        Some(root.0.join("dspark"))
    );
}
