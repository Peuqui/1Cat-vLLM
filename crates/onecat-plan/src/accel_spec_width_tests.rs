// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — The GLM drafter pack and the width of the last pipeline stage it runs on.
// A child of `accel_spec_tests.rs`, whose pack writers and test scaffold it uses.

use std::fs;

use super::{
    TempDir, dflash2_manifest, probe_onecw_pack, write_minimal_onecw, write_onecw_manifest,
};
use crate::accel::resolve_glm_drafter;
use crate::config::EngineConfig;
use crate::fixtures::glm_config;
use crate::stage_layout::StageLayout;

/// The drafter runs on the last pipeline stage, one rank of its pack per card: a pack cut for
/// another number of cards is refused with both numbers, whatever the other stages' widths are.
#[test]
fn a_glm_drafter_pack_cut_for_another_width_than_the_last_stage_is_refused() {
    let root = TempDir::new("glm_drafter_width");
    let stage = root.0.join("stage1");
    fs::create_dir_all(&stage).unwrap();
    write_minimal_onecw(
        &stage.join("rank0.1cw"),
        &["model.layers.10.mlp.gate.weight"],
    );
    let sidecar = root.0.join("dflash2");
    fs::create_dir_all(&sidecar).unwrap();
    // The header written here names four cards.
    write_onecw_manifest(&sidecar.join("rank0.1cw"), &dflash2_manifest(&[]));
    assert_eq!(probe_onecw_pack(&sidecar).unwrap().tp_size, 4);

    let model_cfg = glm_config().unwrap();
    let with_widths = |widths: &str| EngineConfig {
        pack_dir: stage.clone(),
        stage_layout: StageLayout::parse(widths).unwrap(),
        ..EngineConfig::default()
    };
    for (widths, last) in [("1,1", 1), ("4,1", 1), ("1,2,2", 2), ("4,8", 8)] {
        let error = resolve_glm_drafter(&with_widths(widths), &model_cfg)
            .unwrap_err()
            .to_string();
        assert_eq!(
            error,
            format!(
                "the drafter pack in '{}' is cut for 4 card(s), but the last pipeline stage runs \
                 on {last}",
                sidecar.display()
            ),
            "widths {widths}"
        );
    }
    for widths in ["1,4", "4,4", "2,1,4"] {
        assert!(
            resolve_glm_drafter(&with_widths(widths), &model_cfg).is_ok(),
            "widths {widths}"
        );
    }

    // The width is the `tp_size` of the header (bytes 64..68), not its world size (60..64).
    let pack = sidecar.join("rank0.1cw");
    let mut bytes = fs::read(&pack).unwrap();
    bytes[64..68].copy_from_slice(&2u32.to_le_bytes());
    fs::write(&pack, bytes).unwrap();
    assert_eq!(probe_onecw_pack(&sidecar).unwrap().tp_size, 2);
    assert!(resolve_glm_drafter(&with_widths("1,2,2"), &model_cfg).is_ok());
    let error = resolve_glm_drafter(&with_widths("1,4"), &model_cfg)
        .unwrap_err()
        .to_string();
    assert_eq!(
        error,
        format!(
            "the drafter pack in '{}' is cut for 2 card(s), but the last pipeline stage runs on 4",
            sidecar.display()
        )
    );
}
