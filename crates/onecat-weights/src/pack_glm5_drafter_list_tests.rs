// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The tensor lists the planner is given before the drafter is packed are those of the rank files.

use std::fs;
use std::path::Path;

use onecat_plan::{PackManifest, test_env};

use super::cut_tests::{TinyDrafter, scratch, write_drafter};
use super::{pack_glm5_drafter, planned_glm5_drafter_ranks};
use crate::tiny_glm_checkpoint_tests::TinyGlm;

/// Everything of a list the planner reads; the positions in a file are the writer's.
fn listed(manifest: &PackManifest) -> Vec<(String, String, String, Vec<i64>, u64)> {
    let mut tensors: Vec<_> = manifest
        .tensors
        .iter()
        .map(|t| {
            (
                t.name.clone(),
                t.dtype.clone(),
                t.layout.clone(),
                t.shape.clone(),
                t.nbytes,
            )
        })
        .collect();
    tensors.sort();
    tensors
}

fn assert_lists_of_pack(ranks: &[PackManifest], pack: &Path, width: usize) {
    assert_eq!(ranks.len(), width);
    for (rank, planned) in ranks.iter().enumerate() {
        let written = PackManifest::read(&pack.join(format!("rank{rank}.1cw"))).unwrap();
        let what = format!("rank {rank} of {width}");
        assert_eq!(listed(planned), listed(&written), "{what}");
        assert!(!written.meta.is_empty(), "{what}");
        assert_eq!(planned.meta, written.meta, "{what}");
        assert_eq!(planned.arena_bytes, written.arena_bytes, "{what}");
        assert_eq!(planned.tp_size, written.tp_size, "{what}");
        assert_eq!(planned.pp_size, written.pp_size, "{what}");
    }
}

#[test]
fn the_planned_rank_lists_are_those_of_the_written_rank_files() {
    let target = TinyGlm::write("drafter-list");
    let root = scratch("list");
    for (kind, fp16, fp8) in [
        ("bf16", false, false),
        ("fp16", true, false),
        ("fp8", false, true),
    ] {
        let drafter = root.join(kind);
        write_drafter(
            &drafter,
            &TinyDrafter {
                fp16,
                fp8,
                ..TinyDrafter::default()
            },
        );
        for width in [1, 2] {
            let pack = root.join(format!("{kind}-{width}"));
            pack_glm5_drafter(&drafter, target.dir(), &pack, width).unwrap();
            let ranks = planned_glm5_drafter_ranks(&drafter, target.dir(), width).unwrap();
            assert!(ranks.iter().all(|rank| rank.source == drafter));
            assert_lists_of_pack(&ranks, &pack, width);
        }
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
#[ignore = "needs the headers of the real drafter, model and drafter pack of GLM-5.3-Flash"]
fn the_planned_rank_lists_of_the_real_drafter_are_those_of_its_pack() {
    let path = |name| test_env::require_path(name).unwrap();
    let ranks =
        planned_glm5_drafter_ranks(&path("GLM_DFLASH2_DRAFTER_DIR"), &path("GLM_MODEL_DIR"), 2)
            .unwrap();
    for rank in &ranks {
        println!(
            "{} tensors, {} arena bytes, meta {:?}",
            rank.tensors.len(),
            rank.arena_bytes,
            rank.meta
        );
    }
    assert_lists_of_pack(&ranks, &path("GLM_DFLASH2_PACK_DIR"), 2);
}
