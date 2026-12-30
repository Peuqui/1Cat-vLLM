// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Tests of the step lifetimes of the stage scratch (`scratch_layout.rs`,
// `glm_scratch_steps.rs`); no GPU needed.

use crate::fixtures::glm_config;
use crate::glm_scratch::{
    GlmScratchDims, GlmStageLayers, GlmStageScratchBytes, IndexerOwned, glm_stage_scratch_bytes,
};
use crate::glm_scratch_layout::HOLE_BUFFERS;
use crate::glm_tp::GlmTpDims;
use crate::scratch_layout::{
    PersistentScratch, ScratchLife, ScratchPhase, ScratchSteps, scratch_aligned,
};
use crate::scratch_layout_tests::MIB;

#[test]
fn steps_are_bits_of_the_launch_order() {
    assert!(ScratchSteps::at(3).overlaps(ScratchSteps::span(2, 5)));
    assert!(!ScratchSteps::at(6).overlaps(ScratchSteps::span(2, 5)));
    assert!(ScratchSteps::span(0, 2).overlaps(ScratchSteps::span(2, 4)));
    assert!(!ScratchSteps::span(0, 1).overlaps(ScratchSteps::span(2, 4)));
    assert!(
        ScratchSteps::at(1)
            .or(ScratchSteps::at(7))
            .overlaps(ScratchSteps::at(7))
    );
    assert!(
        !ScratchSteps::at(1)
            .or(ScratchSteps::at(7))
            .overlaps(ScratchSteps::at(4))
    );
    assert_eq!(ScratchSteps::span(0, 63), ScratchSteps::ALL);
}

/// Buffers of one phase share memory exactly when no step is common: `a` and `c` follow one another,
/// `b` is alive across both.
#[test]
fn buffers_of_one_phase_share_memory_only_in_different_steps() {
    let phase = ScratchPhase(0);
    let mut phased = PersistentScratch::new().into_phases();
    let a = phased.place_during(phase, "a", 1024, ScratchSteps::span(0, 1));
    let b = phased.place_during(phase, "b", 512, ScratchSteps::span(1, 2));
    let c = phased.place_during(phase, "c", 1024, ScratchSteps::span(2, 3));
    let d = phased.place_during(phase, "d", 256, ScratchSteps::at(5));
    let layout = phased.finish();
    // `a` and `c` never meet: same memory; `b` meets both: behind them. `d` meets nobody.
    assert_eq!(a.offset, 0);
    assert_eq!(c.offset, 0);
    assert_eq!(b.offset, 1024);
    assert_eq!(d.offset, 0);
    assert_eq!(layout.total(), 1024 + 512);
}

/// A buffer alive in every step (`ScratchSteps::ALL`) shares with no buffer of its phase.
#[test]
fn a_buffer_of_all_steps_gets_memory_of_its_own_in_its_phase() {
    let phase = ScratchPhase(0);
    let mut phased = PersistentScratch::new().into_phases();
    let a = phased.place_during(phase, "a", 1000, ScratchSteps::ALL);
    let b = phased.place_during(phase, "b", 1000, ScratchSteps::at(9));
    assert_ne!(a.offset, b.offset);
}

fn stage0_layers(cfg: &crate::ModelConfig) -> GlmStageLayers {
    GlmStageLayers::from_model_config(cfg, 0, 10, true).unwrap()
}

fn stage0_bytes(tokens: usize) -> GlmStageScratchBytes {
    let cfg = glm_config().unwrap();
    glm_stage_scratch_bytes(
        &GlmScratchDims::from_model_config(&cfg, &GlmTpDims::new(&cfg, 1).unwrap()),
        &stage0_layers(&cfg),
        tokens,
        64 * MIB,
        IndexerOwned {
            seqs: 4,
            blocks_per_seq: 65_537,
        },
    )
}

/// The disjoint layout is what the GPU tests read buffers from: no two non-empty buffers share a
/// byte, and it holds the same buffers as the shared one.
#[test]
fn the_disjoint_layout_shares_nothing_and_holds_the_same_buffers() {
    let bytes = stage0_bytes(4096);
    let disjoint = bytes.layout_disjoint().layout;
    let shared = bytes.layout().layout;
    let mut all = disjoint.placements().to_vec();
    all.sort_by_key(|p| p.slot.offset);
    for pair in all.windows(2) {
        assert!(
            pair[0].slot.bytes == 0
                || pair[1].slot.bytes == 0
                || pair[0].slot.end() <= pair[1].slot.offset,
            "{} and {} overlap",
            pair[0].name,
            pair[1].name
        );
    }
    // A hole buffer has its least size in the disjoint layout and the hole it found in the shared one.
    let names = |layout: &crate::ScratchLayout, holes: bool| {
        let mut names: Vec<_> = layout
            .placements()
            .iter()
            .filter(|p| HOLE_BUFFERS.contains(&p.name) == holes)
            .map(|p| (p.name, p.slot.bytes))
            .collect();
        names.sort();
        names
    };
    assert_eq!(names(&disjoint, false), names(&shared, false));
    let (least, found) = (names(&disjoint, true), names(&shared, true));
    assert_eq!(least.len(), HOLE_BUFFERS.len());
    assert_eq!(found.len(), least.len());
    for (least, found) in least.iter().zip(&found) {
        assert_eq!(least.0, found.0);
        // A stage without the block of a hole buffer has none, in both layouts.
        assert_eq!(least.1 == 0, found.1 == 0, "{least:?} {found:?}");
        assert!(least.1 <= found.1, "{least:?} {found:?}");
    }
    let sum: usize = disjoint
        .placements()
        .iter()
        .map(|p| scratch_aligned(p.slot.bytes))
        .sum();
    assert_eq!(disjoint.total(), sum);
    assert!(shared.total() < disjoint.total());
}

/// No block keeps a workspace of its own alive for the whole step: every workspace sits in its
/// phase and the stage holds no persistent one.
#[test]
fn workspaces_are_phase_buffers_not_persistent_ones() {
    let layout = stage0_bytes(4096).layout().layout;
    let workspaces: Vec<_> = layout
        .placements()
        .iter()
        .filter(|p| {
            p.name.ends_with("workspace") && p.name != "mla.attn_workspace" && p.slot.bytes > 0
        })
        .collect();
    let names: Vec<_> = workspaces.iter().map(|p| p.name).collect();
    for expected in [
        "kda.workspace",
        "mla.workspace",
        "dense.workspace",
        "moe.workspace",
    ] {
        assert!(names.contains(&expected), "{expected} in {names:?}");
    }
    assert!(!names.contains(&"head.workspace"), "stage 0 has no head");
    for workspace in workspaces {
        assert!(
            matches!(workspace.life, ScratchLife::Phase(_)),
            "{}",
            workspace.name
        );
    }
}

/// The dense MLP of layers 0..3 shares the memory of the other phases: at the full chunk it costs
/// the first stage nothing (a stage that sizes the MoE and the attention anyway).
#[test]
fn the_dense_mlp_costs_nothing_at_the_full_chunk() {
    let cfg = glm_config().unwrap();
    let with_dense = stage0_bytes(4096);
    let without_dense = glm_stage_scratch_bytes(
        &GlmScratchDims::from_model_config(&cfg, &GlmTpDims::new(&cfg, 1).unwrap()),
        &GlmStageLayers {
            has_dense: false,
            ..stage0_layers(&cfg)
        },
        4096,
        64 * MIB,
        IndexerOwned {
            seqs: 4,
            blocks_per_seq: 65_537,
        },
    );
    assert!(with_dense.dense_workspace > 0 && without_dense.dense_workspace == 0);
    assert_eq!(with_dense.total(), without_dense.total());
}

/// The last stage's head has a workspace in its own phase, the others have none.
#[test]
fn only_the_last_stage_holds_a_head_workspace() {
    let cfg = glm_config().unwrap();
    let dims = GlmScratchDims::from_model_config(&cfg, &GlmTpDims::new(&cfg, 1).unwrap());
    let owned = IndexerOwned {
        seqs: 4,
        blocks_per_seq: 1025,
    };
    let bytes = |first: usize, count: usize| {
        glm_stage_scratch_bytes(
            &dims,
            &GlmStageLayers::from_model_config(&cfg, first, count, first == 0).unwrap(),
            1024,
            64 * MIB,
            owned,
        )
    };
    assert_eq!(bytes(0, 10).head_workspace, 0);
    // The least the head's GEMM computes in chunks with: 8 columns of the hidden size in FP16.
    assert_eq!(bytes(35, 10).head_workspace, 8 * cfg.hidden_size * 2);
    let last = GlmStageLayers::from_model_config(&cfg, 35, 10, false).unwrap();
    assert!(last.is_last);
}

/// The stage's MLP kinds come from `mlp_layer_types`: layers 0..3 are dense, the rest MoE, and a
/// config without the list is refused instead of being taken for MoE layers.
#[test]
fn a_stage_knows_its_mlp_kinds_only_from_the_config_list() {
    let mut cfg = glm_config().unwrap();
    let kinds = |first: usize, count: usize| {
        let layers = GlmStageLayers::from_model_config(&cfg, first, count, first == 0).unwrap();
        (layers.has_dense, layers.has_moe)
    };
    assert_eq!(kinds(0, 3), (true, false));
    assert_eq!(kinds(0, 10), (true, true));
    assert_eq!(kinds(3, 10), (false, true));
    cfg.dense_mlp_layers.clear();
    let err = GlmStageLayers::from_model_config(&cfg, 3, 10, false).unwrap_err();
    assert!(err.to_string().contains("mlp_layer_types"), "{err}");
}

/// Every buffer of the first stage at 2048 and 4096 tokens, with phase, steps and size; the table
/// is printed (`--nocapture`) and the sum is what the planner reserves.
#[test]
fn the_first_stage_scratch_breakdown_is_what_the_plan_reserves() {
    let mut totals = Vec::new();
    for tokens in [2048usize, 4096] {
        let layout = stage0_bytes(tokens).layout().layout;
        eprintln!(
            "--- first stage, {tokens} tokens: {:.2} MiB ---",
            layout.total() as f64 / MIB as f64
        );
        for p in layout.placements() {
            let life = match p.life {
                ScratchLife::Persistent => "persistent".to_string(),
                ScratchLife::Phase(phase) => {
                    format!("phase {} steps {:#x}", phase.0, p.steps.mask())
                }
            };
            eprintln!(
                "{:>9.3} MiB  @{:>9.3}  {:<22} {life}",
                p.slot.bytes as f64 / MIB as f64,
                p.slot.offset as f64 / MIB as f64,
                p.name
            );
        }
        totals.push(layout.total());
    }
    // The packed totals of the first stage, to the MiB: 496 MiB at 2048 tokens and 873 MiB at 4096.
    // A change of a buffer size, a lifetime table or the placement order moves them and has to
    // state the new numbers here.
    let mib = |bytes: usize| (bytes as f64 / MIB as f64).round() as usize;
    assert_eq!((mib(totals[0]), mib(totals[1])), (496, 873));
}

/// A runner may run the all-reduce of one row chunk of `block_out` on a second stream beside the
/// compute of the next chunk. That is sound because `block_out` shares no byte with any other
/// buffer of the layout, whichever phase it belongs to.
#[test]
fn block_out_is_persistent_and_shares_no_byte() {
    let cfg = glm_config().unwrap();
    for (first_layer, num_layers, is_first) in [(0, 10, true), (10, 14, false), (24, 21, false)] {
        let layers =
            GlmStageLayers::from_model_config(&cfg, first_layer, num_layers, is_first).unwrap();
        let layout = glm_stage_scratch_bytes(
            &GlmScratchDims::from_model_config(&cfg, &GlmTpDims::new(&cfg, 2).unwrap()),
            &layers,
            1024,
            64 * MIB,
            IndexerOwned {
                seqs: 4,
                blocks_per_seq: 65_537,
            },
        )
        .layout();
        let block_out = layout.slots.block_out;
        assert!(block_out.bytes > 0);
        let life = layout
            .layout
            .placements()
            .iter()
            .find(|placement| placement.name == "block_out")
            .map(|placement| placement.life);
        assert!(
            matches!(life, Some(ScratchLife::Persistent)),
            "block_out is not persistent"
        );
        for placement in layout.layout.placements() {
            if placement.name == "block_out" || placement.slot.bytes == 0 {
                continue;
            }
            assert!(
                placement.slot.end() <= block_out.offset
                    || block_out.end() <= placement.slot.offset,
                "{} (layers {first_layer}..{}) shares memory with block_out",
                placement.name,
                first_layer + num_layers
            );
        }
    }
}
