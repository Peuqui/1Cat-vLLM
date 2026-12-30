// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// What the drafter works in, worked out from the GLM drafter's geometry (hidden 4096, five taps, on
// a card of two: 16 query and 4 KV heads of 128).

use super::{DrafterScratchBytes, DrafterStepScratch, GLM_PHASE_DRAFT};
use crate::fixtures::glm_config;
use crate::glm_budget::{INDEXER_SCORES_BUDGET_BYTES, glm_indexer_owned};
use crate::glm_scratch::{
    GlmScratchDims, GlmStageLayers, GlmStageScratchBytes, glm_stage_scratch_bytes,
};
use crate::glm_tp::GlmTpDims;
use crate::scratch_layout::ScratchSlot;
use crate::spec_drafter::DrafterRankDims;

const MIB: usize = 1 << 20;

fn card_of_two() -> DrafterRankDims {
    DrafterRankDims::new(32, 8, 12288, 128, 2).unwrap()
}

#[test]
fn the_buffers_of_a_step_grow_with_the_step_and_not_with_the_round() {
    let bytes = |step, rows| DrafterScratchBytes::new(step, rows, 5, 4096, &card_of_two());
    let one = bytes(2048, 8);
    assert_eq!(
        one.step,
        DrafterStepScratch {
            ctx_cat: 80 * MIB,
            ctx_hidden: 16 * MIB,
            k: 2 * MIB,
            v: 2 * MIB,
        }
    );
    assert_eq!(one.step.total(), 100 * MIB);
    assert_eq!(bytes(2048, 24).step, one.step);
    assert_eq!(bytes(4096, 8).step.total(), 200 * MIB);
}

#[test]
fn mapping_keeps_each_buffer_in_its_place_and_stops_at_the_first_error() {
    let step = DrafterStepScratch {
        ctx_cat: 1,
        ctx_hidden: 2,
        k: 3,
        v: 4,
    };
    assert_eq!(
        step.try_map(|&bytes| Ok::<_, ()>(bytes * 10)),
        Ok(DrafterStepScratch {
            ctx_cat: 10,
            ctx_hidden: 20,
            k: 30,
            v: 40,
        })
    );

    let mut mapped = Vec::new();
    let failed = step.try_map(|&bytes| {
        mapped.push(bytes);
        if bytes < 2 { Ok(bytes) } else { Err(bytes) }
    });
    assert_eq!(failed, Err(2));
    assert_eq!(mapped, [1, 2]);
}

/// Nine FP32 partial sums per output: of 512 rows of K and V, or of Q, K and V of a round.
#[test]
fn the_workspace_holds_the_partial_sums_of_the_longest_tiled_call() {
    let least =
        |step, rows| DrafterScratchBytes::new(step, rows, 5, 4096, &card_of_two()).workspace;
    assert_eq!(least(2048, 8), 9 * 512 * 1024 * 4);
    assert_eq!(least(8192, 8), least(512, 8));
    assert_eq!(least(8, 24), 9 * 24 * 3072 * 4);
    // Rounds of more sequences need more.
    assert!(least(8, 24) > least(8, 8));
}

/// A last stage of two cards, with and without a drafter.
fn last_stage(step: usize, drafter: Option<DrafterScratchBytes>) -> GlmStageScratchBytes {
    let cfg = glm_config().unwrap();
    let dims = GlmScratchDims::from_model_config(&cfg, &GlmTpDims::new(&cfg, 2).unwrap());
    let layers = GlmStageLayers::from_model_config(&cfg, 24, 21, false).unwrap();
    let mut bytes = glm_stage_scratch_bytes(
        &dims,
        &layers,
        step,
        INDEXER_SCORES_BUDGET_BYTES as usize,
        glm_indexer_owned(1, 1 << 20, 16),
    );
    bytes.drafter = drafter.unwrap_or_default();
    bytes
}

/// The drafter works behind the layers and the head, in memory they have finished with: a last
/// stage that prefills 2048 tokens holds it without a byte more, and its buffers lie behind what is
/// persistent (the streams a handover or the next step reads).
#[test]
fn the_drafter_costs_a_prefilling_last_stage_nothing() {
    let drafter = DrafterScratchBytes::new(2048, 24, 5, 4096, &card_of_two());
    let (without, with) = (last_stage(2048, None), last_stage(2048, Some(drafter)));
    assert_eq!(with.total(), without.total());

    let layout = with.layout();
    let slots = layout.slots.drafter;
    assert!(slots.workspace.bytes >= drafter.workspace);
    let step = [
        slots.step.ctx_cat,
        slots.step.ctx_hidden,
        slots.step.k,
        slots.step.v,
        slots.workspace,
    ];
    for slot in step {
        assert!(slot.bytes > 0 && slot.offset >= layout.slots.streams.end());
        assert!(slot.end() <= with.total());
    }
    // What a commit uses together is apart: the taps and the context, the context, K, V and the
    // workspace.
    let together: [&[usize]; 3] = [&[0, 1, 4], &[1, 2, 3, 4], &[2, 3, 4]];
    for set in together {
        for (i, &a) in set.iter().enumerate() {
            for &b in &set[i + 1..] {
                let (a, b) = (step[a], step[b]);
                assert!(a.end() <= b.offset || b.end() <= a.offset, "{a:?} {b:?}");
            }
        }
    }
    assert!(
        layout
            .layout
            .placements()
            .iter()
            .any(|placement| placement.name == "draft.ctx_cat")
    );
    assert_ne!(GLM_PHASE_DRAFT, crate::GLM_PHASE_HEAD);
}

/// Where the layers need less than the drafter, the arena grows until the drafter fits.
#[test]
fn a_stage_smaller_than_the_drafter_grows_to_hold_it() {
    let drafter = DrafterScratchBytes::new(2048, 24, 5, 4096, &card_of_two());
    let (without, with) = (last_stage(8, None), last_stage(8, Some(drafter)));
    assert!(with.total() > without.total());
    let slots = with.layout().slots.drafter;
    assert_eq!(slots.step.ctx_cat.bytes, drafter.step.ctx_cat);
    assert!(slots.workspace.bytes >= drafter.workspace);
}

/// Buffers a step of the drafter uses together are alive together, so no layout may let them share
/// memory: the context is read while K and V are projected from it into the workspace's GEMMs.
#[test]
fn the_context_lives_as_long_as_the_keys_and_values_projected_from_it() {
    let mut lives = Vec::new();
    DrafterScratchBytes::new(2048, 8, 5, 4096, &card_of_two()).place(&mut |name, _, steps| {
        lives.push((name, steps.mask()));
        ScratchSlot::default()
    });
    let life = |name: &str| lives.iter().find(|(n, _)| *n == name).unwrap().1;
    for (a, b) in [
        ("draft.ctx_cat", "draft.ctx_hidden"),
        ("draft.ctx_hidden", "draft.k"),
        ("draft.ctx_hidden", "draft.v"),
        ("draft.ctx_hidden", "draft.workspace"),
        ("draft.k", "draft.workspace"),
    ] {
        assert!(life(a) & life(b) != 0, "{a} and {b}");
    }
}

/// A round has the rows of every sequence, and the workspace grows with them.
#[test]
fn the_workspace_of_a_drafter_grows_with_the_sequences() {
    let plan = crate::glm_drafter_budget_tests::drafter_cut_for(2);
    let workspace = |sequences| plan.scratch_bytes(sequences, 8).workspace;
    assert_eq!(workspace(1), 9 * 8 * 3072 * 4);
    assert_eq!(workspace(3), 9 * 24 * 3072 * 4);
}
