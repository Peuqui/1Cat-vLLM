// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The kernel workspaces of a GLM-5.3 stage are what their blocks ask for, for every step size; no
//! GPU needed.

use onecat_ops::moe as ops_moe;
use onecat_ops::ssm as ops_ssm;

use crate::fixtures::glm_config;
use crate::glm_scratch::{
    GlmScratchDims, GlmStageLayers, GlmStageScratchBytes, IndexerOwned, glm_stage_scratch_bytes,
};
use crate::glm_tp::GlmTpDims;
use crate::scratch_layout_tests::{MIB, SCORES_BYTES};

/// The stages of a three-stage pipeline (TP 1, 2 and 2): `(first layer, cards)`; the first and last are the ends of the model.
const PIPELINE_STAGES: [(usize, usize); 3] = [(0, 1), (15, 2), (30, 2)];
const LAYERS_PER_STAGE: usize = 15;

fn dims(width: usize) -> GlmScratchDims {
    let cfg = glm_config().unwrap();
    GlmScratchDims::from_model_config(&cfg, &GlmTpDims::new(&cfg, width).unwrap())
}

fn stage_bytes(stage: usize, tokens: usize) -> GlmStageScratchBytes {
    let cfg = glm_config().unwrap();
    let (first, width) = PIPELINE_STAGES[stage];
    let layers =
        GlmStageLayers::from_model_config(&cfg, first, LAYERS_PER_STAGE, first == 0).unwrap();
    glm_stage_scratch_bytes(
        &dims(width),
        &layers,
        tokens,
        SCORES_BYTES,
        IndexerOwned {
            seqs: 1,
            blocks_per_seq: 65_537,
        },
    )
}

#[test]
fn the_stages_on_two_cards_need_at_most_210_mib_at_1024_rows() {
    for stage in [1, 2] {
        let total = stage_bytes(stage, 1024).total();
        assert!(total <= 210 * MIB, "stage {stage}: {total} B");
    }
}

/// The blocks' needs at 1024 rows, from the shapes of their FP8 weights (`N x K x 2` bytes) and,
/// for the experts, the layout of the grouped kernel.
#[test]
fn every_block_gets_what_its_kernels_ask_for() {
    let first = stage_bytes(0, 1024);
    assert_eq!(first.kda.workspace, 24_576 * 4096 * 2);
    assert_eq!(first.mla.workspace, 4096 * 16_384 * 2);
    assert_eq!(first.dense_workspace, 24_576 * 4096 * 2);
    let two = stage_bytes(1, 1024);
    assert_eq!(two.kda.workspace, 12_288 * 4096 * 2);
    assert_eq!(two.mla.workspace, 4096 * 8192 * 2);
    // The tile tables are sized for the 96-row tile of the library that answers (sm70).
    assert_eq!(two.moe.workspace, 83_960_320);
}

/// The experts' need grows with the rows of a step and with nothing that shrinks it, so the size
/// for the largest step holds every shorter one, whichever of the two kernel paths it takes.
#[test]
fn the_experts_need_of_the_largest_step_holds_every_shorter_step() {
    for width in [1, 2] {
        let d = dims(width);
        let need = |rows: i32| {
            ops_moe::moe_nvfp4_grouped_workspace_bytes(
                rows,
                d.num_experts as i32,
                d.top_k as i32,
                d.hidden as i32,
                d.expert_inter as i32,
            )
        };
        let mut before = 0;
        for rows in 1..=2048 {
            let bytes = need(rows);
            assert!(bytes > before, "width {width}, {rows} rows: {bytes} B");
            // W13's output and the W2 partials of all rows, in one piece.
            let slots = rows as usize * d.top_k;
            assert!(bytes > slots * (d.expert_inter + d.hidden) * 2);
            before = bytes;
        }
    }
}

/// The chunked KDA prefill of the Volta stages runs a step of 1024 rows in one window (16 chunks of
/// 64 tokens): the hole its workspace takes does not shrink with the GEMM workspaces.
#[test]
fn the_kda_window_of_the_volta_stages_holds_1024_rows() {
    for stage in [0, 1] {
        let bytes = stage_bytes(stage, 1024);
        let layout = bytes.layout();
        let heads = i32::try_from(dims(PIPELINE_STAGES[stage].1).kda_heads).unwrap();
        let window = ops_ssm::kda_chunk_window_chunks(layout.slots.kda.chunk.bytes, heads);
        assert!(window >= 16, "stage {stage}: {window} chunks");
    }
}

/// The head of the last stage takes the arena the layers leave idle, so the plan pays nothing for
/// it.
#[test]
fn the_head_takes_the_whole_arena_and_no_byte_of_its_own() {
    let last = stage_bytes(2, 1024);
    let layout = last.layout();
    let head = layout.slots.head_workspace;
    assert_eq!(head.bytes, layout.layout.arena_bytes());
    let mut without = last;
    without.head_workspace = 0;
    assert_eq!(without.total(), last.total());
}
