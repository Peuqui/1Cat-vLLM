// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests that a verify of N tokens of a GLM-5.3-Flash stage hands on and leaves what N plain
// decode steps do (MTP=0 == MTP_K). The sequence in state slot 0 takes its tokens one per step,
// the one in slot 1 in verify rounds of two to eight tokens. Row `i` of a round must be bit for bit
// what the single step of its position handed on, and after the last round both sequences must
// have left the same KDA state (first and last stage) resp. the same latent rows, pooled indexer
// keys and open-pool ring entries (every stage with an MLA layer).
//
// The first stage holds the embedding, three KDA layers and an MLA layer, the middle one an MLA
// layer, the last one a KDA layer and the LM head. The context is that of
// `verify_mixed_tests.rs`: long enough for the kernels of a served context.
//
// Needs `GLM_CHECKPOINT_DIR`, `GLM5_TEST_TP_PACKS_DIR`, `GLM5_TEST_TP_GPUS`; the tests are `#[ignore]`d.

use std::path::Path;
use std::sync::Barrier;

use anyhow::Result;
use onecat_ops::{Comm, Session};
use onecat_plan::ModelConfig;

use super::spec_tp_tests::{Synthetic, runner_config};
use super::stage_tests::config_of_pack;
use super::test_support::{checkpoint, on_cards, session, tp_pack};
use super::verify_graph_tests::{
    Case, Handover, LAST, MIDDLE, SPEC_TOKENS, Via, build, prefill, rank_of, run_step,
};
use super::verify_mixed_tests::{
    LONG_PROMPT, MAX_CONTEXT, SEQ_BLOCKS, State, sequence_step, state_of,
};
use super::{Glm5Runner, Glm5RunnerConfig, row_invariant};

/// The first stage with an MLA layer (layer 3).
const FIRST: Case = Case {
    split: "4,41",
    stage: 0,
    tap_lanes: 0,
};
const SINGLE_SLOT: i32 = 0;
const VERIFY_SLOT: i32 = 1;

/// `(tokens verified, tokens accepted)`: every verify length with all tokens accepted, then partial
/// acceptance, and a plain step at the end that applies what the verify before it accepted.
const ROUNDS: [(usize, usize); 11] = [
    (2, 2),
    (3, 3),
    (4, 4),
    (5, 5),
    (6, 6),
    (7, 7),
    (8, 8),
    (8, 3),
    (2, 1),
    (5, 2),
    (1, 1),
];

/// The bytes of row `row` of a buffer of `rows` rows.
fn row_of(bytes: &[u8], rows: usize, row: usize) -> &[u8] {
    let width = bytes.len() / rows;
    &bytes[row * width..][..width]
}

/// The parts of the handover of the single step `one` that differ from row `row` of the verify
/// `all` of `rows` rows.
fn differing_parts(all: &Handover, rows: usize, row: usize, one: &Handover) -> Vec<&'static str> {
    let mut out = Vec::new();
    let differs = |all: &[u8], one: &[u8]| !one.is_empty() && row_of(all, rows, row) != one;
    if differs(&all.streams, &one.streams) {
        out.push("streams");
    }
    if all
        .lanes
        .iter()
        .zip(&one.lanes)
        .any(|(all, one)| differs(all, one))
    {
        out.push("tap lanes");
    }
    if differs(&all.logits, &one.logits) {
        out.push("logits");
    }
    if !one.tokens.is_empty() && all.tokens[row] != one.tokens[0] {
        out.push("tokens");
    }
    out
}

/// The names of the parts of state that differ.
fn differing_state(single: &State, verify: &State) -> Vec<String> {
    single
        .iter()
        .zip(verify)
        .filter(|((_, a), (_, b))| a != b)
        .map(|((name, _), _)| name.clone())
        .collect()
}

/// The prompt and the rounds of both sequences on one rank: what differs, by name.
#[allow(clippy::too_many_arguments)]
fn run(
    sess: &Session,
    comm: Option<&Comm>,
    cfg: &ModelConfig,
    case: &Case,
    pack: &Path,
    rank_no: usize,
    width: usize,
) -> Result<Vec<String>> {
    let config = Glm5RunnerConfig {
        max_context: MAX_CONTEXT,
        prefix_slots: 0,
        kv_blocks: 2 * SEQ_BLOCKS + 1,
        ..runner_config(cfg, width, SPEC_TOKENS, 2)?
    };
    let mut runner: Glm5Runner = build(sess, comm, cfg, &config, pack, rank_no, width)?;
    let order: Vec<usize> = (0..case.tap_lanes).collect();
    let verified: usize = ROUNDS.iter().map(|&(length, _)| length).sum();
    let synthetic = Synthetic::new(cfg.hidden_size, LONG_PROMPT + verified, &order, 0);
    let rank = rank_of(sess, comm, &synthetic, cfg, width)?;
    for slot in [SINGLE_SLOT, VERIFY_SLOT] {
        for start in (0..LONG_PROMPT).step_by(config.max_step_tokens) {
            let count = config.max_step_tokens.min(LONG_PROMPT - start);
            prefill(&mut runner, &rank, sequence_step(cfg, start, count, slot))?;
        }
    }
    let mut differences = Vec::new();
    let mut position = LONG_PROMPT;
    for (round, (length, accepted)) in ROUNDS.into_iter().enumerate() {
        let verify = run_step(
            &mut runner,
            &rank,
            &sequence_step(cfg, position, length, VERIFY_SLOT),
            accepted,
            Via::Eager,
        )?;
        assert!(
            verify.streams.iter().chain(&verify.logits).any(|&b| b != 0),
            "rank {rank_no}, round {round}: the stage handed over nothing"
        );
        for row in 0..accepted {
            let one = run_step(
                &mut runner,
                &rank,
                &sequence_step(cfg, position + row, 1, SINGLE_SLOT),
                1,
                Via::Eager,
            )?;
            let parts = differing_parts(&verify, length, row, &one);
            if !parts.is_empty() {
                differences.push(format!(
                    "round {round} ({length}, {accepted}) row {row}: {}",
                    parts.join(", ")
                ));
            }
        }
        position += accepted;
    }
    let single = state_of(&runner, sess, cfg, SINGLE_SLOT, position)?;
    let verify = state_of(&runner, sess, cfg, VERIFY_SLOT, position)?;
    assert!(
        !single.is_empty()
            && single
                .iter()
                .all(|(_, bytes)| bytes.iter().any(|&b| b != 0)),
        "rank {rank_no}: a part of the state is missing or all zeros"
    );
    eprintln!(
        "stage {}/{}, width {width}, rank {rank_no}: {} rounds and {} parts of state compared",
        case.split,
        case.stage,
        ROUNDS.len(),
        single.len()
    );
    differences.extend(differing_state(&single, &verify));
    Ok(differences)
}

fn check_rows(case: &Case, width: usize) -> Result<()> {
    let checkpoint = checkpoint()?;
    let pack = tp_pack(&checkpoint, case.split, case.stage, width)?;
    let cfg = config_of_pack(&checkpoint, &pack)?;
    let per_rank = if width == 1 {
        vec![run(&session()?, None, &cfg, case, &pack, 0, 1)?]
    } else {
        let barrier = Barrier::new(width);
        on_cards(width, |rank, sess, comm| {
            let out = run(sess, Some(comm), &cfg, case, &pack, rank, width);
            barrier.wait();
            out
        })?
    };
    for (rank, differences) in per_rank.iter().enumerate() {
        assert!(
            differences.is_empty(),
            "rank {rank}: {} differences between verify rounds and single steps:\n{}",
            differences.len(),
            differences.join("\n")
        );
    }
    Ok(())
}

#[test]
fn only_decode_and_verify_sized_steps_take_the_row_invariant_route() {
    let longest_verify = ROUNDS.iter().map(|&(length, _)| length).max().unwrap_or(0);
    assert!((1..=longest_verify).all(|rows| row_invariant(rows as i32)));
    // A prompt chunk, from the first row count above on.
    assert!(
        [longest_verify + 1, 64, LONG_PROMPT]
            .iter()
            .all(|&rows| !row_invariant(rows as i32))
    );
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the checkpoint and one card"]
fn a_verify_leaves_what_single_steps_do_first_stage_one_card() -> Result<()> {
    check_rows(&FIRST, 1)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the checkpoint and one card"]
fn a_verify_leaves_what_single_steps_do_middle_stage_one_card() -> Result<()> {
    check_rows(&MIDDLE, 1)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the checkpoint and one card"]
fn a_verify_leaves_what_single_steps_do_last_stage_one_card() -> Result<()> {
    check_rows(&LAST, 1)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn a_verify_leaves_what_single_steps_do_middle_stage_two_cards() -> Result<()> {
    check_rows(&MIDDLE, 2)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn a_verify_leaves_what_single_steps_do_last_stage_two_cards() -> Result<()> {
    check_rows(&LAST, 2)
}
