// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of one sequence of a GLM-5.3-Flash stage that changes between graph replay and eager
// steps, as the engine does when a round has no captured graph. The sequence in state slot 1 runs
// the rounds of `ROUNDS` on the path named there, the one in slot 0 runs the same rounds eagerly.
// Every round must hand on the same bytes in both, and after the last round both must have left the
// same KDA state (the last stage) resp. the same latent rows, pooled indexer keys and open-pool
// ring entries (the middle stage, whose layer is an MLA one).
//
// The context is long enough for the kernels of a served context: 49 152 tokens are 12 288 pools,
// above the 4 096 where the split top-k takes over and more 128-pool tiles than the cards have SMs,
// while the eager block table spans only the blocks in use. The prompt is longer than the 2 048
// tokens the indexer selects. The draft tokens a verify rejects carry other numbers than the next
// step writes at their positions.
//
// The control commits one draft token too many in the mixed sequence; the comparison must see it.
//
// Needs `GLM_CHECKPOINT_DIR`, `GLM5_TEST_TP_PACKS_DIR`, `GLM5_TEST_TP_GPUS`; the tests are `#[ignore]`d.

use std::path::Path;
use std::sync::Barrier;

use anyhow::Result;
use onecat_ops::{Comm, DevicePtr, Session};
use onecat_plan::ModelConfig;

use super::runner_tests::BLOCK_SIZE;
use super::spec_tp_tests::{Synthetic, runner_config, step};
use super::stage_tests::token_ids;
use super::test_support::{checkpoint, download, on_cards, session, tp_pack};
use super::verify_graph_tests::{
    Case, DECODE_KEY, Handover, LAST, MIDDLE, SPEC_TOKENS, Via, build, capture, prefill, rank_of,
    run_step,
};
use super::{Glm5LayerState, Glm5Runner, Glm5RunnerConfig};
use crate::StepInput;

pub(super) const MAX_CONTEXT: usize = 49_152;
/// Blocks of one sequence; sequence `slot` owns the blocks from `slot * SEQ_BLOCKS` on.
pub(super) const SEQ_BLOCKS: usize = 192;
pub(super) const LONG_PROMPT: usize = 2_600;
const REJECTED_SHIFT: usize = 64;
const EAGER_SLOT: i32 = 0;
const MIXED_SLOT: i32 = 1;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StepPath {
    Graph,
    Eager,
}

/// `(tokens verified, tokens accepted, path of the mixed sequence)`; one token is a plain decode
/// step. Every change between the paths occurs, also after a rejection and across block boundaries.
const ROUNDS: [(usize, usize, StepPath); 12] = [
    (7, 3, StepPath::Graph),
    (7, 2, StepPath::Eager),
    (7, 7, StepPath::Graph),
    (1, 1, StepPath::Eager),
    (5, 1, StepPath::Graph),
    (1, 1, StepPath::Graph),
    (6, 4, StepPath::Eager),
    (2, 1, StepPath::Eager),
    (7, 1, StepPath::Graph),
    (1, 1, StepPath::Eager),
    (4, 4, StepPath::Graph),
    // The last step is a plain one: it applies what the verify before it accepted.
    (1, 1, StepPath::Graph),
];

/// Named bytes a sequence left in the stage.
pub(super) type State = Vec<(String, Vec<u8>)>;

/// What one rank saw of both sequences.
struct Run {
    /// `(eager sequence, mixed sequence)` of every round.
    rounds: Vec<(Handover, Handover)>,
    eager: State,
    mixed: State,
}

/// The step of `tokens` at `start` in `slot`, with a block table as wide as the blocks in use.
pub(super) fn sequence_step(cfg: &ModelConfig, start: usize, count: usize, slot: i32) -> StepInput {
    let tokens = token_ids(start + count, cfg.vocab_size);
    let blocks = (start + count).div_ceil(BLOCK_SIZE);
    let first = slot as usize * SEQ_BLOCKS;
    StepInput {
        block_table: (first as i32..(first + blocks) as i32).collect(),
        max_blocks_per_seq: blocks as i32,
        ..step(&tokens[start..], start, start == 0, slot)
    }
}

/// The KDA state of the slot of a sequence and, of every MLA layer, what its tokens before `end`
/// left: latent rows, pooled keys of the complete pools and the ring entries of the open one.
pub(super) fn state_of(
    runner: &Glm5Runner,
    sess: &Session,
    cfg: &ModelConfig,
    slot: i32,
    end: usize,
) -> Result<State> {
    let pool = cfg.index_kpool;
    let mut out = State::new();
    let physical = runner.kda_pool.translate_slot(slot) as usize;
    for (index, layer) in runner.kda_pool.layers.iter().enumerate() {
        for (name, buffer) in [
            ("conv_state", &layer.conv_state),
            ("ssm_state", &layer.ssm_state),
        ] {
            let bytes = buffer.len() / runner.kda_pool.phys_total_slots;
            let at = DevicePtr::from_buf_offset(buffer, physical * bytes);
            out.push((
                format!("KDA {index} {name}"),
                download::<u8>(sess, at, bytes)?,
            ));
        }
    }
    let first_block = slot as usize * SEQ_BLOCKS;
    for (index, layer) in runner.state.layers.iter().enumerate() {
        let Glm5LayerState::Mla(cache) = layer else {
            continue;
        };
        let indexer = &cache.indexer;
        let block_size = cache.block_size as usize;
        for (name, buffer, block_bytes, rows) in [
            ("latent", &cache.latent, cache.latent_block_bytes, end),
            (
                "latent scales",
                &cache.latent_scales,
                cache.latent_scale_block_bytes,
                end,
            ),
            (
                "pools",
                &indexer.pools,
                indexer.pool_block_bytes,
                end / pool * pool,
            ),
            (
                "pool scales",
                &indexer.pool_scales,
                indexer.pool_scale_block_bytes,
                end / pool * pool,
            ),
        ] {
            let at = DevicePtr::from_buf_offset(buffer, first_block * block_bytes);
            let bytes = rows * block_bytes / block_size;
            out.push((
                format!("MLA {index} {name}"),
                download::<u8>(sess, at, bytes)?,
            ));
        }
        // One FP16 pooled key or gate per ring entry.
        let row_bytes = cfg.index_head_dim * 2;
        for (name, buffer) in [
            ("ring k", &indexer.ring_k),
            ("ring gate", &indexer.ring_gate),
        ] {
            let mut bytes = Vec::new();
            for position in end / pool * pool..end {
                let row =
                    physical * indexer.ring_size as usize + position % indexer.ring_size as usize;
                let at = DevicePtr::from_buf_offset(buffer, row * row_bytes);
                bytes.extend(download::<u8>(sess, at, row_bytes)?);
            }
            out.push((format!("MLA {index} {name}"), bytes));
        }
    }
    Ok(out)
}

/// The prompt and the rounds of both sequences on one rank. `extra` tokens are committed on top of
/// the accepted ones after the first round of the mixed sequence (the control).
#[allow(clippy::too_many_arguments)]
fn run(
    sess: &Session,
    comm: Option<&Comm>,
    cfg: &ModelConfig,
    case: &Case,
    pack: &Path,
    rank_no: usize,
    width: usize,
    barrier: &Barrier,
    extra: usize,
) -> Result<Run> {
    let config = Glm5RunnerConfig {
        max_context: MAX_CONTEXT,
        prefix_slots: 0,
        kv_blocks: 2 * SEQ_BLOCKS + 1,
        ..runner_config(cfg, width, SPEC_TOKENS, 2)?
    };
    let mut runner = build(sess, comm, cfg, &config, pack, rank_no, width)?;
    let order: Vec<usize> = (0..case.tap_lanes).collect();
    let verified: usize = ROUNDS.iter().map(|&(length, ..)| length).sum();
    let synthetic = Synthetic::new(
        cfg.hidden_size,
        LONG_PROMPT + verified + REJECTED_SHIFT,
        &order,
        0,
    );
    let mut rank = rank_of(sess, comm, &synthetic, cfg, width)?;
    rank.rejected_shift = REJECTED_SHIFT;
    let graphs = capture(&mut runner, sess, comm, barrier, 2..=SPEC_TOKENS + 1, true)?;
    for slot in [EAGER_SLOT, MIXED_SLOT] {
        for start in (0..LONG_PROMPT).step_by(config.max_step_tokens) {
            let count = config.max_step_tokens.min(LONG_PROMPT - start);
            prefill(&mut runner, &rank, sequence_step(cfg, start, count, slot))?;
        }
    }
    let mut rounds = Vec::new();
    let mut position = LONG_PROMPT;
    for (round, (length, accepted, path)) in ROUNDS.into_iter().enumerate() {
        let eager = run_step(
            &mut runner,
            &rank,
            &sequence_step(cfg, position, length, EAGER_SLOT),
            accepted,
            Via::Eager,
        )?;
        let via = match path {
            StepPath::Eager => Via::Eager,
            StepPath::Graph => Via::Graph {
                graphs: &graphs,
                key: if length == 1 {
                    DECODE_KEY
                } else {
                    length as u64
                },
                verify_k: length,
            },
        };
        let mixed = run_step(
            &mut runner,
            &rank,
            &sequence_step(cfg, position, length, MIXED_SLOT),
            accepted + if round == 0 { extra } else { 0 },
            via,
        )?;
        position += accepted;
        rounds.push((eager, mixed));
    }
    Ok(Run {
        rounds,
        eager: state_of(&runner, sess, cfg, EAGER_SLOT, position)?,
        mixed: state_of(&runner, sess, cfg, MIXED_SLOT, position)?,
    })
}

/// What differs between the two sequences of a rank, by name.
fn differences(run: &Run) -> Vec<String> {
    let rounds = run
        .rounds
        .iter()
        .zip(ROUNDS)
        .enumerate()
        .filter(|(_, ((eager, mixed), _))| eager != mixed)
        .map(|(round, (_, (length, accepted, path)))| {
            format!("round {round} ({length}, {accepted}, {path:?}): handover")
        });
    let state = run
        .eager
        .iter()
        .zip(&run.mixed)
        .filter(|((_, eager), (_, mixed))| eager != mixed)
        .map(|((name, _), _)| name.clone());
    rounds.chain(state).collect()
}

/// Runs `case` on `width` cards and returns what every rank saw.
fn runs_of(case: &Case, width: usize, extra: usize) -> Result<Vec<Run>> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let pack = tp_pack(&checkpoint, case.split, case.stage, width)?;
    let barrier = Barrier::new(width);
    if width == 1 {
        let sess = session()?;
        return Ok(vec![run(
            &sess, None, &cfg, case, &pack, 0, 1, &barrier, extra,
        )?]);
    }
    on_cards(width, |rank, sess, comm| {
        run(
            sess,
            Some(comm),
            &cfg,
            case,
            &pack,
            rank,
            width,
            &barrier,
            extra,
        )
    })
}

fn check_mixed(case: &Case, width: usize) -> Result<()> {
    let runs = runs_of(case, width, 0)?;
    for (rank, run) in runs.iter().enumerate() {
        // The comparison says something: the stage has a state and it is not empty.
        assert!(
            !run.eager.is_empty()
                && run
                    .eager
                    .iter()
                    .all(|(_, bytes)| bytes.iter().any(|&b| b != 0)),
            "rank {rank}: a part of the state is missing or all zeros"
        );
        for (round, (eager, _)) in run.rounds.iter().enumerate() {
            assert!(
                eager.streams.iter().chain(&eager.logits).any(|&b| b != 0),
                "rank {rank}, round {round}: the stage handed over nothing"
            );
        }
        eprintln!(
            "stage {}/{}, width {width}, rank {rank}: {} rounds and {} parts of state compared",
            case.split,
            case.stage,
            run.rounds.len(),
            run.eager.len()
        );
        assert_eq!(
            differences(run),
            Vec::<String>::new(),
            "rank {rank}: the mixed sequence differs from the eager one"
        );
    }
    assert!(
        runs.iter().all(|run| run
            .rounds
            .iter()
            .zip(&runs[0].rounds)
            .all(|(a, b)| a.1 == b.1)),
        "the ranks hand over different things"
    );
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and one card"]
fn graph_and_eager_steps_mixed_in_one_sequence_match_an_eager_run_last_one_card() -> Result<()> {
    check_mixed(&LAST, 1)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and one card"]
fn graph_and_eager_steps_mixed_in_one_sequence_match_an_eager_run_middle_one_card() -> Result<()> {
    check_mixed(&MIDDLE, 1)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn graph_and_eager_steps_mixed_in_one_sequence_match_an_eager_run_last_two_cards() -> Result<()> {
    check_mixed(&LAST, 2)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn graph_and_eager_steps_mixed_in_one_sequence_match_an_eager_run_middle_two_cards() -> Result<()> {
    check_mixed(&MIDDLE, 2)
}

/// The control of the comparison: the mixed sequence keeps one rejected token in its KDA state.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the checkpoint and one card"]
fn the_mixed_run_comparison_sees_a_commit_of_one_token_too_many() -> Result<()> {
    let differ = differences(&runs_of(&LAST, 1, 1)?[0]);
    eprintln!("one token too many after the first round: {differ:?}");
    // The convolution only holds the last inputs, which are the same again at the end.
    for part in ["round 1 ", "ssm_state"] {
        assert!(
            differ.iter().any(|name| name.contains(part)),
            "{part} does not differ: {differ:?}"
        );
    }
    Ok(())
}
