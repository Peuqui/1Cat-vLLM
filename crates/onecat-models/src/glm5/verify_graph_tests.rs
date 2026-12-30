// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of the verify CUDA graphs of a GLM-5.3-Flash stage of two cards, driven the way the
// PP engine captures and replays them (`stage_worker_init.rs`, `stage_step.rs`): every rank
// warms the forward of a verify length up, the ranks meet at a barrier, capture it, and meet
// again; a step replays the graph of its length after `prepare_verify_replay` (the plain decode
// step the one of a single token). The earlier stages are not there: the streams and taps a stage
// takes over are synthetic and the same for every width (`spec_tp_tests.rs`).
//
// Two sequences with the same prompt live in the state slots 0 and 1. Slot 0 runs every verify
// length eagerly, slot 1 replays the graph, round by round with the same inputs and the same
// commits, so both slots stand where the other does before a round. What a round hands on (the
// streams and taps of a middle stage, the logits and tokens of the last) must be the same bit for
// bit, and the ranks of one stage must hand over the same. The LM head of two cards is cut by
// vocabulary rows, each rank projects its slice: the logits compared are those of the whole
// vocabulary, gathered from the slices (`gather_full_logits`), which every rank holds alike.
//
// The control puts one rank on a step that names a graph it did not capture (the engine fails such a
// step, `ensure_named_graph_is_held`) while its peer replays its graph and waits inside the first
// all-reduce for the data of that rank. The failed rank aborts the comm group, as the engine's rank
// thread does, and both ranks must end with an error within `MAX_ABORT_TIME`: the peer's kernel
// traps. The trap ends the card's CUDA context, so the control runs in a child process.
//
// Needs `GLM_CHECKPOINT_DIR`, `GLM5_TEST_TP_PACKS_DIR`, `GLM5_TEST_TP_GPUS`; the tests are `#[ignore]`d.

use std::sync::Barrier;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, GraphCache, Session};
use onecat_plan::ModelConfig;

use super::runner_tests::STREAMS;
use super::spec_tp_tests::{PROMPT, Synthetic, TAP_LAYERS, runner_config, step};
use super::stage_tests::token_ids;
use super::test_child::run_test_in_child;
use super::test_support::{checkpoint, load_rank_pack, on_cards, session, tp_pack};
use super::{Glm5Runner, Glm5RunnerConfig};
use crate::{ModelRunner, PipelineStage, StepInput};

/// Draft tokens per round: a verify has one token more, up to eight.
pub(super) const SPEC_TOKENS: usize = 7;
/// The verify lengths with a graph; the length one runs the decode graph.
const VERIFY_LENGTHS: std::ops::RangeInclusive<usize> = 2..=SPEC_TOKENS + 1;
/// The rounds of a case, as `(tokens verified, tokens accepted)`: every verify length, with full,
/// partial and single-token acceptance, and plain decode steps (one token) before the first verify
/// and after a partial one.
const ROUNDS: [(usize, usize); 10] = [
    (1, 1),
    (2, 1),
    (3, 2),
    (1, 1),
    (4, 4),
    (5, 1),
    (6, 3),
    (7, 7),
    (8, 4),
    (1, 1),
];
/// The key of the decode graph of one token (verify graphs use their length, from two).
pub(super) const DECODE_KEY: u64 = 1;
/// Sequences: slot 0 runs eager, slot 1 replays graphs.
const EAGER_SLOT: i32 = 0;
const GRAPH_SLOT: i32 = 1;
/// The longest the ranks of the control may take from the start of the step until both have failed.
const MAX_ABORT_TIME: Duration = Duration::from_secs(5);
/// A child process of the control that has not ended by then hangs.
const CONTROL_TIMEOUT: Duration = Duration::from_secs(150);
/// The key of a graph that no rank captured.
const NO_SUCH_GRAPH: u64 = u64::MAX;
const CONTROL_CHILD: &str = "glm5::verify_graph_tests::the_control_in_its_child_process";
/// Set for the child process of the control only.
const CONTROL_CHILD_ENV: &str = "ONECAT_TEST_VERIFY_CONTROL_CHILD";
const CONTROL_RESULT: &str = "CONTROL-OK";
/// What the communicator library prints when a rank aborts the group.
const LOUD_MESSAGE: &str = "[1cat-comm] TP group aborted by rank";

/// A stage under test: the layers it holds decide whether it hands on streams or logits.
pub(super) struct Case {
    pub(super) split: &'static str,
    pub(super) stage: usize,
    /// The taps the stage takes over (the drafter's layers before it): the last stage all, a
    /// middle stage in front of them none.
    pub(super) tap_lanes: usize,
}

/// The last stage (layer 44 with the LM head) and a middle stage (layer 3: MLA, indexer, experts).
pub(super) const LAST: Case = Case {
    split: "44,1",
    stage: 1,
    tap_lanes: TAP_LAYERS.len(),
};
pub(super) const MIDDLE: Case = Case {
    split: "3,1,41",
    stage: 1,
    tap_lanes: 0,
};

/// What a round hands on, as raw bytes.
#[derive(PartialEq, Eq)]
pub(super) struct Handover {
    /// The streams a stage passes on, its tap lanes and, on the last stage, the logits of every row
    /// over the whole vocabulary (gathered from the ranks' slices) and the greedy tokens.
    pub(super) streams: Vec<u8>,
    lanes: Vec<Vec<u8>>,
    pub(super) logits: Vec<u8>,
    tokens: Vec<i32>,
}

/// One round of one rank: the same inputs run eagerly in slot 0 and by graph in slot 1.
struct Round {
    length: usize,
    eager: Handover,
    graph: Handover,
}

/// How a step runs.
#[derive(Clone, Copy)]
pub(super) enum Via<'a> {
    Eager,
    /// Replays the graph of `key`, prepared for `verify_k` tokens per sequence.
    Graph {
        graphs: &'a GraphCache,
        key: u64,
        verify_k: usize,
    },
}

pub(super) struct Rank<'a> {
    pub(super) sess: &'a Session,
    pub(super) comm: Option<&'a Comm>,
    synthetic: &'a Synthetic,
    pub(super) stream: onecat_ops::OnecatStream,
    tokens_buf: onecat_ops::DeviceBuffer,
    vocab: usize,
    /// The vocabulary rows the rank's LM head projects: its slice of a stage of several cards.
    slice_vocab: usize,
    /// The rows of the draft tokens a verify rejects take the synthetic numbers this many positions
    /// further on, so they differ from what the next step writes at their positions; 0: the numbers
    /// of their own positions.
    pub(super) rejected_shift: usize,
}

/// Warms the forward of the decode step (when `decode`) and of every verify length up and captures
/// it, the ranks in lockstep, as the engine does at start-up.
pub(super) fn capture(
    runner: &mut Glm5Runner,
    sess: &Session,
    comm: Option<&Comm>,
    barrier: &Barrier,
    verify_lengths: impl IntoIterator<Item = usize>,
    decode: bool,
) -> Result<GraphCache> {
    let stream = sess.compute_stream();
    let graphs = GraphCache::new(sess)?;
    let mut shapes: Vec<(u64, Option<usize>)> = Vec::new();
    if decode {
        shapes.push((DECODE_KEY, None));
    }
    shapes.extend(verify_lengths.into_iter().map(|k| (k as u64, Some(k))));
    for (key, length) in shapes {
        let dims = match length {
            Some(k) => runner
                .speculator()
                .context("no speculator")?
                .prepare_verify_capture(sess, 1, k, stream)?,
            None => runner.prepare_graph_capture(sess, 1, stream)?,
        };
        runner.forward_prepared(sess, comm, dims, None, stream)?;
        ops_mem::stream_sync(stream)?;
        barrier.wait();
        graphs.begin_capture(stream)?;
        runner.forward_prepared(sess, comm, dims, None, stream)?;
        graphs.end_capture(key, stream)?;
        if length.is_some() {
            runner
                .speculator()
                .context("no speculator")?
                .end_verify_capture();
        }
        barrier.wait();
    }
    Ok(graphs)
}

/// One prefill chunk, `input` without the logit row the last stage adds.
pub(super) fn prefill(runner: &mut Glm5Runner, rank: &Rank<'_>, input: StepInput) -> Result<()> {
    let (sess, stream) = (rank.sess, rank.stream);
    let start = input.positions[0] as usize;
    let tokens = input.num_tokens as usize;
    let input = StepInput {
        logit_token_indices: if runner.is_last_stage() {
            vec![input.num_tokens - 1]
        } else {
            Vec::new()
        },
        ..input
    };
    runner
        .speculator()
        .context("no speculator")?
        .set_verify_save_rollback_state(false);
    rank.synthetic
        .hand_over(runner, start..start + tokens, stream)?;
    runner.prepare_step(sess, &input, stream)?;
    let rows = runner
        .is_last_stage()
        .then_some(&input.logit_token_indices[..]);
    runner.forward_prepared(sess, rank.comm, input.forward_dims(), rows, stream)?;
    ops_mem::stream_sync(stream)?;
    Ok(())
}

/// The step `input` by `via`, and what it hands on; a verify keeps its first `accepted` tokens.
pub(super) fn run_step(
    runner: &mut Glm5Runner,
    rank: &Rank<'_>,
    input: &StepInput,
    accepted: usize,
    via: Via<'_>,
) -> Result<Handover> {
    let (sess, stream) = (rank.sess, rank.stream);
    let (length, position) = (input.num_tokens as usize, input.positions[0] as usize);
    let slot = input.state_slots[0];
    let verify = length > 1;
    runner
        .speculator()
        .context("no speculator")?
        .set_verify_save_rollback_state(verify && matches!(via, Via::Eager));
    clear_handover(runner, rank, length)?;
    rank.synthetic
        .hand_over(runner, position..position + length, stream)?;
    if rank.rejected_shift > 0 && accepted < length {
        let other = position + rank.rejected_shift;
        rank.synthetic
            .hand_over_at(runner, other + accepted..other + length, accepted, stream)?;
    }
    match via {
        Via::Eager => {
            runner.prepare_step(sess, input, stream)?;
            runner.forward_prepared(sess, rank.comm, input.forward_dims(), None, stream)?;
        }
        Via::Graph {
            graphs,
            key,
            verify_k,
        } => {
            if verify {
                runner
                    .speculator()
                    .context("no speculator")?
                    .prepare_verify_replay(sess, input, 1, verify_k, stream)?;
            } else {
                runner.prepare_graph_replay(sess, input, 1, stream)?;
            }
            runner.before_graph_launch(stream)?;
            graphs.launch(key, stream)?;
        }
    }
    ops_mem::stream_sync(stream)?;
    let handover = read_handover(runner, rank, length)?;
    if verify {
        // The next round starts after the accepted tokens.
        runner
            .speculator()
            .context("no speculator")?
            .verify_commit_accept(&[slot], &[accepted as i32 - 1], length as i32, stream)?;
    }
    Ok(handover)
}

/// Zeroes what a step of `length` tokens hands on, before the step and before its inputs arrive (a
/// middle stage hands on the streams where it took them over). The eager step and the graph of a
/// round write the same buffers with the same result: without this a graph that ran nothing would
/// hand on what the eager step left there.
fn clear_handover(runner: &Glm5Runner, rank: &Rank<'_>, length: usize) -> Result<()> {
    let clear = |ptr: onecat_ops::DevicePtr, bytes: usize| {
        let dst = onecat_ops::DeviceMutPtr::from_raw(ptr.as_ptr().cast_mut());
        ops_mem::memset_async(dst, 0, bytes, rank.stream)
    };
    if runner.is_last_stage() {
        let logits = onecat_ops::DevicePtr::from_raw(runner.logits_ptr());
        return clear(logits, length * rank.slice_vocab * 2);
    }
    let (egress, _) = runner.handover_egress();
    clear(egress, runner.handover_send_nbytes(length as i32))?;
    for lane in runner.handover_aux_egress() {
        clear(lane.buffer, length * lane.bytes_per_token)?;
    }
    Ok(())
}

fn read_handover(runner: &mut Glm5Runner, rank: &Rank<'_>, length: usize) -> Result<Handover> {
    let stream = rank.stream;
    let mut out = Handover {
        streams: Vec::new(),
        lanes: Vec::new(),
        logits: Vec::new(),
        tokens: Vec::new(),
    };
    if runner.is_last_stage() {
        runner.greedy_argmax_prepared(
            rank.comm,
            length as i32,
            rank.tokens_buf.as_mut_ptr().cast(),
            stream,
        )?;
        out.tokens = vec![0i32; length];
        rank.tokens_buf
            .copy_to_host_slice(&mut out.tokens, stream)?;
        // A rank of several cards projects only its slice of the vocabulary (`Glm5Head`), so
        // `logits_ptr` is another slice on every rank. The rows of the whole vocabulary are what
        // the ranks agree on: gathered the way the sampler gathers them.
        let full = runner.gather_full_logits(rank.comm, length as i32, stream)?;
        out.logits = vec![0u8; length * rank.vocab * 2];
        ops_mem::memcpy_d2h_slice_async(
            &mut out.logits,
            onecat_ops::DevicePtr::from_raw(full),
            stream,
        )?;
    } else {
        let (egress, _) = runner.handover_egress();
        out.streams = vec![0u8; runner.handover_send_nbytes(length as i32)];
        ops_mem::memcpy_d2h_slice_async(&mut out.streams, egress, stream)?;
        for lane in runner.handover_aux_egress() {
            let mut bytes = vec![0u8; length * lane.bytes_per_token];
            ops_mem::memcpy_d2h_slice_async(&mut bytes, lane.buffer, stream)?;
            out.lanes.push(bytes);
        }
    }
    ops_mem::stream_sync(stream)?;
    Ok(out)
}

pub(super) fn build(
    sess: &Session,
    comm: Option<&Comm>,
    cfg: &ModelConfig,
    config: &Glm5RunnerConfig,
    pack: &std::path::Path,
    rank: usize,
    width: usize,
) -> Result<Glm5Runner> {
    Glm5Runner::new(
        sess,
        load_rank_pack(sess, comm, pack, rank, width)?,
        cfg,
        config,
        rank,
    )
}

pub(super) fn rank_of<'a>(
    sess: &'a Session,
    comm: Option<&'a Comm>,
    synthetic: &'a Synthetic,
    cfg: &ModelConfig,
    width: usize,
) -> Result<Rank<'a>> {
    let stream = sess.compute_stream();
    Ok(Rank {
        sess,
        comm,
        synthetic,
        stream,
        tokens_buf: sess.alloc_zeroed(SPEC_TOKENS * 4 + 4, stream)?,
        vocab: cfg.vocab_size,
        slice_vocab: cfg.vocab_size / width,
        rejected_shift: 0,
    })
}

fn synthetic_of(cfg: &ModelConfig, case: &Case) -> Synthetic {
    let order: Vec<usize> = (0..case.tap_lanes).collect();
    Synthetic::new(
        cfg.hidden_size,
        PROMPT + ROUNDS.iter().map(|&(length, _)| length).sum::<usize>(),
        &order,
        0,
    )
}

/// The whole prompt of `slot` as one chunk.
fn prompt_step(cfg: &ModelConfig, slot: i32) -> StepInput {
    step(&token_ids(PROMPT, cfg.vocab_size), 0, true, slot)
}

/// The step of `length` tokens of `slot` at `position`.
fn round_step(cfg: &ModelConfig, length: usize, position: usize, slot: i32) -> StepInput {
    let tokens = token_ids(position + length, cfg.vocab_size);
    step(&tokens[position..], position, false, slot)
}

/// The rounds of `ROUNDS`, eager in one slot and by graph in the other.
#[allow(clippy::too_many_arguments)]
fn rounds(
    sess: &Session,
    comm: Option<&Comm>,
    cfg: &ModelConfig,
    case: &Case,
    pack: &std::path::Path,
    rank_no: usize,
    width: usize,
    barrier: &Barrier,
) -> Result<Vec<Round>> {
    let config = runner_config(cfg, width, SPEC_TOKENS, 2)?;
    let mut runner = build(sess, comm, cfg, &config, pack, rank_no, width)?;
    let synthetic = synthetic_of(cfg, case);
    let rank = rank_of(sess, comm, &synthetic, cfg, width)?;
    let graphs = capture(&mut runner, sess, comm, barrier, VERIFY_LENGTHS, true)?;
    for slot in [EAGER_SLOT, GRAPH_SLOT] {
        prefill(&mut runner, &rank, prompt_step(cfg, slot))?;
    }
    let mut out = Vec::new();
    let mut position = PROMPT;
    for (length, accepted) in ROUNDS {
        let key = if length == 1 {
            DECODE_KEY
        } else {
            length as u64
        };
        let eager = run_step(
            &mut runner,
            &rank,
            &round_step(cfg, length, position, EAGER_SLOT),
            accepted,
            Via::Eager,
        )?;
        let graph = run_step(
            &mut runner,
            &rank,
            &round_step(cfg, length, position, GRAPH_SLOT),
            accepted,
            Via::Graph {
                graphs: &graphs,
                key,
                verify_k: length,
            },
        )?;
        position += accepted;
        out.push(Round {
            length,
            eager,
            graph,
        });
    }
    Ok(out)
}

fn check_case(case: &Case, width: usize) -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let pack = tp_pack(&checkpoint, case.split, case.stage, width)?;
    let per_rank: Vec<Vec<Round>> = if width == 1 {
        let barrier = Barrier::new(1);
        vec![rounds(
            &session()?,
            None,
            &cfg,
            case,
            &pack,
            0,
            1,
            &barrier,
        )?]
    } else {
        let barrier = Barrier::new(width);
        on_cards(width, |rank, sess, comm| {
            rounds(sess, Some(comm), &cfg, case, &pack, rank, width, &barrier)
        })?
    };
    for (rank, rounds) in per_rank.iter().enumerate() {
        for round in rounds {
            let same = round.graph == round.eager;
            eprintln!(
                "stage {}/{}, width {width}, rank {rank}, length {}: the graph hands over {} the eager step",
                case.split,
                case.stage,
                round.length,
                if same {
                    "the same as"
                } else {
                    "something else than"
                }
            );
            assert!(
                same,
                "stage {}, rank {rank}, length {}: graph and eager differ",
                case.split, round.length
            );
            let live = round.graph.streams.iter().any(|&b| b != 0)
                || round.graph.logits.iter().any(|&b| b != 0);
            assert!(
                live,
                "length {}: the stage handed over nothing",
                round.length
            );
            // The slice of every rank arrived in every row of the gathered logits.
            let slice_bytes = cfg.vocab_size * 2 / width;
            for (slice, bytes) in round.graph.logits.chunks(slice_bytes).enumerate() {
                assert!(
                    bytes.iter().any(|&b| b != 0),
                    "rank {rank}, length {}: row {} holds no logits of rank {}",
                    round.length,
                    slice / width,
                    slice % width
                );
            }
        }
    }
    // Both ranks of a stage compute the same activations, and after the gather both hold the same
    // logits of the whole vocabulary.
    for (a, b) in per_rank[0]
        .iter()
        .zip(per_rank.get(1).unwrap_or(&per_rank[0]))
    {
        assert!(
            a.graph == b.graph,
            "length {}: the ranks hand over different things",
            a.length
        );
    }
    let _ = STREAMS;
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn the_verify_graphs_of_the_last_stage_of_two_cards_replay_what_the_eager_steps_do() -> Result<()> {
    check_case(&LAST, 2)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn the_verify_graphs_of_a_middle_stage_of_two_cards_replay_what_the_eager_steps_do() -> Result<()> {
    check_case(&MIDDLE, 2)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and one card"]
fn the_verify_graphs_of_the_last_stage_of_one_card_replay_what_the_eager_steps_do() -> Result<()> {
    check_case(&LAST, 1)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and one card"]
fn the_verify_graphs_of_a_middle_stage_of_one_card_replay_what_the_eager_steps_do() -> Result<()> {
    check_case(&MIDDLE, 1)
}

/// The control: rank 1 is told to replay a graph that was never captured, rank 0 replays its own.
/// Rank 1 fails before it launches anything; rank 0 waits in an all-reduce for it until the abort.
fn rank_without_the_graph(case: &Case, length: usize) -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let pack = tp_pack(&checkpoint, case.split, case.stage, 2)?;
    let barrier = Barrier::new(2);
    let outcomes = on_cards(2, |rank, sess, comm| {
        let config = runner_config(&cfg, 2, SPEC_TOKENS, 2)?;
        let mut runner = build(sess, Some(comm), &cfg, &config, &pack, rank, 2)?;
        let synthetic = synthetic_of(&cfg, case);
        let r = rank_of(sess, Some(comm), &synthetic, &cfg, 2)?;
        let graphs = capture(
            &mut runner,
            sess,
            Some(comm),
            &barrier,
            VERIFY_LENGTHS,
            true,
        )?;
        prefill(&mut runner, &r, prompt_step(&cfg, GRAPH_SLOT))?;
        let started = Instant::now();
        let outcome = run_step(
            &mut runner,
            &r,
            &round_step(&cfg, length, PROMPT, GRAPH_SLOT),
            1,
            Via::Graph {
                graphs: &graphs,
                key: if rank == 1 {
                    NO_SUCH_GRAPH
                } else {
                    length as u64
                },
                verify_k: length,
            },
        );
        if outcome.is_err() {
            ops_comm::abort(comm)?;
        }
        Ok((started.elapsed(), outcome.map(|_| ())))
    })?;
    for (rank, (elapsed, outcome)) in outcomes.iter().enumerate() {
        match outcome {
            Err(error) => eprintln!("rank {rank} ended after {elapsed:?} with: {error:#}"),
            Ok(()) => bail!("rank {rank} ended without an error"),
        }
        ensure!(
            *elapsed < MAX_ABORT_TIME,
            "rank {rank} took {elapsed:?} to end, more than {MAX_ABORT_TIME:?}"
        );
    }
    println!("{CONTROL_RESULT}");
    Ok(())
}

/// Runs in the child process of the control; the process ends here, because the context of the card
/// whose kernel trapped cannot be torn down cleanly. A run of all ignored tests reaches this one in
/// the main process too: there it must do nothing, or it would end the run with success and the
/// tests after it would never run.
#[test]
#[ignore = "runs only as the child of the control"]
fn the_control_in_its_child_process() -> Result<()> {
    if std::env::var_os(CONTROL_CHILD_ENV).is_none() {
        return Ok(());
    }
    rank_without_the_graph(&LAST, 5)?;
    std::process::exit(0);
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint, its packs and two cards"]
fn a_rank_on_another_verify_graph_than_its_peer_fails_loudly() -> Result<()> {
    let run = run_test_in_child(CONTROL_CHILD, &[(CONTROL_CHILD_ENV, "1")], CONTROL_TIMEOUT)?;
    eprintln!("{}", run.output);
    ensure!(
        run.output.contains(CONTROL_RESULT),
        "the control failed (child exit: {}):\n{}",
        run.status,
        run.output
    );
    ensure!(
        run.output.contains(LOUD_MESSAGE),
        "the library did not say who aborted the group:\n{}",
        run.output
    );
    Ok(())
}
