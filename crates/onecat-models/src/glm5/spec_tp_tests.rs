// SPDX-License-Identifier: Apache-2.0
// GPU tests of the speculation of a last GLM-5.3-Flash stage of two cards (layer 44 with the
// LM head and the DFlash2 drafter), driven the way the PP engine drives the last stage of a
// speculative round: a prefill chunk whose taps the drafter commits and whose first token the
// drafter drafts from, then verify rounds (verify forward, the drafter's context commit, the draft
// round from the accepted anchor, the commit of what the target accepted). The earlier stages are
// not there: the streams a stage takes over and the drafter's five taps are synthetic, the same
// numbers for every width.
//
// The stage on one card is the reference. The stage on two cards, each card with its own cut of
// the stage pack and of the drafter pack, must verify the same tokens and feed the draft head the
// same hidden states up to the rounding of the FP16 all-reduces of the drafter's layers. That
// rounding may decide between two drafts whose scores are almost the same, so the drafts are held
// against what the head of one card picks from the hidden states of the two cards: there the two
// slices of the vocabulary must pick the same tokens, with no tolerance. Every round verifies the
// drafts of the reference, so a round does not depend on such a decision in the one before.
// Needs `GLM_CHECKPOINT_DIR`, `GLM_DFLASH2_DRAFTER_DIR`, `GLM5_TEST_TP_PACKS_DIR` and
// `GLM5_TEST_TP_GPUS`; the tests are `#[ignore]`d.

use std::path::{Path, PathBuf};
use std::sync::Barrier;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, Event, Session};
use onecat_plan::{GlmTpDims, LmHeadAccelPolicy, LmHeadTop1Policy, ModelConfig};

use super::runner_draft::accepted_count;
use super::runner_tests::{BLOCK_SIZE, STREAMS, empty_step};
use super::stage_tests::{load_rank_pack, token_ids};
use super::test_support::{
    activations, checkpoint, drafter_pack, f16_to_f32, on_cards, rel_rms, session, tp_pack,
};
use super::verify_graph_tests::capture;
use super::{Glm5Runner, Glm5RunnerConfig};
use crate::{ModelRunner, PipelineStage, StepInput};

const SPLIT: &str = "44,1";
const STAGE: usize = 1;
/// Drafts per round, as the drafter's block of the engine (a verify has one token more).
pub(super) const DRAFTS: usize = 6;
/// Layer boundaries after which the drafter takes its taps.
pub(super) const TAP_LAYERS: [usize; 5] = [5, 14, 24, 33, 42];
pub(super) const PROMPT: usize = 40;
const ROUNDS: usize = 3;
/// Blocks of one sequence.
pub(super) const TABLE_BLOCKS: usize = 16;
const MAX_STEP_TOKENS: usize = 64;
/// How far two cards may be from one card, in units of the one-card run's own noise: the hidden
/// states of a run whose taps differ in the last mantissa bit.
const NOISE_FACTOR: f32 = 2.0;
/// What the check must be able to see: the hidden states of two runs with the taps in another order
/// differ by at least this much (relative RMS).
const MIN_TAP_EFFECT: f32 = 0.1;

/// The numbers the earlier stages would hand over, by position: the four streams of every token
/// (`[position][4][hidden]` FP32) and one FP16 tap per drafter layer (`[tap][position][hidden]`).
pub(super) struct Synthetic {
    hidden: usize,
    streams: Vec<f32>,
    taps: Vec<Vec<u16>>,
}

impl Synthetic {
    pub(super) fn new(hidden: usize, positions: usize, tap_order: &[usize], flip: u16) -> Self {
        let streams = activations(positions * STREAMS, hidden)
            .into_iter()
            .map(f16_to_f32)
            .collect();
        // One block of numbers per tap, the lanes taken in `tap_order`.
        let all = activations(TAP_LAYERS.len() * positions, hidden);
        let taps = tap_order
            .iter()
            .map(|&tap| {
                all[tap * positions * hidden..][..positions * hidden]
                    .iter()
                    .map(|bits| bits ^ flip)
                    .collect()
            })
            .collect();
        Self {
            hidden,
            streams,
            taps,
        }
    }

    /// Puts the streams and taps of `positions` where the stage takes them over.
    pub(super) fn hand_over(
        &self,
        runner: &Glm5Runner,
        positions: std::ops::Range<usize>,
        stream: onecat_ops::OnecatStream,
    ) -> Result<()> {
        let row = STREAMS * self.hidden;
        let (ingress, _) = runner.handover_ingress();
        ops_mem::memcpy_h2d_slice_async(
            ingress,
            &self.streams[positions.start * row..positions.end * row],
            stream,
        )?;
        let lanes = runner.handover_aux_ingress();
        ensure!(
            lanes.len() == self.taps.len(),
            "the stage takes {} tap lanes, the test has {}",
            lanes.len(),
            self.taps.len()
        );
        for (lane, tap) in lanes.iter().zip(&self.taps) {
            ensure!(lane.bytes_per_token == self.hidden * 2, "a tap is FP16");
            ops_mem::memcpy_h2d_slice_async(
                lane.buffer,
                &tap[positions.start * self.hidden..positions.end * self.hidden],
                stream,
            )?;
        }
        Ok(())
    }
}

/// What the stage and its drafter produced, round by round.
pub(super) struct Trace {
    /// The token after the prompt.
    first: i32,
    /// The token every draft round started from, the first after the prefill; its drafts; and the
    /// hidden states of their mask rows (`[DRAFTS][hidden]` FP16 bits).
    anchors: Vec<i32>,
    drafts: Vec<Vec<i32>>,
    hidden: Vec<Vec<u16>>,
    /// The tokens every verify round predicted.
    verified: Vec<Vec<i32>>,
    pub(super) timings: Vec<RoundTiming>,
}

pub(super) fn runner_config(
    cfg: &ModelConfig,
    width: usize,
    spec_tokens: usize,
    max_batch: usize,
) -> Result<Glm5RunnerConfig> {
    Ok(Glm5RunnerConfig {
        tp: GlmTpDims::new(cfg, width)?,
        max_step_tokens: MAX_STEP_TOKENS,
        max_batch,
        prefix_slots: 0,
        max_context: TABLE_BLOCKS * BLOCK_SIZE,
        block_size: BLOCK_SIZE,
        kv_blocks: max_batch * TABLE_BLOCKS + 1,
        spec_tokens,
        tap_layers: TAP_LAYERS.to_vec(),
        drafter_host_tensors: Vec::new(),
        lm_head_policy: LmHeadAccelPolicy::Fp8LmHead,
        top1_policy: LmHeadTop1Policy::DeviceArgmax,
        prefill_overlap: false,
    })
}

/// One step of the sequence in state slot `slot`, whose blocks are the `TABLE_BLOCKS` after those of
/// the slots before it.
pub(super) fn step(tokens: &[i32], start: usize, reset: bool, slot: i32) -> StepInput {
    let n = tokens.len();
    StepInput {
        token_ids: tokens.to_vec(),
        positions: (start as i32..(start + n) as i32).collect(),
        block_table: (slot * TABLE_BLOCKS as i32..(slot + 1) * TABLE_BLOCKS as i32).collect(),
        max_blocks_per_seq: TABLE_BLOCKS as i32,
        seq_lens: vec![(start + n) as i32],
        query_start_loc: vec![0, n as i32],
        state_slots: vec![slot],
        reset_state_slots: if reset { vec![slot] } else { Vec::new() },
        num_seqs: 1,
        num_tokens: n as i32,
        max_q_len: n as i32,
        max_kv_len: (start + n) as i32,
        is_pure_decode: n == 1,
        ..empty_step()
    }
}

/// How the verify rounds run: eagerly, or by the graph of their length (captured with the ranks in
/// lockstep at the barrier), and how many of them.
#[derive(Clone, Copy)]
pub(super) struct Mode<'a> {
    pub(super) graph: Option<&'a Barrier>,
    pub(super) rounds: usize,
}

/// Where the time of one verify round went on this rank. The `gpu` times are on the stream (events
/// around the part, so a part the host feeds too slowly counts its gaps); the `wall` times on the
/// host.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct RoundTiming {
    /// The host work before the launch: the metadata upload and the drafter's staging.
    pub(super) host_prepare_ms: f64,
    /// The verify forward and its argmax.
    pub(super) verify_gpu_ms: f64,
    /// The drafter's context commit.
    pub(super) commit_gpu_ms: f64,
    /// The draft round and the copy of its drafts.
    pub(super) draft_gpu_ms: f64,
    /// The call that reads the verify tokens back and runs the draft round.
    pub(super) enqueue_wall_ms: f64,
    /// The wait for the drafts on the host.
    pub(super) finish_wall_ms: f64,
    /// From the start of the round to the drafts on the host.
    pub(super) round_wall_ms: f64,
}

/// One rank of the last stage with its drafter.
fn load(
    sess: &Session,
    comm: Option<&Comm>,
    cfg: &ModelConfig,
    pack: &Path,
    drafter: &Path,
    rank: usize,
    width: usize,
) -> Result<Glm5Runner> {
    let config = runner_config(cfg, width, DRAFTS, 1)?;
    let mut runner = Glm5Runner::new(
        sess,
        load_rank_pack(sess, comm, pack, rank, width)?,
        cfg,
        &config,
        rank,
    )?;
    ensure!(
        runner
            .speculator()
            .context("no speculator")?
            .load_draft(sess, comm, drafter, 1)?,
        "the last stage did not load the drafter"
    );
    Ok(runner)
}

/// One rank of the last stage: the prefill, then `mode.rounds` verify rounds, every call the engine
/// makes on this stage. The rounds verify `verify_drafts` (one list per round), or else the
/// stage's own drafts.
#[allow(clippy::too_many_arguments)]
pub(super) fn drive(
    sess: &Session,
    comm: Option<&Comm>,
    cfg: &ModelConfig,
    pack: &Path,
    drafter: &Path,
    synthetic: &Synthetic,
    rank: usize,
    width: usize,
    mode: Mode<'_>,
    verify_drafts: Option<&[Vec<i32>]>,
) -> Result<Trace> {
    let mut runner = load(sess, comm, cfg, pack, drafter, rank, width)?;
    let graphs = mode
        .graph
        .map(|barrier| capture(&mut runner, sess, comm, barrier, [DRAFTS + 1], false))
        .transpose()?;
    let stream = sess.compute_stream();
    let tokens_buf = sess.alloc_zeroed(8 * 4, stream)?;
    let read_tokens = |rows: usize| -> Result<Vec<i32>> {
        let mut out = vec![0i32; rows];
        tokens_buf.copy_to_host_slice(&mut out, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(out)
    };
    let prompt = token_ids(PROMPT, cfg.vocab_size);

    // Prefill: the drafter commits the taps of the chunk, then drafts from the first token.
    let input = StepInput {
        logit_token_indices: vec![PROMPT as i32 - 1],
        ..step(&prompt, 0, true, 0)
    };
    let spec = runner.speculator().context("no speculator")?;
    let (slots, positions) = spec.draft_prepare_prefill_aux(&input, stream)?;
    synthetic.hand_over(&runner, 0..PROMPT, stream)?;
    runner.prepare_step(sess, &input, stream)?;
    runner.forward_prepared(
        sess,
        comm,
        input.forward_dims(),
        Some(&input.logit_token_indices),
        stream,
    )?;
    ops_mem::stream_sync(stream)?;
    runner.greedy_argmax_prepared(comm, 1, tokens_buf.as_mut_ptr().cast(), stream)?;
    runner
        .speculator()
        .context("no speculator")?
        .draft_commit_context(sess, comm, &slots, &positions, stream)?;
    let first = read_tokens(1)?[0];
    let mut drafts = vec![runner.speculator().context("no speculator")?.draft_block(
        sess,
        comm,
        &[first],
        &[PROMPT as i32],
        &[0],
        stream,
    )?];
    let mut hidden = vec![runner.draft_mask_hidden(stream)?];
    let mut verified = Vec::new();
    let mut timings = Vec::new();

    // Verify rounds: the anchor and its drafts, the drafter's commit and its next drafts.
    let mut anchors = vec![first];
    let (mut anchor, mut position) = (first, PROMPT);
    for round in 0..mode.rounds {
        let verify: Vec<i32> = std::iter::once(anchor)
            .chain(verify_drafts.unwrap_or(&drafts)[round].iter().copied())
            .collect();
        let n = verify.len();
        let input = step(&verify, position, false, 0);
        let started = Instant::now();
        let spec = runner.speculator().context("no speculator")?;
        spec.set_verify_save_rollback_state(graphs.is_none());
        synthetic.hand_over(&runner, position..position + n, stream)?;
        if graphs.is_some() {
            runner
                .speculator()
                .context("no speculator")?
                .prepare_verify_replay(sess, &input, 1, n, stream)?;
        } else {
            runner.prepare_step(sess, &input, stream)?;
        }
        let staged = runner
            .speculator()
            .context("no speculator")?
            .draft_stage_verify_ctx_meta(&input, n, stream)?;
        let host_prepare = started.elapsed();
        let [e_start, e_verified, e_committed, e_drafted] =
            [(); 4].map(|()| Event::new(sess, true));
        let (e_start, e_verified, e_committed, e_drafted) =
            (e_start?, e_verified?, e_committed?, e_drafted?);
        e_start.record(stream)?;
        match &graphs {
            Some(graphs) => {
                runner.before_graph_launch(stream)?;
                graphs.launch(n as u64, stream)?;
            }
            None => {
                runner.forward_prepared(sess, comm, input.forward_dims(), None, stream)?;
            }
        }
        runner.greedy_argmax_prepared(comm, n as i32, tokens_buf.as_mut_ptr().cast(), stream)?;
        e_verified.record(stream)?;
        let spec = runner.speculator().context("no speculator")?;
        spec.draft_record_verify_done(stream)?;
        spec.draft_launch_staged_ctx_commit(sess, comm, staged, stream)?;
        e_committed.record(stream)?;
        let enqueued = Instant::now();
        let ticket = spec
            .draft_enqueue_greedy(sess, comm, Some(&tokens_buf), 1, n, DRAFTS, 0, stream)?
            .context("the drafter returned no ticket")?;
        e_drafted.record(stream)?;
        let enqueue_wall = enqueued.elapsed();
        let finishing = Instant::now();
        let (output, next_drafts) = ticket.finish_with_vtoks()?;
        let finish_wall = finishing.elapsed();
        let round_wall = started.elapsed();
        e_drafted.sync()?;
        let gpu_ms = |from: &Event, to: &Event| -> Result<f64> {
            Ok(f64::from(Event::elapsed_us(from, to)?) / 1000.0)
        };
        timings.push(RoundTiming {
            host_prepare_ms: host_prepare.as_secs_f64() * 1000.0,
            verify_gpu_ms: gpu_ms(&e_start, &e_verified)?,
            commit_gpu_ms: gpu_ms(&e_verified, &e_committed)?,
            draft_gpu_ms: gpu_ms(&e_committed, &e_drafted)?,
            enqueue_wall_ms: enqueue_wall.as_secs_f64() * 1000.0,
            finish_wall_ms: finish_wall.as_secs_f64() * 1000.0,
            round_wall_ms: round_wall.as_secs_f64() * 1000.0,
        });
        ensure!(
            output == read_tokens(n)?,
            "the ticket's verify tokens differ from the stage's"
        );
        hidden.push(runner.draft_mask_hidden(stream)?);
        let accepted = accepted_count(&verify, &output);
        runner
            .speculator()
            .context("no speculator")?
            .verify_commit_accept(&[0], &[accepted as i32 - 1], n as i32, stream)?;
        ops_mem::stream_sync(stream)?;
        anchor = output[accepted - 1];
        anchors.push(anchor);
        position += accepted;
        verified.push(output);
        drafts.push(next_drafts);
    }
    Ok(Trace {
        first,
        anchors,
        drafts,
        hidden,
        verified,
        timings,
    })
}

fn synthetic_for(cfg: &ModelConfig, tap_order: &[usize], flip: u16) -> Synthetic {
    Synthetic::new(
        cfg.hidden_size,
        PROMPT + ROUNDS * (DRAFTS + 1),
        tap_order,
        flip,
    )
}

/// The packs of the stage and of its drafter for `width` cards, made when they are missing.
pub(super) fn packs(width: usize) -> Result<(PathBuf, PathBuf)> {
    let checkpoint = checkpoint()?;
    Ok((
        tp_pack(&checkpoint, SPLIT, STAGE, width)?,
        drafter_pack(&checkpoint, width)?,
    ))
}

/// The stage on one card.
fn one_card(
    cfg: &ModelConfig,
    tap_order: &[usize],
    flip: u16,
    verify_drafts: Option<&[Vec<i32>]>,
) -> Result<Trace> {
    let (pack, drafter) = packs(1)?;
    drive(
        &session()?,
        None,
        cfg,
        &pack,
        &drafter,
        &synthetic_for(cfg, tap_order, flip),
        0,
        1,
        Mode {
            graph: None,
            rounds: ROUNDS,
        },
        verify_drafts,
    )
}

/// The stage on two cards: what each rank saw.
fn two_cards(
    cfg: &ModelConfig,
    tap_order: &[usize],
    verify_drafts: &[Vec<i32>],
) -> Result<Vec<Trace>> {
    let (pack, drafter) = packs(2)?;
    let synthetic = synthetic_for(cfg, tap_order, 0);
    on_cards(2, |rank, sess, comm| {
        drive(
            sess,
            Some(comm),
            cfg,
            &pack,
            &drafter,
            &synthetic,
            rank,
            2,
            Mode {
                graph: None,
                rounds: ROUNDS,
            },
            Some(verify_drafts),
        )
    })
}

/// How far the draft head's hidden states of a run are from those of another, per draft round.
fn rels_of(got: &Trace, want: &Trace) -> Vec<f32> {
    got.hidden
        .iter()
        .zip(&want.hidden)
        .map(|(got, want)| rel_of(got, want))
        .collect()
}

fn rel_of(got: &[u16], want: &[u16]) -> f32 {
    let f = |bits: &[u16]| bits.iter().map(|&b| f16_to_f32(b)).collect::<Vec<_>>();
    rel_rms(&f(got), &f(want))
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM_DFLASH2_DRAFTER_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint, the drafter and two cards"]
fn the_last_stage_of_two_cards_verifies_and_drafts_like_one_card() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    // The packs first: a run without cards only makes them.
    packs(1)?;
    packs(2)?;
    let order: Vec<usize> = (0..TAP_LAYERS.len()).collect();
    let reference = one_card(&cfg, &order, 0, None)?;
    // What the drafter's hidden states move by when its taps move by one unit in the last place of
    // FP16: the noise the two cards' all-reduces must stay within.
    let noise = rels_of(
        &one_card(&cfg, &order, 1, Some(&reference.drafts))?,
        &reference,
    );
    let ranks = two_cards(&cfg, &order, &reference.drafts)?;
    let (pack, drafter) = packs(1)?;
    let sess = session()?;
    let whole = load(&sess, None, &cfg, &pack, &drafter, 0, 1)?;
    let head_of_one_card = |trace: &Trace| -> Result<Vec<Vec<i32>>> {
        trace
            .anchors
            .iter()
            .zip(&trace.hidden)
            .map(|(&anchor, hidden)| {
                whole.drafts_from_mask_hidden(&sess, None, anchor, hidden, sess.compute_stream())
            })
            .collect()
    };
    assert_eq!(
        head_of_one_card(&reference)?,
        reference.drafts,
        "the draft head alone repeats the drafts of the reference"
    );
    for (rank, trace) in ranks.iter().enumerate() {
        assert_eq!(trace.first, reference.first, "rank {rank}: the first token");
        assert_eq!(
            trace.verified, reference.verified,
            "rank {rank}: the tokens the verify rounds predicted"
        );
        let rels = rels_of(trace, &reference);
        eprintln!(
            "rank {rank}: the draft head's hidden states differ from one card by {rels:?} relative RMS per draft round; one card with the taps one unit in the last place away: {noise:?}; drafts {:?}, one card {:?}",
            trace.drafts, reference.drafts
        );
        for (round, (rel, floor)) in rels.iter().zip(&noise).enumerate() {
            assert!(
                *rel < NOISE_FACTOR * floor,
                "rank {rank}, draft round {round}: {rel} away from one card, its own noise is {floor}"
            );
        }
        assert_eq!(
            trace.drafts,
            head_of_one_card(trace)?,
            "rank {rank}: the drafts of the two slices against the whole vocabulary, from the same hidden states"
        );
    }
    // The two ranks drafted from the same numbers: they hold the same hidden states.
    assert!(
        ranks[0].hidden == ranks[1].hidden,
        "the two ranks feed the draft head different hidden states"
    );
    // The chain says something: the drafts are not one token over and over.
    let distinct: std::collections::BTreeSet<i32> =
        reference.drafts.iter().flatten().copied().collect();
    assert!(
        distinct.len() >= 3,
        "degenerate drafts {:?}",
        reference.drafts
    );
    Ok(())
}

/// The control: taps in another order give hidden states and drafts the comparison above would
/// call different, so equal traces mean the drafter read the taps and not nothing.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM_DFLASH2_DRAFTER_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint, the drafter and one card"]
fn the_drafts_depend_on_the_taps() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let order: Vec<usize> = (0..TAP_LAYERS.len()).collect();
    let swapped: Vec<usize> = order.iter().rev().copied().collect();
    let reference = one_card(&cfg, &order, 0, None)?;
    let other = one_card(&cfg, &swapped, 0, Some(&reference.drafts))?;
    let rel = rels_of(&other, &reference)
        .into_iter()
        .fold(f32::MAX, f32::min);
    eprintln!("taps in the other order: the hidden states differ by at least {rel:e} relative RMS");
    assert!(
        rel > MIN_TAP_EFFECT,
        "the hidden states barely depend on the taps ({rel})"
    );
    Ok(())
}

/// The drafter pack of a stage of two cards gives each rank its half of the vocabulary: the
/// candidate selector loaded for rank `r` of 2 is sharded and starts at `r * vocab / 2`.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM_DFLASH2_DRAFTER_DIR, GLM5_TEST_TP_PACKS_DIR: the drafter pack cut for two cards, one card"]
fn selector_of_each_rank_holds_its_half_of_the_vocabulary() -> Result<()> {
    let sess = session()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint()?)?;
    let dir = drafter_pack(&checkpoint()?, 2)?;
    for rank in 0..2 {
        let arena = load_rank_pack(&sess, None, &dir, rank, 2)?;
        let selector = crate::blocks::SpecCandidateSelector::try_load(
            &sess,
            &arena,
            rank,
            2,
            i32::try_from(cfg.vocab_size)?,
            i32::try_from(cfg.hidden_size)?,
            1,
            DRAFTS,
            crate::blocks::DEFAULT_SELECTOR_TOP_K,
            sess.compute_stream(),
        )?
        .context("the drafter pack holds a selector")?;
        assert!(selector.sharded, "rank {rank} of 2");
        assert_eq!(selector.tp_size, 2);
        assert_eq!(
            usize::try_from(selector.vocab_start)?,
            rank * cfg.vocab_size / 2
        );
        assert_eq!(usize::try_from(selector.rows_per_rank)?, cfg.vocab_size / 2);
    }
    Ok(())
}
