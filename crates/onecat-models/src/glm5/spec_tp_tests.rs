// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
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
use std::sync::{Arc, Barrier};

use anyhow::{Context, Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, Session};
use onecat_plan::{
    GLM5_DRAFTER_EMBEDDING, GlmTpDims, LmHeadAccelPolicy, LmHeadTop1Policy, ModelConfig,
};
use onecat_weights::SharedHostTensors;

use super::runner_draft::accepted_count;
use super::runner_draft_tests::glm_drafter_cut_for;
use super::runner_tests::{BLOCK_SIZE, STREAMS, empty_step};
use super::stage_tests::token_ids;
use super::test_support::{
    activations, checkpoint, drafter_pack, f16_to_f32, load_rank_pack, on_cards, rel_rms, session,
    tp_pack,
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
/// The tokens each verify round of the comparison of two cards with one keeps: partial, full and
/// partial again, out of `DRAFTS + 1`.
const ACCEPTED: [usize; 3] = [3, DRAFTS + 1, 2];
const ROUNDS: usize = ACCEPTED.len();
/// Rounds of the probe run, which keeps one token a round and so reads the target's token of every
/// position the rounds of `ACCEPTED` verify.
const PROBE_ROUNDS: usize = 12;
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
        self.hand_over_at(runner, positions, 0, stream)
    }

    /// `hand_over` to the rows of the step from `first_row` on.
    pub(super) fn hand_over_at(
        &self,
        runner: &Glm5Runner,
        positions: std::ops::Range<usize>,
        first_row: usize,
        stream: onecat_ops::OnecatStream,
    ) -> Result<()> {
        // The first stage takes token ids only.
        if runner.is_first_stage() {
            return Ok(());
        }
        let row = STREAMS * self.hidden;
        let (ingress, _) = runner.handover_ingress();
        ops_mem::memcpy_h2d_slice_async(
            ingress.byte_add(first_row * row * 4),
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
                lane.buffer.byte_add(first_row * self.hidden * 2),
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
        max_context: TABLE_BLOCKS * BLOCK_SIZE,
        prefix_slots: 0,
        block_size: BLOCK_SIZE,
        kv_blocks: max_batch * TABLE_BLOCKS + 1,
        spec_tokens,
        tap_layers: TAP_LAYERS.to_vec(),
        drafter_host_tensors: Vec::new(),
        lm_head_policy: LmHeadAccelPolicy::Fp8LmHead,
        top1_policy: LmHeadTop1Policy::DeviceArgmax,
        two_part_min_tokens: None,
        drafter_scratch: None,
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
    let config = Glm5RunnerConfig {
        drafter_scratch: Some(
            glm_drafter_cut_for(width)
                .0
                .scratch_bytes(1, MAX_STEP_TOKENS),
        ),
        ..runner_config(cfg, width, DRAFTS, 1)?
    };
    let mut runner = Glm5Runner::new(
        sess,
        load_rank_pack(sess, comm, pack, rank, width)?,
        cfg,
        &config,
        rank,
    )?;
    ensure!(
        runner.speculator().context("no speculator")?.load_draft(
            sess,
            comm,
            drafter,
            1,
            &Arc::default()
        )?,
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

    // Verify rounds: the anchor and its drafts, the drafter's commit and its next drafts.
    let mut anchors = vec![first];
    let (mut anchor, mut position) = (first, PROMPT);
    for round in 0..mode.rounds {
        let verify: Vec<i32> = std::iter::once(anchor)
            .chain(verify_drafts.unwrap_or(&drafts)[round].iter().copied())
            .collect();
        let n = verify.len();
        let input = step(&verify, position, false, 0);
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
        let spec = runner.speculator().context("no speculator")?;
        spec.draft_record_verify_done(stream)?;
        spec.draft_launch_staged_ctx_commit(sess, comm, staged, stream)?;
        let ticket = spec
            .draft_enqueue_greedy(sess, comm, Some(&tokens_buf), 1, n, DRAFTS, 0, stream)?
            .context("the drafter returned no ticket")?;
        let (output, next_drafts) = ticket.finish_with_vtoks()?;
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
    })
}

fn synthetic_for(cfg: &ModelConfig, tap_order: &[usize], flip: u16) -> Synthetic {
    Synthetic::new(
        cfg.hidden_size,
        PROMPT + PROBE_ROUNDS * (DRAFTS + 1),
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
            rounds: verify_drafts.map_or(ROUNDS, <[_]>::len),
        },
        verify_drafts,
    )
}

/// The tokens each round of `trace` kept when it verified `drafts`.
fn accepted_of(trace: &Trace, drafts: &[Vec<i32>]) -> Vec<usize> {
    trace
        .verified
        .iter()
        .zip(&trace.anchors)
        .zip(drafts)
        .map(|((verified, &anchor), drafts)| {
            let verify: Vec<i32> = std::iter::once(anchor)
                .chain(drafts.iter().copied())
                .collect();
            accepted_count(&verify, verified)
        })
        .collect()
}

/// Drafts that make the rounds keep the tokens of `ACCEPTED`. The target's token at a position
/// follows from what the earlier stages hand over for it, not from the draft ids, so a probe run
/// with drafts that never match reads it for every position; a round then gets the right drafts up
/// to its count and a wrong one behind them.
fn drafts_of_the_accepted_counts(cfg: &ModelConfig, tap_order: &[usize]) -> Result<Vec<Vec<i32>>> {
    let never = vec![vec![0; DRAFTS]; PROBE_ROUNDS];
    let probe = one_card(cfg, tap_order, 0, Some(&never))?;
    let mut target = std::collections::BTreeMap::new();
    let mut position = PROMPT;
    for (verified, accepted) in probe.verified.iter().zip(accepted_of(&probe, &never)) {
        for (offset, &token) in verified.iter().enumerate() {
            target.insert(position + offset, token);
        }
        position += accepted;
    }
    let mut position = PROMPT;
    ACCEPTED
        .iter()
        .map(|&accepted| {
            let drafts = (0..DRAFTS)
                .map(|i| {
                    let token = *target
                        .get(&(position + i))
                        .with_context(|| format!("the probe did not reach {}", position + i))?;
                    Ok(if i + 1 < accepted {
                        token
                    } else {
                        (token + 1) % cfg.vocab_size as i32
                    })
                })
                .collect::<Result<Vec<i32>>>()?;
            position += accepted;
            Ok(drafts)
        })
        .collect()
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

/// With the drafter's embedding in host RAM, the two ranks of the last stage read the one buffer
/// of their process: 1.18 GiB pinned once, as the planner counts it.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM_DFLASH2_DRAFTER_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint, the drafter and two cards"]
fn the_ranks_of_the_last_stage_share_the_drafters_host_embedding() -> Result<()> {
    const WIDTH: usize = 2;
    let cfg = ModelConfig::from_model_dir(&checkpoint()?)?;
    let (pack, drafter) = packs(WIDTH)?;
    let host_shared = Arc::new(SharedHostTensors::default());
    // Both ranks hold their runner until both have loaded: a freed buffer could be handed out
    // again at the same address.
    let loaded = Barrier::new(WIDTH);
    let addresses = on_cards(WIDTH, |rank, sess, comm| {
        let load = || -> Result<(Glm5Runner, usize)> {
            let config = Glm5RunnerConfig {
                drafter_scratch: Some(
                    glm_drafter_cut_for(WIDTH)
                        .0
                        .scratch_bytes(1, MAX_STEP_TOKENS),
                ),
                drafter_host_tensors: vec![GLM5_DRAFTER_EMBEDDING.to_string()],
                ..runner_config(&cfg, WIDTH, DRAFTS, 1)?
            };
            let arena = load_rank_pack(sess, Some(comm), &pack, rank, WIDTH)?;
            let mut runner = Glm5Runner::new(sess, arena, &cfg, &config, rank)?;
            ensure!(
                runner.speculator().context("no speculator")?.load_draft(
                    sess,
                    Some(comm),
                    &drafter,
                    1,
                    &host_shared
                )?,
                "the last stage did not load the drafter"
            );
            let embedding = runner.drafter_embedding().context("no drafter")?;
            Ok((runner, embedding.as_ptr() as usize))
        };
        let rank_loaded = load();
        loaded.wait();
        rank_loaded.map(|(_runner, address)| address)
    })?;
    assert_eq!(addresses[0], addresses[1]);
    Ok(())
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
    let verify_drafts = drafts_of_the_accepted_counts(&cfg, &order)?;
    let reference = one_card(&cfg, &order, 0, Some(&verify_drafts))?;
    assert_eq!(
        accepted_of(&reference, &verify_drafts),
        ACCEPTED,
        "the rounds of the reference keep other counts than the drafts were made for"
    );
    // What the drafter's hidden states move by when its taps move by one unit in the last place of
    // FP16: the noise the two cards' all-reduces must stay within.
    let noise = rels_of(
        &one_card(&cfg, &order, 1, Some(&verify_drafts))?,
        &reference,
    );
    let ranks = two_cards(&cfg, &order, &verify_drafts)?;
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
        assert_eq!(
            accepted_of(trace, &verify_drafts),
            ACCEPTED,
            "rank {rank}: the accepted counts"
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
