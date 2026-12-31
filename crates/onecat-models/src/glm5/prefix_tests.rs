// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of the prefix cache of the GLM-5.3-Flash runner with real weights: a sequence that
// resumes from a snapshot of the KDA state (A tokens cached, B tokens to compute) must continue
// exactly like the sequence that computed A and went on. Environment as in `stage_tests.rs`; the
// tests are `#[ignore]`d: they need the checkpoint.
//
// Per case three runs on the same runner, through the `ModelRunner` calls the engine makes:
//
// * P: prefill A in slot 0, save the slot to the snapshot slot, prefill B, then two decode steps.
// * Q: restore the snapshot into slot 1, whose indexer ring still holds an earlier sequence, and
//   prefill B and the two decode steps on a block table that shares the blocks of A with P.
// * R: prefill A + B in one step.
//
// P and Q run the same kernels on the same shapes, so everything after A must be bit-identical:
// the streams or logits, the KDA state, the latent and pooled-key blocks of B. R takes another
// chunking of the same tokens, so it is compared within `ONE_PIECE_REL_RMS` as long as the router
// of every MoE layer picks the same experts for every token in P and in R. The two chunkings round
// differently (and the INT8 latent cache turns a changed rounding of a cached row into one INT8
// step now and then); a top-8 choice whose score gap is below that noise goes to other experts,
// and the token's row and everything that reads it later differs by several percent. Where the
// flip is in the last layer of the stage, the experts write only the token's own row and the
// other rows are compared without it; any other flip says nothing about the chunking and the case
// is not compared. `MIN_CLEAN_CASES` of the cases must be free of it. A boundary inside a pool
// shows why the snapshot needs no ring: the control run restores at one and the pooled key of the
// pool it splits comes out different.
//
// * first stage: layers 0..4 (KDA x3, sparse MLA), streams compared;
// * last stage: layers 43..45 (sparse MLA, KDA) and the LM head, logits compared.

use std::ops::Range;

use anyhow::Result;
use onecat_ops::{Comm, Session};
use onecat_plan::{
    GlmTpDims, LmHeadAccelPolicy, LmHeadTop1Policy, ModelConfig, glm_state_slots, mla_slot_bytes,
};

use super::moe::route_trace;
use super::router_flips::{
    joined_routes, own_row_flip_tokens, rel_rms_without_rows, routing_flips,
};
use super::runner_spec_tests::{
    Output, Place, Prompt, StepKind, assert_same, execute_as, kda_state, prompt_of,
};
use super::runner_tests::BLOCK_SIZE;
use super::stage_tests::{config_of_pack, load_arena, pack_config};
use super::test_support::{
    checkpoint, download, f16s, f32s, load_rank_pack, on_cards, rel_rms, session, tp_pack,
};
use super::{Glm5LayerState, Glm5Runner, Glm5RunnerConfig};
use crate::{ModelRunner, StageSpeculator};

const MAX_BATCH: usize = 2;
const PREFIX_SLOTS: usize = 2;
const MAX_CONTEXT: usize = 256;
const MAX_STEP_TOKENS: usize = 160;
/// Blocks of one sequence: room for 160 tokens.
const TABLE_BLOCKS: usize = 10;
const SEQUENCES: usize = 3;
const DECODE_STEPS: usize = 2;
/// Largest relative RMS difference between prefilling A + B in one step and in two (the chunk
/// kernel splits the same tokens into other tiles) in a case with the same experts everywhere.
/// With the FP16 latent cache the largest measured was 6.7e-4 on V100 and on RTX 8000, three times
/// below the bound. The INT8 latent cache lifts the noise of the router logits between the two
/// chunkings from 4.2e-4 to 1.0e-3 (mean relative difference over the tokens of the last stage on
/// V100 at A 64 + B 80), and the largest difference of a case of `ONE_PIECE_CASES` without other
/// experts is 1.4e-3 (RTX 8000, last stage, A 64 + B 17).
const ONE_PIECE_REL_RMS: f32 = 2e-3;
/// Cases of one stage (A tokens cached, B tokens after them); A is a multiple of the block size.
/// Chunked prefill resuming from chunked, from the recurrent kernel, and the other way round.
const ONE_PIECE_CASES: [(usize, usize); 6] =
    [(64, 80), (16, 100), (64, 17), (32, 96), (48, 32), (16, 128)];
/// Cases that must show no router flip, or the stage compared nothing.
const MIN_CLEAN_CASES: usize = 3;
/// Tokens of the verify step of the hit-after-verify test, and the accept index of its commit:
/// three of the four tokens stay to be replayed.
const VERIFY_TOKENS: usize = 4;
const VERIFY_ACCEPT: i32 = 2;

/// What the one-piece run R showed against the two-step run P in one case.
struct OnePiece {
    /// Over the rows of the tokens whose experts R and P agree on, see `own_row_flip_tokens`.
    rel: f32,
    /// `(MoE layer of the stage, token)` where R and P picked other experts.
    flips: Vec<(usize, usize)>,
    /// Every flip changes only the row of its own token, which `rel` leaves out.
    own_row: bool,
}

impl OnePiece {
    /// Whether `rel` compares the chunkings: no flip, or flips that touch no other row.
    fn comparable(&self) -> bool {
        self.flips.is_empty() || self.own_row
    }
}

pub(super) fn runner_config(cfg: &ModelConfig, width: usize) -> Result<Glm5RunnerConfig> {
    Ok(Glm5RunnerConfig {
        tp: GlmTpDims::new(cfg, width)?,
        max_step_tokens: MAX_STEP_TOKENS,
        max_batch: MAX_BATCH,
        prefix_slots: PREFIX_SLOTS,
        max_context: MAX_CONTEXT,
        block_size: BLOCK_SIZE,
        kv_blocks: SEQUENCES * TABLE_BLOCKS + 1,
        spec_tokens: 0,
        tap_layers: Vec::new(),
        lm_head_policy: LmHeadAccelPolicy::Fp8LmHead,
        drafter_host_tensors: Vec::new(),
        top1_policy: LmHeadTop1Policy::DeviceArgmax,
        drafter_scratch: None,
    })
}

/// The blocks `sequence` owns: `TABLE_BLOCKS` consecutive ones.
pub(super) fn own_table(sequence: usize) -> Vec<i32> {
    ((sequence * TABLE_BLOCKS) as i32..((sequence + 1) * TABLE_BLOCKS) as i32).collect()
}

/// A plain step of `place`.
pub(super) fn execute(
    runner: &mut Glm5Runner,
    sess: &Session,
    comm: Option<&Comm>,
    prompt: &Prompt,
    range: Range<usize>,
    place: &Place,
    reset: bool,
) -> Result<Output> {
    execute_as(
        runner,
        sess,
        comm,
        prompt,
        range,
        place,
        StepKind::Plain { reset },
    )
}

/// The latent rows and pooled keys of `blocks` in every MLA layer of the stage, with their
/// scales.
pub(super) fn kv_blocks(runner: &Glm5Runner, sess: &Session, blocks: &[i32]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for state in &runner.state.layers {
        let Glm5LayerState::Mla(cache) = state else {
            continue;
        };
        let total = cache.num_blocks as usize;
        for buffer in [
            &cache.latent,
            &cache.latent_scales,
            &cache.indexer.pools,
            &cache.indexer.pool_scales,
        ] {
            let all = download::<u8>(sess, buffer, buffer.len())?;
            let per_block = buffer.len() / total;
            for &block in blocks {
                bytes.extend_from_slice(&all[block as usize * per_block..][..per_block]);
            }
        }
    }
    Ok(bytes)
}

/// The pooled-key row of `pool` in `block` of the first MLA layer: 128 INT8 values.
fn pooled_key(runner: &Glm5Runner, sess: &Session, block: i32, pool: usize) -> Result<Vec<u8>> {
    for state in &runner.state.layers {
        let Glm5LayerState::Mla(cache) = state else {
            continue;
        };
        let all = download::<u8>(sess, &cache.indexer.pools, cache.indexer.pools.len())?;
        let per_block = all.len() / cache.num_blocks as usize;
        let row = per_block / (BLOCK_SIZE / 4);
        return Ok(all[block as usize * per_block + pool * row..][..row].to_vec());
    }
    unreachable!("the stage has no MLA layer");
}

/// Whether the stage holds a layer with experts (the router records its picks), one with MLA
/// (the pooled keys) and one with KDA (the state the prefix cache snapshots).
#[derive(PartialEq)]
struct StageKinds {
    moe: bool,
    /// The last layer of the stage has experts: nothing reads its output but the next stage.
    moe_last: bool,
    mla: bool,
    kda: bool,
}

fn stage_kinds(runner: &Glm5Runner, cfg: &ModelConfig) -> StageKinds {
    StageKinds {
        moe: runner.layers.clone().any(|l| !cfg.dense_mlp_layers[l]),
        moe_last: !cfg.dense_mlp_layers[runner.layers.end - 1],
        mla: runner
            .state
            .layers
            .iter()
            .any(|state| matches!(state, Glm5LayerState::Mla(_))),
        kda: !runner.kda_pool.layers.is_empty(),
    }
}

/// What a stage hands on for B in the one-piece run, as the rows after the first `a` tokens.
fn rows_after(out: &Output, a: usize, row_bytes: usize) -> Vec<u8> {
    if out.streams.is_empty() {
        out.logits.clone()
    } else {
        out.streams[a * row_bytes..].to_vec()
    }
}

/// Runs P, Q and R of one case and compares them. `a` is the cached prefix, `b` the tokens after
/// it, `a` a multiple of the block size in the engine and of the pool for the ring to be empty.
fn compare_runs(
    runner: &mut Glm5Runner,
    sess: &Session,
    comm: Option<&Comm>,
    prompt: &Prompt,
    a: usize,
    b: usize,
    kinds: &StageKinds,
) -> Result<OnePiece> {
    let total = a + b;
    let blocks_of_a = a / BLOCK_SIZE;
    let p = Place {
        slot: 0,
        table: own_table(0),
    };
    let mut q = Place {
        slot: 1,
        table: own_table(1),
    };
    // Q reads the blocks P wrote for A, as a prefix hit hands them over.
    q.table[..blocks_of_a].copy_from_slice(&p.table[..blocks_of_a]);
    let r = Place {
        slot: 0,
        table: own_table(2),
    };
    let snapshot = runner.gdn_prefix_slot_start();
    let stream = sess.compute_stream();
    let row_bytes = prompt.row_floats * 4;

    // Slot 1 held another sequence, ring included.
    let other = Prompt {
        tokens: prompt.tokens.iter().rev().copied().collect(),
        streams: prompt.streams.iter().rev().copied().collect(),
        row_floats: prompt.row_floats,
        logits_bytes: prompt.logits_bytes,
    };
    execute(
        runner,
        sess,
        comm,
        &other,
        0..40,
        &Place {
            slot: 1,
            table: own_table(2),
        },
        true,
    )?;

    // P.
    route_trace::start();
    execute(runner, sess, comm, prompt, 0..a, &p, true)?;
    let routes_a = route_trace::take();
    if kinds.kda {
        runner.save_gdn_states(&[(p.slot, snapshot)], stream)?;
    }
    route_trace::start();
    let p_b = execute(runner, sess, comm, prompt, a..total, &p, false)?;
    let routes_b = route_trace::take();
    let p_state = kda_state(runner, sess, p.slot)?;
    // The blocks B fills completely; the last block is partly stale in every run.
    let full_blocks = blocks_of_a..total / BLOCK_SIZE;
    let p_blocks = kv_blocks(runner, sess, &p.table[full_blocks.clone()])?;
    let p_decode: Vec<Output> = (0..DECODE_STEPS)
        .map(|i| {
            execute(
                runner,
                sess,
                comm,
                prompt,
                total + i..total + i + 1,
                &p,
                false,
            )
        })
        .collect::<Result<_>>()?;

    // Q.
    if kinds.kda {
        runner.restore_gdn_states(&[(snapshot, q.slot)], stream)?;
    }
    let q_b = execute(runner, sess, comm, prompt, a..total, &q, false)?;
    assert_same(
        "B output",
        &rows_after(&q_b, 0, row_bytes),
        &rows_after(&p_b, 0, row_bytes),
    );
    if kinds.kda {
        assert_same(
            "KDA state after B",
            &kda_state(runner, sess, q.slot)?,
            &p_state,
        );
    }
    assert_same(
        "blocks of B",
        &kv_blocks(runner, sess, &q.table[full_blocks])?,
        &p_blocks,
    );
    for (i, want) in p_decode.iter().enumerate() {
        let got = execute(
            runner,
            sess,
            comm,
            prompt,
            total + i..total + i + 1,
            &q,
            false,
        )?;
        assert_same(
            &format!("decode step {i}"),
            &rows_after(&got, 0, row_bytes),
            &rows_after(want, 0, row_bytes),
        );
    }

    // R.
    route_trace::start();
    let r_all = execute(runner, sess, comm, prompt, 0..total, &r, true)?;
    let routes_r = route_trace::take();
    let flips = routing_flips(
        &joined_routes(&routes_a, &routes_b),
        &routes_r,
        total,
        kinds.moe,
    );
    let own_row_tokens = own_row_flip_tokens(&flips, routes_r.len(), kinds.moe_last);
    let rel = if r_all.streams.is_empty() {
        rel_rms(&f16s(&r_all.logits), &f16s(&p_b.logits))
    } else {
        // The rows of B only: a flip among the tokens of A leaves no trace in them.
        let skip: Vec<usize> = own_row_tokens
            .iter()
            .flatten()
            .filter_map(|token| token.checked_sub(a))
            .collect();
        rel_rms_without_rows(
            &f32s(&rows_after(&r_all, a, row_bytes)),
            &f32s(&p_b.streams),
            prompt.row_floats,
            &skip,
        )
    };
    eprintln!(
        "A {a} + B {b}: P and Q bit-identical (B output, KDA state, KV blocks of B, {DECODE_STEPS} decode steps); one piece differs by {rel:e} relative RMS, other experts at {} (MoE layer, token): {flips:?}",
        flips.len()
    );
    Ok(OnePiece {
        rel,
        flips,
        own_row: own_row_tokens.is_some() && !r_all.streams.is_empty(),
    })
}

/// The pooled key of the pool that holds the first position after a snapshot (position `a`), in Q
/// after the restore and in P. The ring of Q's slot is not P's, so the keys agree only when the
/// snapshot sits on a pool edge and `a` opens the pool; a snapshot inside the pool splits it.
fn pool_key_after_snapshot(
    runner: &mut Glm5Runner,
    sess: &Session,
    comm: Option<&Comm>,
    prompt: &Prompt,
    a: usize,
    kda: bool,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let p = Place {
        slot: 0,
        table: own_table(0),
    };
    let mut q = Place {
        slot: 1,
        table: own_table(1),
    };
    // Only blocks A fills completely are shared: a block B continues is the sequence's own.
    let blocks_of_a = a / BLOCK_SIZE;
    q.table[..blocks_of_a].copy_from_slice(&p.table[..blocks_of_a]);
    let snapshot = runner.gdn_prefix_slot_start();
    let stream = sess.compute_stream();
    let other = Prompt {
        tokens: prompt.tokens.iter().rev().copied().collect(),
        streams: prompt.streams.iter().rev().copied().collect(),
        row_floats: prompt.row_floats,
        logits_bytes: prompt.logits_bytes,
    };
    execute(
        runner,
        sess,
        comm,
        &other,
        0..40,
        &Place {
            slot: 1,
            table: own_table(2),
        },
        true,
    )?;
    execute(runner, sess, comm, prompt, 0..a, &p, true)?;
    if kda {
        runner.save_gdn_states(&[(p.slot, snapshot)], stream)?;
    }
    execute(runner, sess, comm, prompt, a..a + 16, &p, false)?;
    if kda {
        runner.restore_gdn_states(&[(snapshot, q.slot)], stream)?;
    }
    execute(runner, sess, comm, prompt, a..a + 16, &q, false)?;
    // The pool of position `a`, which closes at position `a / 4 * 4 + 3` (a = 62: 60..63, a = 64: 64..67).
    let (block, pool) = (a / BLOCK_SIZE, (a % BLOCK_SIZE) / 4);
    Ok((
        pooled_key(runner, sess, p.table[block], pool)?,
        pooled_key(runner, sess, q.table[block], pool)?,
    ))
}

/// The prefix-cache cases on a stage of `width` cards: every rank runs the same sequence of calls
/// (the all-reduces of the layers keep them in step) and checks its own state and blocks.
fn run_stage(split: &str, stage: usize, width: usize) -> Result<()> {
    let checkpoint = checkpoint()?;
    let pack = tp_pack(&checkpoint, split, stage, width)?;
    let cfg = config_of_pack(&checkpoint, &pack)?;
    let config = runner_config(&cfg, width)?;
    if width == 1 {
        return check_stage(&session()?, None, &cfg, &pack, &config, 0, 1);
    }
    on_cards(width, |rank, sess, comm| {
        check_stage(sess, Some(comm), &cfg, &pack, &config, rank, width)
    })?;
    Ok(())
}

fn check_stage(
    sess: &Session,
    comm: Option<&Comm>,
    cfg: &ModelConfig,
    pack: &std::path::Path,
    config: &Glm5RunnerConfig,
    rank: usize,
    width: usize,
) -> Result<()> {
    let mut runner = Glm5Runner::new(
        sess,
        load_rank_pack(sess, comm, pack, rank, width)?,
        cfg,
        config,
        rank,
    )?;
    let kinds = stage_kinds(&runner, cfg);
    assert_eq!(
        runner.num_gdn_prefix_slots(),
        if kinds.kda { PREFIX_SLOTS } else { 0 }
    );
    // The indexer rings are per sequence slot: the snapshot slots of the pool hold none.
    for state in &runner.state.layers {
        if let Glm5LayerState::Mla(cache) = state {
            assert_eq!(
                (cache.indexer.ring_k.len() + cache.indexer.ring_gate.len()) as u64,
                glm_state_slots(MAX_BATCH) * mla_slot_bytes(cfg, 0)
            );
        }
    }
    assert_eq!(runner.gdn_prefix_slot_start(), MAX_BATCH as i32 + 1);
    let prompt = prompt_of(&runner, cfg, MAX_STEP_TOKENS);
    let mut clean = 0;
    for (a, b) in ONE_PIECE_CASES {
        let one_piece = compare_runs(&mut runner, sess, comm, &prompt, a, b, &kinds)?;
        if one_piece.comparable() {
            assert!(
                one_piece.rel < ONE_PIECE_REL_RMS,
                "A {a} + B {b} in one step differs from A then B by {} with the same experts everywhere (flipped tokens left out)",
                one_piece.rel
            );
            clean += 1;
        }
    }
    assert!(
        clean >= MIN_CLEAN_CASES,
        "only {clean} of {} cases kept the router's experts between the chunkings",
        ONE_PIECE_CASES.len()
    );
    if kinds.mla {
        let (aligned_p, aligned_q) =
            pool_key_after_snapshot(&mut runner, sess, comm, &prompt, 64, kinds.kda)?;
        assert_same("pooled key at a pool edge", &aligned_q, &aligned_p);
    }
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn first_stage_resumes_from_a_snapshot_like_the_uninterrupted_sequence() -> Result<()> {
    run_stage("4,41", 0, 1)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn last_stage_resumes_from_a_snapshot_like_the_uninterrupted_sequence() -> Result<()> {
    run_stage("43,2", 1, 1)
}

/// A stage of two cards with only KDA layers (layer 0: KDA and the dense MLP): each rank keeps the
/// snapshot of its own heads and resumes from it like the uninterrupted sequence. The stages with
/// sparse MLA and experts follow with their TP (T8, T9).
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn a_kda_stage_of_two_cards_resumes_from_a_snapshot_like_the_uninterrupted_sequence() -> Result<()>
{
    run_stage("1,44", 0, 2)
}

/// Steps of the stage-output comparison: a chunked prefill, then single decode steps.
const OUTPUT_STEPS: [usize; 4] = [100, 1, 1, 1];
/// Largest relative RMS difference between the streams a stage of two cards hands over and those
/// of one card: the partial sums of both all-reduces are rounded to FP16.
const TWO_CARD_REL_RMS: f32 = 2e-3;

/// What the first `OUTPUT_STEPS` steps of a prompt hand over, and the experts the router picked.
#[derive(PartialEq)]
struct StageRun {
    /// One buffer per step.
    streams: Vec<Vec<u8>>,
    /// The lists of `route_trace` of every step.
    routes: Vec<Vec<Vec<i32>>>,
    kinds: StageKinds,
    row_floats: usize,
}

fn stage_streams(
    sess: &Session,
    comm: Option<&Comm>,
    cfg: &ModelConfig,
    pack: &std::path::Path,
    config: &Glm5RunnerConfig,
    rank: usize,
    width: usize,
) -> Result<StageRun> {
    let mut runner = Glm5Runner::new(
        sess,
        load_rank_pack(sess, comm, pack, rank, width)?,
        cfg,
        config,
        rank,
    )?;
    let prompt = prompt_of(&runner, cfg, MAX_STEP_TOKENS);
    let place = Place {
        slot: 0,
        table: own_table(0),
    };
    let mut first = 0;
    let mut run = StageRun {
        streams: Vec::new(),
        routes: Vec::new(),
        kinds: stage_kinds(&runner, cfg),
        row_floats: prompt.row_floats,
    };
    for &tokens in &OUTPUT_STEPS {
        route_trace::start();
        let out = execute(
            &mut runner,
            sess,
            comm,
            &prompt,
            first..first + tokens,
            &place,
            first == 0,
        )?;
        run.routes.push(route_trace::take());
        run.streams.push(out.streams);
        first += tokens;
    }
    Ok(run)
}

/// The first stage of the model with KDA layers only, on two cards against one card: the streams it
/// hands to the next stage are the same within the rounding of the FP16 partial sums, and both
/// ranks hold the same bits after the all-reduces.
fn check_streams_of_two_cards(split: &str, stage: usize) -> Result<()> {
    let checkpoint = checkpoint()?;
    let one_pack = tp_pack(&checkpoint, split, stage, 1)?;
    let two_pack = tp_pack(&checkpoint, split, stage, 2)?;
    let cfg = config_of_pack(&checkpoint, &one_pack)?;
    let one = stage_streams(
        &session()?,
        None,
        &cfg,
        &one_pack,
        &runner_config(&cfg, 1)?,
        0,
        1,
    )?;
    let config = runner_config(&cfg, 2)?;
    let ranks = on_cards(2, |rank, sess, comm| {
        stage_streams(sess, Some(comm), &cfg, &two_pack, &config, rank, 2)
    })?;
    assert!(
        ranks[0] == ranks[1],
        "the two ranks hold different streams or picked different experts"
    );
    let two = &ranks[0];
    for (step, &tokens) in OUTPUT_STEPS.iter().enumerate() {
        let flips = routing_flips(&one.routes[step], &two.routes[step], tokens, one.kinds.moe);
        // A flipped token's own row is left out, see `own_row_flip_tokens`; any other flip says
        // nothing about the cards.
        let skip = own_row_flip_tokens(&flips, two.routes[step].len(), one.kinds.moe_last)
            .unwrap_or_else(|| {
                assert!(
                    flips.is_empty(),
                    "step {step}: other experts at (MoE layer, token) {flips:?} reach the other rows"
                );
                Vec::new()
            });
        if skip.len() == tokens {
            eprintln!(
                "stage {split}/{stage}, step {step}: the only token flipped, nothing to compare"
            );
            continue;
        }
        let rel = rel_rms_without_rows(
            &f32s(&two.streams[step]),
            &f32s(&one.streams[step]),
            one.row_floats,
            &skip,
        );
        eprintln!(
            "stage {split}/{stage}, {tokens} tokens: the streams of two cards differ from those of one card by {rel:e} relative RMS, other experts at {} (MoE layer, token): {flips:?}",
            flips.len()
        );
        assert!(
            rel < TWO_CARD_REL_RMS,
            "step {step}: the streams of two cards are {rel} away from those of one card"
        );
    }
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn a_kda_stage_of_two_cards_hands_over_the_streams_of_one_card() -> Result<()> {
    check_streams_of_two_cards("1,44", 0)
}

/// The stage of layer 3 alone: sparse MLA with its indexer and the experts.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn an_mla_stage_with_experts_of_two_cards_hands_over_the_streams_of_one_card() -> Result<()> {
    check_streams_of_two_cards("3,1,41", 1)
}

/// The same stage resumes from the snapshot of each rank like the uninterrupted sequence: KV
/// blocks, pooled keys and the router's picks on every rank.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn an_mla_stage_with_experts_of_two_cards_resumes_from_a_snapshot_like_the_uninterrupted_sequence()
-> Result<()> {
    run_stage("3,1,41", 1, 2)
}

/// The control: a snapshot taken inside a pool (position 62 of the pool 60..63) leaves two of its
/// keys in the ring of the sequence that took it, so the restored sequence closes a different
/// pool. The engine takes snapshots on block boundaries only, which are pool edges.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn a_snapshot_inside_a_pool_would_need_the_ring() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = pack_config(&checkpoint, "4,41", 0)?;
    let sess = session()?;
    let mut runner = Glm5Runner::new(
        &sess,
        load_rank_pack(&sess, None, &tp_pack(&checkpoint, "4,41", 0, 1)?, 0, 1)?,
        &cfg,
        &runner_config(&cfg, 1)?,
        0,
    )?;
    let prompt = prompt_of(&runner, &cfg, MAX_STEP_TOKENS);
    let (p, q) = pool_key_after_snapshot(&mut runner, &sess, None, &prompt, 62, true)?;
    assert!(p != q, "the pooled key does not depend on the ring");
    Ok(())
}

/// A prefix hit in a slot whose last sequence ended on a verify. The stage process commits that
/// verify with the next frame, sends no reset for the slot (the restore replaces its state) and
/// restores the snapshot before the forward. The tokens the old sequence's verify accepted must
/// not be replayed into the restored state: the hit continues bit for bit like the same hit in
/// a slot that never verified (streams of the first stage, logits of the last, and the KDA state).
fn hit_after_verify(split: &str, stage: usize) -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = pack_config(&checkpoint, split, stage)?;
    let sess = session()?;
    let mut runner = Glm5Runner::new(
        &sess,
        load_arena(&sess, &checkpoint, split, stage)?,
        &cfg,
        &Glm5RunnerConfig {
            spec_tokens: VERIFY_TOKENS - 1,
            ..runner_config(&cfg, 1)?
        },
        0,
    )?;
    let prompt = prompt_of(&runner, &cfg, MAX_STEP_TOKENS);
    let (a, b) = (64, 48);
    let total = a + b;
    let blocks_of_a = a / BLOCK_SIZE;
    let p = Place {
        slot: 0,
        table: own_table(0),
    };
    let mut q = Place {
        slot: 1,
        table: own_table(1),
    };
    q.table[..blocks_of_a].copy_from_slice(&p.table[..blocks_of_a]);
    let snapshot = runner.gdn_prefix_slot_start();
    let stream = sess.compute_stream();
    let hit = StepKind::Restored { snapshot };

    execute(&mut runner, &sess, None, &prompt, 0..a, &p, true)?;
    runner.save_gdn_states(&[(p.slot, snapshot)], stream)?;

    // The hit in a slot that has nothing to replay: the reference.
    let want = execute_as(&mut runner, &sess, None, &prompt, a..total, &q, hit)?;
    let want_state = kda_state(&runner, &sess, q.slot)?;

    // The sequence goes on with a verify, the next frame commits it, and the sequence ends.
    let drafts = total..total + VERIFY_TOKENS;
    execute_as(
        &mut runner,
        &sess,
        None,
        &prompt,
        drafts,
        &q,
        StepKind::Verify,
    )?;
    runner.verify_commit_accept(&[q.slot], &[VERIFY_ACCEPT], VERIFY_TOKENS as i32, stream)?;

    // The same hit again, now in a slot with three accepted tokens of the old sequence pending.
    let got = execute_as(&mut runner, &sess, None, &prompt, a..total, &q, hit)?;
    let row_bytes = prompt.row_floats * 4;
    assert_same(
        "B output of a hit after a verify in the slot",
        &rows_after(&got, 0, row_bytes),
        &rows_after(&want, 0, row_bytes),
    );
    assert_same(
        "KDA state of a hit after a verify in the slot",
        &kda_state(&runner, &sess, q.slot)?,
        &want_state,
    );
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn a_prefix_hit_after_a_verify_does_not_replay_the_old_sequence() -> Result<()> {
    hit_after_verify("4,41", 0)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn a_prefix_hit_after_a_verify_on_the_last_stage_does_not_replay_the_old_sequence() -> Result<()> {
    hit_after_verify("43,2", 1)
}
