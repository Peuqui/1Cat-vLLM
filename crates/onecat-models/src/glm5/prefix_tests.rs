// SPDX-License-Identifier: Apache-2.0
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
// and the token's row and everything that reads it later differs by several percent. Such a case
// says nothing about the chunking and is not compared; `MIN_CLEAN_CASES` of the cases must be
// free of it. A boundary inside a pool shows why the snapshot needs no ring: the control run
// restores at one and the pooled key of the pool it splits comes out different.
//
// * first stage: layers 0..4 (KDA x3, sparse MLA), streams compared;
// * last stage: layers 43..45 (sparse MLA, KDA) and the LM head, logits compared.

use std::ops::Range;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DevicePtr, Session};
use onecat_plan::{
    LmHeadAccelPolicy, LmHeadTop1Policy, ModelConfig, glm_state_slots, mla_slot_bytes,
};

use super::moe::route_trace;
use super::runner_tests::{BLOCK_SIZE, STREAMS, empty_step};
use super::stage_tests::{load_arena, token_ids};
use super::test_support::{
    activations, checkpoint, download, f16_to_f32, f16s, f32s, rel_rms, session,
};
use super::{Glm5LayerSpec, Glm5LayerState, Glm5Runner, Glm5RunnerConfig};
use crate::{ModelRunner, PipelineStage, StepInput};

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

/// A prompt's tokens and, for a stage without embedding, the streams the previous stage hands
/// over for each token.
struct Prompt {
    tokens: Vec<i32>,
    streams: Vec<f32>,
    row_floats: usize,
    /// Bytes of one row of logits (FP16 over the vocabulary).
    logits_bytes: usize,
}

/// What a step leaves behind that the next stage or the sampler reads.
#[derive(Default)]
struct Output {
    streams: Vec<u8>,
    logits: Vec<u8>,
}

/// Where a sequence lives: its KDA slot and its block table.
#[derive(Clone)]
struct Place {
    slot: i32,
    table: Vec<i32>,
}

/// What the one-piece run R showed against the two-step run P in one case.
struct OnePiece {
    rel: f32,
    /// `(MoE layer of the stage, token)` where R and P picked other experts.
    flips: Vec<(usize, usize)>,
}

fn runner_config() -> Glm5RunnerConfig {
    Glm5RunnerConfig {
        max_step_tokens: MAX_STEP_TOKENS,
        max_batch: MAX_BATCH,
        prefix_slots: PREFIX_SLOTS,
        max_context: MAX_CONTEXT,
        block_size: BLOCK_SIZE,
        kv_blocks: SEQUENCES * TABLE_BLOCKS + 1,
        spec_tokens: 0,
        tap_layers: Vec::new(),
        lm_head_policy: LmHeadAccelPolicy::Fp8LmHead,
        drafter_embedding_on_host: false,
        top1_policy: LmHeadTop1Policy::DeviceArgmax,
    }
}

/// The blocks `sequence` owns: `TABLE_BLOCKS` consecutive ones.
fn own_table(sequence: usize) -> Vec<i32> {
    ((sequence * TABLE_BLOCKS) as i32..((sequence + 1) * TABLE_BLOCKS) as i32).collect()
}

/// Runs `range` of `prompt` as one step of `place` and reads what the step produced: the handover
/// streams of its tokens (stages that hand on) and the logits of its last token (the last stage).
fn execute(
    runner: &mut Glm5Runner,
    sess: &Session,
    prompt: &Prompt,
    range: Range<usize>,
    place: &Place,
    reset: bool,
) -> Result<Output> {
    let stream = sess.compute_stream();
    let n = range.len();
    let is_last = runner.is_last_stage();
    let step = StepInput {
        token_ids: prompt.tokens[range.clone()].to_vec(),
        positions: (range.start as i32..range.end as i32).collect(),
        block_table: place.table.clone(),
        max_blocks_per_seq: place.table.len() as i32,
        seq_lens: vec![range.end as i32],
        query_start_loc: vec![0, n as i32],
        state_slots: vec![place.slot],
        reset_state_slots: if reset { vec![place.slot] } else { Vec::new() },
        logit_token_indices: if is_last {
            vec![n as i32 - 1]
        } else {
            Vec::new()
        },
        num_seqs: 1,
        num_tokens: n as i32,
        max_q_len: n as i32,
        max_kv_len: range.end as i32,
        is_pure_decode: n == 1,
        ..empty_step()
    };
    let (ingress, ingress_bytes) = runner.handover_ingress();
    if ingress_bytes > 0 {
        let rows = &prompt.streams[range.start * prompt.row_floats..range.end * prompt.row_floats];
        ops_mem::memcpy_h2d_slice_async(ingress, rows, stream)?;
    }
    runner.prepare_step(sess, &step, stream)?;
    let logits = runner.forward_prepared(
        sess,
        None,
        step.forward_dims(),
        is_last.then_some(&step.logit_token_indices[..]),
        stream,
    )?;
    ops_mem::stream_sync(stream)?;
    let mut out = Output::default();
    if !runner.is_last_stage() {
        let (egress, _) = runner.handover_egress();
        out.streams = vec![0u8; n * prompt.row_floats * 4];
        ops_mem::memcpy_d2h_slice_async(&mut out.streams, egress, stream)?;
    } else {
        out.logits = vec![0u8; prompt.logits_bytes];
        ops_mem::memcpy_d2h_slice_async(&mut out.logits, DevicePtr::from_raw(logits), stream)?;
    }
    ops_mem::stream_sync(stream)?;
    Ok(out)
}

/// The KDA state (convolution history and delta-rule matrices of every KDA layer) of `slot`.
fn kda_state(runner: &Glm5Runner, sess: &Session, slot: i32) -> Result<Vec<u8>> {
    let pool = &runner.kda_pool;
    let slot = pool.translate_slot(slot) as usize;
    let mut bytes = Vec::new();
    for layer in &pool.layers {
        let conv = download::<u8>(sess, &layer.conv_state, layer.conv_state.len())?;
        let ssm = download::<u8>(sess, &layer.ssm_state, layer.ssm_state.len())?;
        bytes.extend_from_slice(&conv[slot * pool.conv_slot_bytes..][..pool.conv_slot_bytes]);
        bytes.extend_from_slice(&ssm[slot * pool.ssm_slot_bytes..][..pool.ssm_slot_bytes]);
    }
    Ok(bytes)
}

/// The latent rows and pooled keys of `blocks` in every MLA layer of the stage.
fn kv_blocks(runner: &Glm5Runner, sess: &Session, blocks: &[i32]) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for state in &runner.state.layers {
        let Glm5LayerState::Mla(cache) = state else {
            continue;
        };
        let total = cache.num_blocks as usize;
        for buffer in [&cache.latent, &cache.indexer.pools] {
            let all = download::<u8>(sess, buffer, buffer.len())?;
            let per_block = buffer.len() / total;
            for &block in blocks {
                bytes.extend_from_slice(&all[block as usize * per_block..][..per_block]);
            }
        }
    }
    Ok(bytes)
}

/// The pooled-key row of `pool` in `block` of the first MLA layer: 128 FP16 values.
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

/// Where the router picked other experts in R than in P: `(MoE layer, token)`. `routes_a` and
/// `routes_b` are the lists P's two steps recorded (A and B tokens), `routes_r` those of R, one list
/// of `top_k` expert ids per token for every MoE layer of the stage.
fn routing_flips(
    routes_a: &[Vec<i32>],
    routes_b: &[Vec<i32>],
    routes_r: &[Vec<i32>],
    a: usize,
) -> Vec<(usize, usize)> {
    assert!(!routes_r.is_empty(), "the stage ran no MoE layer");
    assert_eq!(routes_a.len(), routes_r.len(), "MoE layers in A");
    assert_eq!(routes_b.len(), routes_r.len(), "MoE layers in B");
    let sorted = |ids: &[i32]| {
        let mut ids = ids.to_vec();
        ids.sort_unstable();
        ids
    };
    let mut flips = Vec::new();
    for (layer, r) in routes_r.iter().enumerate() {
        let top_k = routes_a[layer].len() / a;
        for (token, picked) in r.chunks_exact(top_k).enumerate() {
            let p = if token < a {
                &routes_a[layer][token * top_k..][..top_k]
            } else {
                &routes_b[layer][(token - a) * top_k..][..top_k]
            };
            if sorted(p) != sorted(picked) {
                flips.push((layer, token));
            }
        }
    }
    flips
}

fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    a.iter().zip(b).position(|(x, y)| x != y)
}

fn assert_same(what: &str, got: &[u8], want: &[u8]) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    assert!(
        got == want,
        "{what}: differs from byte {}",
        first_difference(got, want).unwrap_or(0)
    );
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
    prompt: &Prompt,
    a: usize,
    b: usize,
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
    execute(runner, sess, prompt, 0..a, &p, true)?;
    let routes_a = route_trace::take();
    runner.save_gdn_states(&[(p.slot, snapshot)], stream)?;
    route_trace::start();
    let p_b = execute(runner, sess, prompt, a..total, &p, false)?;
    let routes_b = route_trace::take();
    let p_state = kda_state(runner, sess, p.slot)?;
    // The blocks B fills completely; the last block is partly stale in every run.
    let full_blocks = blocks_of_a..total / BLOCK_SIZE;
    let p_blocks = kv_blocks(runner, sess, &p.table[full_blocks.clone()])?;
    let p_decode: Vec<Output> = (0..DECODE_STEPS)
        .map(|i| execute(runner, sess, prompt, total + i..total + i + 1, &p, false))
        .collect::<Result<_>>()?;

    // Q.
    runner.restore_gdn_states(&[(snapshot, q.slot)], stream)?;
    let q_b = execute(runner, sess, prompt, a..total, &q, false)?;
    assert_same(
        "B output",
        &rows_after(&q_b, 0, row_bytes),
        &rows_after(&p_b, 0, row_bytes),
    );
    assert_same(
        "KDA state after B",
        &kda_state(runner, sess, q.slot)?,
        &p_state,
    );
    assert_same(
        "blocks of B",
        &kv_blocks(runner, sess, &q.table[full_blocks])?,
        &p_blocks,
    );
    for (i, want) in p_decode.iter().enumerate() {
        let got = execute(runner, sess, prompt, total + i..total + i + 1, &q, false)?;
        assert_same(
            &format!("decode step {i}"),
            &rows_after(&got, 0, row_bytes),
            &rows_after(want, 0, row_bytes),
        );
    }

    // R.
    route_trace::start();
    let r_all = execute(runner, sess, prompt, 0..total, &r, true)?;
    let flips = routing_flips(&routes_a, &routes_b, &route_trace::take(), a);
    let (got, want) = if r_all.streams.is_empty() {
        (f16s(&r_all.logits), f16s(&p_b.logits))
    } else {
        (f32s(&rows_after(&r_all, a, row_bytes)), f32s(&p_b.streams))
    };
    let rel = rel_rms(&got, &want);
    eprintln!(
        "A {a} + B {b}: P and Q bit-identical (B output, KDA state, KV blocks of B, {DECODE_STEPS} decode steps); one piece differs by {rel:e} relative RMS, other experts at {} (MoE layer, token): {flips:?}",
        flips.len()
    );
    Ok(OnePiece { rel, flips })
}

/// The pooled key of the pool that holds the first position after a snapshot (position `a`), in Q
/// after the restore and in P. The ring of Q's slot is not P's, so the keys agree only when the
/// snapshot sits on a pool edge and `a` opens the pool; a snapshot inside the pool splits it.
fn pool_key_after_snapshot(
    runner: &mut Glm5Runner,
    sess: &Session,
    prompt: &Prompt,
    a: usize,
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
        &other,
        0..40,
        &Place {
            slot: 1,
            table: own_table(2),
        },
        true,
    )?;
    execute(runner, sess, prompt, 0..a, &p, true)?;
    runner.save_gdn_states(&[(p.slot, snapshot)], stream)?;
    execute(runner, sess, prompt, a..a + 16, &p, false)?;
    runner.restore_gdn_states(&[(snapshot, q.slot)], stream)?;
    execute(runner, sess, prompt, a..a + 16, &q, false)?;
    // The pool of position `a`, which closes at position `a / 4 * 4 + 3` (a = 62: 60..63, a = 64: 64..67).
    let (block, pool) = (a / BLOCK_SIZE, (a % BLOCK_SIZE) / 4);
    Ok((
        pooled_key(runner, sess, p.table[block], pool)?,
        pooled_key(runner, sess, q.table[block], pool)?,
    ))
}

fn prompt_of(runner: &Glm5Runner, cfg: &ModelConfig, rows: usize) -> Prompt {
    let spec = Glm5LayerSpec::from_model_config(cfg);
    let hidden = spec.hc.hidden_size as usize;
    let row_floats = STREAMS * hidden;
    let streams = if runner.handover_recv_bytes_per_token() > 0 {
        activations(rows * STREAMS, hidden)
            .into_iter()
            .map(f16_to_f32)
            .collect()
    } else {
        Vec::new()
    };
    Prompt {
        tokens: token_ids(rows, cfg.vocab_size),
        streams,
        row_floats,
        logits_bytes: cfg.vocab_size * 2,
    }
}

fn run_stage(split: &str, stage: usize) -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let sess = session()?;
    let mut runner = Glm5Runner::new(
        &sess,
        load_arena(&sess, &checkpoint, split, stage)?,
        &cfg,
        &runner_config(),
    )?;
    assert_eq!(runner.num_gdn_prefix_slots(), PREFIX_SLOTS);
    // The indexer rings are per sequence slot: the snapshot slots of the pool hold none.
    for state in &runner.state.layers {
        if let Glm5LayerState::Mla(cache) = state {
            assert_eq!(
                (cache.indexer.ring_k.len() + cache.indexer.ring_gate.len()) as u64,
                glm_state_slots(MAX_BATCH) * mla_slot_bytes(&cfg, 0)
            );
        }
    }
    assert_eq!(runner.gdn_prefix_slot_start(), MAX_BATCH as i32 + 1);
    let prompt = prompt_of(&runner, &cfg, MAX_STEP_TOKENS);
    let mut clean = 0;
    for (a, b) in ONE_PIECE_CASES {
        let one_piece = compare_runs(&mut runner, &sess, &prompt, a, b)?;
        if one_piece.flips.is_empty() {
            assert!(
                one_piece.rel < ONE_PIECE_REL_RMS,
                "A {a} + B {b} in one step differs from A then B by {} with the same experts everywhere",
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
    let (aligned_p, aligned_q) = pool_key_after_snapshot(&mut runner, &sess, &prompt, 64)?;
    assert_same("pooled key at a pool edge", &aligned_q, &aligned_p);
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn first_stage_resumes_from_a_snapshot_like_the_uninterrupted_sequence() -> Result<()> {
    run_stage("4,41", 0)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn last_stage_resumes_from_a_snapshot_like_the_uninterrupted_sequence() -> Result<()> {
    run_stage("43,2", 1)
}

/// The control: a snapshot taken inside a pool (position 62 of the pool 60..63) leaves two of its
/// keys in the ring of the sequence that took it, so the restored sequence closes a different
/// pool. The engine takes snapshots on block boundaries only, which are pool edges.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn a_snapshot_inside_a_pool_would_need_the_ring() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let sess = session()?;
    let mut runner = Glm5Runner::new(
        &sess,
        load_arena(&sess, &checkpoint, "4,41", 0)?,
        &cfg,
        &runner_config(),
    )?;
    let prompt = prompt_of(&runner, &cfg, MAX_STEP_TOKENS);
    let (p, q) = pool_key_after_snapshot(&mut runner, &sess, &prompt, 62)?;
    assert!(p != q, "the pooled key does not depend on the ring");
    Ok(())
}
