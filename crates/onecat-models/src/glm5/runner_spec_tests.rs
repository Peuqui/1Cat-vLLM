// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of the speculative verify of the GLM-5.3-Flash runner with real weights, through the
// calls the stage process makes (`pp_worker/stage_step.rs`): an eager verify step, the commit of
// its accepted tokens with the next frame, then a plain step. Environment as in `stage_tests.rs`;
// the tests are `#[ignore]`d: they need the checkpoint.
//
// A verify of four tokens keeps three (the anchor and two drafts) and rejects the last. Two
// sequences run it with a different rejected draft; the step after it must not see which one it
// was: its output and the KDA state are compared bit for bit (same kernels, same shapes, another
// slot and other blocks). The control changes an accepted draft instead and must change the step.
//
// * first stage: layers 0..4 (KDA x3, sparse MLA), streams compared;
// * last stage: layers 43..45 (sparse MLA, KDA) and the LM head, logits compared.
//
// The indexer rings of the runner hold a whole verify besides the unfinished pool before it: after a
// verify of seven tokens, the latent cache and the pooled keys do not depend on which drafts it
// rejected.
//
// The step harness (`Prompt`, `Place`, `StepKind`, `execute_as`) is shared with the prefix-cache
// tests (`prefix_tests.rs`).

use std::ops::Range;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DevicePtr, Session};
use onecat_plan::{ModelConfig, indexer_ring_tokens};
use onecat_weights::f32_to_f16;

use super::runner_tests::{BLOCK_SIZE, STREAMS, config, empty_step};
use super::stage_tests::{load_arena, pack_config, token_ids};
use super::test_support::{activations, checkpoint, download, f16_to_f32, session, whole_stage};
use super::{Glm5LayerSpec, Glm5LayerState, Glm5Runner, Glm5RunnerConfig};
use crate::{ModelRunner, PipelineStage, StageSpeculator, StepInput};

/// Tokens of the sequence before the verify step.
const PREFIX_TOKENS: usize = 20;
/// Tokens of the verify step: the anchor and three drafts.
const VERIFY_TOKENS: usize = 4;
/// Accept index of the commit: the anchor and two drafts stay, the last draft is rejected.
const VERIFY_ACCEPT: i32 = 2;
/// Tokens of a verify with the six drafts of the drafter's full width, which starts at a pool
/// boundary (`PREFIX_TOKENS`).
const WIDE_VERIFY_TOKENS: usize = 7;
const MAX_BATCH: usize = 2;
/// Blocks of one sequence: room for 64 tokens.
const TABLE_BLOCKS: usize = 4;
/// Rows of the prompt: the sequence and the rows the variants take their other drafts from.
const PROMPT_ROWS: usize = 32;

/// A prompt's tokens and, for a stage without embedding, the streams the previous stage hands
/// over for each token.
#[derive(Clone)]
pub(super) struct Prompt {
    pub(super) tokens: Vec<i32>,
    pub(super) streams: Vec<f32>,
    pub(super) row_floats: usize,
    /// Bytes of one row of logits (FP16 over the vocabulary).
    pub(super) logits_bytes: usize,
}

/// What a step leaves behind that the next stage or the sampler reads.
#[derive(Default)]
pub(super) struct Output {
    pub(super) streams: Vec<u8>,
    pub(super) logits: Vec<u8>,
}

/// Where a sequence lives: its KDA slot and its block table.
#[derive(Clone)]
pub(super) struct Place {
    pub(super) slot: i32,
    pub(super) table: Vec<i32>,
}

/// What the stage process does around the forward of a step (`pp_worker/stage_step.rs`).
#[derive(Clone, Copy)]
pub(super) enum StepKind {
    /// A plain step; `reset` starts a new sequence in the slot.
    Plain { reset: bool },
    /// An eager verify step: its tokens are drafts until the next frame commits them.
    Verify,
    /// The first step after a prefix hit: no reset, the snapshot is restored into the slot
    /// between `prepare_step` and the forward.
    Restored { snapshot: i32 },
}

pub(super) fn prompt_of(runner: &Glm5Runner, cfg: &ModelConfig, rows: usize) -> Prompt {
    let spec = Glm5LayerSpec::from_model_config(cfg, &whole_stage(cfg).expect("one card"));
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

/// Runs `range` of `prompt` as one step of `place` and reads what the step produced: the handover
/// streams of its tokens (stages that hand on) and the logits of its last token (the last stage).
/// `comm` joins the cards of a stage of several; a stage of one card passes `None`.
pub(super) fn execute_as(
    runner: &mut Glm5Runner,
    sess: &Session,
    comm: Option<&Comm>,
    prompt: &Prompt,
    range: Range<usize>,
    place: &Place,
    kind: StepKind,
) -> Result<Output> {
    let reset = matches!(kind, StepKind::Plain { reset: true });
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
        // A verify keeps a logit row for every token, a plain step for its last one.
        logit_token_indices: match kind {
            _ if !is_last => Vec::new(),
            StepKind::Verify => (0..n as i32).collect(),
            StepKind::Plain { .. } | StepKind::Restored { .. } => vec![n as i32 - 1],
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
    match kind {
        StepKind::Plain { .. } => {}
        StepKind::Restored { snapshot } => {
            runner.restore_gdn_states(&[(snapshot, place.slot)], stream)?;
        }
        StepKind::Verify => runner.set_verify_save_rollback_state(true),
    }
    let logits = runner.forward_prepared(
        sess,
        comm,
        step.forward_dims(),
        is_last.then_some(&step.logit_token_indices[..]),
        stream,
    )?;
    if matches!(kind, StepKind::Verify) {
        runner.set_verify_save_rollback_state(false);
    }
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
pub(super) fn kda_state(runner: &Glm5Runner, sess: &Session, slot: i32) -> Result<Vec<u8>> {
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

pub(super) fn assert_same(what: &str, got: &[u8], want: &[u8]) {
    assert_eq!(got.len(), want.len(), "{what}: lengths");
    assert!(
        got == want,
        "{what}: differs from byte {}",
        got.iter().zip(want).position(|(x, y)| x != y).unwrap_or(0)
    );
}

fn runner_config(cfg: &ModelConfig) -> Glm5RunnerConfig {
    Glm5RunnerConfig {
        max_step_tokens: PROMPT_ROWS,
        max_batch: MAX_BATCH,
        max_context: TABLE_BLOCKS * BLOCK_SIZE,
        prefix_slots: 0,
        kv_blocks: MAX_BATCH * TABLE_BLOCKS + 1,
        spec_tokens: VERIFY_TOKENS - 1,
        ..config(cfg)
    }
}

/// `prompt` with the token of row `from` (and the streams handed over for it) at position `at`.
fn with_row(prompt: &Prompt, at: usize, from: usize) -> Prompt {
    let mut tokens = prompt.tokens.clone();
    tokens[at] = prompt.tokens[from];
    let mut streams = prompt.streams.clone();
    if !streams.is_empty() {
        let floats = prompt.row_floats;
        streams.copy_within(from * floats..(from + 1) * floats, at * floats);
    }
    Prompt {
        tokens,
        streams,
        row_floats: prompt.row_floats,
        logits_bytes: prompt.logits_bytes,
    }
}

/// A sequence of `PREFIX_TOKENS` tokens in `slot` that verifies the next four tokens of `drafts`,
/// keeps three of them and goes on with the token of `prompt` at the fourth position: what that
/// step produced and the KDA state after it.
fn verify_then_step(
    runner: &mut Glm5Runner,
    sess: &Session,
    prompt: &Prompt,
    drafts: &Prompt,
    slot: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let first_block = (slot * TABLE_BLOCKS) as i32;
    let place = Place {
        slot: slot as i32,
        table: (first_block..first_block + TABLE_BLOCKS as i32).collect(),
    };
    let stream = sess.compute_stream();
    let begin = StepKind::Plain { reset: true };
    execute_as(runner, sess, None, prompt, 0..PREFIX_TOKENS, &place, begin)?;
    let verify = PREFIX_TOKENS..PREFIX_TOKENS + VERIFY_TOKENS;
    execute_as(runner, sess, None, drafts, verify, &place, StepKind::Verify)?;
    runner.verify_commit_accept(
        &[place.slot],
        &[VERIFY_ACCEPT],
        VERIFY_TOKENS as i32,
        stream,
    )?;
    let kept = PREFIX_TOKENS + VERIFY_ACCEPT as usize + 1;
    let go_on = StepKind::Plain { reset: false };
    let out = execute_as(runner, sess, None, prompt, kept..kept + 1, &place, go_on)?;
    let produced = if out.streams.is_empty() {
        out.logits
    } else {
        out.streams
    };
    Ok((produced, kda_state(runner, sess, place.slot)?))
}

/// A runner of the first stage that verifies `WIDE_VERIFY_TOKENS` tokens per step.
fn wide_runner(sess: &Session) -> Result<(Glm5Runner, ModelConfig)> {
    let checkpoint = checkpoint()?;
    let cfg = pack_config(&checkpoint, "4,41", 0)?;
    let config = Glm5RunnerConfig {
        spec_tokens: WIDE_VERIFY_TOKENS - 1,
        ..runner_config(&cfg)
    };
    let arena = load_arena(sess, &checkpoint, "4,41", 0)?;
    let runner = Glm5Runner::new(sess, arena, &cfg, &config, 0)?;
    Ok((runner, cfg))
}

/// A sequence of `PREFIX_TOKENS` tokens in `slot` that verifies the next `WIDE_VERIFY_TOKENS` rows
/// of `drafts`, keeps the tokens up to `accept` and runs the rest of the verify and one more token
/// of `prompt` as a plain step: the latent rows and pooled keys of its blocks.
fn kv_after_verify(
    runner: &mut Glm5Runner,
    sess: &Session,
    prompt: &Prompt,
    drafts: &Prompt,
    accept: usize,
    slot: usize,
) -> Result<Vec<u8>> {
    let first_block = (slot * TABLE_BLOCKS) as i32;
    let place = Place {
        slot: slot as i32,
        table: (first_block..first_block + TABLE_BLOCKS as i32).collect(),
    };
    let stream = sess.compute_stream();
    let begin = StepKind::Plain { reset: true };
    execute_as(runner, sess, None, prompt, 0..PREFIX_TOKENS, &place, begin)?;
    let verify = PREFIX_TOKENS..PREFIX_TOKENS + WIDE_VERIFY_TOKENS;
    execute_as(runner, sess, None, drafts, verify, &place, StepKind::Verify)?;
    let verified = WIDE_VERIFY_TOKENS as i32;
    runner.verify_commit_accept(&[place.slot], &[accept as i32], verified, stream)?;
    let rest = PREFIX_TOKENS + accept + 1..PREFIX_TOKENS + WIDE_VERIFY_TOKENS + 1;
    let go_on = StepKind::Plain { reset: false };
    execute_as(runner, sess, None, prompt, rest, &place, go_on)?;
    kv_blocks(runner, sess, &place.table)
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

/// A verify that crossed into a block the scheduler had not allocated yet: the staged block moves
/// to the allocated one with the latent rows and pooled keys of every MLA layer.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn copied_kv_blocks_hold_the_rows_of_the_source_block() -> Result<()> {
    let sess = session()?;
    let (mut runner, cfg) = wide_runner(&sess)?;
    let stream = sess.compute_stream();
    let prompt = prompt_of(&runner, &cfg, PREFIX_TOKENS);
    let place = Place {
        slot: 0,
        table: (0..TABLE_BLOCKS as i32).collect(),
    };
    let begin = StepKind::Plain { reset: true };
    execute_as(
        &mut runner,
        &sess,
        None,
        &prompt,
        0..PREFIX_TOKENS,
        &place,
        begin,
    )?;
    // The first block of the sequence, and one of the second slot that nothing wrote.
    let (source, target) = (0, TABLE_BLOCKS as i32);
    let written = kv_blocks(&runner, &sess, &[source])?;
    assert_ne!(kv_blocks(&runner, &sess, &[target])?, written);
    runner.copy_kv_blocks(None, &[source], &[target], stream)?;
    ops_mem::stream_sync(stream)?;
    assert_same(
        "copied block",
        &kv_blocks(&runner, &sess, &[target])?,
        &written,
    );
    Ok(())
}

/// A stage that is not the last hands the taps of its layers on beside its streams: the tap after its
/// last layer is the mean of the four streams it passes on.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn a_stage_hands_on_its_tap_beside_the_streams() -> Result<()> {
    // The last of the layers 0..4 of the stage.
    const TAP_LAYER: usize = 3;
    let sess = session()?;
    let checkpoint = checkpoint()?;
    let cfg = pack_config(&checkpoint, "4,41", 0)?;
    let config = Glm5RunnerConfig {
        tap_layers: vec![TAP_LAYER],
        ..runner_config(&cfg)
    };
    let arena = load_arena(&sess, &checkpoint, "4,41", 0)?;
    let mut runner = Glm5Runner::new(&sess, arena, &cfg, &config, 0)?;
    let prompt = prompt_of(&runner, &cfg, PREFIX_TOKENS);
    let place = Place {
        slot: 0,
        table: (0..TABLE_BLOCKS as i32).collect(),
    };
    let begin = StepKind::Plain { reset: true };
    let rows = 0..PREFIX_TOKENS;
    let out = execute_as(&mut runner, &sess, None, &prompt, rows, &place, begin)?;

    let lanes = runner.handover_aux_egress();
    assert_eq!(lanes.len(), 1, "one tap goes on");
    let hidden = prompt.row_floats / STREAMS;
    assert_eq!(lanes[0].bytes_per_token, hidden * 2);
    let stream = sess.compute_stream();
    let mut tap = vec![0u16; PREFIX_TOKENS * hidden];
    ops_mem::memcpy_d2h_slice_async(&mut tap, lanes[0].buffer, stream)?;
    ops_mem::stream_sync(stream)?;
    let streams: Vec<f32> = out
        .streams
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        .collect();
    let mean: Vec<u16> = streams
        .chunks_exact(prompt.row_floats)
        .flat_map(|row| {
            (0..hidden).map(move |i| {
                let sum = ((row[i] + row[hidden + i]) + row[2 * hidden + i]) + row[3 * hidden + i];
                f32_to_f16(sum * 0.25)
            })
        })
        .collect();
    assert!(tap == mean, "the tap differs from the mean of the streams");
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn the_indexer_rings_of_a_speculative_runner_hold_a_whole_verify() -> Result<()> {
    let sess = session()?;
    let (runner, cfg) = wide_runner(&sess)?;
    let rings: Vec<i32> = runner
        .state
        .layers
        .iter()
        .filter_map(|state| match state {
            Glm5LayerState::Mla(cache) => Some(cache.indexer.ring_size),
            _ => None,
        })
        .collect();
    let want = indexer_ring_tokens(&cfg, WIDE_VERIFY_TOKENS - 1) as i32;
    assert!(!rings.is_empty(), "the stage has no MLA layer");
    assert!(
        rings.iter().all(|&ring| ring == want),
        "indexer rings {rings:?}, a verify of {WIDE_VERIFY_TOKENS} tokens needs {want}"
    );
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn rejected_drafts_leave_no_trace_in_the_pooled_keys() -> Result<()> {
    let sess = session()?;
    let (mut runner, cfg) = wide_runner(&sess)?;
    let prompt = prompt_of(&runner, &cfg, PROMPT_ROWS);
    for accept in [0, 2] {
        // Every draft after the accepted ones is another token than the sequence has there.
        let rejected = PREFIX_TOKENS + accept + 1..PREFIX_TOKENS + WIDE_VERIFY_TOKENS;
        let drafts = rejected.fold(prompt.clone(), |drafts, row| {
            with_row(&drafts, row, row + 5)
        });
        let got = kv_after_verify(&mut runner, &sess, &prompt, &drafts, accept, 0)?;
        // The reference rejects the sequence's own tokens, in a step of the same shapes.
        let want = kv_after_verify(&mut runner, &sess, &prompt, &prompt, accept, 1)?;
        assert_same(
            &format!("latent rows and pooled keys after accept index {accept}"),
            &got,
            &want,
        );
    }
    Ok(())
}

fn run_stage(split: &str, stage: usize) -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = pack_config(&checkpoint, split, stage)?;
    let sess = session()?;
    let mut runner = Glm5Runner::new(
        &sess,
        load_arena(&sess, &checkpoint, split, stage)?,
        &cfg,
        &runner_config(&cfg),
        0,
    )?;
    let prompt = prompt_of(&runner, &cfg, PROMPT_ROWS);
    let rejected = PREFIX_TOKENS + VERIFY_TOKENS - 1;
    // Two verify steps that differ in the rejected draft only, and one that differs in the last
    // accepted draft.
    let one = with_row(&prompt, rejected, 28);
    let other = with_row(&prompt, rejected, 29);
    let accepted_differs = with_row(&one, rejected - 1, 30);

    let (want, want_state) = verify_then_step(&mut runner, &sess, &prompt, &one, 0)?;
    let (got, got_state) = verify_then_step(&mut runner, &sess, &prompt, &other, 1)?;
    assert_same(
        "the step after a verify with another rejected draft",
        &got,
        &want,
    );
    assert_same(
        "KDA state after a verify with another rejected draft",
        &got_state,
        &want_state,
    );

    let (control, control_state) =
        verify_then_step(&mut runner, &sess, &prompt, &accepted_differs, 1)?;
    assert!(
        control != want && control_state != want_state,
        "the step after a verify does not depend on an accepted draft"
    );
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn first_stage_forgets_the_rejected_draft_of_a_verify() -> Result<()> {
    run_stage("4,41", 0)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn last_stage_forgets_the_rejected_draft_of_a_verify() -> Result<()> {
    run_stage("43,2", 1)
}
