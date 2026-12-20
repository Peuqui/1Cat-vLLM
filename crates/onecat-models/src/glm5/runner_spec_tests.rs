// SPDX-License-Identifier: Apache-2.0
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
// The step harness (`Prompt`, `Place`, `StepKind`, `execute_as`) is shared with the prefix-cache
// tests (`prefix_tests.rs`).

use std::ops::Range;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DevicePtr, Session};
use onecat_plan::{ModelConfig, test_env};

use super::runner_draft::accepted_count;
use super::runner_tests::{BLOCK_SIZE, STREAMS, config, empty_step};
use super::stage_tests::{load_arena, token_ids};
use super::test_support::{activations, checkpoint, download, f16_to_f32, session};
use super::{Glm5LayerSpec, Glm5Runner, Glm5RunnerConfig};
use crate::{ModelRunner, PipelineStage, StageSpeculator, StepInput};

/// Tokens of the sequence before the verify step.
const PREFIX_TOKENS: usize = 20;
/// Tokens of the verify step: the anchor and three drafts.
const VERIFY_TOKENS: usize = 4;
/// Accept index of the commit: the anchor and two drafts stay, the last draft is rejected.
const VERIFY_ACCEPT: i32 = 2;
const MAX_BATCH: usize = 2;
/// Blocks of one sequence: room for 64 tokens.
const TABLE_BLOCKS: usize = 4;
/// Rows of the prompt: the sequence and the rows the variants take their other drafts from.
const PROMPT_ROWS: usize = 32;

/// A prompt's tokens and, for a stage without embedding, the streams the previous stage hands
/// over for each token.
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
    /// The first step after a prefix hit: no reset, the snapshot is restored into the slot
    /// between `prepare_step` and the forward.
    Restored { snapshot: i32 },
    /// An eager verify step: its tokens are drafts until the next frame commits them.
    Verify,
}

pub(super) fn prompt_of(runner: &Glm5Runner, cfg: &ModelConfig, rows: usize) -> Prompt {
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

/// Runs `range` of `prompt` as one step of `place` and reads what the step produced: the handover
/// streams of its tokens (stages that hand on) and the logits of its last token (the last stage).
pub(super) fn execute_as(
    runner: &mut Glm5Runner,
    sess: &Session,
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
        None,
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

fn runner_config() -> Glm5RunnerConfig {
    Glm5RunnerConfig {
        max_step_tokens: PROMPT_ROWS,
        max_batch: MAX_BATCH,
        max_context: TABLE_BLOCKS * BLOCK_SIZE,
        kv_blocks: MAX_BATCH * TABLE_BLOCKS + 1,
        spec_tokens: VERIFY_TOKENS - 1,
        ..config()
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
    execute_as(runner, sess, prompt, 0..PREFIX_TOKENS, &place, begin)?;
    let verify = PREFIX_TOKENS..PREFIX_TOKENS + VERIFY_TOKENS;
    execute_as(runner, sess, drafts, verify, &place, StepKind::Verify)?;
    runner.verify_commit_accept(
        &[place.slot],
        &[VERIFY_ACCEPT],
        VERIFY_TOKENS as i32,
        stream,
    )?;
    let kept = PREFIX_TOKENS + VERIFY_ACCEPT as usize + 1;
    let go_on = StepKind::Plain { reset: false };
    let out = execute_as(runner, sess, prompt, kept..kept + 1, &place, go_on)?;
    let produced = if out.streams.is_empty() {
        out.logits
    } else {
        out.streams
    };
    Ok((produced, kda_state(runner, sess, place.slot)?))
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

/// Tap layers of the GLM-5.3-Flash drafter.
const DRAFTER_TAP_LAYERS: [usize; 5] = [5, 14, 24, 33, 42];

/// The calls a speculative request makes on the last stage with its drafter, through the trait the
/// stage process calls: the prefill of two sequences with the commit of their context, one draft
/// round per anchor, a verify with the commit of its taps, the drafts that follow from the accepted
/// anchor, and a draft round from that anchor again.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR, GLM_DFLASH2_PACK_DIR: the checkpoint, a folder next to which the stage packs are made and the packed drafter"]
fn the_last_stage_drafts_after_a_prefill_and_after_a_verify() -> Result<()> {
    let checkpoint = checkpoint()?;
    let drafter = test_env::require_path("GLM_DFLASH2_PACK_DIR")?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let sess = session()?;
    let stream = sess.compute_stream();
    let config = Glm5RunnerConfig {
        tap_layers: DRAFTER_TAP_LAYERS.to_vec(),
        ..runner_config()
    };
    let mut runner = Glm5Runner::new(
        &sess,
        load_arena(&sess, &checkpoint, "43,2", 1)?,
        &cfg,
        &config,
    )?;
    assert!(runner.load_draft(&sess, None, &drafter, 1)?, "no drafter");
    let prompt = prompt_of(&runner, &cfg, PROMPT_ROWS);
    let steps = VERIFY_TOKENS - 1;
    let places: Vec<Place> = (0..MAX_BATCH)
        .map(|slot| {
            let first = (slot * TABLE_BLOCKS) as i32;
            Place {
                slot: slot as i32,
                table: (first..first + TABLE_BLOCKS as i32).collect(),
            }
        })
        .collect();
    let step_of = |tokens: &[i32], start: usize, slot: i32| StepInput {
        token_ids: tokens.to_vec(),
        positions: (start as i32..(start + tokens.len()) as i32).collect(),
        query_start_loc: vec![0, tokens.len() as i32],
        state_slots: vec![slot],
        num_seqs: 1,
        num_tokens: tokens.len() as i32,
        ..empty_step()
    };
    let tokens_buf = sess.alloc_zeroed(VERIFY_TOKENS * 4, stream)?;

    // Prefill: the drafter commits the taps of each chunk.
    let mut anchors = Vec::new();
    for place in &places {
        let input = step_of(&prompt.tokens[..PREFIX_TOKENS], 0, place.slot);
        let (slots, positions) = runner.draft_prepare_prefill_aux(&input, stream)?;
        let begin = StepKind::Plain { reset: true };
        execute_as(&mut runner, &sess, &prompt, 0..PREFIX_TOKENS, place, begin)?;
        runner.greedy_argmax_prepared(None, 1, tokens_buf.as_mut_ptr().cast(), stream)?;
        runner.draft_commit_context(&sess, None, &slots, &positions, stream)?;
        let mut first = vec![0i32; VERIFY_TOKENS];
        tokens_buf.copy_to_host_slice(&mut first, stream)?;
        ops_mem::stream_sync(stream)?;
        anchors.push(first[0]);
    }

    // One round per anchor, behind each other in anchor order.
    let positions = vec![PREFIX_TOKENS as i32; MAX_BATCH];
    let slots: Vec<i32> = places.iter().map(|place| place.slot).collect();
    let both = runner.draft_block(&sess, None, &anchors, &positions, &slots, stream)?;
    assert_eq!(both.len(), MAX_BATCH * steps);
    for (seq, drafts) in both.chunks_exact(steps).enumerate() {
        let alone = runner.draft_block(
            &sess,
            None,
            &anchors[seq..=seq],
            &positions[seq..=seq],
            &slots[seq..=seq],
            stream,
        )?;
        assert_eq!(drafts, alone, "sequence {seq}");
    }

    // Verify of the first sequence: its anchor and drafts.
    let verify: Vec<i32> = std::iter::once(anchors[0])
        .chain(both[..steps].iter().copied())
        .collect();
    let rows = PREFIX_TOKENS..PREFIX_TOKENS + VERIFY_TOKENS;
    let mut tokens = prompt.tokens.clone();
    tokens[rows.clone()].copy_from_slice(&verify);
    let drafted = Prompt {
        tokens,
        streams: prompt.streams.clone(),
        ..prompt
    };
    let input = step_of(&verify, PREFIX_TOKENS, places[0].slot);
    let staged = runner.draft_stage_verify_ctx_meta(&input, VERIFY_TOKENS, stream)?;
    execute_as(
        &mut runner,
        &sess,
        &drafted,
        rows,
        &places[0],
        StepKind::Verify,
    )?;
    runner.greedy_argmax_prepared(
        None,
        VERIFY_TOKENS as i32,
        tokens_buf.as_mut_ptr().cast(),
        stream,
    )?;
    runner.draft_record_verify_done(stream)?;
    runner.draft_launch_staged_ctx_commit(&sess, None, staged, stream)?;
    let (output, next) = runner
        .draft_enqueue_greedy(
            &sess,
            None,
            Some(&tokens_buf),
            1,
            VERIFY_TOKENS,
            steps,
            0,
            stream,
        )?
        .expect("the drafter returns a ticket")
        .finish_with_vtoks()?;
    let mut read = vec![0i32; VERIFY_TOKENS];
    tokens_buf.copy_to_host_slice(&mut read, stream)?;
    ops_mem::stream_sync(stream)?;
    assert_eq!(output, read, "the ticket's verify tokens");
    assert_eq!(next.len(), steps);
    let accepted = accepted_count(&verify, &output);
    runner.verify_commit_accept(
        &[places[0].slot],
        &[accepted as i32 - 1],
        VERIFY_TOKENS as i32,
        stream,
    )?;

    // The next anchor: the drafts of the ticket are those of a round from it.
    let anchor = [output[accepted - 1]];
    let position = [(PREFIX_TOKENS + accepted) as i32];
    let slot = [places[0].slot];
    let again = runner.draft_block(&sess, None, &anchor, &position, &slot, stream)?;
    assert_eq!(again, next, "drafts from the accepted anchor");
    // The same round on the path of a sampled request, whose anchor the engine's sampler accepted.
    let sampled = runner
        .draft_enqueue(&sess, None, &anchor, &position, &slot, steps, stream, None)?
        .expect("the drafter returns a ticket")
        .finish()?;
    assert_eq!(sampled, next, "drafts of the sampled path");
    Ok(())
}
