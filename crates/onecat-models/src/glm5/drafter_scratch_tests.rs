// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU test of the drafter's phase of the stage scratch (`GLM_PHASE_DRAFT`, `onecat-plan`
// `drafter_scratch.rs`): the drafter of the last stage works in memory the layers and the head have
// used before it, so it must write every value it reads. The last stage of two cards (layer 44, LM
// head, drafter) runs as the engine drives it, with one to three sequences in flight and long
// prefill steps. The whole scratch except the streams is overwritten with
// NaN (0xFF bytes) or with huge finite values (0x7F bytes) before every context commit and before
// every draft round. The drafts, the hidden rows the draft head picks them from, the verify tokens,
// the streams and the drafter's KV must equal those of the run that left the scratch alone, bit for
// bit. Each case prints what the run left as digests, so two builds can be held against each other.
//
// Needs `GLM_CHECKPOINT_DIR`, `GLM_DFLASH2_DRAFTER_DIR`, `GLM5_TEST_TP_PACKS_DIR`,
// `GLM5_TEST_TP_GPUS`; `#[ignore]`d.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::{Arc, Barrier};

use anyhow::{Context, Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, Event, Session};
use onecat_plan::ModelConfig;

use super::runner_draft::accepted_count;
use super::runner_draft_tests::glm_drafter_cut_for;
use super::runner_tests::{BLOCK_SIZE, empty_step};
use super::spec_tp_tests::{DRAFTS, Synthetic, TAP_LAYERS, packs, runner_config};
use super::stage_tests::token_ids;
use super::test_support::{checkpoint, load_rank_pack, on_cards, read_streams};
use super::verify_graph_tests::capture;
use super::{Glm5Runner, Glm5RunnerConfig};
use crate::{ModelRunner, PipelineStage, StepInput};

pub(super) const WIDTH: usize = 2;
/// The prefill chunk, as the pipeline entry serves GLM-5.3-Flash.
const MAX_STEP: usize = 2048;
/// Blocks of one sequence.
pub(super) const TABLE_BLOCKS: usize = 200;
/// Rows of the first chunk of each sequence, and of each sequence in the step that holds them all.
const LONG_CHUNK: usize = MAX_STEP;
const SHORT_CHUNK: usize = 100;
/// Verify rounds of every sequence.
const ROUNDS: usize = 4;
/// Positions of numbers the sequences cut their rows from.
const DATA_ROWS: usize = MAX_STEP + 1024;

/// What the ranks of a case share.
struct Shared<'a> {
    cfg: &'a ModelConfig,
    synthetic: Synthetic,
    ids: Vec<i32>,
}

/// One sequence: its state slot and how far it got.
struct Sequence {
    slot: usize,
    position: usize,
    anchor: i32,
    drafts: Vec<i32>,
}

/// The rows of `sequence` for its positions `start..start + n`: a run of the shared numbers of its
/// own, so no two sequences carry the same rows.
fn rows_of(sequence: usize, start: usize, n: usize) -> std::ops::Range<usize> {
    let from = (sequence * 331 + start) % (DATA_ROWS - n + 1);
    from..from + n
}

/// One step of `parts` (sequence, tokens, first position).
pub(super) fn step(parts: &[(usize, Vec<i32>, usize)]) -> StepInput {
    let mut input = StepInput {
        max_blocks_per_seq: TABLE_BLOCKS as i32,
        query_start_loc: vec![0],
        num_seqs: parts.len() as i32,
        ..empty_step()
    };
    for (slot, tokens, start) in parts {
        let n = tokens.len();
        input.token_ids.extend_from_slice(tokens);
        input.positions.extend(*start as i32..(start + n) as i32);
        input
            .block_table
            .extend((slot * TABLE_BLOCKS) as i32..((slot + 1) * TABLE_BLOCKS) as i32);
        input.seq_lens.push((start + n) as i32);
        input.query_start_loc.push(input.token_ids.len() as i32);
        input.state_slots.push(*slot as i32);
        if *start == 0 {
            input.reset_state_slots.push(*slot as i32);
        }
        input.max_q_len = input.max_q_len.max(n as i32);
        input.max_kv_len = input.max_kv_len.max((start + n) as i32);
    }
    input.num_tokens = input.token_ids.len() as i32;
    input.logit_token_indices = input.query_start_loc[1..]
        .iter()
        .map(|end| end - 1)
        .collect();
    input.is_pure_decode = input.max_q_len == 1;
    input
}

fn digest<T: Hash>(value: &T) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

fn load(
    sess: &Session,
    comm: &Comm,
    shared: &Shared<'_>,
    pack: &Path,
    drafter: &Path,
    rank: usize,
    sequences: usize,
) -> Result<Glm5Runner> {
    let cfg = shared.cfg;
    let max_context = TABLE_BLOCKS * BLOCK_SIZE;
    let config = Glm5RunnerConfig {
        max_step_tokens: MAX_STEP,
        max_context,
        prefix_slots: 0,
        kv_blocks: sequences * TABLE_BLOCKS + 1,
        drafter_scratch: Some(
            glm_drafter_cut_for(WIDTH)
                .0
                .scratch_bytes(sequences, MAX_STEP),
        ),
        ..runner_config(cfg, WIDTH, DRAFTS, sequences)?
    };
    let arena = load_rank_pack(sess, Some(comm), pack, rank, WIDTH)?;
    let mut runner = Glm5Runner::new(sess, arena, cfg, &config, rank)?;
    ensure!(
        runner.speculator().context("no speculator")?.load_draft(
            sess,
            Some(comm),
            drafter,
            1,
            &Arc::default()
        )?,
        "the last stage did not load the drafter"
    );
    Ok(runner)
}

/// What one rank's run left, one line per thing compared.
fn run_case(
    sess: &Session,
    comm: &Comm,
    shared: &Shared<'_>,
    rank: usize,
    sequences: usize,
    poison: Option<i32>,
    barrier: &Barrier,
) -> Result<Vec<String>> {
    let cfg = shared.cfg;
    let hidden = cfg.hidden_size;
    let (pack, drafter) = packs(WIDTH)?;
    let mut runner = load(sess, comm, shared, &pack, &drafter, rank, sequences)?;
    let graphs = capture(&mut runner, sess, Some(comm), barrier, [DRAFTS + 1], false)?;
    let stream = sess.compute_stream();
    let tokens_buf = sess.alloc_zeroed(16 * 4, stream)?;
    let read_tokens = |rows: usize| -> Result<Vec<i32>> {
        let mut out = vec![0i32; rows];
        tokens_buf.copy_to_host_slice(&mut out, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(out)
    };
    let dirty = |runner: &Glm5Runner| -> Result<()> {
        match poison {
            Some(value) => runner.scratch.poison_except_streams(value, stream),
            None => Ok(()),
        }
    };
    let streams_digest = |runner: &Glm5Runner, rows: usize| -> Result<u64> {
        ops_mem::stream_sync(stream)?;
        Ok(digest(&read_streams(
            sess,
            runner.scratch.streams().ptr(),
            rows,
            hidden,
        )?))
    };
    let mut records = Vec::new();
    let mut states: Vec<Sequence> = (0..sequences)
        .map(|slot| Sequence {
            slot,
            position: 0,
            anchor: 0,
            drafts: Vec::new(),
        })
        .collect();

    // Prefill: one long chunk per sequence, then (with several) one step that holds a short chunk
    // of every sequence.
    let mut steps: Vec<Vec<(usize, usize)>> = (0..sequences)
        .map(|slot| vec![(slot, LONG_CHUNK)])
        .collect();
    if sequences > 1 {
        steps.push((0..sequences).map(|slot| (slot, SHORT_CHUNK)).collect());
    }
    for (at, parts) in steps.iter().enumerate() {
        let parts: Vec<(usize, Vec<i32>, usize)> = parts
            .iter()
            .map(|&(slot, n)| {
                let start = states[slot].position;
                (slot, shared.ids[rows_of(slot, start, n)].to_vec(), start)
            })
            .collect();
        let input = step(&parts);
        let rows = input.num_tokens as usize;
        let spec = runner.speculator().context("no speculator")?;
        spec.set_verify_save_rollback_state(false);
        let (slots, positions) = spec.draft_prepare_prefill_aux(&input, stream)?;
        let mut first_row = 0;
        for (slot, tokens, start) in &parts {
            shared.synthetic.hand_over_at(
                &runner,
                rows_of(*slot, *start, tokens.len()),
                first_row,
                stream,
            )?;
            first_row += tokens.len();
        }
        runner.prepare_step(sess, &input, stream)?;
        runner.forward_prepared(
            sess,
            Some(comm),
            input.forward_dims(),
            Some(&input.logit_token_indices),
            stream,
        )?;
        let streams = streams_digest(&runner, rows)?;
        runner.greedy_argmax_prepared(
            Some(comm),
            input.num_seqs,
            tokens_buf.as_mut_ptr().cast(),
            stream,
        )?;
        dirty(&runner)?;
        runner
            .speculator()
            .context("no speculator")?
            .draft_commit_context(sess, Some(comm), &slots, &positions, stream)?;
        let firsts = read_tokens(parts.len())?;
        records.push(format!(
            "prefill {at}: tokens {firsts:?} streams {streams:016x} kv {:016x}",
            digest(&runner.draft_kv(stream)?)
        ));
        for ((slot, tokens, start), first) in parts.iter().zip(firsts) {
            let sequence = &mut states[*slot];
            sequence.position = start + tokens.len();
            sequence.anchor = first;
            dirty(&runner)?;
            sequence.drafts = runner.speculator().context("no speculator")?.draft_block(
                sess,
                Some(comm),
                &[first],
                &[sequence.position as i32],
                &[*slot as i32],
                stream,
            )?;
            records.push(format!(
                "prefill {at} sequence {slot}: drafts {:?} hidden {:016x}",
                sequence.drafts,
                digest(&runner.draft_mask_hidden(stream)?)
            ));
        }
    }

    // Verify rounds, one sequence after the other.
    for round in 0..ROUNDS {
        for sequence in &mut states {
            let slot = sequence.slot;
            let verify: Vec<i32> = std::iter::once(sequence.anchor)
                .chain(sequence.drafts.iter().copied())
                .collect();
            let n = verify.len();
            let input = step(&[(slot, verify.clone(), sequence.position)]);
            let spec = runner.speculator().context("no speculator")?;
            spec.set_verify_save_rollback_state(false);
            shared.synthetic.hand_over_at(
                &runner,
                rows_of(slot, sequence.position, n),
                0,
                stream,
            )?;
            runner
                .speculator()
                .context("no speculator")?
                .prepare_verify_replay(sess, &input, 1, n, stream)?;
            let staged = runner
                .speculator()
                .context("no speculator")?
                .draft_stage_verify_ctx_meta(&input, n, stream)?;
            runner.before_graph_launch(stream)?;
            graphs.launch(n as u64, stream)?;
            let streams = streams_digest(&runner, n)?;
            runner.greedy_argmax_prepared(
                Some(comm),
                n as i32,
                tokens_buf.as_mut_ptr().cast(),
                stream,
            )?;
            dirty(&runner)?;
            let spec = runner.speculator().context("no speculator")?;
            spec.draft_record_verify_done(stream)?;
            spec.draft_launch_staged_ctx_commit(sess, Some(comm), staged, stream)?;
            dirty(&runner)?;
            let ticket = runner
                .speculator()
                .context("no speculator")?
                .draft_enqueue_greedy(sess, Some(comm), Some(&tokens_buf), 1, n, DRAFTS, 0, stream)?
                .context("the drafter returned no ticket")?;
            let (output, drafts) = ticket.finish_with_vtoks()?;
            records.push(format!(
                "round {round} sequence {slot}: verified {output:?} drafts {drafts:?} streams {streams:016x} hidden {:016x} kv {:016x}",
                digest(&runner.draft_mask_hidden(stream)?),
                digest(&runner.draft_kv(stream)?)
            ));
            let accepted = accepted_count(&verify, &output);
            runner
                .speculator()
                .context("no speculator")?
                .verify_commit_accept(&[slot as i32], &[accepted as i32 - 1], n as i32, stream)?;
            ops_mem::stream_sync(stream)?;
            sequence.anchor = output[accepted - 1];
            sequence.position += accepted;
            sequence.drafts = drafts;
        }
    }
    let written = runner.draft_kv(stream)?;
    ensure!(
        written.iter().any(|&byte| byte != 0),
        "the drafter's KV holds nothing: the comparison says nothing"
    );
    Ok(records)
}

fn case(sequences: usize) -> Result<()> {
    let cfg = ModelConfig::from_model_dir(&checkpoint()?)?;
    packs(WIDTH)?;
    let order: Vec<usize> = (0..TAP_LAYERS.len()).collect();
    let shared = Shared {
        cfg: &cfg,
        synthetic: Synthetic::new(cfg.hidden_size, DATA_ROWS, &order, 0),
        ids: token_ids(DATA_ROWS, cfg.vocab_size),
    };
    let run = |poison| {
        let barrier = Barrier::new(WIDTH);
        on_cards(WIDTH, |rank, sess, comm| {
            run_case(sess, comm, &shared, rank, sequences, poison, &barrier)
        })
    };
    let clean = run(None)?;
    for (rank, records) in clean.iter().enumerate() {
        for record in records {
            eprintln!("DIGEST sequences {sequences} rank {rank} | {record}");
        }
    }
    for poison in [0xff, 0x7f] {
        for (rank, (dirty, clean)) in run(Some(poison))?.iter().zip(&clean).enumerate() {
            for (dirty, clean) in dirty.iter().zip(clean) {
                assert_eq!(
                    dirty, clean,
                    "{sequences} sequences, rank {rank}: the drafter read what was left in the scratch \
                     ({poison:#x} bytes)"
                );
            }
            assert_eq!(dirty.len(), clean.len());
        }
        eprintln!("SAME sequences {sequences} scratch of {poison:#x} bytes");
    }
    Ok(())
}

/// The stage process reads its pinned host buffers again only after the event it hands to a draft
/// round from host anchors (`draft_enqueue`): the round must record it.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM_DFLASH2_DRAFTER_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint, the drafter and two cards"]
fn a_draft_round_from_host_anchors_records_the_event_of_its_uploads() -> Result<()> {
    let cfg = ModelConfig::from_model_dir(&checkpoint()?)?;
    let (pack, drafter) = packs(WIDTH)?;
    let order: Vec<usize> = (0..TAP_LAYERS.len()).collect();
    let shared = Shared {
        cfg: &cfg,
        synthetic: Synthetic::new(cfg.hidden_size, DATA_ROWS, &order, 0),
        ids: token_ids(DATA_ROWS, cfg.vocab_size),
    };
    on_cards(WIDTH, |rank, sess, comm| {
        let mut runner = load(sess, comm, &shared, &pack, &drafter, rank, 1)?;
        let stream = sess.compute_stream();
        let start = Event::new(sess, true)?;
        let uploaded = Event::new(sess, true)?;
        start.record(stream)?;
        runner
            .speculator()
            .context("no speculator")?
            .draft_enqueue(
                sess,
                Some(comm),
                &[shared.ids[0]],
                &[1],
                &[0],
                DRAFTS,
                stream,
                Some(&uploaded),
            )?
            .context("the drafter returned no ticket")?
            .finish()?;
        ops_mem::stream_sync(stream)?;
        // The time between two events is an error for an event nothing has recorded.
        Event::elapsed_us(&start, &uploaded).context("the round recorded no event")?;
        Ok(())
    })?;
    Ok(())
}

macro_rules! cases {
    ($($name:ident: $sequences:literal;)*) => {$(
        #[test]
        #[ignore = "needs GLM_CHECKPOINT_DIR, GLM_DFLASH2_DRAFTER_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint, the drafter and two cards"]
        fn $name() -> Result<()> {
            case($sequences)
        }
    )*};
}

cases! {
    a_dirty_scratch_changes_nothing_with_one_sequence: 1;
    a_dirty_scratch_changes_nothing_with_two_sequences: 2;
    a_dirty_scratch_changes_nothing_with_three_sequences: 3;
}
