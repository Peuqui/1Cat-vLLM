// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU test of the drafter behind a prefix hit. The last stage of two cards (layer 44, LM head,
// drafter) takes synthetic taps, so the drafts depend on the drafter's own KV only. A sequence that
// starts from a snapshot in a slot another sequence has used must draft what it drafts without the
// hit, bit for bit, also when the snapshot went through host memory. Without the drafter's window
// the drafts must not depend on what the slot held before. A step of two sequences, one behind a
// hit and one new, must leave each what it gets in a step of its own.
//
// Environment as in `drafter_scratch_tests.rs`; `#[ignore]`d.

use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, Event, PinnedBuf, Session, Stream};
use onecat_plan::{GlmTpDims, ModelConfig, kda_slot_bytes};
use onecat_weights::SharedHostTensors;

use super::drafter_scratch_tests::{TABLE_BLOCKS, WIDTH, step};
use super::runner_draft_tests::glm_drafter_cut_for;
use super::runner_spec_tests::kda_state;
use super::runner_tests::BLOCK_SIZE;
use super::spec_tp_tests::{DRAFTS, Synthetic, TAP_LAYERS, packs, runner_config};
use super::stage_tests::token_ids;
use super::test_support::load_rank_pack;
use super::test_support::{checkpoint, on_cards};
use super::{Glm5Runner, Glm5RunnerConfig};
use crate::{ModelRunner, PipelineStage};

/// Tokens the snapshot covers: one chunk, longer than the drafter's window with the rest behind it.
const PREFIX: usize = 2048;
/// The steps behind the snapshot; the drafter drafts after each.
const REST: [usize; 3] = [100, 5, 7];
/// Tokens of the new sequence that shares a step with the hit.
const NEW: usize = 90;
/// Rows of numbers: the sequence under test, and two others that start further back.
const DATA_ROWS: usize = PREFIX + 1024;
const OTHERS: [usize; 2] = [400, 700];

pub(super) struct Bench<'a> {
    pub(super) sess: &'a Session,
    comm: &'a Comm,
    synthetic: &'a Synthetic,
    ids: &'a [i32],
}

/// Drafts of one round and the hidden rows the draft head picked them from.
type Round = (Vec<i32>, Vec<u16>);
/// The round of a sequence and the KDA state its step left.
type Sequence = (Round, Vec<u8>);

/// How a sequence comes to its slot.
#[derive(Clone, Copy)]
enum Start {
    Cold,
    /// From the snapshot in this state slot, with or without the drafter's window.
    Hit {
        snapshot: i32,
        window: bool,
    },
}

impl Bench<'_> {
    /// Runs `n` tokens from position `start`, cut from the numbers `offset` rows further on, in state
    /// slot `slot` with the KV blocks of sequence `table`, as a stage runs a prefill chunk.
    fn chunk(
        &self,
        runner: &mut Glm5Runner,
        (slot, table, offset): (usize, usize, usize),
        (start, n): (usize, usize),
        from: Start,
    ) -> Result<Round> {
        let stream = self.sess.compute_stream();
        let data = offset + start..offset + start + n;
        let mut input = step(&[(slot, self.ids[data.clone()].to_vec(), start)]);
        input.block_table =
            ((table * TABLE_BLOCKS) as i32..((table + 1) * TABLE_BLOCKS) as i32).collect();
        let spec = runner.speculator().context("no speculator")?;
        spec.set_verify_save_rollback_state(false);
        let (slots, positions) = spec.draft_prepare_prefill_aux(&input, stream)?;
        self.synthetic.hand_over_at(runner, data, 0, stream)?;
        runner.prepare_step(self.sess, &input, stream)?;
        if let Start::Hit { snapshot, window } = from {
            let copies = [(snapshot, slot as i32)];
            runner.restore_gdn_states(&copies, stream)?;
            if window {
                runner.draft_prefix_sync(&input, &copies, true, stream)?;
            }
        }
        runner.forward_prepared(
            self.sess,
            Some(self.comm),
            input.forward_dims(),
            Some(&input.logit_token_indices),
            stream,
        )?;
        let spec = runner.speculator().context("no speculator")?;
        spec.draft_commit_context(self.sess, Some(self.comm), &slots, &positions, stream)?;
        let anchor = self.ids[offset + start + n];
        let drafts = spec.draft_block(
            self.sess,
            Some(self.comm),
            &[anchor],
            &[(start + n) as i32],
            &[slot as i32],
            stream,
        )?;
        Ok((drafts, runner.draft_mask_hidden(stream)?))
    }

    /// One step of two sequences: `REST[0]` tokens behind the hit on `snapshot` in slot 1, on
    /// the blocks of sequence 0, and the first `NEW` tokens of a new sequence in slot 0.
    fn together(
        &self,
        runner: &mut Glm5Runner,
        snapshot: i32,
        offset: usize,
    ) -> Result<[Sequence; 2]> {
        let stream = self.sess.compute_stream();
        let parts = [
            (1usize, 0usize, 0usize, PREFIX, REST[0]),
            (0, 1, offset, 0, NEW),
        ];
        let data = |(_, _, offset, start, n): (usize, usize, usize, usize, usize)| {
            offset + start..offset + start + n
        };
        let mut input = step(&parts.map(|part| (part.0, self.ids[data(part)].to_vec(), part.3)));
        input.block_table = parts
            .iter()
            .flat_map(|&(_, table, ..)| {
                (table * TABLE_BLOCKS) as i32..((table + 1) * TABLE_BLOCKS) as i32
            })
            .collect();
        let spec = runner.speculator().context("no speculator")?;
        spec.set_verify_save_rollback_state(false);
        let (slots, positions) = spec.draft_prepare_prefill_aux(&input, stream)?;
        self.synthetic
            .hand_over_at(runner, data(parts[0]), 0, stream)?;
        self.synthetic
            .hand_over_at(runner, data(parts[1]), REST[0], stream)?;
        runner.prepare_step(self.sess, &input, stream)?;
        let copies = [(snapshot, 1)];
        runner.restore_gdn_states(&copies, stream)?;
        runner.draft_prefix_sync(&input, &copies, true, stream)?;
        runner.forward_prepared(
            self.sess,
            Some(self.comm),
            input.forward_dims(),
            Some(&input.logit_token_indices),
            stream,
        )?;
        let spec = runner.speculator().context("no speculator")?;
        spec.draft_commit_context(self.sess, Some(self.comm), &slots, &positions, stream)?;
        let mut sequences = Vec::new();
        for (slot, _, offset, start, n) in parts {
            let anchor = self.ids[offset + start + n];
            let spec = runner.speculator().context("no speculator")?;
            let drafts = spec.draft_block(
                self.sess,
                Some(self.comm),
                &[anchor],
                &[(start + n) as i32],
                &[slot as i32],
                stream,
            )?;
            let round = (drafts, runner.draft_mask_hidden(stream)?);
            sequences.push((round, kda_state(runner, self.sess, slot as i32)?));
        }
        sequences
            .try_into()
            .map_err(|_| anyhow::anyhow!("two sequences"))
    }

    /// Another sequence fills slot 1 and its ring.
    fn other(&self, runner: &mut Glm5Runner, offset: usize) -> Result<()> {
        self.chunk(runner, (1, 1, offset), (0, PREFIX), Start::Cold)?;
        self.chunk(runner, (1, 1, offset), (PREFIX, 90), Start::Cold)?;
        Ok(())
    }

    /// The steps behind the prefix, in state slot `slot` on the blocks of sequence 0.
    fn rest(&self, runner: &mut Glm5Runner, slot: usize, mut from: Start) -> Result<Vec<Round>> {
        let mut start = PREFIX;
        REST.iter()
            .map(|&n| {
                let round = self.chunk(runner, (slot, 0, 0), (start, n), from)?;
                start += n;
                from = Start::Cold;
                Ok(round)
            })
            .collect()
    }
}

/// The last stage of `rank` with its drafter, two sequence slots and two snapshot slots.
pub(super) fn load(bench: &Bench<'_>, cfg: &ModelConfig, rank: usize) -> Result<Glm5Runner> {
    let sess = bench.sess;
    let (pack, drafter) = packs(WIDTH)?;
    let plan = glm_drafter_cut_for(WIDTH).0;
    let config = Glm5RunnerConfig {
        max_step_tokens: PREFIX,
        max_context: TABLE_BLOCKS * BLOCK_SIZE,
        kv_blocks: 2 * TABLE_BLOCKS + 1,
        prefix_slots: 2,
        drafter_scratch: Some(plan.scratch_bytes(2, PREFIX)),
        ..runner_config(cfg, WIDTH, DRAFTS, 2)?
    };
    let arena = load_rank_pack(sess, Some(bench.comm), &pack, rank, WIDTH)?;
    let mut runner = Glm5Runner::new(sess, arena, cfg, &config, rank)?;
    ensure!(
        runner.speculator().context("no speculator")?.load_draft(
            sess,
            Some(bench.comm),
            &drafter,
            1,
            &Arc::new(SharedHostTensors::default()),
        )?,
        "the last stage did not load the drafter"
    );
    Ok(runner)
}

fn run(bench: &Bench<'_>, cfg: &ModelConfig, rank: usize) -> Result<()> {
    let sess = bench.sess;
    let stream = sess.compute_stream();
    let plan = glm_drafter_cut_for(WIDTH).0;
    let mut runner = load(bench, cfg, rank)?;
    let runner = &mut runner;
    let snapshot = runner.gdn_prefix_slot_start();

    bench.chunk(runner, (0, 0, 0), (0, PREFIX), Start::Cold)?;
    let save = [(0, snapshot)];
    runner.save_gdn_states(&save, stream)?;
    runner.draft_prefix_sync(&step(&[]), &save, false, stream)?;
    let want = bench.rest(runner, 0, Start::Cold)?;

    let hit = |snapshot| Start::Hit {
        snapshot,
        window: true,
    };
    bench.other(runner, OTHERS[0])?;
    assert!(
        bench.rest(runner, 1, hit(snapshot))? == want,
        "rank {rank}: other drafts after a hit"
    );

    // The planner budgets a rank's snapshot as this many bytes.
    let bytes = runner.gdn_host_bytes_per_slot();
    let window = plan.prefix_window_bytes(DRAFTS + 1).context("no ring")?;
    let state = runner.kda_pool.layers.len() as u64
        * kda_slot_bytes(cfg, GlmTpDims::new(cfg, WIDTH)?.kda_heads);
    assert_eq!(bytes as u64, state + window, "host bytes of one snapshot");
    let host = PinnedBuf::<u8>::new(bytes)?;
    let (dma, done) = (Stream::new(sess, false)?, Event::new(sess, false)?);
    ops_mem::stream_sync(stream)?;
    let moved = runner.evict_gdn_slot_to_host_async(
        snapshot as usize,
        host.as_host_mut_ptr(),
        dma.raw(),
        &done,
    )?;
    assert_eq!(moved, bytes);
    dma.sync()?;
    let second = snapshot + 1;
    let moved = runner.prefetch_gdn_slot_from_host_async(
        host.as_host_ptr(),
        second as usize,
        dma.raw(),
        &done,
    )?;
    assert_eq!(moved, bytes);
    dma.sync()?;
    bench.other(runner, OTHERS[1])?;
    assert!(
        bench.rest(runner, 1, hit(second))? == want,
        "rank {rank}: other drafts after a hit from host memory"
    );

    let mut bare = Vec::new();
    for offset in OTHERS {
        bench.other(runner, offset)?;
        let from = Start::Hit {
            snapshot,
            window: false,
        };
        bare.push(bench.rest(runner, 1, from)?);
    }
    assert!(
        bare[0] == bare[1],
        "rank {rank}: without its window the drafter reads the rows of the sequence before"
    );
    assert!(
        bare[0] != want,
        "rank {rank}: the window changes nothing, the test says nothing"
    );
    let drafts = |rounds: &[Round]| rounds.iter().map(|r| r.0.clone()).collect::<Vec<_>>();
    eprintln!(
        "rank {rank}: window of {window} bytes; drafts {:?}, without the window {:?}",
        drafts(&want),
        drafts(&bare[0])
    );
    Ok(())
}

/// The hit and the new sequence each alone, then both in one step.
fn run_together(bench: &Bench<'_>, cfg: &ModelConfig, rank: usize) -> Result<()> {
    let sess = bench.sess;
    let stream = sess.compute_stream();
    let mut runner = load(bench, cfg, rank)?;
    let runner = &mut runner;
    let snapshot = runner.gdn_prefix_slot_start();
    bench.chunk(runner, (0, 0, 0), (0, PREFIX), Start::Cold)?;
    let save = [(0, snapshot)];
    runner.save_gdn_states(&save, stream)?;
    runner.draft_prefix_sync(&step(&[]), &save, false, stream)?;

    bench.other(runner, OTHERS[0])?;
    let hit = Start::Hit {
        snapshot,
        window: true,
    };
    let resumed = bench.chunk(runner, (1, 0, 0), (PREFIX, REST[0]), hit)?;
    let resumed = (resumed, kda_state(runner, sess, 1)?);
    let new = bench.chunk(runner, (0, 1, OTHERS[1]), (0, NEW), Start::Cold)?;
    let new = (new, kda_state(runner, sess, 0)?);

    bench.other(runner, OTHERS[0])?;
    let [first, second] = bench.together(runner, snapshot, OTHERS[1])?;
    for (name, got, want) in [("hit", first, resumed), ("new", second, new)] {
        let ((drafts, hidden), state) = got;
        let ((want_drafts, want_hidden), want_state) = want;
        assert_eq!(
            drafts, want_drafts,
            "rank {rank}: drafts of the {name} sequence"
        );
        assert!(
            hidden == want_hidden,
            "rank {rank}: hidden rows of the {name} sequence differ from its own step"
        );
        assert!(
            state == want_state,
            "rank {rank}: KDA state of the {name} sequence differs from its own step"
        );
    }
    Ok(())
}

/// Runs `test` on the two cards of the last stage.
pub(super) fn on_the_last_stage(
    test: impl Fn(&Bench<'_>, &ModelConfig, usize) -> Result<()> + Sync,
) -> Result<()> {
    let cfg = ModelConfig::from_model_dir(&checkpoint()?)?;
    let order: Vec<usize> = (0..TAP_LAYERS.len()).collect();
    let synthetic = Synthetic::new(cfg.hidden_size, DATA_ROWS, &order, 0);
    let ids = token_ids(DATA_ROWS, cfg.vocab_size);
    on_cards(WIDTH, |rank, sess, comm| {
        let bench = Bench {
            sess,
            comm,
            synthetic: &synthetic,
            ids: &ids,
        };
        test(&bench, &cfg, rank)
    })?;
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM_DFLASH2_DRAFTER_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint, the drafter and two cards"]
fn the_drafts_of_two_cards_behind_a_prefix_hit_are_those_without_it() -> Result<()> {
    on_the_last_stage(run)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM_DFLASH2_DRAFTER_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint, the drafter and two cards"]
fn a_hit_and_a_new_sequence_in_one_step_get_what_they_get_alone() -> Result<()> {
    on_the_last_stage(run_together)
}
