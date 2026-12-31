// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The prompt pass of a GLM-5.3-Flash stage in two parts (`two_part.rs`). The reference of a split
// step is the serial run of its two parts: two steps over the rows and sequences the shared plan
// gives each part, the second after the first, each whole. Both runs compute the same rows with the
// same kernels, so everything they leave must be equal byte for byte: the streams, the drafter's
// taps, the KV and pooled-key caches, the KDA state, the indexer rings and the logits. Neither is
// compared with one pass over the whole step, which rounds differently.
//
// The card tests are `#[ignore]`d: `GLM_CHECKPOINT_DIR`, `GLM5_TEST_TP_PACKS_DIR` and
// `GLM5_TEST_TP_GPUS` as in `layer_tp_tests`, and `GLM5_TEST_STAGE_PACK` for the test of a whole
// stage of a real pipeline (a stage of two cards).

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatCommTransport, Session};
use onecat_plan::{GlmTpDims, LmHeadAccelPolicy, LmHeadTop1Policy, ModelConfig, test_env};

use super::layer::Glm5Batch;
use super::runner_tests::{BLOCK_SIZE, STREAMS, empty_step};
use super::spec_tp_tests::DRAFTS;
use super::stage_tests::{config_of_pack, token_ids};
use super::test_support::{
    activations, checkpoint, download, f16_to_f32, load_rank_pack, on_cards, tp_pack,
};
use super::two_part::indexer_shares_beside_exchange;
use super::{Glm5LayerState, Glm5Runner, Glm5RunnerConfig};
use crate::blocks::{TwoPartPlan, TwoPartPolicy};
use crate::{ModelRunner, PipelineStage, StepInput};

const WIDTH: usize = 2;
const MAX_STEP: usize = 2048;
const MIN_SPLIT: usize = 256;
const SEQUENCES: usize = 2;
/// The drafter's taps, and one of its own for each of the short stages (layers 0 and 43).
const TAP_LAYERS: [usize; 7] = [0, 5, 14, 24, 33, 42, 43];
/// The numbers handed over and the token ids repeat after this many rows, so the row at a
/// position of a sequence is the same in a step of any cut.
const PERIOD: usize = 256;
/// Rows held of them: a step reads a run from an offset below the period.
const HANDOVER_ROWS: usize = PERIOD + MAX_STEP;

/// The new rows of each sequence of a step, from the first sequence on.
type Step = &'static [usize];

/// From empty contexts: the shortest step that is cut, lengths whose middle is a multiple of 64 and
/// lengths next to them, odd ones, the longest step, steps that are not cut after cut ones, and
/// steps of two sequences whose second part begins in the first or in the second one.
const SHORT_CONTEXT: [Step; 18] = [
    &[256],
    &[257],
    &[100],
    &[384],
    &[385],
    &[1],
    &[1024],
    &[1025],
    &[1153],
    &[2047],
    &[2048],
    &[255],
    &[300, 724],
    &[512, 512],
    &[900, 40],
    &[40, 900],
    &[1, 1],
    &[300],
];
/// After `LONG_PREFIX` steps of the longest length in the first sequence: the ranks share the
/// indexer (`INDEXER_SPLIT_MIN_CONTEXT_TOKENS`).
const LONG_CONTEXT: [Step; 7] = [
    &[2048],
    &[1025],
    &[1],
    &[1153, 300],
    &[2000, 40],
    &[40],
    &[300, 1153],
];
const LONG_PREFIX: usize = 96;

/// Whether a run cuts its long steps in the runner or runs their two parts as steps of their own.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Arm {
    Split,
    Serial,
}

/// The rows one sequence has in one call of the runner.
#[derive(Clone, Copy, Debug)]
struct Rows {
    sequence: usize,
    start: usize,
    rows: usize,
}

/// What a step leaves behind.
#[derive(Default)]
struct StepOutput {
    streams: Vec<u32>,
    /// `[tap][rows, hidden]`, the received ones included.
    taps: Vec<Vec<u16>>,
    /// The logits of the last row of each sequence of the step, on a last stage.
    logits: BTreeMap<usize, Vec<u16>>,
}

/// The state of the stage after a run, by name.
type State = Vec<(String, Vec<u8>)>;

/// What a run leaves: the rows and the output of every step, and the state at the end.
type Run = (Vec<(Vec<Rows>, StepOutput)>, State);

struct RankReport {
    rank: usize,
    differences: Vec<String>,
    compared_steps: usize,
    split_steps: usize,
    /// Cut steps whose later part begins in the second sequence.
    later_part_in_second_sequence: usize,
}

struct Bench<'a> {
    sess: &'a Session,
    comm: &'a Comm,
    runner: Glm5Runner,
    vocab: usize,
    hidden: usize,
    /// Blocks of the table row of each sequence.
    blocks: usize,
    streams: Vec<f32>,
    taps: Vec<Vec<u16>>,
    ids: Vec<i32>,
}

fn context_blocks() -> usize {
    let long = LONG_PREFIX * MAX_STEP + LONG_CONTEXT.iter().map(|s| s[0]).sum::<usize>();
    long.div_ceil(BLOCK_SIZE)
}

/// The two parts of a step of `rows`, as the shared plan cuts it.
fn plan_of(rows: &[Rows], hidden: usize) -> Option<TwoPartPlan> {
    let mut offsets = vec![0i32];
    let mut total = 0;
    for r in rows {
        total += r.rows as i32;
        offsets.push(total);
    }
    let lengths: Vec<i32> = rows.iter().map(|r| (r.start + r.rows) as i32).collect();
    TwoPartPlan::build(
        OnecatCommTransport::ONECAT_COMM_TRANSPORT_PCIE_HOST_MAPPED,
        TwoPartPolicy::PcieOnly,
        WIDTH,
        &offsets,
        &lengths,
        total,
        hidden as i32,
        &[],
    )
}

/// The rows of each part, sequence by sequence.
fn parts_of(rows: &[Rows], plan: &TwoPartPlan) -> [Vec<Rows>; 2] {
    [&plan.part_a, &plan.part_b].map(|part| {
        part.query_start_loc
            .windows(2)
            .zip(&part.seq_lens)
            .enumerate()
            .map(|(index, (bounds, &end))| {
                let count = (bounds[1] - bounds[0]) as usize;
                Rows {
                    sequence: rows[part.seq_offset as usize + index].sequence,
                    start: end as usize - count,
                    rows: count,
                }
            })
            .collect()
    })
}

/// `HANDOVER_ROWS` rows of `width` numbers that cycle through the rows of `period`.
fn repeated<T: Copy>(period: &[T], width: usize) -> Vec<T> {
    assert_eq!(period.len(), PERIOD * width);
    period
        .iter()
        .copied()
        .cycle()
        .take(HANDOVER_ROWS * width)
        .collect()
}

/// How many of `a` and `b` differ and where the first one does, as a row of `width` and a column.
fn differences_of<T: PartialEq>(a: &[T], b: &[T], width: usize) -> Option<String> {
    assert_eq!(a.len(), b.len());
    let first = a.iter().zip(b).position(|(x, y)| x != y)?;
    let count = a.iter().zip(b).filter(|(x, y)| x != y).count();
    Some(format!(
        "{count} of {} differ, the first in row {} at {}",
        a.len(),
        first / width,
        first % width
    ))
}

impl<'a> Bench<'a> {
    fn load(
        sess: &'a Session,
        comm: &'a Comm,
        cfg: &ModelConfig,
        pack: &Path,
        rank: usize,
    ) -> Result<Self> {
        let blocks = context_blocks();
        let config = Glm5RunnerConfig {
            tp: GlmTpDims::new(cfg, WIDTH)?,
            max_step_tokens: MAX_STEP,
            max_batch: SEQUENCES,
            prefix_slots: 0,
            max_context: blocks * BLOCK_SIZE,
            block_size: BLOCK_SIZE,
            kv_blocks: SEQUENCES * blocks + 1,
            spec_tokens: DRAFTS,
            tap_layers: TAP_LAYERS.to_vec(),
            drafter_host_tensors: Vec::new(),
            lm_head_policy: LmHeadAccelPolicy::Fp8LmHead,
            top1_policy: LmHeadTop1Policy::DeviceArgmax,
            two_part_min_tokens: Some(MIN_SPLIT),
            drafter_scratch: None,
        };
        let arena = load_rank_pack(sess, Some(comm), pack, rank, WIDTH)?;
        let runner = Glm5Runner::new(sess, arena, cfg, &config, rank)?;
        let received = runner.handover_aux_ingress().len();
        let hidden = cfg.hidden_size;
        Ok(Self {
            sess,
            comm,
            runner,
            vocab: cfg.vocab_size,
            hidden,
            blocks,
            streams: repeated(
                &activations(PERIOD * STREAMS, hidden)
                    .into_iter()
                    .map(f16_to_f32)
                    .collect::<Vec<_>>(),
                STREAMS * hidden,
            ),
            taps: activations(PERIOD * received, hidden)
                .chunks(PERIOD * hidden)
                .map(|tap| repeated(tap, hidden))
                .collect(),
            ids: repeated(&token_ids(PERIOD, cfg.vocab_size), 1),
        })
    }

    /// Where the rows of `r` lie in the handed-over numbers and token ids: the same in both arms.
    fn source(r: Rows) -> usize {
        (r.sequence * 97 + r.start) % PERIOD
    }

    /// The numbers of the previous stage for the step of `rows`, where the stage takes them over.
    fn hand_over(&self, rows: &[Rows]) -> Result<()> {
        let stream = self.sess.compute_stream();
        if self.runner.is_first_stage() {
            return Ok(());
        }
        let row = STREAMS * self.hidden;
        let mut at = 0;
        for &r in rows {
            let from = Self::source(r);
            ops_mem::memcpy_h2d_slice_async(
                self.runner.handover_ingress().0.elem_add::<f32>(at * row),
                &self.streams[from * row..(from + r.rows) * row],
                stream,
            )?;
            for (lane, tap) in self.runner.handover_aux_ingress().iter().zip(&self.taps) {
                ops_mem::memcpy_h2d_slice_async(
                    lane.buffer.elem_add::<u16>(at * self.hidden),
                    &tap[from * self.hidden..(from + r.rows) * self.hidden],
                    stream,
                )?;
            }
            at += r.rows;
        }
        ops_mem::stream_sync(stream)?;
        Ok(())
    }

    /// One step over `rows`; each sequence has the state slot and the blocks of its number.
    fn input(&self, rows: &[Rows]) -> StepInput {
        let table_blocks = rows
            .iter()
            .map(|r| (r.start + r.rows).div_ceil(BLOCK_SIZE))
            .max()
            .unwrap_or(0);
        let mut input = empty_step();
        input.query_start_loc = vec![0];
        for r in rows {
            let from = Self::source(*r);
            let end = (r.start + r.rows) as i32;
            input.token_ids.extend(&self.ids[from..from + r.rows]);
            input.positions.extend(r.start as i32..end);
            let first = (r.sequence * self.blocks) as i32;
            input
                .block_table
                .extend((0..table_blocks as i32).map(|b| first + self.blocks as i32 - 1 - b));
            input.seq_lens.push(end);
            input.num_tokens += r.rows as i32;
            input.query_start_loc.push(input.num_tokens);
            input.state_slots.push(r.sequence as i32);
            if r.start == 0 {
                input.reset_state_slots.push(r.sequence as i32);
            }
        }
        input.logit_token_indices = input.query_start_loc[1..]
            .iter()
            .map(|end| end - 1)
            .collect();
        input.max_blocks_per_seq = table_blocks as i32;
        input.num_seqs = rows.len() as i32;
        input.max_q_len = rows.iter().map(|r| r.rows as i32).max().unwrap_or(0);
        input.max_kv_len = input.seq_lens.iter().copied().max().unwrap_or(0);
        input.is_pure_decode = input.max_q_len == 1;
        input
    }

    /// One call of the runner over `rows`; its streams, taps and logits are appended to `output`.
    fn forward(&mut self, rows: &[Rows], output: Option<&mut StepOutput>) -> Result<()> {
        let stream = self.sess.compute_stream();
        self.hand_over(rows)?;
        let input = self.input(rows);
        self.runner.prepare_step(self.sess, &input, stream)?;
        self.runner.forward_prepared(
            self.sess,
            Some(self.comm),
            input.forward_dims(),
            Some(&input.logit_token_indices),
            stream,
        )?;
        ops_mem::stream_sync(stream)?;
        let Some(output) = output else {
            return Ok(());
        };
        let count = input.num_tokens as usize;
        output.streams.extend(download::<u32>(
            self.sess,
            self.runner.streams().0.as_const(),
            count * STREAMS * self.hidden,
        )?);
        if let Some(taps) = self.runner.aux_taps() {
            output.taps.resize(taps.plan().held(), Vec::new());
            for (slot, all) in output.taps.iter_mut().enumerate() {
                all.extend(download::<u16>(
                    self.sess,
                    taps.slot(slot)?,
                    count * self.hidden,
                )?);
            }
        }
        if self.runner.is_last_stage() {
            let logits = self
                .runner
                .gather_full_logits(Some(self.comm), input.num_seqs, stream)?;
            let logits: Vec<u16> = download(
                self.sess,
                DevicePtr::from_raw(logits),
                rows.len() * self.vocab,
            )?;
            for (r, row) in rows.iter().zip(logits.chunks(self.vocab)) {
                output.logits.insert(r.sequence, row.to_vec());
            }
        }
        Ok(())
    }

    /// Runs the step over `rows` as `arm` says; `output` takes what it leaves.
    fn step(&mut self, arm: Arm, rows: &[Rows], mut output: Option<&mut StepOutput>) -> Result<()> {
        let plan = plan_of(rows, self.hidden);
        match (arm, plan) {
            (Arm::Split, plan) => {
                self.forward(rows, output)?;
                let cut = self.runner.two_part.as_ref().and_then(|t| t.cut);
                if let Some(plan) = plan {
                    ensure!(
                        cut == Some(plan.part_a.num_tokens),
                        "a step the plan cuts at {} ran cut at {cut:?}",
                        plan.part_a.num_tokens
                    );
                }
            }
            (Arm::Serial, Some(plan)) => {
                let switch = self.runner.two_part.take();
                for part in parts_of(rows, &plan) {
                    self.forward(&part, output.as_deref_mut())?;
                }
                self.runner.two_part = switch;
            }
            (Arm::Serial, None) => {
                let switch = self.runner.two_part.take();
                self.forward(rows, output)?;
                self.runner.two_part = switch;
            }
        }
        Ok(())
    }

    fn state_buffers(&self) -> Vec<(String, &DeviceBuffer)> {
        let mut buffers = Vec::new();
        for (index, layer) in self.runner.kda_pool.layers.iter().enumerate() {
            buffers.push((format!("KDA {index} convolution"), &layer.conv_state));
            buffers.push((format!("KDA {index} recurrence"), &layer.ssm_state));
        }
        for (index, layer) in self.runner.state.layers.iter().enumerate() {
            let Glm5LayerState::Mla(cache) = layer else {
                continue;
            };
            for (name, buffer) in [
                ("latents", &cache.latent),
                ("latent scales", &cache.latent_scales),
                ("pooled keys", &cache.indexer.pools),
                ("pooled key scales", &cache.indexer.pool_scales),
                ("ring keys", &cache.indexer.ring_k),
                ("ring gates", &cache.indexer.ring_gate),
            ] {
                buffers.push((format!("layer {index} {name}"), buffer));
            }
        }
        buffers
    }

    fn clear_state(&self) -> Result<()> {
        let stream = self.sess.compute_stream();
        for (_, buffer) in self.state_buffers() {
            ops_mem::memset_async(DeviceMutPtr::from_buf(buffer), 0, buffer.len(), stream)?;
        }
        ops_mem::stream_sync(stream)?;
        Ok(())
    }

    fn read_state(&self) -> Result<State> {
        self.state_buffers()
            .into_iter()
            .map(|(name, buffer)| {
                let bytes = download(self.sess, DevicePtr::from_buf(buffer), buffer.len())?;
                Ok((name, bytes))
            })
            .collect()
    }

    /// A run from an empty state: `prefix` steps of the longest length in the first sequence, then
    /// `steps`. Returns what every step leaves and the state at the end.
    fn run(&mut self, arm: Arm, prefix: usize, steps: &[Step]) -> Result<Run> {
        self.clear_state()?;
        let mut starts = [0; SEQUENCES];
        for _ in 0..prefix {
            let rows = [Rows {
                sequence: 0,
                start: starts[0],
                rows: MAX_STEP,
            }];
            self.step(arm, &rows, None)?;
            starts[0] += MAX_STEP;
        }
        let mut outputs = Vec::new();
        for &step in steps {
            let rows: Vec<Rows> = step
                .iter()
                .enumerate()
                .map(|(sequence, &rows)| Rows {
                    sequence,
                    start: starts[sequence],
                    rows,
                })
                .collect();
            let mut output = StepOutput::default();
            self.step(arm, &rows, Some(&mut output))?;
            for r in &rows {
                starts[r.sequence] += r.rows;
            }
            outputs.push((rows, output));
        }
        Ok((outputs, self.read_state()?))
    }

    /// Runs the steps both ways and lists every difference.
    fn compare(&mut self, rank: usize, prefix: usize, steps: &[Step]) -> Result<RankReport> {
        let (serial, serial_state) = self.run(Arm::Serial, prefix, steps)?;
        let (split, split_state) = self.run(Arm::Split, prefix, steps)?;
        let mut differences = Vec::new();
        let mut note = |what: String, differing: Option<String>| {
            differences.extend(differing.map(|d| format!("{what}: {d}")));
        };
        let (mut split_steps, mut in_second) = (0, 0);
        for (index, ((rows, a), (_, b))) in serial.iter().zip(&split).enumerate() {
            let what = format!("step {index} ({rows:?})");
            ensure!(
                a.streams.iter().any(|&bits| bits != 0)
                    && a.streams
                        .iter()
                        .all(|&bits| f32::from_bits(bits).is_finite()),
                "{what}: degenerate streams"
            );
            note(
                format!("{what} streams"),
                differences_of(&a.streams, &b.streams, STREAMS * self.hidden),
            );
            ensure!(!a.taps.is_empty(), "{what}: no taps");
            for (slot, (a, b)) in a.taps.iter().zip(&b.taps).enumerate() {
                ensure!(
                    a.iter().any(|&bits| bits != 0),
                    "{what}: tap {slot} is empty"
                );
                note(
                    format!("{what} tap {slot}"),
                    differences_of(a, b, self.hidden),
                );
            }
            ensure!(
                a.logits.len() == b.logits.len(),
                "{what}: logits of other sequences"
            );
            for (sequence, logits) in &a.logits {
                let other = b
                    .logits
                    .get(sequence)
                    .context("logits of a sequence are missing")?;
                note(
                    format!("{what} logits of sequence {sequence}"),
                    differences_of(logits, other, self.vocab),
                );
            }
            if let Some(plan) = plan_of(rows, self.hidden) {
                split_steps += 1;
                in_second += usize::from(plan.part_b.seq_offset == 1);
            }
        }
        for ((name, a), (_, b)) in serial_state.iter().zip(&split_state) {
            ensure!(a.iter().any(|&byte| byte != 0), "{name} is empty");
            note(name.clone(), differences_of(a, b, a.len()));
        }
        Ok(RankReport {
            rank,
            differences,
            compared_steps: steps.len(),
            split_steps,
            later_part_in_second_sequence: in_second,
        })
    }
}

/// Both step lists on the stage in `pack`; fails with every difference of every rank.
fn check_stage(name: &str, pack: &Path) -> Result<()> {
    let cfg = config_of_pack(&checkpoint()?, pack)?;
    let reports = on_cards(WIDTH, |rank, sess, comm| {
        let mut bench = Bench::load(sess, comm, &cfg, pack, rank)?;
        Ok([
            ("short context", bench.compare(rank, 0, &SHORT_CONTEXT)?),
            (
                "long context",
                bench.compare(rank, LONG_PREFIX, &LONG_CONTEXT)?,
            ),
        ])
    })?;
    let mut differences = Vec::new();
    for (context, report) in reports.iter().flatten() {
        eprintln!(
            "{name}, {context}, rank {}: {} steps compared, {} cut ({} with the later part in the \
             second sequence), {} differences",
            report.rank,
            report.compared_steps,
            report.split_steps,
            report.later_part_in_second_sequence,
            report.differences.len()
        );
        differences.extend(
            report
                .differences
                .iter()
                .map(|d| format!("{context}, rank {}: {d}", report.rank)),
        );
    }
    for line in &differences {
        eprintln!("  {line}");
    }
    assert!(
        differences.is_empty(),
        "{name}: {} differences",
        differences.len()
    );
    for (context, report) in reports.iter().flatten() {
        ensure!(report.split_steps > 0, "{name}, {context}: no step was cut");
        ensure!(
            report.later_part_in_second_sequence > 0,
            "{name}, {context}: no later part began in the second sequence"
        );
    }
    Ok(())
}

#[test]
fn the_indexer_shares_no_rows_beside_an_exchange_over_direct_p2p() {
    use OnecatCommTransport::{
        ONECAT_COMM_TRANSPORT_PCIE_DIRECT_P2P as DIRECT,
        ONECAT_COMM_TRANSPORT_PCIE_HOST_MAPPED as HOST,
    };
    assert!(indexer_shares_beside_exchange(HOST));
    assert!(!indexer_shares_beside_exchange(DIRECT));
}

#[test]
fn a_part_reads_its_tokens_and_sequences_behind_the_earlier_part() {
    let at = |address: u64| DevicePtr::from_raw_u64(address);
    let whole = Glm5Batch {
        block_table: at(0x1000),
        state_slots: at(0x2000),
        query_start_loc: at(0x3000),
        token_to_seq: at(0x4000),
        positions: at(0x5000),
        num_seqs: 3,
        num_tokens: 1024,
        max_blocks_per_seq: 7,
        kda_chunks: Default::default(),
        kda_replay: None,
    };
    let plan = TwoPartPlan::build(
        OnecatCommTransport::ONECAT_COMM_TRANSPORT_PCIE_HOST_MAPPED,
        TwoPartPolicy::PcieOnly,
        2,
        &[0, 100, 900, 1024],
        &[100, 1800, 124],
        1024,
        4096,
        &[],
    )
    .unwrap();
    let part = whole.part(&plan.part_b, at(0x6000), at(0x7000)).unwrap();
    // Part B begins at token 512, inside the second sequence.
    assert_eq!((plan.part_b.tok_offset, plan.part_b.seq_offset), (512, 1));
    assert_eq!(part.block_table.as_u64(), 0x1000 + 7 * 4);
    assert_eq!(part.state_slots.as_u64(), 0x2000 + 4);
    assert_eq!(part.positions.as_u64(), 0x5000 + 512 * 4);
    assert_eq!(part.query_start_loc.as_u64(), 0x6000);
    assert_eq!(part.token_to_seq.as_u64(), 0x7000);
    assert_eq!((part.num_seqs, part.num_tokens), (2, 512));
    assert_eq!(part.max_blocks_per_seq, 7);
    assert!(part.kda_replay.is_none());
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn a_split_step_of_a_last_stage_equals_its_parts_in_turn() -> Result<()> {
    // Layer 43 is sparse MLA, layer 44 KDA, both with the MoE; the stage holds the head.
    check_stage("layers 43..45", &tp_pack(&checkpoint()?, "43,2", 1, WIDTH)?)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn a_split_step_of_a_first_stage_equals_its_parts_in_turn() -> Result<()> {
    // Layer 0 is KDA with the dense MLP; the stage embeds the tokens.
    check_stage("layer 0", &tp_pack(&checkpoint()?, "1,44", 0, WIDTH)?)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_STAGE_PACK, GLM5_TEST_TP_GPUS: the checkpoint, the pack of a stage and two cards"]
fn a_split_step_of_a_whole_stage_equals_its_parts_in_turn() -> Result<()> {
    check_stage(
        "whole stage",
        &test_env::require_path("GLM5_TEST_STAGE_PACK")?,
    )
}
