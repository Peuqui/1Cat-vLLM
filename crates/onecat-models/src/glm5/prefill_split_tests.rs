// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of the split prefill step of a GLM-5.3-Flash stage (`prefill_split.rs`) on the two cards
// of a stage, through the runner. The reference of a split step is the serial run of its halves:
// two prefill steps with the same rows, the second handed over after the first ran, in one pass
// each on the main session. Both runs compute the same rows with the same kernels, so everything
// they leave must be equal byte for byte: the streams, the drafter's taps, the KV and pooled-key
// caches, the KDA state, the indexer rings and the logits.
//
// `GLM_CHECKPOINT_DIR`, `GLM5_TEST_TP_PACKS_DIR` and `GLM5_TEST_TP_GPUS` as in `layer_tp_tests`,
// `GLM5_TEST_COPY_PATH=1` to run with every all-reduce of the main communicator on the copy
// engines. The tests of a whole stage of a real pipeline take the pack `GLM5_TEST_STAGE_PACK`
// names (a stage of two cards). All are `#[ignore]`d.

use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Session};
use onecat_plan::{
    GlmTpDims, LmHeadAccelPolicy, LmHeadTop1Policy, ModelConfig, indexer_rows_split,
    split_head_rows, test_env,
};

use super::runner_tests::{BLOCK_SIZE, STREAMS, empty_step};
use super::spec_tp_tests::DRAFTS;
use super::stage_tests::{config_of_pack, load_rank_pack, token_ids};
use super::test_support::{
    activations, checkpoint, copy_path_requested, download, f16_to_f32, on_cards, tp_devices,
    tp_pack,
};
use super::{Glm5LayerState, Glm5Runner, Glm5RunnerConfig};
use crate::prefill_split::{PartnerHome, PrefillPartner, PrefillPartnerHome};
use crate::{ModelRunner, PipelineStage, StepInput};

const WIDTH: usize = 2;
const MAX_STEP: usize = 2048;
const MIN_SPLIT: usize = 256;
const SLOT: i32 = 1;
/// The drafter's taps, and one of its own for each of the short stages (layers 0 and 43).
const TAP_LAYERS: [usize; 7] = [0, 5, 14, 24, 33, 42, 43];
/// Rows of the numbers handed over; every step takes a run of them from an offset of its own.
const HANDOVER_ROWS: usize = MAX_STEP + 256;

/// From an empty context: the shortest split step, lengths whose middle is a multiple of 64 and
/// lengths next to them, odd ones, the longest step twice, and steps that are not split after split
/// ones. The context passes the 2048 tokens from which the ranks share the indexer on the way.
const SHORT_CONTEXT: [usize; 20] = [
    256, 257, 100, 383, 384, 385, 1, 1023, 1024, 1025, 1151, 1152, 1153, 2047, 2048, 2048, 255, 1,
    300, 1,
];
/// After `LONG_PREFIX` steps of the longest length.
const LONG_CONTEXT: [usize; 7] = [2048, 1024, 1025, 1, 1153, 2047, 40];
const LONG_PREFIX: usize = 96;

/// Whether a run splits its long steps or runs their halves one after the other.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Arm {
    Split,
    Serial,
}

/// What a step leaves behind, and what a step of a run is compared by.
#[derive(PartialEq, Default)]
struct StepOutput {
    streams: Vec<u32>,
    /// `[tap][rows, hidden]`, the received ones included.
    taps: Vec<Vec<u16>>,
    logits: Vec<u16>,
}

/// The state of the stage after a run, by name.
type State = Vec<(String, Vec<u8>)>;

/// The two runs of one rank, step by step, and the coverage of the steps.
struct RankReport {
    rank: usize,
    differences: Vec<String>,
    compared_steps: usize,
    split_steps: usize,
    /// Split steps whose halves share the indexer between the ranks: (both halves, none).
    shared_indexer: (usize, usize),
}

struct Bench<'a> {
    sess: &'a Session,
    comm: &'a Comm,
    runner: Glm5Runner,
    vocab: usize,
    hidden: usize,
    streams: Vec<f32>,
    taps: Vec<Vec<u16>>,
    ids: Vec<i32>,
    table: Vec<i32>,
}

fn context_blocks() -> usize {
    let long = LONG_PREFIX * MAX_STEP + LONG_CONTEXT.iter().sum::<usize>();
    long.div_ceil(BLOCK_SIZE)
}

fn count_different<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

/// The partners of the ranks, as the engine makes them: a session per card and one group of them.
fn partners() -> Result<Mutex<Vec<Option<PrefillPartnerHome>>>> {
    let sessions = tp_devices(WIDTH)?
        .into_iter()
        .map(|device| Ok(Session::new(device)?))
        .collect::<Result<Vec<_>>>()?;
    let comms = Comm::create_local_p2p(&sessions)?;
    let homes = sessions
        .into_iter()
        .zip(comms)
        .map(|(sess, comm)| {
            Ok(Some(PartnerHome::new(PrefillPartner::new(
                sess,
                Some(comm),
            )?)))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Mutex::new(homes))
}

impl<'a> Bench<'a> {
    fn load(
        sess: &'a Session,
        comm: &'a Comm,
        cfg: &ModelConfig,
        pack: &Path,
        rank: usize,
        partner: &PrefillPartnerHome,
    ) -> Result<Self> {
        let blocks = context_blocks();
        let config = Glm5RunnerConfig {
            tp: GlmTpDims::new(cfg, WIDTH)?,
            max_step_tokens: MAX_STEP,
            max_batch: 2,
            prefix_slots: 0,
            max_context: blocks * BLOCK_SIZE,
            block_size: BLOCK_SIZE,
            kv_blocks: blocks + 1,
            spec_tokens: DRAFTS,
            tap_layers: TAP_LAYERS.to_vec(),
            drafter_host_tensors: Vec::new(),
            lm_head_policy: LmHeadAccelPolicy::Fp8LmHead,
            top1_policy: LmHeadTop1Policy::DeviceArgmax,
            prefill_overlap: true,
        };
        let arena = load_rank_pack(sess, Some(comm), pack, rank, WIDTH)?;
        let mut runner = Glm5Runner::new(sess, arena, cfg, &config, rank)?;
        let too_short = runner.attach_prefill_partner(sess, partner.lease()?, MIN_SPLIT - 1);
        ensure!(too_short.is_err(), "halves below the copy path were taken");
        runner.attach_prefill_partner(sess, partner.lease()?, MIN_SPLIT)?;
        let received = runner.handover_aux_ingress().len();
        let hidden = cfg.hidden_size;
        Ok(Self {
            sess,
            comm,
            runner,
            vocab: cfg.vocab_size,
            hidden,
            streams: activations(HANDOVER_ROWS * STREAMS, hidden)
                .into_iter()
                .map(f16_to_f32)
                .collect(),
            taps: activations(HANDOVER_ROWS * received, hidden)
                .chunks(HANDOVER_ROWS * hidden)
                .map(<[u16]>::to_vec)
                .collect(),
            ids: token_ids(HANDOVER_ROWS, cfg.vocab_size),
            table: (0..blocks as i32).rev().collect(),
        })
    }

    fn select(&mut self, arm: Arm) -> Result<()> {
        let split = self.runner.split.as_mut().context("no partner attached")?;
        split.min_tokens = match arm {
            Arm::Split => MIN_SPLIT,
            Arm::Serial => usize::MAX,
        };
        Ok(())
    }

    /// The numbers of the previous stage for `rows` rows from `offset` on, where the stage takes
    /// them over.
    fn hand_over(&self, offset: usize, rows: usize) -> Result<()> {
        let stream = self.sess.compute_stream();
        if self.runner.is_first_stage() {
            return Ok(());
        }
        let row = STREAMS * self.hidden;
        ops_mem::memcpy_h2d_slice_async(
            self.runner.handover_ingress().0,
            &self.streams[offset * row..(offset + rows) * row],
            stream,
        )?;
        for (lane, tap) in self.runner.handover_aux_ingress().iter().zip(&self.taps) {
            let values = &tap[offset * self.hidden..(offset + rows) * self.hidden];
            ops_mem::memcpy_h2d_slice_async(lane.buffer, values, stream)?;
        }
        ops_mem::stream_sync(stream)?;
        Ok(())
    }

    /// `rows` rows at `start` of the one sequence, with a block table of `table_blocks` entries.
    fn input(&self, offset: usize, start: usize, rows: usize, table_blocks: usize) -> StepInput {
        let end = (start + rows) as i32;
        StepInput {
            token_ids: self.ids[offset..offset + rows].to_vec(),
            positions: (start as i32..end).collect(),
            block_table: self.table[..table_blocks].to_vec(),
            max_blocks_per_seq: table_blocks as i32,
            seq_lens: vec![end],
            query_start_loc: vec![0, rows as i32],
            state_slots: vec![SLOT],
            reset_state_slots: if start == 0 { vec![SLOT] } else { Vec::new() },
            logit_token_indices: vec![rows as i32 - 1],
            num_seqs: 1,
            num_tokens: rows as i32,
            max_q_len: rows as i32,
            max_kv_len: end,
            is_pure_decode: rows == 1,
            ..empty_step()
        }
    }

    /// One call of the runner; the logits of its last row on a last stage.
    fn forward(&mut self, input: &StepInput) -> Result<Vec<u16>> {
        let stream = self.sess.compute_stream();
        self.runner.prepare_step(self.sess, input, stream)?;
        self.runner.forward_prepared(
            self.sess,
            Some(self.comm),
            input.forward_dims(),
            Some(&input.logit_token_indices),
            stream,
        )?;
        ensure!(
            self.comm.has_copy_path() == copy_path_requested(),
            "the step left the main communicator on another all-reduce path"
        );
        if !self.runner.is_last_stage() {
            return Ok(Vec::new());
        }
        let logits = self.runner.gather_full_logits(Some(self.comm), 1, stream)?;
        download(self.sess, DevicePtr::from_raw(logits), self.vocab)
    }

    fn read(&self, rows: usize) -> Result<StepOutput> {
        let floats = rows * STREAMS * self.hidden;
        let taps = self.runner.aux_taps().map_or(Ok(Vec::new()), |taps| {
            (0..taps.plan().held())
                .map(|slot| download(self.sess, taps.slot(slot)?, rows * self.hidden))
                .collect::<Result<Vec<_>>>()
        })?;
        Ok(StepOutput {
            streams: download(self.sess, self.runner.streams().0.as_const(), floats)?,
            taps,
            logits: Vec::new(),
        })
    }

    /// Runs `rows` rows at `start` as `arm` says; `keep` reads what they leave.
    fn step(&mut self, arm: Arm, start: usize, rows: usize, keep: bool) -> Result<StepOutput> {
        let offset = start % (HANDOVER_ROWS - MAX_STEP);
        let table_blocks = (start + rows).div_ceil(BLOCK_SIZE);
        let parts = match (arm, split_head_rows(rows)) {
            (Arm::Serial, head) if rows >= MIN_SPLIT => vec![head, rows - head],
            _ => vec![rows],
        };
        let mut output = StepOutput::default();
        let mut done = 0;
        for part in parts {
            self.hand_over(offset + done, part)?;
            let input = self.input(offset + done, start + done, part, table_blocks);
            let logits = self.forward(&input)?;
            if keep {
                let read = self.read(part)?;
                output.streams.extend(read.streams);
                output.taps.resize(read.taps.len(), Vec::new());
                for (all, tap) in output.taps.iter_mut().zip(read.taps) {
                    all.extend(tap);
                }
                output.logits = logits;
            }
            done += part;
        }
        Ok(output)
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

    /// A run from an empty state: `prefix` steps of the longest length, then `steps`.
    fn run(
        &mut self,
        arm: Arm,
        prefix: usize,
        steps: &[usize],
    ) -> Result<(Vec<StepOutput>, State)> {
        self.select(arm)?;
        self.clear_state()?;
        let mut start = 0;
        for _ in 0..prefix {
            self.step(arm, start, MAX_STEP, false)?;
            start += MAX_STEP;
        }
        let mut outputs = Vec::new();
        for &rows in steps {
            outputs.push(self.step(arm, start, rows, true)?);
            start += rows;
        }
        Ok((outputs, self.read_state()?))
    }

    /// Runs the steps both ways and lists every difference.
    fn compare(&mut self, rank: usize, prefix: usize, steps: &[usize]) -> Result<RankReport> {
        let (serial, serial_state) = self.run(Arm::Serial, prefix, steps)?;
        let (split, split_state) = self.run(Arm::Split, prefix, steps)?;
        let mut differences = Vec::new();
        let mut note = |what: String, differing: usize, of: usize| {
            if differing > 0 {
                differences.push(format!("{what}: {differing} of {of} differ"));
            }
        };
        let mut start = prefix * MAX_STEP;
        let (mut split_steps, mut shared_indexer) = (0, (0, 0));
        for (index, (&rows, (a, b))) in steps.iter().zip(serial.iter().zip(&split)).enumerate() {
            let what = format!("step {index} ({rows} rows at {start})");
            ensure!(
                a.streams.iter().any(|&bits| bits != 0)
                    && a.streams
                        .iter()
                        .all(|&bits| f32::from_bits(bits).is_finite()),
                "{what}: degenerate streams"
            );
            note(
                format!("{what} streams"),
                count_different(&a.streams, &b.streams),
                a.streams.len(),
            );
            for (slot, (a, b)) in a.taps.iter().zip(&b.taps).enumerate() {
                ensure!(
                    a.iter().any(|&bits| bits != 0),
                    "{what}: tap {slot} is empty"
                );
                note(format!("{what} tap {slot}"), count_different(a, b), a.len());
            }
            note(
                format!("{what} logits"),
                count_different(&a.logits, &b.logits),
                a.logits.len(),
            );
            start += rows;
            if rows >= MIN_SPLIT {
                split_steps += 1;
                let context = start.div_ceil(BLOCK_SIZE) * BLOCK_SIZE;
                let head = split_head_rows(rows);
                let shared = |rows| indexer_rows_split(rows, context, WIDTH);
                shared_indexer.0 += usize::from(shared(head) && shared(rows - head));
                shared_indexer.1 += usize::from(!shared(head) && !shared(rows - head));
            }
        }
        for ((name, a), (_, b)) in serial_state.iter().zip(&split_state) {
            ensure!(a.iter().any(|&byte| byte != 0), "{name} is empty");
            note(name.clone(), count_different(a, b), a.len());
        }
        Ok(RankReport {
            rank,
            differences,
            compared_steps: steps.len(),
            split_steps,
            shared_indexer,
        })
    }

    /// Median ms of the layers over `rows` rows at the end of the present context, per arm: split,
    /// its halves one after the other, and the step in one pass as a stage without the split runs it.
    fn time(&mut self, start: usize, rows: usize, rounds: usize) -> Result<[f64; 3]> {
        let stream = self.sess.compute_stream();
        let table_blocks = (start + rows).div_ceil(BLOCK_SIZE);
        let head = split_head_rows(rows);
        let mut times = [Vec::new(), Vec::new(), Vec::new()];
        let arms = [
            (Arm::Split, vec![rows]),
            (Arm::Serial, vec![head, rows - head]),
            (Arm::Serial, vec![rows]),
        ];
        for round in 0..rounds + 2 {
            for (index, (arm, parts)) in arms.iter().enumerate() {
                self.select(*arm)?;
                let mut elapsed = 0.0;
                let mut done = 0;
                for &part in parts {
                    self.hand_over(done, part)?;
                    let input = self.input(done, start + done, part, table_blocks);
                    self.runner.prepare_step(self.sess, &input, stream)?;
                    ops_mem::stream_sync(stream)?;
                    let begun = Instant::now();
                    self.runner.forward_prepared(
                        self.sess,
                        Some(self.comm),
                        input.forward_dims(),
                        Some(&input.logit_token_indices),
                        stream,
                    )?;
                    ops_mem::stream_sync(stream)?;
                    elapsed += begun.elapsed().as_secs_f64() * 1e3;
                    done += part;
                }
                if round >= 2 {
                    times[index].push(elapsed);
                }
            }
        }
        Ok(times.map(|mut ms| {
            ms.sort_by(f64::total_cmp);
            ms[ms.len() / 2]
        }))
    }
}

fn with_stage<T: Send>(
    pack: &Path,
    work: impl Fn(usize, &mut Bench) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let cfg = config_of_pack(&checkpoint()?, pack)?;
    let partners = partners()?;
    on_cards(WIDTH, |rank, sess, comm| {
        let home = partners
            .lock()
            .map_err(|_| anyhow::anyhow!("a rank panicked"))?[rank]
            .take()
            .context("the partner of the rank is taken")?;
        let mut bench = Bench::load(sess, comm, &cfg, pack, rank, &home)?;
        work(rank, &mut bench)
    })
}

/// Fails with every difference of every rank.
fn check(name: &str, reports: &[RankReport]) {
    let mut differences = Vec::new();
    for report in reports {
        eprintln!(
            "{name}, rank {}: {} steps compared, {} split, indexer shared in both halves of {} and \
             in none of {}; {} differences",
            report.rank,
            report.compared_steps,
            report.split_steps,
            report.shared_indexer.0,
            report.shared_indexer.1,
            report.differences.len()
        );
        differences.extend(
            report
                .differences
                .iter()
                .map(|d| format!("rank {}: {d}", report.rank)),
        );
    }
    for line in differences.iter().take(12) {
        eprintln!("  {line}");
    }
    assert!(
        differences.is_empty(),
        "{name}: {} differences",
        differences.len()
    );
}

/// Both step lists on the stage in `pack`.
fn check_stage(name: &str, pack: &Path) -> Result<()> {
    let reports = with_stage(pack, |rank, bench| {
        Ok([
            bench.compare(rank, 0, &SHORT_CONTEXT)?,
            bench.compare(rank, LONG_PREFIX, &LONG_CONTEXT)?,
        ])
    })?;
    let (short, long): (Vec<_>, Vec<_>) = reports.into_iter().map(|[a, b]| (a, b)).unzip();
    // The steps must cover both ways of the indexer, or the comparison misses one.
    assert!(short[0].shared_indexer.0 > 0 && short[0].shared_indexer.1 > 0);
    assert!(long[0].shared_indexer.0 > 0);
    check(&format!("{name}, short context"), &short);
    check(&format!("{name}, long context"), &long);
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn a_split_step_of_a_last_stage_equals_its_halves_in_turn() -> Result<()> {
    // Layer 43 is sparse MLA, layer 44 KDA, both with the MoE; the stage holds the head.
    check_stage("layers 43..45", &tp_pack(&checkpoint()?, "43,2", 1, WIDTH)?)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn a_split_step_of_a_first_stage_equals_its_halves_in_turn() -> Result<()> {
    // Layer 0 is KDA with the dense MLP; the stage embeds the tokens.
    check_stage("layer 0", &tp_pack(&checkpoint()?, "1,44", 0, WIDTH)?)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_STAGE_PACK, GLM5_TEST_TP_GPUS: the checkpoint, the pack of a stage and two cards"]
fn a_split_step_of_a_whole_stage_equals_its_halves_in_turn() -> Result<()> {
    check_stage(
        "whole stage",
        &test_env::require_path("GLM5_TEST_STAGE_PACK")?,
    )
}

/// What the split saves on one stage: no statement about a pipeline, whose stages wait for each
/// other.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_STAGE_PACK, GLM5_TEST_TP_GPUS: the checkpoint, the pack of a stage and two cards"]
fn time_of_a_split_step_of_a_whole_stage() -> Result<()> {
    let start = 4 * MAX_STEP;
    let times = with_stage(
        &test_env::require_path("GLM5_TEST_STAGE_PACK")?,
        |_, bench| {
            bench.run(Arm::Serial, 4, &[1])?;
            [1024, MAX_STEP]
                .into_iter()
                .map(|rows| Ok((rows, bench.time(start, rows, 11)?)))
                .collect::<Result<Vec<_>>>()
        },
    )?;
    for (rank, times) in times.iter().enumerate() {
        for (rows, [split, serial, one_pass]) in times {
            eprintln!(
                "rank {rank}, {rows} rows: split {split:.1} ms, halves in turn {serial:.1} ms, one pass {one_pass:.1} ms (copy path of the main communicator: {})",
                copy_path_requested()
            );
        }
    }
    Ok(())
}
