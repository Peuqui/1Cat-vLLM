// SPDX-License-Identifier: Apache-2.0
// Five real GLM-5.3-Flash stage runners, one per card, driven the way the PP engine drives them on
// a speculative round: eager or graph verify on every stage, taps and streams handed on, the
// drafter on the last stage, the commit of what the target accepted on every stage. The handover
// between two stages is a bounce through the host (the production path is NCCL, tested in
// `stage_transport_tests.rs`), so the handover time the rig reports is an upper bound. One thread
// drives all five cards, binding itself to the card each call uses. Needs the variables `rig_paths`
// names; the tests that use the rig are `#[ignore]`d.

use std::path::PathBuf;
use std::sync::Barrier;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use onecat_models::glm5::{Glm5Runner, Glm5RunnerConfig};
use onecat_models::{ModelRunner, PipelineStage, StepInput};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, GraphCache, Session, device_free_vram};
use onecat_plan::{LmHeadAccelPolicy, LmHeadTop1Policy, ModelConfig, test_env};
use onecat_weights::gguf_dequant::f16_to_f32;
use onecat_weights::{LoadOptions, WeightArena};

use super::stage_step_spec::{run_standard_sample, run_verify6_sparse_rejection};
use super::stage_worker::{PinnedI32Buf, StageSamplerBufs};
use super::wire::pack_verify_accepts;
use super::wire_codec::PpStepWire;

/// The state slot of the one sequence the rig serves.
pub(super) const SLOT: i32 = 0;
/// Drafts per round: the drafter's block.
pub(super) const DRAFTS: usize = 6;
/// Verify lengths with a graph: the anchor and one to six drafts, but at least two tokens.
pub(super) const GRAPH_LENGTHS: std::ops::RangeInclusive<usize> = 2..=DRAFTS + 1;
const STAGES: usize = 5;
const TAP_LAYERS: [usize; 5] = [5, 14, 24, 33, 42];
const MAX_STEP_TOKENS: usize = 64;
const BLOCK_SIZE: usize = 16;
const BLOCKS: usize = 32;
const MIB: f64 = 1024.0 * 1024.0;

pub(super) struct RigPaths {
    pub devices: Vec<i32>,
    pub packs: PathBuf,
    pub checkpoint: PathBuf,
    pub drafter: PathBuf,
}

pub(super) fn rig_paths() -> Result<RigPaths> {
    let devices: Vec<i32> = test_env::require("PP_TAPS_TEST_DEVICES")?
        .split(',')
        .map(|d| {
            d.parse()
                .context("PP_TAPS_TEST_DEVICES is a list of device ids")
        })
        .collect::<Result<_>>()?;
    ensure!(devices.len() == STAGES, "one card per stage, five stages");
    Ok(RigPaths {
        devices,
        packs: test_env::require_path("GLM_PACKS_DIR")?,
        checkpoint: test_env::require_path("GLM_CHECKPOINT_DIR")?,
        drafter: test_env::require_path("GLM_DFLASH2_EMBED_PACK_DIR")?,
    })
}

struct Stage {
    sess: Session,
    runner: Glm5Runner,
    graphs: GraphCache,
    /// The verify lengths captured as graphs.
    captured: Vec<usize>,
}

/// The key of the plain decode graph (one token) in a stage's graph cache; verify graphs use their length (2..=7).
const DECODE_GRAPH_KEY: u64 = 1;

/// Wall time (ms) of the parts of one speculative round, every stage run in turn.
#[derive(Debug, Default, Clone)]
pub(super) struct RoundTimes {
    pub verify_ms: [f64; STAGES],
    /// The host part of `verify_ms`: metadata upload and replay preparation before the launch.
    pub prepare_ms: [f64; STAGES],
    pub handover_ms: f64,
    /// Context commit, host read of the verify tokens and the draft round, up to the drafts on the host.
    pub draft_ms: f64,
    pub commit_ms: f64,
    /// The engine's rejection step of a sampled round (logits gather, rejection kernel, read-back
    /// of the accepted tokens), included in neither `verify_ms` nor `draft_ms`; zero when greedy.
    pub reject_ms: f64,
}

/// Temperature sampling of a verify round, run by the engine's own rejection step.
#[derive(Debug, Clone, Copy)]
pub(super) struct Sampling {
    pub temperature: f32,
    pub min_p: f32,
    pub seed: u64,
}

pub(super) struct Rig {
    stages: Vec<Stage>,
    /// `[8]` greedy tokens of the last stage.
    tokens: DeviceBuffer,
    pub vocab: usize,
    /// Read the logits of every output row back to measure how close the best two tokens are.
    pub margins: bool,
    /// The two best tokens behind the prefill's token (with `margins`).
    pub prefill_top: Option<Top2>,
    /// Plain decode steps replay the one-token decode graphs once they are captured.
    pub plain_graph: bool,
    /// Verify rounds sample (the engine's sparse rejection step) instead of taking the argmax.
    pub sampling: Option<Sampling>,
    /// Rounds sampled so far: the sampler's step offset.
    sampled_rounds: u64,
    /// The barrier the sampler's state allocation takes (one rank).
    barrier: Barrier,
    /// The engine's sampler buffers of the last stage, for the plain sampled step.
    sampler: StageSamplerBufs,
}

/// What a step gives back: the greedy token of every row of the last stage, and the drafts.
pub(super) struct StepResult {
    pub tokens: Vec<i32>,
    /// Per row, the two best tokens; only when `Rig::margins` is set.
    pub margins: Vec<Top2>,
    pub drafts: Option<Vec<i32>>,
    pub times: RoundTimes,
    /// Tokens the engine's rejection step kept (`tokens[..kept]`), for a sampled round.
    pub sampled_kept: Option<usize>,
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1000.0
}

/// One sequence of `tokens` starting at position `start`.
pub(super) fn step_input(tokens: &[i32], start: usize, reset: bool) -> StepInput {
    let len = tokens.len();
    StepInput {
        token_ids: tokens.to_vec(),
        positions: (start as i32..(start + len) as i32).collect(),
        slot_mapping: Vec::new(),
        block_table: (0..BLOCKS as i32).collect(),
        max_blocks_per_seq: BLOCKS as i32,
        seq_lens: vec![(start + len) as i32],
        query_start_loc: vec![0, len as i32],
        state_slots: vec![SLOT],
        reset_state_slots: if reset { vec![SLOT] } else { Vec::new() },
        logit_token_indices: Vec::new(),
        num_seqs: 1,
        num_tokens: len as i32,
        max_q_len: len as i32,
        max_kv_len: (start + len) as i32,
        is_pure_decode: len == 1,
        mtp_shifted_tokens: Vec::new(),
        mtp_seq_slots: Vec::new(),
        mtp_produces_output: Vec::new(),
        engram_prefix_seeds: Vec::new(),
        vision_inputs: Vec::new(),
        mrope_positions: None,
        rope_pos_deltas: Vec::new(),
        lora_adapter_ids: Vec::new(),
    }
}

/// Number of tokens a verify keeps (the anchor's successor and every draft the target agreed with):
/// the engine's rule.
pub(super) fn accepted_count(input: &[i32], output: &[i32]) -> usize {
    let mut accepted = 1;
    while accepted < input.len() && output[accepted - 1] == input[accepted] {
        accepted += 1;
    }
    accepted
}

/// The wire step the engine's rejection sampler reads for a verify round of one sequence.
fn sampled_step(input: &StepInput, sampling: &Sampling, round: u64) -> PpStepWire {
    PpStepWire {
        input: input.clone(),
        graph_bucket: None,
        temperatures: vec![sampling.temperature],
        top_ps: vec![1.0],
        top_ks: vec![-1],
        min_ps: vec![sampling.min_p],
        repetition_penalties: Vec::new(),
        presence_penalties: Vec::new(),
        frequency_penalties: Vec::new(),
        logit_bias: Vec::new(),
        token_mask_bitmasks: Vec::new(),
        want_logprobs: Vec::new(),
        top_logprobs: Vec::new(),
        restore_state_copies: Vec::new(),
        save_state_copies: Vec::new(),
        all_greedy: false,
        seeds: vec![sampling.seed],
        step_offset: round,
    }
}

/// The two best tokens of an output row and their logits.
#[derive(Debug, Clone, Copy)]
pub(super) struct Top2 {
    pub best: i32,
    pub second: i32,
    pub gap: f32,
}

/// The FP16 logits of the last stage's `rows` output rows, as raw bits.
fn read_logits(
    runner: &Glm5Runner,
    stream: onecat_ops::OnecatStream,
    rows: usize,
    vocab: usize,
) -> Result<Vec<u16>> {
    let mut bits = vec![0u16; rows * vocab];
    ops_mem::memcpy_d2h_slice_async(
        &mut bits,
        onecat_ops::DevicePtr::from_raw(runner.logits_ptr()),
        stream,
    )?;
    ops_mem::stream_sync(stream)?;
    Ok(bits)
}

/// The two best tokens of each of the last stage's `rows` output rows.
fn logit_margins(
    runner: &Glm5Runner,
    stream: onecat_ops::OnecatStream,
    rows: usize,
    vocab: usize,
) -> Result<Vec<Top2>> {
    Ok(read_logits(runner, stream, rows, vocab)?
        .chunks(vocab)
        .map(|row| {
            let (mut best, mut second) = ((0, f32::MIN), (0, f32::MIN));
            for (id, &value) in row.iter().enumerate() {
                let value = f16_to_f32(value);
                if value > best.1 {
                    (best, second) = ((id as i32, value), best);
                } else if value > second.1 {
                    second = (id as i32, value);
                }
            }
            Top2 {
                best: best.0,
                second: second.0,
                gap: best.1 - second.1,
            }
        })
        .collect())
}

/// The `count` largest logits of a row, best first, as (token id, logit).
fn top_logits(row: &[u16], count: usize) -> Vec<(i32, f32)> {
    let mut top: Vec<(i32, f32)> = Vec::with_capacity(count + 1);
    for (id, &bits) in row.iter().enumerate() {
        let value = f16_to_f32(bits);
        if top.len() == count && value <= top[count - 1].1 {
            continue;
        }
        let at = top.partition_point(|&(_, other)| other >= value);
        top.insert(at, (id as i32, value));
        top.truncate(count);
    }
    top
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Plain,
    Prefill,
    Verify,
}

impl Rig {
    pub(super) fn load(paths: &RigPaths, spec_tokens: usize, with_drafter: bool) -> Result<Self> {
        let cfg = ModelConfig::from_model_dir(&paths.checkpoint)?;
        let config = Glm5RunnerConfig {
            max_step_tokens: MAX_STEP_TOKENS,
            max_batch: 1,
            prefix_slots: 0,
            max_context: BLOCKS * BLOCK_SIZE,
            block_size: BLOCK_SIZE,
            kv_blocks: BLOCKS + 1,
            spec_tokens,
            tap_layers: if spec_tokens > 0 {
                TAP_LAYERS.to_vec()
            } else {
                Vec::new()
            },
            lm_head_policy: LmHeadAccelPolicy::Fp8LmHead,
            drafter_embedding_on_host: false,
            top1_policy: LmHeadTop1Policy::DeviceArgmax,
        };
        let options = LoadOptions {
            strict_plan: false,
            ..LoadOptions::default()
        };
        let mut stages = Vec::new();
        for (index, &device) in paths.devices.iter().enumerate() {
            let sess = Session::new(device)?;
            sess.bind_thread()?;
            let started = Instant::now();
            let dir = paths.packs.join(format!("stage{index}"));
            let arena = WeightArena::load_rank(&sess, None, &dir, 0, 1, &options)?;
            let mut runner = Glm5Runner::new(&sess, arena, &cfg, &config)?;
            if with_drafter && runner.is_last_stage() {
                let spec = runner
                    .speculator()
                    .context("no speculator on the last stage")?;
                ensure!(
                    spec.load_draft(&sess, None, &paths.drafter, 1)?,
                    "the last stage did not load the drafter"
                );
            }
            eprintln!(
                "stage {index} on card {device}: loaded in {:.1} s, {:.0} MiB free",
                started.elapsed().as_secs_f64(),
                device_free_vram(device)? as f64 / MIB
            );
            let graphs = GraphCache::new(&sess)?;
            stages.push(Stage {
                sess,
                runner,
                graphs,
                captured: Vec::new(),
            });
        }
        let last = &stages[STAGES - 1];
        last.sess.bind_thread()?;
        let tokens = last.sess.alloc_zeroed(8 * 4, last.sess.compute_stream())?;
        let sampler = StageSamplerBufs {
            d_out_tokens: last.sess.alloc_zeroed(64 * 4, last.sess.compute_stream())?,
            h_out_tokens: PinnedI32Buf::new_zeroed(64)?,
        };
        Ok(Self {
            stages,
            tokens,
            vocab: cfg.vocab_size,
            margins: false,
            prefill_top: None,
            plain_graph: false,
            sampling: None,
            sampled_rounds: 0,
            barrier: Barrier::new(1),
            sampler,
        })
    }

    /// Every stage speculates (has a speculator) or none does.
    pub(super) fn speculates(&mut self) -> bool {
        self.stages
            .iter_mut()
            .all(|stage| stage.runner.speculator().is_some())
    }

    /// Captures the verify graphs of lengths `GRAPH_LENGTHS` on every stage as the engine does at
    /// start-up and returns the device memory each stage took, in MiB.
    pub(super) fn capture_verify_graphs(&mut self) -> Result<Vec<f64>> {
        let mut taken = Vec::new();
        for stage in &mut self.stages {
            stage.sess.bind_thread()?;
            let stream = stage.sess.compute_stream();
            let before = device_free_vram(stage.sess.device_id())?;
            for vk in GRAPH_LENGTHS {
                let spec = stage
                    .runner
                    .speculator()
                    .context("no speculator to capture a verify graph")?;
                let dims = spec.prepare_verify_capture(&stage.sess, 1, vk, stream)?;
                stage
                    .runner
                    .forward_prepared(&stage.sess, None, dims, None, stream)?;
                ops_mem::stream_sync(stream)?;
                stage.graphs.begin_capture(stream)?;
                stage
                    .runner
                    .forward_prepared(&stage.sess, None, dims, None, stream)?;
                stage.graphs.end_capture(vk as u64, stream)?;
                stage
                    .runner
                    .speculator()
                    .context("no speculator to end a capture")?
                    .end_verify_capture();
                stage.captured.push(vk);
            }
            let after = device_free_vram(stage.sess.device_id())?;
            taken.push(before.saturating_sub(after) as f64 / MIB);
        }
        Ok(taken)
    }

    /// Captures the one-token decode graph on every stage as the engine does at start-up (bucket 1)
    /// and returns the device memory each stage took, in MiB. `plain_graph` then selects it.
    pub(super) fn capture_decode_graphs(&mut self) -> Result<Vec<f64>> {
        let mut taken = Vec::new();
        for stage in &mut self.stages {
            stage.sess.bind_thread()?;
            let stream = stage.sess.compute_stream();
            let before = device_free_vram(stage.sess.device_id())?;
            let dims = stage.runner.prepare_graph_capture(&stage.sess, 1, stream)?;
            stage
                .runner
                .forward_prepared(&stage.sess, None, dims, None, stream)?;
            ops_mem::stream_sync(stream)?;
            stage.graphs.begin_capture(stream)?;
            stage
                .runner
                .forward_prepared(&stage.sess, None, dims, None, stream)?;
            stage.graphs.end_capture(DECODE_GRAPH_KEY, stream)?;
            let after = device_free_vram(stage.sess.device_id())?;
            taken.push(before.saturating_sub(after) as f64 / MIB);
        }
        Ok(taken)
    }

    /// Copies the message of stage `from` to stage `from + 1`: the streams and every tap lane.
    fn hand_over(&mut self, from: usize, tokens: usize) -> Result<()> {
        let (head, tail) = self.stages.split_at_mut(from + 1);
        let (sender, receiver) = (&mut head[from], &mut tail[0]);
        sender.sess.bind_thread()?;
        let send_stream = sender.sess.compute_stream();
        let (egress, _) = sender.runner.handover_egress();
        let mut main = vec![0u8; sender.runner.handover_send_nbytes(tokens as i32)];
        ops_mem::memcpy_d2h_slice_async(&mut main, egress, send_stream)?;
        let mut lanes = Vec::new();
        for lane in sender.runner.handover_aux_egress() {
            let mut bytes = vec![0u8; tokens * lane.bytes_per_token];
            ops_mem::memcpy_d2h_slice_async(&mut bytes, lane.buffer, send_stream)?;
            lanes.push(bytes);
        }
        ops_mem::stream_sync(send_stream)?;
        receiver.sess.bind_thread()?;
        let receive_stream = receiver.sess.compute_stream();
        let (ingress, _) = receiver.runner.handover_ingress();
        ops_mem::memcpy_h2d_slice_async(ingress, &main, receive_stream)?;
        let lane_targets = receiver.runner.handover_aux_ingress();
        ensure!(
            lane_targets.len() == lanes.len(),
            "stage {from} sends {} tap lanes, stage {} takes {}",
            lanes.len(),
            from + 1,
            lane_targets.len()
        );
        for (target, bytes) in lane_targets.iter().zip(&lanes) {
            ops_mem::memcpy_h2d_slice_async(target.buffer, bytes, receive_stream)?;
        }
        ops_mem::stream_sync(receive_stream)
    }

    /// Runs one step through the five stages. `drafted` asks the last stage for drafts after it.
    fn run(&mut self, input: &StepInput, role: Role, drafted: bool) -> Result<StepResult> {
        let tokens = input.num_tokens as usize;
        let mut times = RoundTimes::default();
        let mut prefill_aux = None;
        let mut staged = 0;
        let mut ticket = None;
        let mut out = Vec::new();
        let mut margins = Vec::new();
        let plain_graph = self.plain_graph;
        let (sampling, vocab) = (self.sampling, self.vocab);
        let mut sampled_kept = None;
        for index in 0..STAGES {
            let last = index == STAGES - 1;
            let stage = &mut self.stages[index];
            stage.sess.bind_thread()?;
            let (sess, stream) = (&stage.sess, stage.sess.compute_stream());
            let graph = match role {
                Role::Verify => stage.captured.contains(&tokens),
                Role::Plain => plain_graph,
                Role::Prefill => false,
            };
            let started = Instant::now();
            if last && drafted && role == Role::Prefill {
                let spec = stage.runner.speculator().context("no speculator")?;
                prefill_aux = Some(spec.draft_prepare_prefill_aux(input, stream)?);
            }
            if let Some(spec) = stage.runner.speculator() {
                spec.set_verify_save_rollback_state(role == Role::Verify && !graph);
            }
            if graph && role == Role::Verify {
                stage
                    .runner
                    .speculator()
                    .context("no speculator")?
                    .prepare_verify_replay(sess, input, 1, tokens, stream)?;
            } else if graph {
                stage.runner.prepare_graph_replay(sess, input, 1, stream)?;
            } else {
                stage.runner.prepare_step(sess, input, stream)?;
            }
            if last && drafted && role == Role::Verify {
                staged = stage
                    .runner
                    .speculator()
                    .context("no speculator")?
                    .draft_stage_verify_ctx_meta(input, tokens, stream)?;
            }
            times.prepare_ms[index] = ms(started);
            if graph {
                stage.graphs.launch(tokens as u64, stream)?;
            } else {
                let rows = (role == Role::Prefill).then_some(input.logit_token_indices.as_slice());
                stage
                    .runner
                    .forward_prepared(sess, None, input.forward_dims(), rows, stream)?;
            }
            ops_mem::stream_sync(stream)?;
            times.verify_ms[index] = ms(started);
            if !last {
                let started = Instant::now();
                self.hand_over(index, tokens)?;
                times.handover_ms += ms(started);
                continue;
            }
            let rows = if role == Role::Verify { tokens } else { 1 };
            if let (Some(sampling), true, Role::Verify) = (sampling, drafted, role) {
                // The engine's non-greedy verify: rejection sampling over the gathered logits,
                // then the context commit and the draft round from the accepted anchor.
                let spec = stage.runner.speculator().context("no speculator")?;
                spec.materialize_verify_logits_fp16(sess, tokens as i32, stream)?;
                let step = sampled_step(input, &sampling, self.sampled_rounds);
                self.sampled_rounds += 1;
                let started = Instant::now();
                let (counts, accepted, _) = run_verify6_sparse_rejection(
                    0,
                    1,
                    sess,
                    None,
                    &self.barrier,
                    &stage.runner,
                    &step,
                    tokens,
                    vocab as i32,
                    stream,
                )?;
                times.reject_ms = ms(started);
                let (kept, kept_tokens, anchors, positions, slots, _, _) =
                    pack_verify_accepts(&step, &counts, &accepted, 1, tokens);
                let started = Instant::now();
                let spec = stage.runner.speculator().context("no speculator")?;
                spec.draft_launch_staged_ctx_commit(sess, staged, stream)?;
                ticket = spec.draft_enqueue(
                    sess, None, &anchors, &positions, &slots, DRAFTS, stream, None,
                )?;
                times.draft_ms = ms(started);
                sampled_kept = Some(kept[0] as usize);
                out = kept_tokens;
                continue;
            }
            stage.runner.greedy_argmax_prepared(
                None,
                rows as i32,
                self.tokens.as_mut_ptr().cast(),
                stream,
            )?;
            let started = Instant::now();
            if drafted {
                let spec = stage.runner.speculator().context("no speculator")?;
                match role {
                    Role::Verify => {
                        spec.draft_record_verify_done(stream)?;
                        spec.draft_launch_staged_ctx_commit(sess, staged, stream)?;
                        ticket = spec.draft_enqueue_greedy(
                            sess,
                            None,
                            Some(&self.tokens),
                            1,
                            tokens,
                            DRAFTS,
                            stream,
                        )?;
                    }
                    Role::Prefill => {
                        let (slots, positions) = prefill_aux.take().context("no prefill aux")?;
                        spec.draft_commit_context(sess, &slots, &positions, stream)?;
                    }
                    Role::Plain => {}
                }
            }
            let mut read = vec![0i32; rows];
            self.tokens.copy_to_host_slice(&mut read, stream)?;
            ops_mem::stream_sync(stream)?;
            out = read;
            times.draft_ms = ms(started);
            if self.margins {
                margins = logit_margins(&stage.runner, stream, rows, self.vocab)?;
            }
        }
        let drafts = match ticket {
            Some(ticket) => {
                let started = Instant::now();
                let (vtoks, drafts) = ticket.finish_with_vtoks()?;
                times.draft_ms += ms(started);
                // A sampled round's ticket carries no verify tokens.
                ensure!(
                    sampled_kept.is_some() || vtoks == out,
                    "the ticket's verify tokens {vtoks:?} differ from the stage's {out:?}"
                );
                Some(drafts)
            }
            None => None,
        };
        Ok(StepResult {
            tokens: out,
            margins,
            drafts,
            times,
            sampled_kept,
        })
    }

    /// Prefills `prompt` (one chunk) and returns the first token, and the first drafts when asked.
    pub(super) fn prefill(
        &mut self,
        prompt: &[i32],
        drafted: bool,
    ) -> Result<(i32, Option<Vec<i32>>)> {
        let input = StepInput {
            logit_token_indices: vec![prompt.len() as i32 - 1],
            ..step_input(prompt, 0, true)
        };
        let result = self.run(&input, Role::Prefill, drafted)?;
        let first = result.tokens[0];
        self.prefill_top = result.margins.first().copied();
        if !drafted {
            return Ok((first, None));
        }
        let stage = &mut self.stages[STAGES - 1];
        stage.sess.bind_thread()?;
        let stream = stage.sess.compute_stream();
        let drafts = stage
            .runner
            .speculator()
            .context("no speculator")?
            .draft_block(
                &stage.sess,
                None,
                &[first],
                &[prompt.len() as i32],
                &[SLOT],
                stream,
            )?;
        Ok((first, Some(drafts)))
    }

    /// The token after `token` at position `position`, from a plain decode step, and its two best
    /// tokens (only when `margins` is set).
    pub(super) fn plain_step(
        &mut self,
        token: i32,
        position: usize,
    ) -> Result<(i32, Option<Top2>)> {
        let input = step_input(&[token], position, false);
        let result = self.run(&input, Role::Plain, false)?;
        Ok((result.tokens[0], result.margins.first().copied()))
    }

    /// The `count` largest logits of each of the last stage's `rows` output rows of the step that
    /// ran last, best first.
    pub(super) fn top_logits(&self, rows: usize, count: usize) -> Result<Vec<Vec<(i32, f32)>>> {
        let stage = &self.stages[STAGES - 1];
        stage.sess.bind_thread()?;
        let bits = read_logits(&stage.runner, stage.sess.compute_stream(), rows, self.vocab)?;
        Ok(bits
            .chunks(self.vocab)
            .map(|row| top_logits(row, count))
            .collect())
    }

    /// The FP16 logits of the last stage's first `rows` output rows of the step that ran last.
    pub(super) fn full_logits(&self, rows: usize) -> Result<Vec<Vec<f32>>> {
        let stage = &self.stages[STAGES - 1];
        stage.sess.bind_thread()?;
        let bits = read_logits(&stage.runner, stage.sess.compute_stream(), rows, self.vocab)?;
        Ok(bits
            .chunks(self.vocab)
            .map(|row| row.iter().map(|&b| f16_to_f32(b)).collect())
            .collect())
    }

    /// The engine's rejection step on the logits of the verify forward that ran last (`tokens`
    /// from `position`), once per seed. Returns, per seed, the tokens kept and their list.
    pub(super) fn rejection_samples(
        &mut self,
        tokens: &[i32],
        position: usize,
        temperature: f32,
        min_p: f32,
        seeds: &[u64],
    ) -> Result<Vec<Vec<i32>>> {
        let stage = &self.stages[STAGES - 1];
        stage.sess.bind_thread()?;
        let stream = stage.sess.compute_stream();
        let input = step_input(tokens, position, false);
        let mut samples = Vec::with_capacity(seeds.len());
        for &seed in seeds {
            let step = sampled_step(
                &input,
                &Sampling {
                    temperature,
                    min_p,
                    seed,
                },
                0,
            );
            let (counts, accepted, _) = run_verify6_sparse_rejection(
                0,
                1,
                &stage.sess,
                None,
                &self.barrier,
                &stage.runner,
                &step,
                tokens.len(),
                self.vocab as i32,
                stream,
            )?;
            let (_, kept, ..) = pack_verify_accepts(&step, &counts, &accepted, 1, tokens.len());
            samples.push(kept);
        }
        Ok(samples)
    }

    /// The engine's standard sampler on the logits of the plain step that ran last, once per seed.
    pub(super) fn standard_samples(
        &mut self,
        token: i32,
        position: usize,
        temperature: f32,
        min_p: f32,
        seeds: &[u64],
    ) -> Result<Vec<i32>> {
        let stage = &mut self.stages[STAGES - 1];
        stage.sess.bind_thread()?;
        let stream = stage.sess.compute_stream();
        let input = step_input(&[token], position, false);
        let mut samples = Vec::with_capacity(seeds.len());
        for &seed in seeds {
            let step = sampled_step(
                &input,
                &Sampling {
                    temperature,
                    min_p,
                    seed,
                },
                0,
            );
            run_standard_sample(
                0,
                1,
                &stage.sess,
                None,
                &self.barrier,
                &mut stage.runner,
                &self.sampler,
                &step,
                self.vocab as i32,
                false,
                stream,
            )?;
            let mut out = [0i32; 1];
            self.sampler
                .d_out_tokens
                .copy_to_host_slice(&mut out, stream)?;
            ops_mem::stream_sync(stream)?;
            samples.push(out[0]);
        }
        Ok(samples)
    }

    /// Verifies `tokens` (the anchor and its drafts) from `position` and commits on every stage what
    /// the target accepted, or only the first `keep` tokens when given. Returns the result and the
    /// number of tokens kept.
    pub(super) fn verify_round(
        &mut self,
        tokens: &[i32],
        position: usize,
        drafted: bool,
        keep: Option<usize>,
    ) -> Result<(StepResult, usize)> {
        let input = step_input(tokens, position, false);
        let mut result = self.run(&input, Role::Verify, drafted)?;
        let kept = keep
            .or(result.sampled_kept)
            .unwrap_or_else(|| accepted_count(tokens, &result.tokens));
        let started = Instant::now();
        for stage in &mut self.stages {
            stage.sess.bind_thread()?;
            let stream = stage.sess.compute_stream();
            stage
                .runner
                .speculator()
                .context("no speculator")?
                .verify_commit_accept(&[SLOT], &[kept as i32 - 1], tokens.len() as i32, stream)?;
            ops_mem::stream_sync(stream)?;
        }
        result.times.commit_ms = ms(started);
        Ok((result, kept))
    }
}
