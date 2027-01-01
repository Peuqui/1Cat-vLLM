// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Speculative verify of the GLM-5.3-Flash pipeline-stage runner: what every stage
// does for a round (the target side), for the engine's `StageSpeculator` face.
//
// * The KDA layers do not advance their state in a verify step; they record the raw inputs of its
//   tokens per state slot, and the step after the commit replays the accepted ones first
//   (`spec_state.rs`). So every stage owns a `Glm5KdaReplay`, and no stage keeps rollback copies:
//   `has_verify_rollback_state` is false, and a commit is bookkeeping on the host.
// * The MLA latent cache, the pooled indexer keys and the indexer rings are addressed by position;
//   the next round overwrites what a rejected token wrote before a query can read it.
// * The replay rows have a fixed device address, so a verify graph (one per verify length) replays
//   with the rows uploaded just before the launch. A step that is no verify flushes the pending
//   replay first, outside any graph.
// * Taps for a drafter and the draft round belong to the last stage (`runner_draft.rs`).

use std::path::Path;
use std::sync::{Arc, Barrier};

use anyhow::{Context, Result, bail};
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{Comm, DeviceBuffer, DevicePtr, Event, OnecatStream, Session};
use onecat_plan::{ModelFamily, VerifyLengthConfig};
use onecat_weights::SharedHostTensors;

use super::runner_draft::{DraftSetup, Glm5Draft};
use super::{Glm5KdaBatch, Glm5KdaReplay, Glm5LayerSpec, Glm5Runner, Glm5Stage, KdaReplayRows};
use crate::blocks::HybridGdnPool;
use crate::{DraftTicket, GraphCaptureDims, SpecProfile, StageSpeculator, StepInput, VerifyWidths};

/// Round cost per verified draft token relative to the fixed round cost. The throughput rule
/// picks each sequence's verify length from it. Measured for GLM-5.3-Flash with its DFlash2
/// drafter on the Python engine of the earlier line, five pipeline stages of one card each (three
/// V100, two Quadro RTX 8000), one sequence, greedy: 42.8, 52.4, 57.4 and 65.7 ms per round at
/// verify lengths 1, 3, 4 and 6, fitted by 38.5 ms + 4.6 ms per draft.
const GLM_VERIFY_COST_RATIO: f64 = 0.119;

/// Sequences one verify graph and one draft round hold.
const SPEC_ROUND_SEQS: usize = 1;

/// The speculator keeps its state per sequence slot and sets no limit of its own on the decode
/// batch; the rounds the engine cuts the batch into have to fit `SPEC_ROUND_SEQS`.
const SPEC_MAX_DECODE_BATCH: usize = usize::MAX;

/// What the PP speculation machine needs to know about the GLM speculator: verify length
/// `1 + draft_block`, one sequence per round, a verify length per sequence.
pub fn glm_spec_profile(draft_block: usize) -> Result<SpecProfile> {
    let params = VerifyLengthConfig {
        verify_cost_ratio: Some(GLM_VERIFY_COST_RATIO),
        ..VerifyLengthConfig::default()
    }
    .resolve(draft_block)?;
    SpecProfile::new(
        draft_block + 1,
        SPEC_MAX_DECODE_BATCH,
        vec![SPEC_ROUND_SEQS],
        ModelFamily::Glm5Next.extra_eos_token_ids().to_vec(),
        VerifyWidths::PerSequence(params),
    )
    // The layers capture the taps on every step (`AuxTaps`).
    .map(SpecProfile::with_context_of_every_step)
}

/// How the next `forward_prepared` treats the KDA layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VerifyMode {
    /// A plain step: replays what the last commit left pending first.
    Plain,
    /// An eager verify step (`set_verify_save_rollback_state(true)`).
    Eager,
    /// Capturing the verify graph of this many tokens per sequence.
    Capture(i32),
}

/// The speculative state of a runner.
pub(super) struct Glm5Spec {
    replay: Glm5KdaReplay,
    /// `[max_batch + 1]` zeros: the token offsets of a flush step, which has no tokens.
    zero_offsets: DeviceBuffer,
    mode: VerifyMode,
    /// State slots (physical) of the step `prepare_step` staged, until its forward runs.
    staged_slots: Option<Vec<i32>>,
    /// What the drafter is built from, and the drafter once the last stage loaded it.
    pub(super) draft_setup: DraftSetup,
    pub(super) draft: Option<Glm5Draft>,
}

impl Glm5Spec {
    /// Recordings of `setup.draft_steps + 1` tokens per round for the `setup.ring_slots` state
    /// slots (the same slots the draft ring is keyed by) and `max_rows` sequences per step.
    pub(super) fn new(
        sess: &Session,
        stage: &Glm5Stage,
        layer_spec: &Glm5LayerSpec,
        max_rows: usize,
        draft_setup: DraftSetup,
        stream: OnecatStream,
    ) -> Result<Self> {
        Ok(Self {
            replay: Glm5KdaReplay::new(
                sess,
                &layer_spec.kda,
                stage.kda_layer_count(),
                draft_setup.ring_slots,
                draft_setup.draft_steps as i32 + 1,
                max_rows,
                stream,
            )?,
            zero_offsets: sess.alloc_zeroed((max_rows + 1) * 4, stream)?,
            mode: VerifyMode::Plain,
            staged_slots: None,
            draft_setup,
            draft: None,
        })
    }

    pub(super) fn replay(&self) -> &Glm5KdaReplay {
        &self.replay
    }
}

impl Glm5Runner {
    fn spec_mut(&mut self) -> Result<&mut Glm5Spec> {
        match &mut self.spec {
            Some(spec) => Ok(spec),
            None => bail!("this GLM stage runner was built without speculation (mtp_steps 0)"),
        }
    }

    /// The physical state slots of the step's sequences, the ones the kernels and the replay
    /// tracker are keyed by.
    fn physical_slots(pool: &HybridGdnPool, input: &StepInput) -> Vec<i32> {
        input
            .state_slots
            .iter()
            .take(input.num_seqs.max(0) as usize)
            .map(|&slot| pool.translate_slot(slot))
            .collect()
    }

    /// Forgets the recordings of the slots a step resets (a new sequence in the slot).
    pub(super) fn reset_replay(&mut self, input: &StepInput) -> Result<()> {
        self.forget_sequences(&input.reset_state_slots)
    }

    /// Forgets what the sequences that ran in `slots` (logical state slots) before left there: the
    /// recordings their last verify wants replayed and their rows in the drafter's ring.
    pub(super) fn forget_sequences(&mut self, slots: &[i32]) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        let pool = &self.kda_pool;
        let slots: Vec<i32> = slots
            .iter()
            .map(|&slot| pool.translate_slot(slot))
            .collect();
        match &mut self.spec {
            Some(spec) => {
                if let Some(draft) = &mut spec.draft {
                    draft.forget_rows(&slots)?;
                }
                spec.replay.reset(&slots)
            }
            None => Ok(()),
        }
    }

    /// Remembers the slots of a step `prepare_step` uploaded; whether it verifies or flushes is
    /// decided when its forward runs.
    pub(super) fn stage_replay_slots(&mut self, input: &StepInput) {
        let slots = Self::physical_slots(&self.kda_pool, input);
        if let Some(spec) = &mut self.spec {
            spec.staged_slots = Some(slots);
        }
    }

    /// The forward that follows is the capture of a plain graph, not the step `prepare_step`
    /// uploaded: nothing of such a step is staged for it, neither slots nor the chunk count. (A
    /// verify capture needs no such care for the count: its forward has replay rows, and those keep
    /// every KDA token on the recurrent kernel.)
    pub(super) fn clear_staged(&mut self) {
        self.staged_kda_chunks = ops_ssm::KdaChunkCount::default();
        if let Some(two_part) = &mut self.two_part {
            two_part.clear();
        }
        if let Some(spec) = &mut self.spec {
            spec.staged_slots = None;
        }
    }

    /// Applies the tokens the last verify of `slots` accepted, before a step that is no verify.
    /// `d_state_slots` of the step buffers must already hold `slots`.
    pub(super) fn flush_replay(
        &mut self,
        sess: &Session,
        slots: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(spec) = &mut self.spec else {
            return Ok(());
        };
        let Some(rows) = spec.replay.begin_flush(slots, stream)? else {
            return Ok(());
        };
        let batch = Glm5KdaBatch {
            state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots),
            query_start_loc: DevicePtr::from_buf(&spec.zero_offsets),
            num_seqs: slots.len() as i32,
            num_tokens: 0,
            chunks: ops_ssm::KdaChunkCount::default(),
            replay: Some(rows),
        };
        self.stage
            .flush_kda_replay(sess, &self.scratch, &self.state, &batch, stream)
    }

    /// The replay rows `forward_prepared` hands the KDA layers: the recording rows of a verify
    /// step, none after the flush of a plain one.
    pub(super) fn begin_forward_replay(
        &mut self,
        sess: &Session,
        dims: GraphCaptureDims,
        stream: OnecatStream,
    ) -> Result<Option<KdaReplayRows>> {
        let Some(spec) = &mut self.spec else {
            return Ok(None);
        };
        let staged = spec.staged_slots.take();
        match spec.mode {
            VerifyMode::Capture(tokens) => Ok(Some(spec.replay.capture_rows(tokens))),
            VerifyMode::Eager => {
                let Some(slots) = staged else {
                    bail!("a verify forward without a prepared step");
                };
                if dims.num_seqs < 1 || dims.num_tokens % dims.num_seqs != 0 {
                    bail!(
                        "a verify of {} tokens over {} sequences is not rectangular",
                        dims.num_tokens,
                        dims.num_seqs
                    );
                }
                let tokens = dims.num_tokens / dims.num_seqs;
                Ok(Some(spec.replay.begin_verify(&slots, tokens, stream)?))
            }
            VerifyMode::Plain => {
                if let Some(slots) = staged {
                    self.flush_replay(sess, &slots, stream)?;
                }
                Ok(None)
            }
        }
    }

    /// Whether the forward in flight verifies: its logit rows are all its tokens.
    pub(super) fn is_verify_forward(&self) -> bool {
        self.spec
            .as_ref()
            .is_some_and(|spec| spec.mode != VerifyMode::Plain)
    }

    /// Prepares the metadata of a pure-decode graph replay with the flush the step needs first.
    pub(super) fn flush_for_graph_replay(
        &mut self,
        sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.spec.is_none() {
            return Ok(());
        }
        let slots = Self::physical_slots(&self.kda_pool, input);
        self.flush_replay(sess, &slots, stream)
    }
}

impl StageSpeculator for Glm5Runner {
    fn has_draft(&self) -> bool {
        self.has_drafter()
    }

    fn spec_profile(&self) -> &SpecProfile {
        &self.spec_profile
    }

    fn verify_max_batch(&self) -> usize {
        SPEC_ROUND_SEQS
    }

    fn has_verify_rollback_state(&self) -> bool {
        false
    }

    fn set_verify_save_rollback_state(&mut self, enabled: bool) {
        if let Some(spec) = &mut self.spec
            && !matches!(spec.mode, VerifyMode::Capture(_))
        {
            spec.mode = if enabled {
                VerifyMode::Eager
            } else {
                VerifyMode::Plain
            };
        }
    }

    fn snapshot_verify_rollback_by_slot(
        &self,
        _state_slots: &[i32],
        _verify_k: usize,
        _stream: OnecatStream,
    ) -> Result<()> {
        // The recordings are per slot already; nothing is snapshotted.
        Ok(())
    }

    fn verify_commit_accept(
        &mut self,
        state_slots: &[i32],
        accept_idx: &[i32],
        _verify_k: i32,
        _stream: OnecatStream,
    ) -> Result<()> {
        let slots: Vec<i32> = state_slots
            .iter()
            .map(|&slot| self.kda_pool.translate_slot(slot))
            .collect();
        self.spec_mut()?.replay.commit(&slots, accept_idx)
    }

    fn prepare_verify_replay(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        batch_bucket: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if batch_bucket != SPEC_ROUND_SEQS {
            bail!(
                "the GLM verify graphs are captured for {SPEC_ROUND_SEQS} sequence, not {batch_bucket}"
            );
        }
        self.kda_pool
            .zero_slots_shared(&input.reset_state_slots, stream)?;
        self.reset_replay(input)?;
        self.step_io.prepare_verify_step_replay(
            input,
            batch_bucket,
            verify_k,
            self.dummy_kv_block,
            self.dummy_state_slot,
            stream,
        )?;
        let slots = Self::physical_slots(&self.kda_pool, input);
        let spec = self.spec_mut()?;
        // The graph reads these rows when it launches; the tracker moves on with them.
        spec.replay.begin_verify(&slots, verify_k as i32, stream)?;
        Ok(())
    }

    fn prepare_verify_capture(
        &mut self,
        _sess: &Session,
        batch_size: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        let dims = self.step_io.prepare_verify_graph_capture(
            batch_size,
            verify_k,
            self.dummy_kv_block,
            self.block_size,
            self.dummy_state_slot,
            self.graph_max_kv_len,
            stream,
        )?;
        let spec = self.spec_mut()?;
        spec.staged_slots = None;
        spec.mode = VerifyMode::Capture(verify_k as i32);
        Ok(dims)
    }

    fn end_verify_capture(&mut self) {
        if let Some(spec) = &mut self.spec {
            spec.mode = VerifyMode::Plain;
        }
    }

    fn verify_tokens_buf(&self) -> Option<&DeviceBuffer> {
        None
    }

    fn materialize_verify_logits_fp16(
        &self,
        _sess: &Session,
        _num_tokens: i32,
        _stream: OnecatStream,
    ) -> Result<()> {
        // The head projects FP16 logits for every verify row before it takes the argmax, so the
        // rejection sampler finds them at `logits_ptr()` already.
        Ok(())
    }

    fn load_draft(
        &mut self,
        sess: &Session,
        _tp_comm: Option<&Comm>,
        dir: &Path,
        _loader_threads: usize,
        host_shared: &Arc<SharedHostTensors>,
    ) -> Result<bool> {
        self.load_drafter(sess, dir, host_shared)
    }

    fn capture_draft_graphs(
        &mut self,
        _sess: &Session,
        _tp_comm: Option<&Comm>,
        _buckets: &[usize],
        _tp_barrier: Option<&Barrier>,
        _stream: OnecatStream,
    ) -> Result<Vec<usize>> {
        // The draft round runs eagerly: there is no graph to capture.
        Ok(Vec::new())
    }

    fn draft_set_direct_aux_capture(&mut self, _num_tokens: i32) {
        // The taps are captured by the layers on every step (`AuxTaps`); nothing to switch.
    }

    fn draft_clear_aux_capture(&mut self) {}

    fn draft_stage_verify_ctx_meta(
        &mut self,
        input: &StepInput,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<usize> {
        self.stage_verify_context(input, verify_k, stream)
    }

    fn draft_prepare_prefill_aux(
        &mut self,
        input: &StepInput,
        _stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        Ok(Self::prefill_context(input))
    }

    fn draft_wait_prev_verify_tokens(&self, _stream: OnecatStream) -> Result<()> {
        Ok(())
    }

    fn draft_record_verify_done(&self, _stream: OnecatStream) -> Result<()> {
        Ok(())
    }

    fn draft_launch_staged_ctx_commit(
        &self,
        sess: &Session,
        _tp_comm: Option<&Comm>,
        count: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.commit_staged_context(sess, count, stream)
    }

    fn draft_commit_context(
        &mut self,
        sess: &Session,
        _tp_comm: Option<&Comm>,
        state_slots: &[i32],
        positions: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        self.commit_context(sess, state_slots, positions, stream)
    }

    fn draft_enqueue_greedy(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        vtoks_external: Option<&DeviceBuffer>,
        actual_b: usize,
        verify_k: usize,
        draft_steps: usize,
        staged_ctx_count: usize,
        stream: OnecatStream,
    ) -> Result<Option<DraftTicket>> {
        if actual_b != 1 || draft_steps != self.spec_profile.draft_block() {
            bail!(
                "the GLM drafter drafts {} tokens for one sequence per round, got {draft_steps} for {actual_b}",
                self.spec_profile.draft_block()
            );
        }
        let verify_tokens = vtoks_external
            .context("the GLM verify has no fused token buffer, the engine must pass its own")?;
        if staged_ctx_count > 0 {
            self.commit_staged_context(sess, staged_ctx_count, stream)?;
        }
        self.draft_after_verify(sess, tp_comm, verify_tokens, verify_k, stream)
            .map(Some)
    }

    fn draft_enqueue(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        anchor_tokens: &[i32],
        anchor_positions: &[i32],
        state_slots: &[i32],
        draft_steps: usize,
        stream: OnecatStream,
        ev_meta_done: Option<&Event>,
    ) -> Result<Option<DraftTicket>> {
        if anchor_tokens.len() != 1 || draft_steps != self.spec_profile.draft_block() {
            bail!(
                "the GLM drafter drafts {} tokens for one sequence per round, got {draft_steps} for {}",
                self.spec_profile.draft_block(),
                anchor_tokens.len()
            );
        }
        self.draft_from_anchor(
            sess,
            tp_comm,
            anchor_tokens[0],
            anchor_positions[0],
            state_slots[0],
            stream,
            ev_meta_done,
        )?;
        self.draft_ticket_without_verify_tokens(sess, stream)
            .map(Some)
    }

    fn draft_block(
        &mut self,
        sess: &Session,
        tp_comm: Option<&Comm>,
        anchor_tokens: &[i32],
        anchor_positions: &[i32],
        state_slots: &[i32],
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        self.draft_blocking(
            sess,
            tp_comm,
            anchor_tokens,
            anchor_positions,
            state_slots,
            stream,
        )
    }
}
