// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — A last pipeline stage without cards: a loopback peer that keeps one state per
// slot the way a GLM stage does and answers every frame.
//
// It settles commits with the stage's own bookkeeping (`KdaReplayTracker`, `SlotPenaltyHistory`)
// and in the stage's order (commits, resets, forward). The "model" is a function of the whole token
// sequence a slot's state holds and of its penalty history, so a state that advanced twice, kept a
// rejected token or missed an accepted one changes every later token.

use std::collections::HashMap;
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;

use anyhow::{Result, bail, ensure};
use onecat_models::{SpecProfile, StepInput, VERIFY_REJECTED};

use crate::pp_worker::stage_spec_access::commits_step_context;
use crate::pp_worker::wire::{
    PpWireFrame, STEP_MODE_PREFILL_CTX_ONLY, STEP_MODE_PREFILL_SPEC, STEP_MODE_STANDARD,
    STEP_MODE_VERIFY_SPEC, SlotPenaltyHistory, StageStepReply, TAG_STEP, TAG_TOKENS, read_frame,
    write_frame,
};
use crate::request::TokenLogprobInfo;

pub(super) const SLOTS: usize = 18;
pub(super) const VOCAB: i32 = 17;

#[derive(Default, Clone)]
struct SlotState {
    /// Tokens the recurrent state holds.
    applied: Vec<i32>,
    /// The tokens of a verify that is not committed yet.
    verified: Option<Vec<i32>>,
    /// The accepted tokens of the last committed verify, which the next forward replays.
    pending: Vec<i32>,
    /// The token at every position the drafter's context holds.
    context: HashMap<i32, i32>,
}

impl SlotState {
    /// `accept_idx + 1` tokens of the last verify stay; `VERIFY_REJECTED` keeps none.
    fn commit(&mut self, accept_idx: i32) -> Result<()> {
        let Some(mut tokens) = self.verified.take() else {
            bail!("commit without a verify");
        };
        ensure!(
            (VERIFY_REJECTED..tokens.len() as i32).contains(&accept_idx),
            "accept index {accept_idx} outside the verify of {} tokens",
            tokens.len()
        );
        tokens.truncate((accept_idx + 1) as usize);
        self.pending = tokens;
        Ok(())
    }

    /// Moves the accepted tokens into the state; every verify must be committed first.
    fn replay(&mut self) -> Result<()> {
        ensure!(
            self.verified.is_none(),
            "forward over an uncommitted verify"
        );
        self.applied.append(&mut self.pending);
        Ok(())
    }
}

pub(super) struct SimStage {
    slots: Vec<SlotState>,
    history: SlotPenaltyHistory,
    /// The speculator it simulates.
    profile: SpecProfile,
    /// The mode of every frame received, in order.
    pub(super) modes: Vec<u8>,
    /// Every commit received: `(slot, accept index)`.
    pub(super) commits: Vec<(i32, i32)>,
    /// Ordinary replies lose their last token, as from a broken stage.
    pub(super) short_standard_replies: bool,
}

/// The token after `state`, under the penalty history and, if given, a grammar mask.
fn next_token(state: &[i32], counts: &HashMap<i32, i32>, mask: Option<&[u32]>) -> i32 {
    let mut h = 7u64;
    for &t in state {
        h = h.wrapping_mul(1_000_003).wrapping_add(t as u64 + 1);
    }
    for (&tok, &cnt) in counts {
        // Order independent: the history is a map.
        h = h.wrapping_add(
            (tok as u64 + 3)
                .wrapping_mul(cnt as u64 + 11)
                .wrapping_mul(131),
        );
    }
    let mut tok = ((h ^ (h >> 17)) % VOCAB as u64) as i32;
    if let Some(mask) = mask {
        while mask[0] & (1 << tok) == 0 {
            tok = (tok + 1) % VOCAB;
        }
    }
    tok
}

impl SimStage {
    fn new(profile: SpecProfile) -> Self {
        Self {
            slots: vec![SlotState::default(); SLOTS],
            history: SlotPenaltyHistory::default(),
            profile,
            modes: Vec::new(),
            commits: Vec::new(),
            short_standard_replies: false,
        }
    }

    /// The penalty history of `slot`.
    pub(super) fn counts(&self, slot: i32) -> HashMap<i32, i32> {
        let (_, ids, counts) = self.history.build_csr(&[slot]);
        ids.into_iter().zip(counts).collect()
    }

    /// The tokens the state of `slot` holds once everything committed is replayed. Fails while a
    /// verify of the slot is uncommitted.
    pub(super) fn state(&self, slot: i32) -> Result<Vec<i32>> {
        let mut s = self.slots[slot as usize].clone();
        s.replay()?;
        Ok(s.applied)
    }

    /// The drafter's context takes the tokens of sequence `seq` of a step, as the last stage does
    /// after its forward.
    fn commit_context(&mut self, input: &StepInput, seq: usize) {
        let context = &mut self.slots[input.state_slots[seq] as usize].context;
        for i in input.query_start_loc[seq] as usize..input.query_start_loc[seq + 1] as usize {
            context.insert(input.positions[i], input.token_ids[i]);
        }
    }

    /// The draft block after `anchor`: what the model would say, with a wrong token now and then.
    /// A drafter that is promised the context of every step has to hold every token before it.
    fn draft(&self, slot: i32, state: &[i32], anchor: i32) -> Result<Vec<i32>> {
        if self.profile.context_of_every_step() {
            let context = &self.slots[slot as usize].context;
            for (pos, token) in state.iter().enumerate() {
                let held = context.get(&(pos as i32));
                ensure!(
                    held == Some(token),
                    "slot {slot}: the drafter's context holds {held:?} at position {pos}, not {token}"
                );
            }
        }
        let mut state = state.to_vec();
        state.push(anchor);
        let mut counts = self.counts(slot);
        Ok((0..self.profile.draft_block())
            .map(|_| {
                let tok = next_token(&state, &counts, None);
                let guess = if state.len().is_multiple_of(5) {
                    (tok + 1) % VOCAB
                } else {
                    tok
                };
                state.push(guess);
                *counts.entry(guess).or_insert(0) += 1;
                guess
            })
            .collect())
    }

    fn step(&mut self, frame: &PpWireFrame) -> Result<StageStepReply> {
        self.modes.push(frame.mode);
        if !frame.commit_slots.is_empty() {
            for (&slot, &accept_idx) in frame.commit_slots.iter().zip(&frame.commit_accept_idx) {
                self.slots[slot as usize].commit(accept_idx)?;
            }
            self.history
                .settle_verify(&frame.commit_slots, &frame.commit_accept_idx);
            self.commits.extend(
                frame
                    .commit_slots
                    .iter()
                    .copied()
                    .zip(frame.commit_accept_idx.iter().copied()),
            );
        }
        let step = &frame.step;
        let input = &step.input;
        if !input.reset_state_slots.is_empty() {
            self.history.reset_slots(&input.reset_state_slots);
            for &slot in &input.reset_state_slots {
                self.slots[slot as usize] = SlotState::default();
            }
        }
        if frame.mode == STEP_MODE_VERIFY_SPEC {
            return self.verify(frame);
        }
        for &slot in &input.state_slots {
            self.slots[slot as usize].replay()?;
        }
        for (s, &slot) in input.state_slots.iter().enumerate() {
            let beg = input.query_start_loc[s] as usize;
            let end = input.query_start_loc[s + 1] as usize;
            let applied = &mut self.slots[slot as usize].applied;
            ensure!(
                input.positions[beg] as usize == applied.len(),
                "slot {slot}: the state holds {} tokens, the step starts at position {}",
                applied.len(),
                input.positions[beg]
            );
            applied.extend_from_slice(&input.token_ids[beg..end]);
            if commits_step_context(frame.mode, &self.profile) {
                self.commit_context(input, s);
            }
        }
        if !input.is_pure_decode {
            self.history.record_prompt(step);
        }
        let mut tokens = Vec::new();
        let mut drafts = Vec::new();
        let mut logprobs = Vec::new();
        if frame.mode == STEP_MODE_PREFILL_CTX_ONLY {
            return Ok(StageStepReply::Standard { tokens, logprobs });
        }
        for (s, &slot) in input.state_slots.iter().enumerate() {
            let state = self.slots[slot as usize].applied.clone();
            let mask = step.token_mask_bitmasks.get(s).and_then(Option::as_deref);
            let tok = next_token(&state, &self.counts(slot), mask);
            self.history.record_outputs(&[slot], &[tok]);
            if frame.mode == STEP_MODE_PREFILL_SPEC {
                drafts.extend(self.draft(slot, &state, tok)?);
            }
            if step.want_logprobs.iter().any(|&w| w) {
                logprobs.push(step.want_logprobs[s].then(|| TokenLogprobInfo {
                    logprob: -0.5,
                    top_logprobs: Vec::new(),
                }));
            }
            tokens.push(tok);
        }
        if frame.mode == STEP_MODE_STANDARD && self.short_standard_replies {
            tokens.pop();
        }
        Ok(if frame.mode == STEP_MODE_PREFILL_SPEC {
            StageStepReply::PrefillSpec {
                tokens,
                drafts,
                logprobs,
            }
        } else {
            StageStepReply::Standard { tokens, logprobs }
        })
    }

    fn verify(&mut self, frame: &PpWireFrame) -> Result<StageStepReply> {
        let input = &frame.step.input;
        ensure!(
            input.state_slots.len() <= self.profile.max_round_seqs(),
            "a verify round of {} sequences, the stage holds {}",
            input.state_slots.len(),
            self.profile.max_round_seqs()
        );
        let vk = input.max_q_len as usize;
        for &slot in &input.state_slots {
            self.slots[slot as usize].replay()?;
        }
        let mut counts = Vec::new();
        let mut outputs = vec![0; input.state_slots.len() * vk];
        for (s, &slot) in input.state_slots.iter().enumerate() {
            let query = &input.token_ids[s * vk..(s + 1) * vk];
            let mut state = self.slots[slot as usize].applied.clone();
            ensure!(
                input.positions[s * vk] as usize == state.len(),
                "slot {slot}: the state holds {} tokens, the verify starts at position {}",
                state.len(),
                input.positions[s * vk]
            );
            self.commit_context(input, s);
            self.slots[slot as usize].verified = Some(query.to_vec());
            let mut history = self.counts(slot);
            let mut accepted = 0;
            for (j, &tok) in query.iter().enumerate() {
                state.push(tok);
                let out = next_token(&state, &history, None);
                *history.entry(out).or_insert(0) += 1;
                outputs[s * vk + j] = out;
                accepted = j + 1;
                if query.get(j + 1) != Some(&out) {
                    break;
                }
            }
            counts.push(accepted as i32);
        }
        self.history
            .record_verify_accepts(&input.state_slots, &counts, &outputs, vk);
        let mut tokens = Vec::new();
        let mut new_drafts = Vec::new();
        for (s, &slot) in input.state_slots.iter().enumerate() {
            let cnt = counts[s] as usize;
            let accepted = &outputs[s * vk..s * vk + cnt];
            tokens.extend_from_slice(accepted);
            let mut state = self.slots[slot as usize].applied.clone();
            state.extend_from_slice(&input.token_ids[s * vk..s * vk + cnt]);
            new_drafts.extend(self.draft(slot, &state, accepted[cnt - 1])?);
        }
        Ok(StageStepReply::VerifySpec {
            accepted_counts: counts,
            accepted_tokens: tokens,
            new_drafts,
            logprobs: Vec::new(),
        })
    }
}

fn serve(mut sock: TcpStream, stage: &Mutex<SimStage>) -> Result<()> {
    loop {
        let (tag, payload) = read_frame(&mut sock)?;
        if tag != TAG_STEP {
            return Ok(());
        }
        let (frame, _) = PpWireFrame::decode_with_bt_deltas(&payload)?;
        let reply = stage
            .lock()
            .map_err(|_| anyhow::anyhow!("simulated stage poisoned"))?
            .step(&frame);
        let bytes = match reply {
            Ok(reply) => reply.encode_tagged(frame.micro_batch_id),
            Err(error) => StageStepReply::encode_error(&format!("{error:#}")),
        };
        write_frame(&mut sock, TAG_TOKENS, &bytes)?;
    }
}

/// Starts the simulated last stage; returns the coordinator's socket to it and its state.
pub(super) fn start(profile: SpecProfile) -> Result<(TcpStream, Arc<Mutex<SimStage>>)> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let coordinator = TcpStream::connect(listener.local_addr()?)?;
    let (peer, _) = listener.accept()?;
    coordinator.set_nodelay(true)?;
    peer.set_nodelay(true)?;
    let stage = Arc::new(Mutex::new(SimStage::new(profile)));
    let served = Arc::clone(&stage);
    // The thread ends with the coordinator's socket.
    thread::spawn(move || {
        let _ = serve(peer, &served);
    });
    Ok((coordinator, stage))
}
