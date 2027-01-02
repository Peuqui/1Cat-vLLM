// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — PP Micro-Batch Pipelining, In-Flight State & Verify Frame Builders.

use std::sync::Arc;

use anyhow::{Context, Result, bail};
use onecat_models::{StepInput, VERIFY_REJECTED};

use crate::engine::sampler::SEED_STEP_MIX;

use super::adaptive_verify::{PrefetchedVerifyResult, draft_block_of};
use super::coordinator::PpCoordinator;
use super::radix_sync::{
    StandardReassembled, plan_micro_batches, reassemble_standard_with_logprobs,
};
use super::stage_step_pack::seq_produces_output;
use super::suffix_draft::DraftOrigin;
use super::wire::{
    PpStepWire, PpWireFrame, STEP_LOOP_OP_FLUSH_B, STEP_MODE_PREFILL_SPEC, STEP_MODE_STANDARD,
    STEP_MODE_VERIFY_SPEC, StageStepReply, TAG_STEP, write_frame,
};

/// Accepted counts, accepted tokens and new drafts of a verify micro-batch.
pub(super) type VerifyReplyTuple = (Vec<i32>, Vec<i32>, Vec<i32>);

pub(super) struct VerifySeqSpec<'a> {
    pub(super) orig_i: usize,
    pub(super) slot: i32,
    pub(super) pos: i32,
    pub(super) tok: i32,
    pub(super) seed: u64,
    pub(super) known_blocks: &'a [i32],
}

/// Returns `true` if sequence `idx` has either an active single-step bitmask or a deferred/latent
/// `TokenMaskProvider` (such as `LlGuidanceConstraint` during `<think>`, `ThinkingBudgetMask`, or
/// `SingleToolStopMask`) that must be evaluated per token and never skipped by DSpark5 verify.
#[inline]
pub(super) fn seq_is_masked(step: &PpStepWire, has_mask_provider: &[bool], i: usize) -> bool {
    has_mask_provider.get(i).copied().unwrap_or(false)
        || step.token_mask_bitmasks.get(i).is_some_and(Option::is_some)
}

#[inline]
pub(super) fn seq_requests_logprobs(step: &PpStepWire, idx: usize) -> bool {
    step.want_logprobs.get(idx).copied().unwrap_or(false)
        || step.top_logprobs.get(idx).copied().unwrap_or(0) > 0
}

/// Advances a derived per-sequence seed (`req_base_seed ^ (s * SEED_STEP_MIX)`) by `acc_cnt`
/// accepted tokens without double-XORing `req_base_seed`, matching
/// `derive_seq_seed(req_base_seed, s + acc_cnt)` identically.
#[inline]
pub(super) fn advance_prelaunch_seed(cur_seed: u64, req_base_seed: u64, acc_cnt: usize) -> u64 {
    let cur_off = cur_seed ^ req_base_seed;
    req_base_seed ^ cur_off.wrapping_add((acc_cnt as u64).wrapping_mul(SEED_STEP_MIX))
}

impl PpCoordinator {
    pub(super) fn build_decode_subset_step(
        &self,
        base: &PpStepWire,
        indices: &[usize],
        include_resets: bool,
    ) -> PpStepWire {
        let n = indices.len();
        let src_stride = base.input.max_blocks_per_seq as usize;
        let mut token_ids = Vec::with_capacity(n);
        let mut positions = Vec::with_capacity(n);
        let mut block_table = Vec::with_capacity(n * src_stride);
        let mut seq_lens = Vec::with_capacity(n);
        let mut query_start_loc = Vec::with_capacity(n + 1);
        let mut state_slots = Vec::with_capacity(n);
        let mut logit_token_indices = Vec::with_capacity(n);
        let has_rope_deltas = !base.input.rope_pos_deltas.is_empty();
        let mut rope_pos_deltas = if has_rope_deltas {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };
        let mut temperatures = Vec::new();
        let mut top_ps = Vec::new();
        let mut top_ks = Vec::new();
        let mut min_ps = Vec::new();
        let mut repetition_penalties = Vec::new();
        let mut presence_penalties = Vec::new();
        let mut frequency_penalties = Vec::new();
        let has_bias = base.has_logit_bias();
        let has_masks = base.has_token_masks();
        let has_lp = base.requests_logprobs();
        let mut logit_bias = Vec::new();
        let mut token_mask_bitmasks = Vec::new();
        let mut want_logprobs = Vec::new();
        let mut top_logprobs = Vec::new();
        let has_engram_seeds = !base.input.engram_prefix_seeds.is_empty();
        let mut engram_prefix_seeds = if has_engram_seeds {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };
        let mut penalty_history_seeds = Vec::new();
        let pure_greedy = base.is_pure_greedy();
        let mut max_kv_len = 0i32;

        for (k, &orig) in indices.iter().enumerate() {
            token_ids.push(base.input.token_ids[orig]);
            positions.push(base.input.positions[orig]);
            let sl = base.input.seq_lens[orig];
            seq_lens.push(sl);
            if sl > max_kv_len {
                max_kv_len = sl;
            }
            query_start_loc.push(k as i32);
            logit_token_indices.push(k as i32);
            let slot = base.input.state_slots[orig];
            state_slots.push(slot);
            if has_engram_seeds {
                engram_prefix_seeds.push(
                    base.input
                        .engram_prefix_seeds
                        .get(orig)
                        .copied()
                        .unwrap_or([-1; 3]),
                );
            }
            if let Some(seed_entry) = base
                .penalty_history_seeds
                .iter()
                .find(|(seeded_slot, _)| *seeded_slot == slot)
            {
                penalty_history_seeds.push(seed_entry.clone());
            }
            if has_rope_deltas {
                rope_pos_deltas.push(base.input.rope_pos_deltas.get(orig).copied().unwrap_or(0));
            }
            block_table.extend_from_slice(
                &base.input.block_table[orig * src_stride..(orig + 1) * src_stride],
            );
            if !pure_greedy {
                temperatures.push(base.temperatures.get(orig).copied().unwrap_or(0.0));
                top_ps.push(base.top_ps.get(orig).copied().unwrap_or(1.0));
                top_ks.push(base.top_ks.get(orig).copied().unwrap_or(-1));
                min_ps.push(base.min_ps.get(orig).copied().unwrap_or(0.0));
                repetition_penalties
                    .push(base.repetition_penalties.get(orig).copied().unwrap_or(1.0));
                presence_penalties.push(base.presence_penalties.get(orig).copied().unwrap_or(0.0));
                frequency_penalties
                    .push(base.frequency_penalties.get(orig).copied().unwrap_or(0.0));
            }
            if has_bias {
                logit_bias.push(base.logit_bias.get(orig).cloned().unwrap_or_default());
            }
            if has_masks {
                token_mask_bitmasks.push(base.token_mask_bitmasks.get(orig).cloned().flatten());
            }
            if has_lp {
                want_logprobs.push(base.want_logprobs.get(orig).copied().unwrap_or(false));
                top_logprobs.push(base.top_logprobs.get(orig).copied().unwrap_or(0));
            }
        }
        if !logit_bias.iter().any(|b| !b.is_empty()) {
            logit_bias.clear();
        }
        if !token_mask_bitmasks.iter().any(Option::is_some) {
            token_mask_bitmasks.clear();
        }
        if !want_logprobs.iter().any(|&w| w) && !top_logprobs.iter().any(|&k| k > 0) {
            want_logprobs.clear();
            top_logprobs.clear();
        }
        query_start_loc.push(n as i32);
        let graph_bucket = if max_kv_len <= self.graph_max_kv_len {
            self.captured_buckets.iter().copied().find(|&cap| cap >= n)
        } else {
            None
        };
        let sub_all_greedy = if pure_greedy {
            true
        } else {
            temperatures
                .iter()
                .zip(top_ks.iter())
                .all(|(&t, &k)| t <= 0.0 || k == 1)
        };
        PpStepWire {
            input: StepInput {
                lora_adapter_ids: Vec::new(),
                token_ids,
                positions,
                slot_mapping: Vec::new(),
                block_table,
                max_blocks_per_seq: base.input.max_blocks_per_seq,
                seq_lens,
                query_start_loc,
                state_slots,
                reset_state_slots: if include_resets {
                    base.input.reset_state_slots.clone()
                } else {
                    Vec::new()
                },
                logit_token_indices,
                num_seqs: n as i32,
                num_tokens: n as i32,
                max_q_len: 1,
                max_kv_len,
                is_pure_decode: true,
                mtp_shifted_tokens: Vec::new(),
                mtp_seq_slots: Vec::new(),
                mtp_produces_output: Vec::new(),
                engram_prefix_seeds,
                vision_inputs: Vec::new(),
                mrope_positions: None,
                rope_pos_deltas,
            },
            graph_bucket,
            temperatures,
            top_ps,
            top_ks,
            min_ps,
            repetition_penalties,
            presence_penalties,
            frequency_penalties,
            logit_bias,
            token_mask_bitmasks,
            want_logprobs,
            top_logprobs,
            restore_state_copies: Vec::new(),
            save_state_copies: Vec::new(),
            penalty_history_seeds,
            all_greedy: sub_all_greedy,
            seeds: indices.iter().map(|&i| base.seeds[i]).collect(),
            step_offset: base.step_offset,
        }
    }

    /// Keeps the drafts a step returned with its tokens for the next verify of its sequences.
    pub(super) fn keep_first_drafts(&mut self, step: &PpStepWire, tokens: &[i32], drafts: &[i32]) {
        let input = &step.input;
        let draft_block = self.spec_verify_k().saturating_sub(1);
        let b = input.num_seqs as usize;
        for (s, &token) in tokens.iter().enumerate().take(b) {
            if !seq_produces_output(step, s) {
                continue;
            }
            let slot = input.state_slots[s];
            if slot < 0 || (slot as usize) >= self.spec_slots.len() {
                continue;
            }
            let Some(block) = draft_block_of(drafts, b, draft_block, s) else {
                break;
            };
            let end = input.query_start_loc[s + 1] as usize;
            let last_pos = if end > 0 { input.positions[end - 1] } else { 0 };
            self.stage_initial_draft(slot, last_pos, token, block);
        }
    }

    /// Whether a decode step of the sequence can end with new drafts: the drafter's context has
    /// taken every step before it, and the next verify still fits the context.
    pub(super) fn can_draft_again(&self, slot: i32, pos: i32) -> bool {
        let Some(spec) = &self.spec else {
            return false;
        };
        let profile = spec.profile();
        profile.context_of_every_step()
            && slot >= 0
            && (slot as usize) < self.spec_slots.len()
            && pos + 1 + (profile.draft_block() as i32) < self.graph_max_kv_len
    }

    /// One decode step of `indices`, sequences without drafts, that ends with new ones: their next
    /// step verifies again.
    pub(super) fn run_drafting_decode(
        &mut self,
        step: &PpStepWire,
        indices: &[usize],
        include_resets: bool,
    ) -> Result<Vec<i32>> {
        let sub = self.build_decode_subset_step(step, indices, include_resets);
        let frame = self.next_frame(sub, STEP_MODE_PREFILL_SPEC, 0);
        match self.dispatch_frame(Arc::clone(&frame))? {
            StageStepReply::PrefillSpec { tokens, drafts, .. } => {
                self.keep_first_drafts(&frame.step, &tokens, &drafts);
                Ok(tokens)
            }
            other => bail!("unexpected reply {other:?} for a drafting decode step"),
        }
    }

    /// Runs concurrent decode requests (`C >= 4`, `pp_size > 1`) as
    /// `num_mb = C.min(pp_size.min(4))` balanced pipelined micro-batches across all PP
    /// stages simultaneously, reassembling sampled tokens in strict original sequence order.
    pub(super) fn run_pipelined_standard_decode(
        &mut self,
        base: &PpStepWire,
        indices: &[usize],
        include_resets: bool,
    ) -> Result<StandardReassembled> {
        let local_indices: Vec<usize> = (0..indices.len()).collect();
        let slices = plan_micro_batches(&local_indices, self.pp_size);
        let actual_mbs = slices.len();

        // Pipeline: launch micro-batch m+1 on Stage 0 right after sending micro-batch m to Stage 1.
        for slice in &slices {
            let mb_idx = slice.micro_batch_id as usize;
            let orig_subset: Vec<usize> = slice
                .seq_indices
                .iter()
                .map(|&local_i| indices[local_i])
                .collect();
            let sub =
                self.build_decode_subset_step(base, &orig_subset, include_resets && mb_idx == 0);
            let frame = self.next_frame(sub, STEP_MODE_STANDARD, slice.micro_batch_id);
            let payload = self.encode_frame_for_peers(&frame);
            for (idx, sock) in self.peer_streams.iter_mut().enumerate() {
                write_frame(sock, TAG_STEP, &payload).with_context(|| {
                    format!(
                        "failed sending pipelined micro-batch {mb_idx}/{actual_mbs} to PP stage {}",
                        idx + 1
                    )
                })?;
            }
            let _ = self.stage0_pool.execute_local_step(frame)?;
        }

        // Collect tagged replies from final PP stage and reassemble in strict original seq order.
        let mut replies = Vec::with_capacity(actual_mbs);
        for slice in &slices {
            match self.read_reply(slice.micro_batch_id)? {
                StageStepReply::Standard { tokens, logprobs } => {
                    replies.push((slice.micro_batch_id, tokens, logprobs));
                }
                other => bail!("unexpected reply variant {other:?} in pipelined standard decode"),
            }
        }
        reassemble_standard_with_logprobs(indices.len(), &slices, &replies)
    }

    /// Flushes a single stashed Loop-PP4 Pass-B micro-batch on Stages 1..3 (Stage 0 is a no-op).
    pub(super) fn flush_loop_pending_b(&mut self) -> Result<()> {
        if !self.loop_b_pending {
            return Ok(());
        }
        self.loop_b_pending = false;
        let frame = Arc::new(PpWireFrame {
            step: PpStepWire::empty_flush(),
            mode: STEP_MODE_VERIFY_SPEC | STEP_LOOP_OP_FLUSH_B,
            micro_batch_id: 0,
            commit_slots: Vec::new(),
            commit_accept_idx: Vec::new(),
            kv_copy_src: Vec::new(),
            kv_copy_dst: Vec::new(),
            prefix_deltas: Vec::new(),
        });
        let payload = self.encode_frame_for_peers(&frame);
        for (idx, sock) in self.peer_streams.iter_mut().enumerate() {
            write_frame(sock, TAG_STEP, &payload)
                .with_context(|| format!("failed sending FLUSH_B to PP stage {}", idx + 1))?;
        }
        Ok(())
    }

    pub(super) fn send_and_run_stage0(&mut self, frame: Arc<PpWireFrame>) -> Result<()> {
        let _ = self.stage0_pool.submit_local_step(Arc::clone(&frame))?;
        let payload = self.encode_frame_for_peers(&frame);
        for (idx, sock) in self.peer_streams.iter_mut().enumerate() {
            if let Err(e) = write_frame(sock, TAG_STEP, &payload) {
                let _ = self.stage0_pool.collect_local_step();
                return Err(e)
                    .with_context(|| format!("failed sending TAG_STEP to PP stage {}", idx + 1));
            }
        }
        let _ = self.stage0_pool.collect_local_step()?;
        Ok(())
    }

    pub(super) fn read_mixed_standard(&mut self, count: usize) -> Result<StageStepReply> {
        let reply = self.read_reply(0)?;
        if !matches!(&reply, StageStepReply::Standard { tokens, .. } if tokens.len() == count) {
            bail!("unexpected mixed decode reply token count");
        }
        Ok(reply)
    }

    pub(super) fn read_verify_reply(&mut self, micro_batch_id: u32) -> Result<VerifyReplyTuple> {
        match self.read_reply(micro_batch_id)? {
            StageStepReply::VerifySpec {
                accepted_counts,
                accepted_tokens,
                new_drafts,
                ..
            } => Ok((accepted_counts, accepted_tokens, new_drafts)),
            other => bail!("unexpected reply {other:?} for speculative verify step"),
        }
    }

    /// Observes a completed verify round for `slot`, appends its accepted tokens to the
    /// Stage-0 suffix index, and refines the next draft when hybrid suffix hits.
    pub(super) fn finalize_verify_seq_drafts(
        &mut self,
        slot: i32,
        anchor_pos: i32,
        verify_k: usize,
        acc_slice: &[i32],
        raw_drafts: Option<&[i32]>,
    ) -> Option<(Vec<i32>, DraftOrigin)> {
        let used_origin = if slot >= 0 && (slot as usize) < self.spec_slots.len() {
            std::mem::take(&mut self.spec_slots[slot as usize].in_flight_draft_origin)
        } else {
            DraftOrigin::DsparkOnly
        };
        let proposed = verify_k.saturating_sub(1);
        let accepted = acc_slice.len().saturating_sub(1).min(proposed);
        self.suffix_drafter
            .observe_round(slot, used_origin, proposed, accepted);
        if slot >= 0 && anchor_pos >= 0 {
            self.suffix_drafter
                .append_at(slot, (anchor_pos as usize) + 1, acc_slice);
        }
        raw_drafts.map(|raw| {
            let mut d = raw.to_vec();
            let origin = self.suffix_drafter.refine_draft_slice(slot, &mut d);
            (d, origin)
        })
    }

    /// Takes over or rejects the round a drain parked for `slot`; `None` when none is parked or it
    /// is rejected. `takes` is the position, token and seed a step continues the slot with (no seed
    /// for a pure greedy step, whose tokens do not depend on it) and `None` for a step that cannot
    /// use a verified round (mask provider, logprobs, prefill, a reset or a released slot). The
    /// commit goes to the stages with the next frame: all accepted tokens for a round taken over,
    /// none for a rejected one. Until this decides, the slot's round stays uncommitted on the
    /// stages, so every step that runs or drops the slot has to call it first.
    pub(super) fn settle_parked_round(
        &mut self,
        slot: i32,
        takes: Option<(i32, i32, Option<u64>)>,
    ) -> Option<PrefetchedVerifyResult> {
        let index = usize::try_from(slot).ok()?;
        let block_size = self.block_size;
        let state = self.spec_slots.get_mut(index)?;
        let round = state.prefetched_result.take()?;
        let continues = takes.is_some_and(|(pos, tok, seed)| {
            pos == round.expected_pos
                && tok == round.expected_tok
                && seed.is_none_or(|seed| seed == round.expected_seed)
        });
        if !continues {
            self.maintenance.queue_commit(slot, VERIFY_REJECTED);
            // The suffix index took the rejected tokens at the drain; the engine seeds a cleared slot
            // again from the sequence's own text.
            self.suffix_drafter.clear_slot(slot);
            // Staged blocks past the last token the slot keeps hold nothing to copy back.
            state.prune_unreached((round.expected_pos - 1).max(0) as usize, block_size);
            state.pending_drafts = None;
            state.pending_draft_origin = DraftOrigin::DsparkOnly;
            return None;
        }
        let accepted = round.accepted_tokens.len();
        self.maintenance.queue_commit(slot, accepted as i32 - 1);
        self.observe_verify_round(slot, accepted, round.verify_len);
        self.spec_rounds += 1;
        self.spec_accepted_tokens += accepted as u64;
        Some(round)
    }

    pub(super) fn drain_in_flight(&mut self) -> Result<()> {
        let verify_k_cap = self.spec_verify_k();
        while let Some(mb) = self.in_flight.pop_front() {
            if self.loop_b_pending && self.in_flight.is_empty() {
                self.flush_loop_pending_b()?;
            }
            let (accepted_counts, accepted_tokens, new_drafts) =
                self.read_verify_reply(mb.micro_batch_id)?;
            let vb = mb.seqs.len();
            let verify_k = mb.verify_k.clamp(1, verify_k_cap);
            let mut tok_off = 0usize;
            for (s_idx, seq) in mb.seqs.iter().enumerate() {
                let acc_cnt = (accepted_counts[s_idx] as usize).clamp(1, verify_k);
                let acc_slice = &accepted_tokens[tok_off..tok_off + acc_cnt];
                tok_off += acc_cnt;
                let raw_drafts = draft_block_of(&new_drafts, vb, verify_k_cap - 1, s_idx);
                let refined = self
                    .finalize_verify_seq_drafts(seq.slot, seq.pos, verify_k, acc_slice, raw_drafts);
                let (drafts_arr, draft_origin) = match refined {
                    Some((d, origin)) => (Some(d), origin),
                    None => (None, DraftOrigin::DsparkOnly),
                };

                if seq.slot >= 0 && (seq.slot as usize) < self.spec_slots.len() {
                    let st = &mut self.spec_slots[seq.slot as usize];
                    st.prune_unreached((seq.pos as usize) + acc_cnt - 1, self.block_size);
                    st.pending_drafts = None;
                    st.pending_draft_origin = DraftOrigin::DsparkOnly;
                    st.prefetched_result = Some(PrefetchedVerifyResult {
                        expected_pos: seq.pos,
                        expected_tok: seq.tok,
                        expected_seed: seq.seed,
                        accepted_tokens: acc_slice.to_vec(),
                        new_drafts: drafts_arr,
                        new_draft_origin: draft_origin,
                        verify_len: verify_k,
                    });
                }
            }
        }
        Ok(())
    }

    pub(super) fn in_flight_matches_step(
        &self,
        step: &PpStepWire,
        has_mask_provider: &[bool],
    ) -> bool {
        let b = step.input.num_seqs as usize;
        if self.spec.is_none()
            || !step.input.is_pure_decode
            || b > self.spec_max_concurrency()
            || !step.input.reset_state_slots.is_empty()
        {
            return false;
        }
        let pure_greedy = step.is_pure_greedy();
        for mb in &self.in_flight {
            for seq in &mb.seqs {
                let matched = (0..b).any(|i| {
                    step.input.state_slots[i] == seq.slot
                        && step.input.positions[i] == seq.pos
                        && step.input.token_ids[i] == seq.tok
                        && (pure_greedy || step.seeds.get(i).copied() == Some(seq.seed))
                        && !seq_is_masked(step, has_mask_provider, i)
                        && !seq_requests_logprobs(step, i)
                });
                if !matched {
                    return false;
                }
            }
        }
        true
    }

    pub(super) fn known_blocks_for_seq<'a>(
        &self,
        step: &'a PpStepWire,
        orig_i: usize,
    ) -> &'a [i32] {
        let src_stride = step.input.max_blocks_per_seq as usize;
        let alloc_blks = (step.input.seq_lens[orig_i].max(0) as usize).div_ceil(self.block_size);
        let valid_blks = alloc_blks.min(src_stride);
        &step.input.block_table[orig_i * src_stride..orig_i * src_stride + valid_blks]
    }

    pub(super) fn can_prelaunch_seq(
        &self,
        slot: i32,
        next_pos: i32,
        verify_k: usize,
        acc_slice: &[i32],
        known_blocks: &[i32],
    ) -> bool {
        if slot < 0 || (slot as usize) >= self.spec_slots.len() {
            return false;
        }
        if let Some(spec) = &self.spec
            && acc_slice.iter().any(|&t| spec.profile().is_stop_token(t))
        {
            return false;
        }
        let draft_k = verify_k.clamp(1, self.spec_verify_k()).saturating_sub(1);
        if next_pos + (draft_k as i32) >= self.graph_max_kv_len {
            return false;
        }
        let st = &self.spec_slots[slot as usize];
        if st.pending_drafts.is_none() {
            return false;
        }
        st.can_prelaunch_blocks(
            next_pos as usize,
            draft_k,
            self.block_size,
            self.staging_per_slot,
            known_blocks,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_verify_from_specs(
        &mut self,
        base: &PpStepWire,
        specs: &[VerifySeqSpec<'_>],
        verify_k: usize,
        reset_state_slots: Vec<i32>,
        step_offset: u64,
        is_prelaunch: bool,
    ) -> Result<PpStepWire> {
        let vb = specs.len();
        let vk = verify_k.clamp(1, self.spec_verify_k());
        let draft_k = vk - 1;
        let total_toks = vb * vk;
        let pure_greedy = base.is_pure_greedy();
        let mut verify_stride = 1usize;
        for spec in specs {
            let end_lblk = ((spec.pos as usize) + draft_k) / self.block_size;
            verify_stride = verify_stride.max(spec.known_blocks.len()).max(end_lblk + 1);
        }

        let mut token_ids = Vec::with_capacity(total_toks);
        let mut positions = Vec::with_capacity(total_toks);
        let mut block_table = vec![-1i32; vb * verify_stride];
        let mut seq_lens = Vec::with_capacity(vb);
        let mut query_start_loc = Vec::with_capacity(vb + 1);
        let mut state_slots = Vec::with_capacity(vb);
        let mut temperatures = Vec::new();
        let mut top_ps = Vec::new();
        let mut top_ks = Vec::new();
        let mut min_ps = Vec::new();
        let mut repetition_penalties = Vec::new();
        let mut presence_penalties = Vec::new();
        let mut frequency_penalties = Vec::new();
        let has_bias = base.has_logit_bias();
        let mut logit_bias = Vec::new();
        let has_engram_seeds = !is_prelaunch && !base.input.engram_prefix_seeds.is_empty();
        let mut engram_prefix_seeds = if has_engram_seeds {
            Vec::with_capacity(vb)
        } else {
            Vec::new()
        };
        let mut penalty_history_seeds = Vec::new();
        let mut max_kv_len = 0i32;

        for (s_idx, spec) in specs.iter().enumerate() {
            let orig_i = spec.orig_i;
            let slot = spec.slot;
            let pos = spec.pos;
            let tok = spec.tok;
            let known_blocks = spec.known_blocks;
            let st = &mut self.spec_slots[slot as usize];
            let (_, _, drafts) = st.pending_drafts.take().ok_or_else(|| {
                anyhow::anyhow!("missing pending_drafts for PP verify spec slot {slot}")
            })?;
            st.in_flight_draft_origin = std::mem::take(&mut st.pending_draft_origin);
            token_ids.push(tok);
            positions.push(pos);
            for (j, &draft) in drafts.iter().enumerate().take(draft_k) {
                token_ids.push(draft);
                positions.push(pos + (j as i32) + 1);
            }
            let sl = pos + (vk as i32);
            seq_lens.push(sl);
            if sl > max_kv_len {
                max_kv_len = sl;
            }
            query_start_loc.push((s_idx * vk) as i32);
            state_slots.push(slot);
            if has_engram_seeds {
                engram_prefix_seeds.push(
                    base.input
                        .engram_prefix_seeds
                        .get(orig_i)
                        .copied()
                        .unwrap_or([-1; 3]),
                );
            }
            if !is_prelaunch
                && let Some(seed_entry) = base
                    .penalty_history_seeds
                    .iter()
                    .find(|(seeded_slot, _)| *seeded_slot == slot)
            {
                penalty_history_seeds.push(seed_entry.clone());
            }
            if !pure_greedy {
                temperatures.push(base.temperatures.get(orig_i).copied().unwrap_or(0.0));
                top_ps.push(base.top_ps.get(orig_i).copied().unwrap_or(1.0));
                top_ks.push(base.top_ks.get(orig_i).copied().unwrap_or(-1));
                min_ps.push(base.min_ps.get(orig_i).copied().unwrap_or(0.0));
                repetition_penalties.push(
                    base.repetition_penalties
                        .get(orig_i)
                        .copied()
                        .unwrap_or(1.0),
                );
                presence_penalties
                    .push(base.presence_penalties.get(orig_i).copied().unwrap_or(0.0));
                frequency_penalties
                    .push(base.frequency_penalties.get(orig_i).copied().unwrap_or(0.0));
            }
            if has_bias {
                logit_bias.push(base.logit_bias.get(orig_i).cloned().unwrap_or_default());
            }

            let dst_row = &mut block_table[s_idx * verify_stride..(s_idx + 1) * verify_stride];
            dst_row[..known_blocks.len()].copy_from_slice(known_blocks);

            // Map every logical block touched by `[pos .. pos + draft_k]` to its real block,
            // an already-live staging block, or a freshly allocated staging block from the ring.
            let start_lblk = (pos as usize) / self.block_size;
            let end_lblk = ((pos as usize) + draft_k) / self.block_size;
            for lblk in start_lblk..=end_lblk {
                let st = &mut self.spec_slots[slot as usize];
                if let Some(sblk) = st.staged_block_for(lblk) {
                    dst_row[lblk] = sblk;
                    continue;
                }
                if lblk < known_blocks.len() && known_blocks[lblk] >= 0 {
                    dst_row[lblk] = known_blocks[lblk];
                } else {
                    let sblk = st
                        .allocate_staging_block(
                            self.staging_base,
                            slot,
                            self.staging_per_slot,
                            lblk,
                            self.dcp_size,
                        )
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "exhausted {} staging blocks for PP verify slot {slot} at lblk {lblk}",
                                self.staging_per_slot
                            )
                        })?;
                    dst_row[lblk] = sblk;
                }
            }
        }
        query_start_loc.push(total_toks as i32);

        let verify_bucket = if max_kv_len <= self.graph_max_kv_len {
            self.captured_verify_shapes
                .iter()
                .filter(|&&(_, cap_vk)| cap_vk == vk)
                .map(|&(cap_vb, _)| cap_vb)
                .filter(|&cap_vb| cap_vb >= vb)
                .min()
        } else {
            None
        };
        if !logit_bias.iter().any(|b| !b.is_empty()) {
            logit_bias.clear();
        }
        let verify_all_greedy = if pure_greedy {
            true
        } else {
            temperatures
                .iter()
                .zip(top_ks.iter())
                .all(|(&t, &k)| t <= 0.0 || k == 1)
        };

        Ok(PpStepWire {
            input: StepInput {
                lora_adapter_ids: Vec::new(),
                token_ids,
                positions,
                slot_mapping: Vec::new(),
                block_table,
                max_blocks_per_seq: verify_stride as i32,
                seq_lens,
                query_start_loc,
                state_slots,
                reset_state_slots,
                logit_token_indices: Vec::new(),
                num_seqs: vb as i32,
                num_tokens: total_toks as i32,
                max_q_len: vk as i32,
                max_kv_len,
                is_pure_decode: false,
                mtp_shifted_tokens: Vec::new(),
                mtp_seq_slots: Vec::new(),
                mtp_produces_output: Vec::new(),
                engram_prefix_seeds,
                vision_inputs: Vec::new(),
                mrope_positions: None,
                rope_pos_deltas: Vec::new(),
            },
            graph_bucket: verify_bucket,
            temperatures,
            top_ps,
            top_ks,
            min_ps,
            repetition_penalties,
            presence_penalties,
            frequency_penalties,
            logit_bias,
            token_mask_bitmasks: Vec::new(),
            want_logprobs: Vec::new(),
            top_logprobs: Vec::new(),
            restore_state_copies: Vec::new(),
            save_state_copies: Vec::new(),
            penalty_history_seeds,
            all_greedy: verify_all_greedy,
            seeds: specs.iter().map(|s| s.seed).collect(),
            step_offset,
        })
    }
}
