// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — PP Multi-Step Dispatch & Speculative Zero-Bubble Continuous Pipelining.

use std::sync::Arc;

use anyhow::{Result, bail};

use crate::request::TokenLogprobInfo;

use super::adaptive_verify::{PrefetchedVerifyResult, draft_block_of};
use super::coordinator::{InFlightMb, InFlightSeq, PpCoordinator};
use super::pipeline::{
    VerifySeqSpec, advance_prelaunch_seed, seq_is_masked, seq_requests_logprobs,
};
use super::prefill_pipe::prefill_step_conflicts_with_in_flight;
use super::radix_sync::{MicroBatchSlice, plan_micro_batches};
use super::verify_policy::{SpecRuntime, finished_rounds};
use super::wire::{
    PpStepResult, PpStepWire, STEP_LOOP_OP_INTERLEAVE, STEP_LOOP_OP_PASS_A_ONLY,
    STEP_MODE_PREFILL_CTX_ONLY, STEP_MODE_PREFILL_SPEC, STEP_MODE_STANDARD, STEP_MODE_VERIFY_SPEC,
    StageStepReply,
};

/// Plans verify micro-batches for PP decode. For looped PP4 (`uses_looped_pp && pp_size == 4`),
/// splits `C = 2..=8` into 2 balanced micro-batches (run with `STEP_LOOP_OP_BOTH` so every
/// micro-batch stays at `vb <= 4, M <= 16` with zero stash bubble), while `C >= 9` uses 4
/// micro-batches with `STEP_LOOP_OP_INTERLEAVE`. Non-looped models delegate unchanged to
/// `plan_micro_batches`.
pub(super) fn plan_verify_micro_batches(
    indices: &[usize],
    pp_size: usize,
    uses_looped_pp: bool,
) -> Vec<MicroBatchSlice> {
    let c = indices.len();
    if uses_looped_pp && pp_size == 4 && c == 2 {
        let first = c.div_ceil(2);
        return vec![
            MicroBatchSlice {
                micro_batch_id: 0,
                seq_indices: indices[..first].to_vec(),
            },
            MicroBatchSlice {
                micro_batch_id: 1,
                seq_indices: indices[first..].to_vec(),
            },
        ];
    }
    plan_micro_batches(indices, pp_size)
}

impl PpCoordinator {
    /// Resolves the active verify width, allowing interactive PP online calibration only for
    /// batch-breakpoint speculators so per-sequence throughput policies are never overridden.
    pub(super) fn select_verify_k(&self, batch: usize, slot_ids: &[u64]) -> usize {
        let spec = self.spec.as_ref();
        let breakpoints = spec.is_some_and(SpecRuntime::uses_batch_breakpoints);
        let calibrate = self.interactive_pp && self.spec_dynamic && breakpoints;
        let fallback = self.resolve_verify_k(slot_ids);
        self.prices.select(batch, fallback, calibrate)
    }

    /// Executes one PP step and returns `PpStepResult` (`accepted_per_seq`, optional per-seq
    /// `logprobs`, and `is_spec_round`).
    /// In speculative mode (up to the speculator's concurrency limit), runs balanced micro-batches
    /// (`num_mb = c.min(pp_size.min(4))`) across all PP stages with zero-bubble continuous
    /// cross-round pipelining (`C >= 4`), the speculator profile's verify widths (`spec_dynamic`),
    /// and zero-extra-RTT RadixCache sync,
    /// returning all `1..=verify_k` accepted tokens per sequence in strict original sequence order.
    /// Steps with active grammar masks or logprobs requests safely fall back to standard 1-token
    /// decode so bitmask enforcement and per-token logprobs stay exact.
    /// An error is final for the cluster (`failure()`).
    pub(crate) fn execute_step_multi(
        &mut self,
        step: Arc<PpStepWire>,
        allow_spec: bool,
        has_mask_provider: &[bool],
        req_base_seeds: &[u64],
    ) -> Result<PpStepResult> {
        self.run_unless_failed(|coord| {
            coord.run_step_multi(step, allow_spec, has_mask_provider, req_base_seeds)
        })
    }

    fn run_step_multi(
        &mut self,
        step: Arc<PpStepWire>,
        allow_spec: bool,
        has_mask_provider: &[bool],
        req_base_seeds: &[u64],
    ) -> Result<PpStepResult> {
        // Observe KV/MLA block allocations, prefix hits, and evictions on Stage 0 (piggybacked
        // onto outgoing `PpWireFrame` with ZERO extra network RTT).
        self.record_radix_step(&step);

        let use_spec = self.spec.is_some() && allow_spec;
        let verify_k_cap = self.spec_verify_k();
        let draft_block = verify_k_cap.saturating_sub(1);

        // 1. Prefill / Jump-Forward step: drain any speculatively pre-launched decode micro-batches
        // first so GPU/TCP state is 100% synchronized, then run continuous cross-chunk pipelining.
        if !step.input.is_pure_decode {
            if !self.in_flight.is_empty() {
                self.drain_in_flight()?;
            }
            // Only drain in-flight prefill replies if a slot being reset is currently
            // in flight (e.g. reused slot). Fresh concurrent sequences carry disjoint
            // slots and reset strictly in FIFO frame order on every stage, so draining
            // unconditionally would insert a bubble across all stages per new sequence.
            if prefill_step_conflicts_with_in_flight(&step, &self.in_flight_prefill_slots) {
                self.drain_in_flight_prefill()?;
            }
            for &slot in &step.input.reset_state_slots {
                self.reset_spec_slot(slot);
            }
            for (s, &slot) in step.input.state_slots.iter().enumerate() {
                // A prefill (also a jump-forward) cannot continue from a parked round; rejecting
                // it first keeps its staged blocks out of the copies below.
                self.settle_parked_round(slot, None);
                if slot >= 0 && (slot as usize) < self.spec_slots.len() {
                    let known = self.known_blocks_for_seq(&step, s);
                    let copies = self.spec_slots[slot as usize].drain_ready_copies(known);
                    self.maintenance.queue_kv_copies(copies);
                }
                self.reset_spec_slot(slot);
            }
            let is_output_step = step.input.logit_token_indices.iter().any(|&idx| idx >= 0);
            let should_pipeline = self.pp_size >= 2
                && step.input.num_seqs >= 1
                && (step.input.num_tokens >= 2048
                    || !is_output_step
                    || !self.in_flight_prefill_replies.is_empty());
            let reply = if should_pipeline {
                self.run_pipelined_prefill(&step, use_spec)?
            } else {
                self.drain_in_flight_prefill()?;
                let mode = if !is_output_step {
                    STEP_MODE_PREFILL_CTX_ONLY
                } else if use_spec {
                    STEP_MODE_PREFILL_SPEC
                } else {
                    STEP_MODE_STANDARD
                };
                let frame = self.next_frame((*step).clone(), mode, 0);
                self.dispatch_frame(frame)?
            };
            match reply {
                StageStepReply::Standard { tokens, logprobs } => {
                    if is_output_step {
                        self.record_suffix_step_tokens(&step, &tokens);
                    }
                    return Ok(PpStepResult {
                        accepted_per_seq: tokens.into_iter().map(|t| vec![t]).collect(),
                        logprobs: (!logprobs.is_empty()).then_some(logprobs),
                        is_spec_round: false,
                        verify_len_per_seq: Vec::new(),
                    });
                }
                StageStepReply::PrefillSpec {
                    tokens,
                    drafts,
                    logprobs,
                } => {
                    self.keep_first_drafts(&step, &tokens, &drafts);
                    return Ok(PpStepResult {
                        accepted_per_seq: tokens.into_iter().map(|t| vec![t]).collect(),
                        logprobs: (!logprobs.is_empty()).then_some(logprobs),
                        is_spec_round: false,
                        verify_len_per_seq: Vec::new(),
                    });
                }
                other => bail!("unexpected reply {other:?} for prefill step"),
            }
        }

        // 2. Pure decode step: drain any continuous prefill replies and validate in-flight decode micro-batches.
        self.drain_in_flight_prefill()?;
        if !self.in_flight.is_empty()
            && (!use_spec || !self.in_flight_matches_step(&step, has_mask_provider))
        {
            self.drain_in_flight()?;
        }

        for &slot in &step.input.reset_state_slots {
            self.reset_spec_slot(slot);
        }

        let b = step.input.num_seqs as usize;
        let mut results: Vec<Vec<i32>> = vec![Vec::new(); b];
        let mut verify_lens = vec![0usize; b];

        let mut in_flight_orig_mask = vec![false; b];
        for mb in &self.in_flight {
            for seq in &mb.seqs {
                for (i, in_flight) in in_flight_orig_mask.iter_mut().enumerate() {
                    if step.input.state_slots[i] == seq.slot {
                        *in_flight = true;
                    }
                }
            }
        }

        // Take over or reject what a drain parked, before the width of this round is chosen and
        // before the staged blocks are copied back. A sequence with a mask provider or a logprobs
        // request cannot use it, nor can one that continues with another seed.
        let pure_greedy = step.is_pure_greedy();
        let mut taken: Vec<Option<PrefetchedVerifyResult>> = (0..b)
            .map(|i| {
                let usable =
                    !seq_is_masked(&step, has_mask_provider, i) && !seq_requests_logprobs(&step, i);
                let takes = usable.then(|| {
                    let seed = (!pure_greedy).then(|| step.seeds.get(i).copied().unwrap_or(0));
                    (step.input.positions[i], step.input.token_ids[i], seed)
                });
                self.settle_parked_round(step.input.state_slots[i], takes)
            })
            .collect();

        // Drain staged KV block allocations ONLY for sequences NOT currently executing in flight.
        for (i, &in_flight) in in_flight_orig_mask.iter().enumerate() {
            if in_flight {
                continue;
            }
            let slot = step.input.state_slots[i];
            if slot >= 0 && (slot as usize) < self.spec_slots.len() {
                let known = self.known_blocks_for_seq(&step, i);
                let copies = self.spec_slots[slot as usize].drain_ready_copies(known);
                self.maintenance.queue_kv_copies(copies);
            }
        }

        let mut resets_consumed = false;

        // 3. Synchronized speculative verify path (BOTH greedy AND exact full-vocab /
        //    sparse Top-K stochastic rejection sampling on the last stage, up to the speculator's
        //    concurrency limit) with zero-bubble continuous PP pipelining and the speculator
        //    profile's verify widths. Sequences requesting grammar masks or logprobs are isolated
        //    per-sequence into `plain_indices` so the rest of the batch stays speculative.
        if use_spec && b <= self.spec_max_concurrency() {
            // Checked once, before the round changes any state: a sequence without a state slot
            // is a wiring error, and every later width query reuses these ids.
            let slot_ids = SpecRuntime::slot_ids(&step.input.state_slots[..b])?;
            let active_verify_k = self.select_verify_k(b, &slot_ids);
            let active_draft_k = active_verify_k.saturating_sub(1);
            let mut verify_indices = Vec::with_capacity(b);
            let mut plain_indices = Vec::new();
            // Sequences without usable drafts that speculate again after one decode step.
            let mut drafting_indices = Vec::new();
            // Drafts of a batch too large to verify would only be thrown away.
            let may_draft = self.rounds_fit(b);
            let mut ran_spec = false;

            for i in 0..b {
                if in_flight_orig_mask[i] {
                    continue;
                }
                let seq_has_mask = seq_is_masked(&step, has_mask_provider, i);
                let seq_wants_lp = seq_requests_logprobs(&step, i);
                let slot = step.input.state_slots[i];
                let pos = step.input.positions[i];
                let tok = step.input.token_ids[i];

                // A round taken over from a drain answers this sequence; no step runs for it.
                if let Some(round) = taken[i].take() {
                    let accepted = round.accepted_tokens.len();
                    if let Some(d) = round.new_drafts {
                        let last_tok = round.accepted_tokens[accepted - 1];
                        let st = &mut self.spec_slots[slot as usize];
                        st.pending_drafts = Some((pos + (accepted as i32), last_tok, d));
                        st.pending_draft_origin = round.new_draft_origin;
                    }
                    results[i] = round.accepted_tokens;
                    verify_lens[i] = round.verify_len;
                    ran_spec = true;
                    continue;
                }

                let known_blocks = self.known_blocks_for_seq(&step, i);
                let can_verify = !seq_has_mask
                    && !seq_wants_lp
                    && slot >= 0
                    && (slot as usize) < self.spec_slots.len()
                    && pos + (active_draft_k as i32) < self.graph_max_kv_len
                    && matches!(
                        self.spec_slots[slot as usize].pending_drafts,
                        Some((ep, et, _)) if ep == pos && et == tok
                    )
                    && self.spec_slots[slot as usize].can_prelaunch_blocks(
                        pos as usize,
                        active_draft_k,
                        self.block_size,
                        self.staging_per_slot,
                        known_blocks,
                    );
                if can_verify {
                    verify_indices.push(i);
                } else {
                    if slot >= 0 && (slot as usize) < self.spec_slots.len() {
                        self.spec_slots[slot as usize].pending_drafts = None;
                    }
                    if may_draft
                        && !seq_has_mask
                        && !seq_wants_lp
                        && self.can_draft_again(slot, pos)
                    {
                        drafting_indices.push(i);
                    } else {
                        plain_indices.push(i);
                    }
                }
            }

            // More sequences verify than one round of the drafter holds: they all decode without
            // a verify. Rounds already in flight fitted when they were sent.
            if !self.rounds_fit(verify_indices.len()) {
                for i in verify_indices.drain(..) {
                    // Every verifying sequence has a state slot with drafts.
                    self.spec_slots[step.input.state_slots[i] as usize].pending_drafts = None;
                    plain_indices.push(i);
                }
            }

            // Collect already in-flight micro-batches in exact FIFO reply order.
            struct RunningMb {
                micro_batch_id: u32,
                verify_k: usize,
                seqs: Vec<(usize, i32, i32, i32)>, // (orig_i, slot, pos, tok)
            }
            let mut running_mbs: Vec<RunningMb> = Vec::with_capacity(self.pp_size + 1);
            while let Some(mb) = self.in_flight.pop_front() {
                let mut seqs = Vec::with_capacity(mb.seqs.len());
                for seq in mb.seqs {
                    let orig_i = (0..b)
                        .find(|&i| step.input.state_slots[i] == seq.slot)
                        .ok_or_else(|| {
                            anyhow::anyhow!(
                                "in-flight PP micro-batch slot {} missing from decode step",
                                seq.slot
                            )
                        })?;
                    seqs.push((orig_i, seq.slot, seq.pos, seq.tok));
                }
                running_mbs.push(RunningMb {
                    micro_batch_id: mb.micro_batch_id,
                    verify_k: mb.verify_k,
                    seqs,
                });
            }

            // Launch any remaining `verify_indices` as balanced micro-batches:
            // for `C >= 4 && pp_size > 1`, splits into `C.min(pp_size.min(4))` micro-batches.
            if !verify_indices.is_empty() {
                let base_mb_id = running_mbs
                    .iter()
                    .map(|m| m.micro_batch_id + 1)
                    .max()
                    .unwrap_or(0);
                let planned =
                    plan_verify_micro_batches(&verify_indices, self.pp_size, self.uses_looped_pp);
                let total_mbs_planned = running_mbs.len() + planned.len();
                for (mb_idx, mb_slice) in planned.iter().enumerate() {
                    let slice = &mb_slice.seq_indices;
                    let mb_id = base_mb_id + mb_slice.micro_batch_id;

                    let mut specs = Vec::with_capacity(slice.len());
                    let mut seqs = Vec::with_capacity(slice.len());
                    for &orig_i in slice {
                        let slot = step.input.state_slots[orig_i];
                        let pos = step.input.positions[orig_i];
                        let tok = step.input.token_ids[orig_i];
                        let seed = step.seeds.get(orig_i).copied().unwrap_or(0);
                        let known_blocks = self.known_blocks_for_seq(&step, orig_i);
                        specs.push(VerifySeqSpec {
                            orig_i,
                            slot,
                            pos,
                            tok,
                            seed,
                            known_blocks,
                        });
                        seqs.push((orig_i, slot, pos, tok));
                    }
                    let resets = if mb_idx == 0 && !resets_consumed {
                        resets_consumed = true;
                        step.input.reset_state_slots.clone()
                    } else {
                        Vec::new()
                    };
                    let verify_step = self.build_verify_from_specs(
                        &step,
                        &specs,
                        active_verify_k,
                        resets,
                        step.step_offset,
                        false,
                    )?;
                    let use_loop_interleave = self.uses_looped_pp
                        && self.pp_size == 4
                        && (total_mbs_planned >= 3 || self.loop_b_pending);
                    let frame_mode = if use_loop_interleave {
                        if self.loop_b_pending {
                            STEP_MODE_VERIFY_SPEC | STEP_LOOP_OP_INTERLEAVE
                        } else {
                            self.loop_b_pending = true;
                            STEP_MODE_VERIFY_SPEC | STEP_LOOP_OP_PASS_A_ONLY
                        }
                    } else {
                        STEP_MODE_VERIFY_SPEC
                    };
                    let frame = self.next_frame(verify_step, frame_mode, mb_id);
                    self.send_and_run_stage0(frame)?;
                    running_mbs.push(RunningMb {
                        micro_batch_id: mb_id,
                        verify_k: active_verify_k,
                        seqs,
                    });
                }
            }

            // Append one disjoint ordinary subset behind already-submitted verification.
            // The reply FIFO is verify*, ordinary, next-verify*. Do not move maintenance
            // across a reset or slot handoff.
            let overlap = super::round_prices::overlap_standard(
                self.interactive_pp,
                running_mbs.len(),
                plain_indices.len(),
                step.input.reset_state_slots.is_empty(),
            );
            if overlap {
                let sub = self.build_decode_subset_step(&step, &plain_indices, false);
                let frame = self.next_frame(sub, STEP_MODE_STANDARD, 0);
                self.send_and_run_stage0(frame)?;
            }
            struct DeferredVerifySpec {
                orig_i: usize,
                slot: i32,
                pos: i32,
                tok: i32,
                seed: u64,
                known_blocks: Vec<i32>,
            }
            struct DeferredPrelaunch {
                micro_batch_id: u32,
                verify_k: usize,
                specs: Vec<DeferredVerifySpec>,
                seqs: Vec<InFlightSeq>,
            }
            let mut deferred_prelaunches: Vec<DeferredPrelaunch> = Vec::new();

            if !running_mbs.is_empty() {
                ran_spec = true;
                // Keep PP stages overlapped across `1..=pp_size` micro-batches (including C=1,
                // hiding post-step commit + SSE emit + next schedule behind Stage 0 GPU).
                // When some sequences decode without a verify (e.g. a single sequence requested JSON
                // grammar or logprobs), defer sending the next verify wave until right after
                // their steps complete so TCP frame order stays strictly FIFO while keeping
                // the other speculative sequences continuously pipelined across rounds.
                let defer_prelaunch =
                    (!plain_indices.is_empty() && !overlap) || !drafting_indices.is_empty();
                let prelaunch_limit =
                    if self.pp_size >= 2 && (1..=self.pp_size).contains(&running_mbs.len()) {
                        running_mbs.len()
                    } else {
                        0
                    };

                let total_running = running_mbs.len();
                for (mb_idx, mb) in running_mbs.into_iter().enumerate() {
                    let remaining_after = total_running - mb_idx - 1;
                    if self.loop_b_pending && remaining_after + self.in_flight.len() == 0 {
                        self.flush_loop_pending_b()?;
                    }
                    let (accepted_counts, accepted_tokens, new_drafts) =
                        self.read_verify_reply(mb.micro_batch_id)?;
                    let vb = mb.seqs.len();
                    let mb_vk = mb.verify_k.clamp(1, verify_k_cap);
                    let mb_ids: Vec<u64> = mb
                        .seqs
                        .iter()
                        .map(|&(orig_i, _, _, _)| slot_ids[orig_i])
                        .collect();
                    let finished = finished_rounds(&mb_ids, &accepted_counts, mb_vk);
                    self.observe_verify_micro_batch(b, mb_vk, &finished);
                    let next_verify_k = self.select_verify_k(b, &slot_ids);
                    let mut tok_off = 0usize;
                    let mut next_specs = Vec::with_capacity(vb);
                    let mut next_in_flight_seqs = Vec::with_capacity(vb);
                    // Unlock cross-round continuous prelaunch for BOTH greedy and non-greedy
                    // (`temperature > 0` / penalties): the last stage already recorded round-r accepts into
                    // `st.hist` before replying, and `advance_prelaunch_seed` derives exact
                    // `derive_seq_seed(req_base_seed, s + acc_cnt)` with `step_offset == 0`.
                    let mut can_prelaunch = mb_idx < prelaunch_limit;

                    for (s_idx, &(orig_i, slot, pos, _)) in mb.seqs.iter().enumerate() {
                        let acc_cnt = (accepted_counts[s_idx] as usize).clamp(1, mb_vk);
                        let acc_slice = &accepted_tokens[tok_off..tok_off + acc_cnt];
                        tok_off += acc_cnt;
                        results[orig_i] = acc_slice.to_vec();
                        verify_lens[orig_i] = mb_vk;

                        let next_pos = pos + (acc_cnt as i32);
                        let next_tok = acc_slice[acc_cnt - 1];
                        let known_blocks = self.known_blocks_for_seq(&step, orig_i);

                        let raw_drafts = draft_block_of(&new_drafts, vb, draft_block, s_idx);
                        let refined = self
                            .finalize_verify_seq_drafts(slot, pos, mb_vk, acc_slice, raw_drafts);
                        {
                            let st = &mut self.spec_slots[slot as usize];
                            st.prune_unreached((pos as usize) + acc_cnt - 1, self.block_size);
                            self.maintenance
                                .queue_kv_copies(st.drain_ready_copies(known_blocks));
                            if let Some((d, origin)) = refined {
                                st.pending_drafts = Some((next_pos, next_tok, d));
                                st.pending_draft_origin = origin;
                            }
                        }

                        self.maintenance.queue_commit(slot, (acc_cnt - 1) as i32);
                        self.spec_rounds += 1;
                        self.spec_accepted_tokens += acc_cnt as u64;

                        if can_prelaunch {
                            if !seq_is_masked(&step, has_mask_provider, orig_i)
                                && !seq_requests_logprobs(&step, orig_i)
                                && self.can_prelaunch_seq(
                                    slot,
                                    next_pos,
                                    next_verify_k,
                                    acc_slice,
                                    known_blocks,
                                )
                            {
                                let cur_seed = step.seeds.get(orig_i).copied().unwrap_or(0);
                                let req_base_seed =
                                    req_base_seeds.get(orig_i).copied().unwrap_or(cur_seed);
                                let next_seed =
                                    advance_prelaunch_seed(cur_seed, req_base_seed, acc_cnt);
                                next_specs.push(VerifySeqSpec {
                                    orig_i,
                                    slot,
                                    pos: next_pos,
                                    tok: next_tok,
                                    seed: next_seed,
                                    known_blocks,
                                });
                                next_in_flight_seqs.push(InFlightSeq {
                                    slot,
                                    pos: next_pos,
                                    tok: next_tok,
                                    seed: next_seed,
                                });
                            } else {
                                can_prelaunch = false;
                            }
                        }
                    }

                    if can_prelaunch && !next_specs.is_empty() && !defer_prelaunch {
                        let next_step = self.build_verify_from_specs(
                            &step,
                            &next_specs,
                            next_verify_k,
                            Vec::new(),
                            step.step_offset,
                            true,
                        )?;
                        let next_mode = if self.uses_looped_pp
                            && self.pp_size == 4
                            && (total_running >= 3 || self.loop_b_pending)
                        {
                            if self.loop_b_pending {
                                STEP_MODE_VERIFY_SPEC | STEP_LOOP_OP_INTERLEAVE
                            } else {
                                self.loop_b_pending = true;
                                STEP_MODE_VERIFY_SPEC | STEP_LOOP_OP_PASS_A_ONLY
                            }
                        } else {
                            STEP_MODE_VERIFY_SPEC
                        };
                        let next_frame = self.next_frame(next_step, next_mode, mb.micro_batch_id);
                        self.send_and_run_stage0(next_frame)?;
                        self.in_flight.push_back(InFlightMb {
                            micro_batch_id: mb.micro_batch_id,
                            verify_k: next_verify_k,
                            seqs: next_in_flight_seqs,
                        });
                    } else if can_prelaunch && !next_specs.is_empty() {
                        let owned_specs = next_specs
                            .into_iter()
                            .map(|s| DeferredVerifySpec {
                                orig_i: s.orig_i,
                                slot: s.slot,
                                pos: s.pos,
                                tok: s.tok,
                                seed: s.seed,
                                known_blocks: s.known_blocks.to_vec(),
                            })
                            .collect();
                        deferred_prelaunches.push(DeferredPrelaunch {
                            micro_batch_id: mb.micro_batch_id,
                            verify_k: next_verify_k,
                            specs: owned_specs,
                            seqs: next_in_flight_seqs,
                        });
                    }
                }
            }

            let mut plain_logprobs: Option<Vec<Option<TokenLogprobInfo>>> = None;
            if !plain_indices.is_empty() {
                let (toks, sub_lps) = if overlap {
                    match self.read_mixed_standard(plain_indices.len())? {
                        StageStepReply::Standard { tokens, logprobs } => {
                            (tokens, (!logprobs.is_empty()).then_some(logprobs))
                        }
                        _ => bail!("mixed decode expected ordinary subset"),
                    }
                } else if plain_indices.len() >= 4 && self.pp_size > 1 {
                    self.run_pipelined_standard_decode(&step, &plain_indices, !resets_consumed)?
                } else {
                    let sub =
                        self.build_decode_subset_step(&step, &plain_indices, !resets_consumed);
                    let frame = self.next_frame(sub, STEP_MODE_STANDARD, 0);
                    match self.dispatch_frame(frame)? {
                        StageStepReply::Standard { tokens, logprobs } => {
                            (tokens, (!logprobs.is_empty()).then_some(logprobs))
                        }
                        other => bail!("unexpected reply {other:?} for plain decode subset"),
                    }
                };
                resets_consumed = true;
                for (&orig_i, tok) in plain_indices.iter().zip(toks) {
                    self.record_suffix_decode_token(&step, orig_i, tok);
                    results[orig_i] = vec![tok];
                }
                if let Some(sub_lps) = sub_lps {
                    let mut merged = vec![None; b];
                    for (&orig_i, lp) in plain_indices.iter().zip(sub_lps) {
                        merged[orig_i] = lp;
                    }
                    plain_logprobs = Some(merged);
                }
            }
            if !drafting_indices.is_empty() {
                let toks = self.run_drafting_decode(&step, &drafting_indices, !resets_consumed)?;
                for (&orig_i, tok) in drafting_indices.iter().zip(toks) {
                    results[orig_i] = vec![tok];
                }
            }
            for def in deferred_prelaunches {
                let spec_refs: Vec<VerifySeqSpec<'_>> = def
                    .specs
                    .iter()
                    .map(|s| VerifySeqSpec {
                        orig_i: s.orig_i,
                        slot: s.slot,
                        pos: s.pos,
                        tok: s.tok,
                        seed: s.seed,
                        known_blocks: s.known_blocks.as_slice(),
                    })
                    .collect();
                let next_step = self.build_verify_from_specs(
                    &step,
                    &spec_refs,
                    def.verify_k,
                    Vec::new(),
                    step.step_offset,
                    true,
                )?;
                let next_frame =
                    self.next_frame(next_step, STEP_MODE_VERIFY_SPEC, def.micro_batch_id);
                self.send_and_run_stage0(next_frame)?;
                self.in_flight.push_back(InFlightMb {
                    micro_batch_id: def.micro_batch_id,
                    verify_k: def.verify_k,
                    seqs: def.seqs,
                });
            }
            return Ok(PpStepResult {
                accepted_per_seq: results,
                logprobs: plain_logprobs,
                is_spec_round: ran_spec,
                verify_len_per_seq: verify_lens,
            });
        }

        // 4. Standard decode path (high concurrency C > 16, top_k > 64, grammar mask, or logprobs):
        // Rounds taken over from a drain answer their sequences; pipeline the remaining ones.
        let mut standard_indices = Vec::with_capacity(b);
        for (i, result) in results.iter_mut().enumerate() {
            let slot = step.input.state_slots[i];
            if slot >= 0 && (slot as usize) < self.spec_slots.len() {
                self.spec_slots[slot as usize].pending_drafts = None;
            }
            if let Some(round) = taken[i].take() {
                *result = round.accepted_tokens;
                verify_lens[i] = round.verify_len;
                continue;
            }
            standard_indices.push(i);
        }
        let mut all_logprobs: Option<Vec<Option<TokenLogprobInfo>>> = None;
        if !standard_indices.is_empty() {
            let (decoded, sub_lps) = if standard_indices.len() >= 4 && self.pp_size >= 2 {
                self.run_pipelined_standard_decode(&step, &standard_indices, !resets_consumed)?
            } else {
                let sub = if standard_indices.len() == b {
                    (*step).clone()
                } else {
                    self.build_decode_subset_step(&step, &standard_indices, !resets_consumed)
                };
                let frame = self.next_frame(sub, STEP_MODE_STANDARD, 0);
                match self.dispatch_frame(frame)? {
                    StageStepReply::Standard { tokens, logprobs } => {
                        (tokens, (!logprobs.is_empty()).then_some(logprobs))
                    }
                    other => bail!("unexpected reply {other:?} for standard decode"),
                }
            };
            for (&orig_i, tok) in standard_indices.iter().zip(decoded) {
                self.record_suffix_decode_token(&step, orig_i, tok);
                results[orig_i] = vec![tok];
            }
            if let Some(sub_lps) = sub_lps {
                let mut merged = vec![None; b];
                for (&orig_i, lp) in standard_indices.iter().zip(sub_lps) {
                    merged[orig_i] = lp;
                }
                all_logprobs = Some(merged);
            }
        }
        Ok(PpStepResult {
            accepted_per_seq: results,
            logprobs: all_logprobs,
            is_spec_round: verify_lens.iter().any(|&len| len > 0),
            verify_len_per_seq: verify_lens,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_micro_batches_looped_pp4_vs_standard() {
        let cases: &[(usize, &[usize], &[usize])] = &[
            (0, &[], &[]),
            (1, &[1], &[1]),
            (2, &[1, 1], &[1, 1]),
            (3, &[1, 1, 1], &[1, 1, 1]),
            (4, &[1, 1, 1, 1], &[1, 1, 1, 1]),
            (8, &[2, 2, 2, 2], &[2, 2, 2, 2]),
            (9, &[3, 2, 2, 2], &[3, 2, 2, 2]),
            (16, &[4, 4, 4, 4], &[4, 4, 4, 4]),
        ];
        for &(c, exp_looped, exp_std) in cases {
            let idx: Vec<usize> = (0..c).collect();
            let looped = plan_verify_micro_batches(&idx, 4, true);
            let std_pp = plan_verify_micro_batches(&idx, 4, false);
            let looped_lens: Vec<usize> = looped.iter().map(|s| s.seq_indices.len()).collect();
            let std_lens: Vec<usize> = std_pp.iter().map(|s| s.seq_indices.len()).collect();
            assert_eq!(looped_lens.as_slice(), exp_looped, "looped PP4 c={c}");
            assert_eq!(std_lens.as_slice(), exp_std, "standard PP4 c={c}");
            for (i, s) in looped.iter().enumerate() {
                assert_eq!(s.micro_batch_id, i as u32);
            }
            let flat: Vec<usize> = looped.into_iter().flat_map(|s| s.seq_indices).collect();
            assert_eq!(flat, idx, "looped PP4 preserves order for c={c}");
        }
    }
}
