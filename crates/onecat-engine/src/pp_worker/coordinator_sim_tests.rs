// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — The coordinator against simulated stages: what becomes of a verify round that
// was launched ahead when the next step can or cannot use it.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

use onecat_models::deepseek_v41::dspark_spec_profile;
use onecat_models::{SpecProfile, StepInput, VerifyWidths};
use onecat_plan::VerifyLengthConfig;

use super::*;
use crate::engine::sampler::derive_seq_seed;
use crate::pp_worker::wire::{
    PpStepResult, STEP_MODE_PREFILL_SPEC, STEP_MODE_STANDARD, STEP_MODE_VERIFY_SPEC,
};

#[path = "sim_stage.rs"]
mod sim_stage;

#[path = "cluster_failure_tests.rs"]
pub(crate) mod cluster_failure_tests;

#[path = "drafting_again_tests.rs"]
mod drafting_again_tests;

#[path = "verify_length_tests.rs"]
mod verify_length_tests;

#[path = "parked_round_sim_tests.rs"]
mod parked_round_sim_tests;

use sim_stage::{SLOTS, SimStage, VOCAB};

const DRAFT_BLOCK: usize = 5;
const BLOCK_SIZE: usize = 16;
/// The seed of the simulated requests; a decode step carries the seed derived from it and from the
/// tokens the sequence has generated, as the scheduler does.
const REQUEST_SEED: u64 = 77;
/// Grammar mask that forbids every second token.
const MASK: u32 = 0b1_0101_0101_0101_0101;

/// A verify length per sequence, the policy at `cost_ratio`.
fn per_sequence(cost_ratio: f64) -> VerifyWidths {
    let params = VerifyLengthConfig {
        verify_cost_ratio: Some(cost_ratio),
        ..VerifyLengthConfig::default()
    }
    .resolve(DRAFT_BLOCK)
    .unwrap();
    VerifyWidths::PerSequence(params)
}

/// A speculator that verifies one sequence per round, takes any decode batch and is fed by every
/// step.
fn one_per_round_profile() -> SpecProfile {
    let widths = per_sequence(0.119);
    SpecProfile::new(DRAFT_BLOCK + 1, usize::MAX, vec![1], Vec::new(), widths)
        .unwrap()
        .with_context_of_every_step()
}

/// What the next step of a sequence asks for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ask {
    Plain,
    Mask,
    Logprobs,
}

struct Seq {
    slot: i32,
    prompt: Vec<i32>,
    output: Vec<i32>,
}

impl Seq {
    fn new(slot: i32, first: i32) -> Self {
        Self {
            slot,
            prompt: (0..11).map(|i| (first + 3 * i) % VOCAB).collect(),
            output: Vec::new(),
        }
    }

    /// Tokens the state holds before the next decode step: all but the last output.
    fn position(&self) -> usize {
        self.prompt.len() + self.output.len() - 1
    }
}

struct Cluster {
    coord: PpCoordinator,
    stage: Arc<Mutex<SimStage>>,
    penalties: bool,
    step_offset: u64,
}

impl Cluster {
    fn new(speculate: bool, penalties: bool) -> Self {
        Self::of_stages(2, speculate, penalties)
    }

    fn of_stages(pp_size: usize, speculate: bool, penalties: bool) -> Self {
        Self::with_profile(one_per_round_profile(), pp_size, speculate, penalties)
    }

    fn with_profile(
        profile: SpecProfile,
        pp_size: usize,
        speculate: bool,
        penalties: bool,
    ) -> Self {
        let (sock, stage) = sim_stage::start(profile.clone()).unwrap();
        let coord = PpCoordinator {
            stage0_pool: LocalPpStagePool::simulated(),
            peer_streams: vec![sock],
            pp_size,
            dcp_size: 1,
            vocab_size: VOCAB as usize,
            block_size: BLOCK_SIZE,
            graph_max_kv_len: 1 << 20,
            captured_buckets: vec![1, 2, 4],
            captured_verify_shapes: (1..=DRAFT_BLOCK + 1).map(|vk| (1, vk)).collect(),
            spec: speculate.then(|| SpecRuntime::new(profile, pp_size, false, false)),
            staging_base: 10_000,
            staging_per_slot: STAGING_BLOCKS_PER_SLOT,
            spec_slots: vec![SpecSlotState::default(); SLOTS],
            in_flight: VecDeque::new(),
            in_flight_prefill_replies: VecDeque::new(),
            in_flight_prefill_slots: Vec::new(),
            uses_looped_pp: false,
            loop_b_pending: false,
            interactive_pp: false,
            prices: Default::default(),
            spec_dynamic: false,
            maintenance: FrameMaintenance::default(),
            radix_tracker: DistributedRadixTracker::new(BLOCK_SIZE),
            bt_tx_sync: SlotBlockTableSync::default(),
            spec_rounds: 0,
            spec_accepted_tokens: 0,
            failure: ClusterFailure::default(),
            _dma_latency_guard: CpuDmaLatencyGuard::acquire_zero_latency(),
            shutdown_sent: false,
        };
        Self {
            coord,
            stage,
            penalties,
            step_offset: 0,
        }
    }

    fn stage(&self) -> MutexGuard<'_, SimStage> {
        self.stage.lock().unwrap()
    }

    fn step(&mut self, step: PpStepWire) -> PpStepResult {
        self.step_with_providers(step, &[])
    }

    /// A step in which the scheduler holds a latent token mask provider for the marked sequences.
    fn step_with_providers(
        &mut self,
        mut step: PpStepWire,
        has_mask_provider: &[bool],
    ) -> PpStepResult {
        let base_seeds = vec![REQUEST_SEED; step.input.num_seqs as usize];
        self.step_offset += 1;
        step.step_offset = self.step_offset;
        if self.penalties {
            let n = step.input.num_seqs as usize;
            step.repetition_penalties = vec![1.0; n];
            step.presence_penalties = vec![0.5; n];
            step.frequency_penalties = vec![0.0; n];
            step.temperatures = vec![0.0; n];
            step.top_ps = vec![1.0; n];
            step.top_ks = vec![1; n];
            step.min_ps = vec![0.0; n];
        }
        self.coord
            .execute_step_multi(Arc::new(step), true, has_mask_provider, &base_seeds)
            .unwrap()
    }

    fn prefill(&mut self, seq: &mut Seq) {
        let n = seq.prompt.len();
        let step = wire_step(
            seq.prompt.clone(),
            (0..n as i32).collect(),
            vec![0, n as i32],
            vec![seq.slot],
            false,
        );
        let mut step = step;
        step.input.reset_state_slots = vec![seq.slot];
        let result = self.step(step);
        seq.output.extend_from_slice(&result.accepted_per_seq[0]);
    }

    /// One decode step over `seqs`; returns the result the scheduler would get.
    fn decode(&mut self, seqs: &mut [(&mut Seq, Ask)]) -> PpStepResult {
        let n = seqs.len();
        let mut step = wire_step(
            seqs.iter()
                .map(|(s, _)| *s.output.last().unwrap())
                .collect(),
            seqs.iter().map(|(s, _)| s.position() as i32).collect(),
            (0..=n as i32).collect(),
            seqs.iter().map(|(s, _)| s.slot).collect(),
            true,
        );
        step.seeds = seqs
            .iter()
            .map(|(s, _)| derive_seq_seed(REQUEST_SEED, s.output.len() as u64))
            .collect();
        if seqs.iter().any(|(_, ask)| *ask == Ask::Mask) {
            step.token_mask_bitmasks = seqs
                .iter()
                .map(|(_, ask)| (*ask == Ask::Mask).then(|| vec![MASK]))
                .collect();
        }
        if seqs.iter().any(|(_, ask)| *ask == Ask::Logprobs) {
            step.want_logprobs = seqs.iter().map(|(_, ask)| *ask == Ask::Logprobs).collect();
            step.top_logprobs = vec![0; n];
        }
        let result = self.step(step);
        for ((seq, _), accepted) in seqs.iter_mut().zip(&result.accepted_per_seq) {
            seq.output.extend_from_slice(accepted);
        }
        result
    }

    /// Decodes `seq` alone until a round runs ahead of the step that would consume it.
    fn run_ahead(&mut self, seq: &mut Seq) {
        for _ in 0..3 {
            self.decode(&mut [(seq, Ask::Plain)]);
        }
        assert!(!self.coord.in_flight.is_empty(), "no round runs ahead");
    }
}

fn wire_step(
    token_ids: Vec<i32>,
    positions: Vec<i32>,
    query_start_loc: Vec<i32>,
    state_slots: Vec<i32>,
    is_pure_decode: bool,
) -> PpStepWire {
    let b = state_slots.len();
    let num_tokens = token_ids.len();
    let seq_lens: Vec<i32> = query_start_loc[1..]
        .iter()
        .map(|&end| positions[end as usize - 1] + 1)
        .collect();
    // Two blocks per sequence are known; a verify that crosses further uses staging blocks.
    let blocks = seq_lens
        .iter()
        .map(|&len| (len as usize).div_ceil(BLOCK_SIZE))
        .max()
        .unwrap();
    let block_table = (0..b)
        .flat_map(|s| (0..blocks).map(move |i| (s * 100 + i) as i32))
        .collect();
    PpStepWire {
        input: StepInput {
            lora_adapter_ids: Vec::new(),
            token_ids,
            positions,
            slot_mapping: Vec::new(),
            block_table,
            max_blocks_per_seq: blocks as i32,
            max_kv_len: seq_lens.iter().copied().max().unwrap(),
            seq_lens,
            logit_token_indices: query_start_loc[1..].iter().map(|&end| end - 1).collect(),
            query_start_loc,
            state_slots,
            reset_state_slots: Vec::new(),
            num_seqs: b as i32,
            num_tokens: num_tokens as i32,
            max_q_len: if is_pure_decode { 1 } else { num_tokens as i32 },
            is_pure_decode,
            mtp_shifted_tokens: Vec::new(),
            mtp_seq_slots: Vec::new(),
            mtp_produces_output: Vec::new(),
            engram_prefix_seeds: Vec::new(),
            vision_inputs: Vec::new(),
            mrope_positions: None,
            rope_pos_deltas: Vec::new(),
        },
        graph_bucket: None,
        temperatures: Vec::new(),
        top_ps: Vec::new(),
        top_ks: Vec::new(),
        min_ps: Vec::new(),
        repetition_penalties: Vec::new(),
        presence_penalties: Vec::new(),
        frequency_penalties: Vec::new(),
        logit_bias: Vec::new(),
        token_mask_bitmasks: Vec::new(),
        want_logprobs: Vec::new(),
        top_logprobs: Vec::new(),
        restore_state_copies: Vec::new(),
        save_state_copies: Vec::new(),
        penalty_history_seeds: Vec::new(),
        all_greedy: true,
        seeds: vec![0; b],
        step_offset: 0,
    }
}

/// The first `len` output tokens of a sequence with 1-token decode only, `masked_from` on under
/// the grammar mask, with the state and the penalty history the stage ends with.
fn reference(
    first: i32,
    len: usize,
    masked_from: usize,
    penalties: bool,
) -> (Vec<i32>, Vec<i32>, HashMap<i32, i32>) {
    let mut cluster = Cluster::new(false, penalties);
    let mut seq = Seq::new(0, first);
    cluster.prefill(&mut seq);
    while seq.output.len() < len {
        let ask = if seq.output.len() >= masked_from {
            Ask::Mask
        } else {
            Ask::Plain
        };
        cluster.decode(&mut [(&mut seq, ask)]);
    }
    let stage = cluster.stage();
    (seq.output, stage.state(0).unwrap(), stage.counts(0))
}

/// Runs ahead, then asks `ask` of the sequence: the parked round must leave no trace in the
/// tokens, the state or the penalty history.
fn a_round_the_next_step_cannot_use(ask: Ask, penalties: bool) {
    for extra in 0..4 {
        let mut cluster = Cluster::new(true, penalties);
        let mut seq = Seq::new(0, 1);
        cluster.prefill(&mut seq);
        cluster.run_ahead(&mut seq);
        for _ in 0..extra {
            cluster.decode(&mut [(&mut seq, Ask::Plain)]);
        }
        let from = seq.output.len();
        let taken = cluster.coord.spec_rounds;
        for _ in 0..3 {
            let result = cluster.decode(&mut [(&mut seq, ask)]);
            assert_eq!(result.accepted_per_seq[0].len(), 1);
            assert_eq!(result.logprobs.is_some(), ask == Ask::Logprobs);
        }
        assert_eq!(cluster.coord.spec_rounds, taken, "a rejected round counted");
        let masked_from = if ask == Ask::Mask { from } else { usize::MAX };
        let (output, state, counts) = reference(1, seq.output.len(), masked_from, penalties);
        assert_eq!(seq.output, output);
        let stage = cluster.stage();
        assert_eq!(stage.state(0).unwrap(), state);
        assert_eq!(stage.counts(0), counts);
        assert!(stage.commits.contains(&(0, -1)));
    }
}

#[test]
fn a_grammar_mask_rejects_the_round_that_ran_ahead() {
    a_round_the_next_step_cannot_use(Ask::Mask, false);
}

#[test]
fn a_logprobs_request_rejects_the_round_that_ran_ahead() {
    a_round_the_next_step_cannot_use(Ask::Logprobs, false);
}

#[test]
fn a_rejected_round_leaves_the_penalty_history_as_it_was() {
    a_round_the_next_step_cannot_use(Ask::Mask, true);
}

/// A single request sends the same frames in the same order and runs the same rounds ahead,
/// whatever the decode batch limit is.
#[test]
fn a_single_request_keeps_its_step_sequence() {
    let mut cluster = Cluster::new(true, false);
    let mut seq = Seq::new(0, 1);
    cluster.prefill(&mut seq);
    let mut steps = Vec::new();
    for ask in [
        Ask::Plain,
        Ask::Plain,
        Ask::Plain,
        Ask::Plain,
        Ask::Mask,
        Ask::Plain,
    ] {
        let result = cluster.decode(&mut [(&mut seq, ask)]);
        steps.push((
            result.accepted_per_seq[0].len(),
            result.is_spec_round,
            cluster.coord.in_flight.len(),
        ));
    }
    cluster.coord.release_finished_slot(seq.slot);
    assert_eq!(
        steps,
        [
            (4, true, 1),
            (5, true, 1),
            (5, true, 1),
            (5, true, 1),
            (1, false, 0),
            (1, false, 0)
        ]
    );
    // Prefill, rounds, the masked step, then the step that drafts again.
    assert_eq!(
        cluster.stage().modes,
        [
            STEP_MODE_PREFILL_SPEC,
            STEP_MODE_VERIFY_SPEC,
            STEP_MODE_VERIFY_SPEC,
            STEP_MODE_VERIFY_SPEC,
            STEP_MODE_VERIFY_SPEC,
            STEP_MODE_VERIFY_SPEC,
            STEP_MODE_STANDARD,
            STEP_MODE_PREFILL_SPEC,
        ]
    );
}

#[test]
fn a_round_a_prefill_of_another_sequence_drained_is_taken_over() {
    for penalties in [false, true] {
        let mut cluster = Cluster::new(true, penalties);
        let (mut a, mut b) = (Seq::new(0, 1), Seq::new(1, 2));
        cluster.prefill(&mut a);
        cluster.run_ahead(&mut a);
        cluster.prefill(&mut b);
        assert!(cluster.coord.in_flight.is_empty());
        for _ in 0..6 {
            cluster.decode(&mut [(&mut a, Ask::Plain), (&mut b, Ask::Plain)]);
        }
        assert!(cluster.stage().commits.iter().all(|&(_, idx)| idx >= 0));
        settle(&mut cluster, &mut [&mut a, &mut b]);
        for (seq, first) in [(&a, 1), (&b, 2)] {
            let (output, state, counts) = reference(first, seq.output.len(), usize::MAX, penalties);
            assert_eq!(seq.output, output);
            let stage = cluster.stage();
            assert_eq!(stage.state(seq.slot).unwrap(), state);
            assert_eq!(stage.counts(seq.slot), counts);
        }
    }
}

/// The speculator of DeepSeek V4.1 verifies several sequences at once, so rounds of one sequence
/// run ahead while another one joins, on every number of stages.
#[test]
fn several_sequences_that_speculate_ahead_decode_as_they_do_alone() {
    for (pp_size, penalties) in [(2, false), (2, true), (3, false), (3, true)] {
        for joining in 1..=3 {
            let profile = onecat_models::deepseek_v41::dspark_spec_profile().unwrap();
            let mut cluster = Cluster::with_profile(profile, pp_size, true, penalties);
            let mut seqs = vec![Seq::new(0, 1)];
            cluster.prefill(&mut seqs[0]);
            cluster.run_ahead(&mut seqs[0]);
            for slot in 1..=joining {
                let mut seq = Seq::new(slot, 1 + slot);
                cluster.prefill(&mut seq);
                seqs.push(seq);
            }
            for _ in 0..6 {
                let mut step: Vec<_> = seqs.iter_mut().map(|seq| (seq, Ask::Plain)).collect();
                cluster.decode(&mut step);
            }
            // A step with logprobs takes the standard path and leaves no round uncommitted.
            let mut step: Vec<_> = seqs.iter_mut().map(|seq| (seq, Ask::Logprobs)).collect();
            cluster.decode(&mut step);
            for (first, seq) in (1..).zip(&seqs) {
                let (output, state, counts) =
                    reference(first, seq.output.len(), usize::MAX, penalties);
                let at = format!("{pp_size} stages, {} sequences", seqs.len());
                assert_eq!(seq.output, output, "{at}");
                let stage = cluster.stage();
                assert_eq!(stage.state(seq.slot).unwrap(), state, "{at}");
                assert_eq!(stage.counts(seq.slot), counts, "{at}");
            }
        }
    }
}

/// Three sequences on two stages make a round of two, more than the speculator verifies at once,
/// so the step takes the standard path; it must not take a parked round for a sequence with a mask
/// or logprobs.
#[test]
fn the_standard_path_rejects_a_parked_round_a_sequence_cannot_use() {
    for ask in [Ask::Mask, Ask::Logprobs] {
        let mut cluster = Cluster::new(true, false);
        let (mut a, mut b, mut c) = (Seq::new(0, 1), Seq::new(1, 2), Seq::new(2, 3));
        cluster.prefill(&mut a);
        cluster.run_ahead(&mut a);
        cluster.prefill(&mut b);
        cluster.prefill(&mut c);
        let from = a.output.len();
        for _ in 0..3 {
            let result =
                cluster.decode(&mut [(&mut a, ask), (&mut b, Ask::Plain), (&mut c, Ask::Plain)]);
            assert_eq!(result.accepted_per_seq[0].len(), 1);
            if ask == Ask::Logprobs {
                assert!(result.logprobs.unwrap()[0].is_some());
            }
        }
        let masked_from = if ask == Ask::Mask { from } else { usize::MAX };
        let (output, state, _) = reference(1, a.output.len(), masked_from, false);
        assert_eq!(a.output, output);
        assert_eq!(cluster.stage().state(0).unwrap(), state);
    }
}

/// A jump-forward is a prefill step of a running sequence: it starts where the sequence stands.
#[test]
fn a_jump_forward_rejects_the_round_that_ran_ahead() {
    let mut cluster = Cluster::new(true, false);
    let mut seq = Seq::new(0, 1);
    cluster.prefill(&mut seq);
    cluster.run_ahead(&mut seq);
    let at = seq.position() as i32;
    let forced = vec![*seq.output.last().unwrap(), 4, 5];
    let step = wire_step(
        forced.clone(),
        (at..at + 3).collect(),
        vec![0, 3],
        vec![0],
        false,
    );
    // What the state holds once the round is rejected: everything up to the sequence's position.
    let mut expected: Vec<i32> = seq.prompt.iter().chain(&seq.output).copied().collect();
    expected.truncate(at as usize);
    expected.extend(forced);
    cluster.step(step);
    assert_eq!(cluster.stage().state(0).unwrap(), expected);
    assert!(cluster.stage().commits.contains(&(0, -1)));
}

/// A reset in a decode step, a released slot and drafts from a remote prefill each drop the parked
/// round; the stage must be told that nothing of it stays.
#[test]
fn every_path_that_drops_a_parked_round_rejects_it() {
    for path in 0..3 {
        let mut cluster = Cluster::new(true, false);
        let (mut a, mut b) = (Seq::new(0, 1), Seq::new(1, 2));
        cluster.prefill(&mut a);
        cluster.run_ahead(&mut a);
        match path {
            0 => {
                cluster.prefill(&mut b);
                let mut step = wire_step(
                    vec![*b.output.last().unwrap()],
                    vec![b.position() as i32],
                    vec![0, 1],
                    vec![1],
                    true,
                );
                step.input.reset_state_slots = vec![0];
                cluster.step(step);
            }
            1 => cluster.coord.release_finished_slot(0),
            _ => {
                cluster.coord.drain_in_flight_if_any();
                cluster
                    .coord
                    .inject_pd_initial_drafts(0, 3, 4, &[1; DRAFT_BLOCK]);
            }
        }
        // The commit travels with the next frame.
        let mut c = Seq::new(2, 3);
        cluster.prefill(&mut c);
        let commits = cluster.stage().commits.clone();
        assert_eq!(
            commits.iter().rfind(|&&(slot, _)| slot == 0),
            Some(&(0, -1)),
            "path {path}"
        );
    }
}

/// `--interactive-pp` sends the ordinary subset behind the verify: here the sequence that asks for
/// logprobs. Its reply is checked like every other one.
#[test]
fn a_broken_reply_to_the_ordinary_subset_behind_a_verify_ends_the_cluster() {
    let profile = onecat_models::deepseek_v41::dspark_spec_profile().unwrap();
    let mut cluster = Cluster::with_profile(profile, 2, true, false);
    cluster.coord.interactive_pp = true;
    let (mut a, mut b) = (Seq::new(0, 1), Seq::new(1, 2));
    cluster.prefill(&mut a);
    cluster.prefill(&mut b);
    cluster.stage().short_standard_replies = true;
    let mut step = wire_step(
        vec![*a.output.last().unwrap(), *b.output.last().unwrap()],
        vec![a.position() as i32, b.position() as i32],
        vec![0, 1, 2],
        vec![a.slot, b.slot],
        true,
    );
    step.want_logprobs = vec![false, true];
    step.top_logprobs = vec![0; 2];
    step.step_offset = cluster.step_offset + 1;
    let result = cluster
        .coord
        .execute_step_multi(Arc::new(step), true, &[], &[]);
    let error = result.err().unwrap().to_string();
    assert!(
        error.contains("unexpected mixed decode reply token count"),
        "{error}"
    );
    assert!(cluster.coord.failure().is_some());
}

/// The sequence decoded as `seq` was, on its own and without speculation, ends the same.
fn assert_as_alone(cluster: &Cluster, seq: &Seq, first: i32, masked_from: usize) {
    let (output, state, counts) =
        reference(first, seq.output.len(), masked_from, cluster.penalties);
    assert_eq!(seq.output, output, "slot {}", seq.slot);
    let stage = cluster.stage();
    assert_eq!(stage.state(seq.slot).unwrap(), state, "slot {}", seq.slot);
    assert_eq!(stage.counts(seq.slot), counts, "slot {}", seq.slot);
}

/// One logprobs step for every sequence: it rejects the rounds that run ahead and carries the
/// commits still waiting for a frame, so the stage state can be read. The tokens do not change.
fn settle(cluster: &mut Cluster, seqs: &mut [&mut Seq]) {
    let mut batch: Vec<(&mut Seq, Ask)> = seqs
        .iter_mut()
        .map(|seq| (&mut **seq, Ask::Logprobs))
        .collect();
    cluster.decode(&mut batch);
}

fn decode_plain(cluster: &mut Cluster, seqs: &mut [Seq]) -> PpStepResult {
    let mut batch: Vec<(&mut Seq, Ask)> = seqs.iter_mut().map(|s| (s, Ask::Plain)).collect();
    cluster.decode(&mut batch)
}

/// One round per sequence runs ahead, each under its own micro-batch id.
fn assert_rounds_ahead(cluster: &Cluster, sequences: usize) {
    let ids: std::collections::HashSet<u32> = cluster
        .coord
        .in_flight
        .iter()
        .map(|mb| mb.micro_batch_id)
        .collect();
    assert_eq!(cluster.coord.in_flight.len(), sequences);
    assert_eq!(ids.len(), sequences, "two rounds share a micro-batch id");
}

#[test]
fn the_decode_batch_speculates_while_every_micro_batch_fits_one_round() {
    // GLM verifies one sequence per round: as many sequences as the step has micro-batches.
    for (pp_size, largest) in [(1, 1), (2, 2), (3, 3), (4, 4), (5, 4)] {
        let cluster = Cluster::of_stages(pp_size, true, false);
        assert!(cluster.coord.rounds_fit(largest), "PP{pp_size}");
        assert!(!cluster.coord.rounds_fit(largest + 1), "PP{pp_size}");
    }
    // DSpark verifies 16 per round and takes 64 at most.
    for (pp_size, largest) in [(1, 16), (2, 32), (3, 48), (4, 64), (8, 64)] {
        let profile = dspark_spec_profile().unwrap();
        let cluster = Cluster::with_profile(profile, pp_size, true, false);
        assert!(
            (1..=largest).all(|n| cluster.coord.rounds_fit(n)),
            "PP{pp_size}"
        );
        assert!(!cluster.coord.rounds_fit(largest + 1), "PP{pp_size}");
    }
    assert!(!Cluster::new(false, false).coord.rounds_fit(1));
}

#[test]
fn one_to_four_sequences_on_one_to_three_stages_decode_as_they_do_alone() {
    for penalties in [false, true] {
        for pp_size in 1..=3 {
            for n in 1..=4 {
                decode_batch_as_alone(pp_size, n, penalties);
            }
        }
    }
}

/// `n` sequences speculate on `pp_size` stages exactly while each gets a micro-batch of its own,
/// and each ends as it would alone.
fn decode_batch_as_alone(pp_size: usize, n: i32, penalties: bool) {
    let mut cluster = Cluster::of_stages(pp_size, true, penalties);
    let mut seqs: Vec<Seq> = (0..n).map(|i| Seq::new(i, i + 1)).collect();
    for seq in &mut seqs {
        cluster.prefill(seq);
    }
    let speculates = n as usize <= pp_size;
    let case = format!("PP{pp_size}, {n} sequences, penalties {penalties}");
    for _ in 0..6 {
        let before = cluster.coord.spec_rounds;
        let result = decode_plain(&mut cluster, &mut seqs);
        let rounds = cluster.coord.spec_rounds - before;
        assert_eq!(result.is_spec_round, speculates, "{case}");
        assert_eq!(rounds, if speculates { n as u64 } else { 0 }, "{case}");
        if speculates && pp_size >= 2 {
            assert_rounds_ahead(&cluster, n as usize);
        } else {
            assert!(cluster.coord.in_flight.is_empty(), "{case}");
        }
    }
    settle(&mut cluster, &mut seqs.iter_mut().collect::<Vec<_>>());
    for (seq, first) in seqs.iter().zip(1..) {
        assert_as_alone(&cluster, seq, first, usize::MAX);
    }
}

/// A sequence joins while the rounds of the others run ahead, and one ends while its own does.
#[test]
fn a_sequence_joins_and_one_ends_between_rounds_that_run_ahead() {
    for penalties in [false, true] {
        let mut cluster = Cluster::of_stages(3, true, penalties);
        let (mut a, mut b, mut c) = (Seq::new(0, 1), Seq::new(1, 2), Seq::new(2, 3));
        for seq in [&mut a, &mut b, &mut c] {
            cluster.prefill(seq);
        }
        for _ in 0..3 {
            cluster.decode(&mut [(&mut a, Ask::Plain), (&mut b, Ask::Plain)]);
        }
        assert_rounds_ahead(&cluster, 2);
        for _ in 0..3 {
            let before = cluster.coord.spec_rounds;
            cluster.decode(&mut [
                (&mut a, Ask::Plain),
                (&mut b, Ask::Plain),
                (&mut c, Ask::Plain),
            ]);
            assert_eq!(cluster.coord.spec_rounds - before, 3);
            assert_rounds_ahead(&cluster, 3);
        }
        cluster.coord.release_finished_slot(a.slot);
        for _ in 0..3 {
            let result = cluster.decode(&mut [(&mut b, Ask::Plain), (&mut c, Ask::Plain)]);
            assert!(result.is_spec_round);
        }
        assert_rounds_ahead(&cluster, 2);
        settle(&mut cluster, &mut [&mut b, &mut c]);
        assert_as_alone(&cluster, &b, 2, usize::MAX);
        assert_as_alone(&cluster, &c, 3, usize::MAX);
    }
}

/// The next rounds of the other sequences are sent after the masked one's plain step, so the
/// replies keep the order of the frames.
#[test]
fn rounds_launched_after_a_masked_sequence_keep_the_reply_order() {
    for penalties in [false, true] {
        let mut cluster = Cluster::of_stages(3, true, penalties);
        let (mut a, mut b, mut c) = (Seq::new(0, 1), Seq::new(1, 2), Seq::new(2, 3));
        for seq in [&mut a, &mut b, &mut c] {
            cluster.prefill(seq);
        }
        for _ in 0..3 {
            cluster.decode(&mut [
                (&mut a, Ask::Plain),
                (&mut b, Ask::Plain),
                (&mut c, Ask::Plain),
            ]);
        }
        let from = b.output.len();
        for step in 0..4 {
            let result = cluster.decode(&mut [
                (&mut a, Ask::Plain),
                (&mut b, Ask::Mask),
                (&mut c, Ask::Plain),
            ]);
            assert!(result.is_spec_round);
            assert_eq!(result.accepted_per_seq[1].len(), 1);
            // The first masked step drains and takes over; the later ones run ahead again.
            if step > 0 {
                assert_rounds_ahead(&cluster, 2);
            }
        }
        cluster.decode(&mut [
            (&mut a, Ask::Logprobs),
            (&mut b, Ask::Mask),
            (&mut c, Ask::Logprobs),
        ]);
        assert_as_alone(&cluster, &a, 1, usize::MAX);
        assert_as_alone(&cluster, &b, 2, from);
        assert_as_alone(&cluster, &c, 3, usize::MAX);
    }
}

/// DSpark verifies 16 sequences per round: a seventeenth on one stage sends the step down the
/// standard path instead of into a round the drafter cannot hold.
#[test]
fn a_decode_batch_over_one_draft_round_takes_the_standard_path() {
    for n in [16, 17] {
        let profile = dspark_spec_profile().unwrap();
        let mut cluster = Cluster::with_profile(profile, 1, true, false);
        let mut seqs: Vec<Seq> = (0..n).map(|i| Seq::new(i, i + 1)).collect();
        for seq in &mut seqs {
            cluster.prefill(seq);
        }
        for _ in 0..3 {
            let result = decode_plain(&mut cluster, &mut seqs);
            assert_eq!(result.is_spec_round, n == 16, "{n}");
        }
        settle(&mut cluster, &mut seqs.iter_mut().collect::<Vec<_>>());
        for (seq, first) in seqs.iter().zip(1..) {
            assert_as_alone(&cluster, seq, first, usize::MAX);
        }
    }
}
