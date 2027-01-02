// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Which step takes a parked round over and which one rejects it, on the simulated cluster.

use super::*;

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

/// What the step that finds the parked round of its sequence brings with it.
#[derive(Clone, Copy, Debug)]
enum Continuation {
    PureGreedyAnySeed,
    SampledSameSeed,
    SampledOtherSeed,
    MaskProvider,
    GrammarMask,
    Logprobs,
}

/// A drain parks the round that ran ahead. The next step takes it over with the seed the round was
/// sampled with, or with any seed when it is pure greedy; a latent mask provider, a grammar mask, a
/// logprobs request and another seed reject it. Each rejecting case differs from a taken one in
/// that single condition.
#[test]
fn a_parked_round_is_taken_over_only_by_a_step_that_can_use_it() {
    use Continuation::*;
    for continuation in [
        PureGreedyAnySeed,
        SampledSameSeed,
        SampledOtherSeed,
        MaskProvider,
        GrammarMask,
        Logprobs,
    ] {
        let mut cluster = Cluster::new(true, false);
        let mut seq = Seq::new(0, 1);
        cluster.prefill(&mut seq);
        cluster.run_ahead(&mut seq);
        cluster.coord.suffix_drafter = HybridSuffixDrafter::new(true, SLOTS);
        cluster
            .coord
            .seed_suffix_slot(0, 1, &seq.prompt, &seq.output);
        cluster.coord.drain_in_flight_if_any();
        let parked = cluster.coord.spec_slots[0]
            .prefetched_result
            .as_ref()
            .expect("the drain parks the round");
        let tokens = parked.accepted_tokens.clone();
        let seed = derive_seq_seed(REQUEST_SEED, seq.output.len() as u64);
        assert_eq!(parked.expected_seed, seed, "the seed the scheduler sends");

        let mut step = wire_step(
            vec![*seq.output.last().unwrap()],
            vec![seq.position() as i32],
            vec![0, 1],
            vec![seq.slot],
            true,
        );
        step.all_greedy = !matches!(continuation, SampledSameSeed | SampledOtherSeed);
        step.seeds = vec![match continuation {
            PureGreedyAnySeed | SampledOtherSeed => seed ^ 1,
            _ => seed,
        }];
        if matches!(continuation, GrammarMask) {
            step.token_mask_bitmasks = vec![Some(vec![MASK])];
        }
        if matches!(continuation, Logprobs) {
            step.want_logprobs = vec![true];
            step.top_logprobs = vec![0];
        }
        let provider = [matches!(continuation, MaskProvider)];
        let rounds = cluster.coord.spec_rounds;
        let result = cluster.step_with_providers(step, &provider);
        seq.output.extend_from_slice(&result.accepted_per_seq[0]);

        let taken = matches!(continuation, PureGreedyAnySeed | SampledSameSeed);
        assert!(cluster.coord.spec_slots[0].prefetched_result.is_none());
        assert_eq!(
            cluster.coord.spec_rounds,
            rounds + u64::from(taken),
            "{continuation:?}"
        );
        assert_eq!(
            cluster.coord.suffix_slot_matches_seq(0, 1),
            taken,
            "{continuation:?}: an index with rejected tokens is seeded again"
        );
        if taken {
            assert_eq!(result.accepted_per_seq[0], tokens, "{continuation:?}");
        } else {
            assert_eq!(result.accepted_per_seq[0].len(), 1, "{continuation:?}");
        }
        // A step of another sequence carries a commit that is still queued to the stages.
        cluster.prefill(&mut Seq::new(1, 2));
        let commit = if taken { tokens.len() as i32 - 1 } else { -1 };
        let commits = cluster.stage().commits.clone();
        assert_eq!(
            commits.iter().rfind(|&&(slot, _)| slot == 0),
            Some(&(0, commit)),
            "{continuation:?}"
        );
    }
}
