// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — A sequence that decoded without speculation for a while speculates again, with
// a drafter context that has no gap.

use super::*;

/// Decodes with `ask` for three steps, then plainly: the first plain step drafts, the next ones
/// verify.
fn speculates_again_after(ask: Ask, penalties: bool) {
    let mut cluster = Cluster::new(true, penalties);
    let mut seq = Seq::new(0, 1);
    cluster.prefill(&mut seq);
    cluster.run_ahead(&mut seq);
    let from = seq.output.len();
    for _ in 0..3 {
        cluster.decode(&mut [(&mut seq, ask)]);
    }
    let until = seq.output.len();
    let first = cluster.decode(&mut [(&mut seq, Ask::Plain)]);
    assert!(!first.is_spec_round);
    for _ in 0..4 {
        let result = cluster.decode(&mut [(&mut seq, Ask::Plain)]);
        assert!(result.is_spec_round);
    }
    settle(&mut cluster, &mut [&mut seq]);

    let mut alone = Cluster::new(false, penalties);
    let mut plain = Seq::new(0, 1);
    alone.prefill(&mut plain);
    while plain.output.len() < seq.output.len() {
        let masked = ask == Ask::Mask && (from..until).contains(&plain.output.len());
        let ask = if masked { Ask::Mask } else { Ask::Plain };
        alone.decode(&mut [(&mut plain, ask)]);
    }
    assert_eq!(seq.output, plain.output);
    assert_eq!(
        cluster.stage().state(0).unwrap(),
        alone.stage().state(0).unwrap()
    );
    assert_eq!(cluster.stage().counts(0), alone.stage().counts(0));
}

#[test]
fn a_sequence_speculates_again_after_a_grammar_mask() {
    speculates_again_after(Ask::Mask, false);
    speculates_again_after(Ask::Mask, true);
}

#[test]
fn a_sequence_speculates_again_after_logprobs() {
    speculates_again_after(Ask::Logprobs, false);
}

/// Three sequences are too many for two stages; when one ends, the other two speculate again.
#[test]
fn two_sequences_speculate_again_once_a_third_has_ended() {
    let mut cluster = Cluster::new(true, false);
    let mut seqs: Vec<Seq> = (0..3).map(|i| Seq::new(i, i + 1)).collect();
    for seq in &mut seqs {
        cluster.prefill(seq);
    }
    for _ in 0..3 {
        assert!(!decode_plain(&mut cluster, &mut seqs).is_spec_round);
    }
    cluster.coord.release_finished_slot(2);
    seqs.truncate(2);
    assert!(!decode_plain(&mut cluster, &mut seqs).is_spec_round);
    for _ in 0..4 {
        let before = cluster.coord.spec_rounds;
        decode_plain(&mut cluster, &mut seqs);
        assert_eq!(cluster.coord.spec_rounds - before, 2);
        assert_rounds_ahead(&cluster, 2);
    }
    settle(&mut cluster, &mut seqs.iter_mut().collect::<Vec<_>>());
    assert_as_alone(&cluster, &seqs[0], 1, usize::MAX);
    assert_as_alone(&cluster, &seqs[1], 2, usize::MAX);
}

/// One sequence drafts again while another keeps its mask and a third its rounds ahead.
#[test]
fn a_sequence_drafts_again_between_a_masked_and_a_speculating_one() {
    let mut cluster = Cluster::of_stages(3, true, false);
    let (mut a, mut b, mut c) = (Seq::new(0, 1), Seq::new(1, 2), Seq::new(2, 3));
    for seq in [&mut a, &mut b, &mut c] {
        cluster.prefill(seq);
    }
    let masked_from = b.output.len();
    for ask in [Ask::Logprobs, Ask::Plain, Ask::Plain, Ask::Plain] {
        cluster.decode(&mut [(&mut a, ask), (&mut b, Ask::Mask), (&mut c, Ask::Plain)]);
    }
    assert_rounds_ahead(&cluster, 2);
    cluster.decode(&mut [
        (&mut a, Ask::Logprobs),
        (&mut b, Ask::Mask),
        (&mut c, Ask::Logprobs),
    ]);
    assert_as_alone(&cluster, &a, 1, usize::MAX);
    assert_as_alone(&cluster, &b, 2, masked_from);
    assert_as_alone(&cluster, &c, 3, usize::MAX);
}

/// The drafter of a speculator whose decode steps leave no features would draft from a context
/// with gaps, so its sequences stay without drafts.
#[test]
fn a_speculator_without_the_context_of_every_step_does_not_draft_again() {
    let mut cluster = Cluster::with_profile(dspark_spec_profile().unwrap(), 2, true, false);
    let mut seq = Seq::new(0, 1);
    cluster.prefill(&mut seq);
    cluster.decode(&mut [(&mut seq, Ask::Logprobs)]);
    for _ in 0..3 {
        let result = cluster.decode(&mut [(&mut seq, Ask::Plain)]);
        assert!(!result.is_spec_round);
    }
    let modes = cluster.stage().modes.clone();
    assert!(modes[1..].iter().all(|&mode| mode == STEP_MODE_STANDARD));
}
