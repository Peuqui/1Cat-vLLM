// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Throughput verify-length controller against the V1 reference.
//
// `throughput_value_table.txt` holds the output of V1's `ThroughputController`
// (`vllm/v1/core/sched/adaptive_verify.py`, Python 3.12) for scripted and closed-loop acceptance
// sequences: the length after every round, the cumulative acceptance estimates, `E(n)` and the
// argmax. Lengths and argmax must match exactly, floating point values to 1e-12.
//
// Regenerating the table: build V1's `ThroughputController` from a `case` line's settings
// (`max min initial ratio alpha prior weight margin`) and feed it the `round <verified drafts>
// <accepted drafts> <length after the round>` lines of that case in order; each round line also
// holds the cumulative acceptance (`cum`), `E(n)` (`e`) and the argmax (`best`), printed with
// `repr` precision. `fn` lines are `best_verify_length` samples (`ratio lo hi cum e best`). The
// generator is not kept in this repository (no Python here); the case lines carry all its inputs.

use onecat_plan::VerifyLengthConfig;

use super::adaptive_spec::AdaptiveSpecController;
use super::throughput_controller::{ThroughputController, best_verify_length, expected_throughput};
use super::verify_policy::VerifyWidthPolicy;

const TABLE: &str = include_str!("throughput_value_table.txt");
const SEQ: u64 = 1;
const TOLERANCE: f64 = 1e-12;

fn field<'a>(line: &'a str, key: &str) -> &'a str {
    line.split_whitespace()
        .find_map(|word| word.strip_prefix(key).and_then(|v| v.strip_prefix('=')))
        .unwrap_or_else(|| panic!("no `{key}` in `{line}`"))
}

fn number(line: &str, key: &str) -> f64 {
    field(line, key).parse().unwrap()
}

fn count(line: &str, key: &str) -> usize {
    field(line, key).parse().unwrap()
}

fn floats(line: &str, key: &str) -> Vec<f64> {
    field(line, key)
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect()
}

fn assert_close(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= TOLERANCE * w.abs().max(1.0),
            "{what}: {g} vs {w}"
        );
    }
}

fn controller_of(case: &str) -> (ThroughputController, f64, usize, usize) {
    let max = count(case, "max");
    let min = count(case, "min");
    let ratio = number(case, "ratio");
    let params = VerifyLengthConfig {
        min_tokens: Some(min),
        initial_tokens: Some(count(case, "initial")),
        ema_alpha: Some(number(case, "alpha")),
        prior_conditional_acceptance: Some(number(case, "prior")),
        prior_weight: Some(number(case, "weight")),
        verify_cost_ratio: Some(ratio),
        switch_margin: Some(number(case, "margin")),
        forced_tokens: None,
    }
    .resolve(max)
    .unwrap();
    (ThroughputController::new(params), ratio, min, max)
}

#[test]
fn rounds_follow_the_v1_value_table() {
    let (mut cases, mut rounds) = (0, 0);
    let mut current: Option<(ThroughputController, f64, usize, usize)> = None;
    for line in TABLE.lines() {
        if line.starts_with("case ") {
            current = Some(controller_of(line));
            cases += 1;
        } else if let Some(rest) = line.strip_prefix("round ") {
            let (policy, ratio, min, max) = current.as_mut().expect("round before case");
            let mut head = rest.split_whitespace();
            let drafted: usize = head.next().unwrap().parse().unwrap();
            let accepted: usize = head.next().unwrap().parse().unwrap();
            let length: usize = head.next().unwrap().parse().unwrap();
            policy.observe_round(SEQ, accepted, drafted);
            assert_eq!(
                policy.width_for_batch(&[SEQ]),
                length,
                "length after round {rounds} ({drafted} drafted, {accepted} accepted)"
            );
            let cumulative = policy.cumulative_of(SEQ, drafted.min(*max)).unwrap();
            assert_close(&cumulative, &floats(line, "cum"), "cumulative acceptance");
            let e: Vec<f64> = (*min..=*max)
                .map(|n| expected_throughput(&cumulative, n, *ratio))
                .collect();
            assert_close(&e, &floats(line, "e"), "E(n)");
            assert_eq!(
                best_verify_length(&cumulative, *ratio, *min, *max),
                count(line, "best")
            );
            rounds += 1;
        }
    }
    assert_eq!(
        (cases, rounds),
        (9, 479),
        "the table was regenerated with another shape"
    );
}

#[test]
fn best_length_follows_the_v1_function_table() {
    let mut rows = 0;
    for line in TABLE.lines().filter(|l| l.starts_with("fn ")) {
        let (ratio, lo, hi) = (number(line, "ratio"), count(line, "lo"), count(line, "hi"));
        let cumulative = floats(line, "cum");
        let e: Vec<f64> = (lo..=hi)
            .map(|n| expected_throughput(&cumulative, n, ratio))
            .collect();
        assert_close(&e, &floats(line, "e"), line);
        assert_eq!(
            best_verify_length(&cumulative, ratio, lo, hi),
            count(line, "best"),
            "{line}"
        );
        rows += 1;
    }
    assert_eq!(rows, 61);
}

// The remaining tests port V1's `tests/v1/core/test_adaptive_verify.py` throughput cases.

const SAMPLED: [f64; 7] = [0.62, 0.37, 0.23, 0.15, 0.10, 0.07, 0.04];
const GREEDY: [f64; 7] = [0.72, 0.50, 0.34, 0.23, 0.17, 0.11, 0.08];
const COST_RATIO: f64 = 0.108;

fn controller(max: usize, edit: impl FnOnce(&mut VerifyLengthConfig)) -> ThroughputController {
    let mut config = VerifyLengthConfig {
        verify_cost_ratio: Some(COST_RATIO),
        ..VerifyLengthConfig::default()
    };
    edit(&mut config);
    ThroughputController::new(config.resolve(max).unwrap())
}

#[test]
fn best_length_follows_the_throughput_optimum_and_bounds() {
    let high: Vec<f64> = (1..=7).map(|j| 0.85_f64.powi(j)).collect();
    assert_eq!(best_verify_length(&SAMPLED, COST_RATIO, 1, 7), 3);
    assert_eq!(best_verify_length(&GREEDY, COST_RATIO, 1, 7), 4);
    assert_eq!(best_verify_length(&high, COST_RATIO, 1, 7), 7);
    assert_eq!(best_verify_length(&high, COST_RATIO, 1, 5), 5);
    assert_eq!(best_verify_length(&SAMPLED, COST_RATIO, 4, 7), 4);
}

#[test]
fn unobserved_positions_do_not_move() {
    let mut policy = controller(7, |c| c.initial_tokens = Some(3));
    policy.observe_round(SEQ, 2, 3);
    // Seen over all seven positions, the conditional acceptance of positions 4..=7 is still the
    // prior (0.7); positions 1..=3 moved.
    let cumulative = policy.cumulative_of(SEQ, 7).unwrap();
    let conditional: Vec<f64> = std::iter::once(cumulative[0])
        .chain(cumulative.windows(2).map(|w| w[1] / w[0]))
        .collect();
    assert!(
        conditional[..3].iter().all(|c| (c - 0.7).abs() > 1e-6),
        "{conditional:?}"
    );
    assert!(
        conditional[3..].iter().all(|c| (c - 0.7).abs() < 1e-12),
        "{conditional:?}"
    );
}

#[test]
fn full_acceptance_probes_one_draft_further() {
    let mut policy = controller(7, |c| {
        c.initial_tokens = Some(3);
        c.prior_conditional_acceptance = Some(0.05);
    });
    policy.observe_round(SEQ, 3, 3);
    assert_eq!(policy.width_for_batch(&[SEQ]), 4);
}

#[test]
fn positions_after_the_first_rejection_are_not_counted() {
    let mut policy = controller(6, |_| {});
    policy.observe_round(SEQ, 1, 5);
    let cumulative = policy.cumulative_of(SEQ, 6).unwrap();
    let conditional: Vec<f64> = std::iter::once(cumulative[0])
        .chain(cumulative.windows(2).map(|w| w[1] / w[0]))
        .collect();
    // Position 1 was accepted, position 2 tried and rejected; positions 3..=6 were never reached.
    assert!(
        conditional[..2].iter().all(|c| (c - 0.7).abs() > 1e-6),
        "{conditional:?}"
    );
    assert!(
        conditional[2..].iter().all(|c| (c - 0.7).abs() < 1e-12),
        "{conditional:?}"
    );
}

#[test]
fn low_acceptance_lowers_the_length_within_bounds() {
    let mut policy = controller(7, |c| c.min_tokens = Some(2));
    for _ in 0..30 {
        let n = policy.width_for_batch(&[SEQ]);
        policy.observe_round(SEQ, 0, n);
    }
    assert_eq!(policy.width_for_batch(&[SEQ]), 2);
}

#[test]
fn forced_length_never_changes() {
    let mut policy = ThroughputController::new(
        VerifyLengthConfig {
            forced_tokens: Some(3),
            ..VerifyLengthConfig::default()
        }
        .resolve(7)
        .unwrap(),
    );
    assert_eq!(policy.width_for_batch(&[SEQ]), 3);
    for accepted in [0, 3, 3, 1] {
        policy.observe_round(SEQ, accepted, 3);
        assert_eq!(policy.width_for_batch(&[SEQ]), 3);
    }
}

#[test]
fn batches_of_several_sequences_verify_the_full_block() {
    let mut policy = controller(6, |c| c.initial_tokens = Some(2));
    assert_eq!(
        policy.width_for_batch(&[SEQ]),
        2,
        "unseen sequence starts at the initial length"
    );
    assert_eq!(policy.width_for_batch(&[SEQ, 2]), 6);
    assert_eq!(policy.width_for_batch(&[]), 6);
    for _ in 0..20 {
        policy.observe_round(SEQ, 0, 2);
    }
    assert_eq!(policy.width_for_batch(&[SEQ]), 1);
    assert_eq!(
        policy.width_for_batch(&[SEQ, 2]),
        6,
        "V1 keeps one query length per batch"
    );
    assert_eq!(policy.max_width(), 6);
}

#[test]
fn rounds_without_drafts_and_removed_sequences_leave_no_state() {
    let mut policy = controller(6, |_| {});
    policy.observe_round(SEQ, 0, 0);
    assert!(policy.cumulative_of(SEQ, 1).is_none());
    policy.observe_round(SEQ, 0, 6);
    assert!(policy.cumulative_of(SEQ, 6).is_some());
    policy.remove_seq(SEQ);
    assert!(policy.cumulative_of(SEQ, 6).is_none());
    assert_eq!(
        policy.width_for_batch(&[SEQ]),
        6,
        "a reused slot starts over"
    );
}

#[test]
fn track_b_controller_is_the_other_policy_behind_the_same_trait() {
    let mut fixed: Box<dyn VerifyWidthPolicy> = Box::new(AdaptiveSpecController::new(6, false));
    let mut adaptive: Box<dyn VerifyWidthPolicy> = Box::new(AdaptiveSpecController::new(6, true));
    for policy in [&mut fixed, &mut adaptive] {
        assert_eq!(policy.max_width(), 6);
        assert_eq!(
            policy.width_for_batch(&[SEQ]),
            6,
            "a new sequence verifies the full block"
        );
    }
    for _ in 0..40 {
        for policy in [&mut fixed, &mut adaptive] {
            let n = policy.width_for_batch(&[SEQ]);
            policy.observe_round(SEQ, 0, n);
        }
    }
    assert_eq!(fixed.width_for_batch(&[SEQ]), 6, "Track A never narrows");
    assert!(
        adaptive.width_for_batch(&[SEQ]) < 6,
        "Track B narrows under persistent rejection"
    );
    adaptive.remove_seq(SEQ);
    assert_eq!(adaptive.width_for_batch(&[SEQ]), 6);
}
