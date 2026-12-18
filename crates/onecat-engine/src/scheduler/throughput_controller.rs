// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Throughput-optimal verify length from per-position acceptance (port of V1
// `ThroughputController` in `vllm/v1/core/sched/adaptive_verify.py`; arithmetic in f64 like V1).

use std::collections::HashMap;

use onecat_plan::{ThroughputRule, VerifyLengthParams, VerifyLengthRule};

use super::verify_policy::VerifyWidthPolicy;

/// Expected tokens per round over round cost, in units of the fixed round cost.
/// `cumulative[j - 1]` is `A_j`, the probability that at least `j` drafts are accepted:
/// `E(n) = (1 + sum_{j<=n} A_j) / (1 + cost_ratio * n)`.
pub(crate) fn expected_throughput(cumulative: &[f64], n: usize, cost_ratio: f64) -> f64 {
    (1.0 + cumulative[..n].iter().sum::<f64>()) / (1.0 + cost_ratio * n as f64)
}

/// `argmax_n E(n)` over `min_tokens..=max_tokens`; the shorter length wins a tie.
pub(crate) fn best_verify_length(
    cumulative: &[f64],
    cost_ratio: f64,
    min_tokens: usize,
    max_tokens: usize,
) -> usize {
    let mut best = min_tokens;
    let mut best_value = expected_throughput(cumulative, min_tokens, cost_ratio);
    for n in min_tokens + 1..=max_tokens {
        let value = expected_throughput(cumulative, n, cost_ratio);
        if value > best_value {
            best = n;
            best_value = value;
        }
    }
    best
}

#[derive(Debug, Clone)]
struct SeqState {
    successes: Vec<f64>,
    trials: Vec<f64>,
    length: usize,
}

/// Each draft position `j` keeps an EMA of its conditional acceptance
/// `c_j = P(position j accepted | positions < j accepted)`; `A_j = prod_{i<=j} c_i`. A round that
/// verified `n` drafts says nothing about positions beyond `n`, so those continue with the last
/// observed conditional acceptance.
///
/// Like V1, a decode batch of several sequences always verifies the full block (concurrent
/// batches have a tiny marginal verify cost per token and need one query length to replay a
/// captured graph); only a lone sequence follows its own length.
#[derive(Debug, Clone)]
pub struct ThroughputController {
    params: VerifyLengthParams,
    seqs: HashMap<u64, SeqState>,
}

impl ThroughputController {
    pub fn new(params: VerifyLengthParams) -> Self {
        Self {
            params,
            seqs: HashMap::new(),
        }
    }

    fn new_state(&self, rule: &ThroughputRule) -> SeqState {
        let max_tokens = self.params.max_tokens();
        SeqState {
            successes: vec![rule.prior_conditional_acceptance * rule.prior_weight; max_tokens],
            trials: vec![rule.prior_weight; max_tokens],
            length: self.params.initial_tokens(),
        }
    }

    fn cumulative_acceptance(state: &SeqState, observed: usize) -> Vec<f64> {
        let conditional: Vec<f64> = state
            .successes
            .iter()
            .zip(&state.trials)
            .map(|(s, t)| s / t)
            .collect();
        let carried = conditional[observed - 1];
        let mut product = 1.0;
        conditional
            .iter()
            .enumerate()
            .map(|(index, &value)| {
                product *= if index < observed { value } else { carried };
                product
            })
            .collect()
    }

    fn update(&self, state: &mut SeqState, rule: &ThroughputRule, drafted: usize, accepted: usize) {
        let max_tokens = self.params.max_tokens();
        let alpha = rule.ema_alpha;
        let observed = drafted.min(max_tokens);
        // Position j is tried only if all earlier drafts were accepted.
        for position in 1..=observed {
            if accepted + 1 < position {
                break;
            }
            let hit = if accepted >= position { 1.0 } else { 0.0 };
            let index = position - 1;
            state.trials[index] = (1.0 - alpha) * state.trials[index] + alpha;
            state.successes[index] = (1.0 - alpha) * state.successes[index] + alpha * hit;
        }
        // A fully accepted round probes one draft further, so the estimate of the next position
        // is observed instead of extrapolated.
        if accepted >= drafted && state.length < max_tokens {
            state.length += 1;
            return;
        }
        let cumulative = Self::cumulative_acceptance(state, observed);
        let ratio = rule.verify_cost_ratio;
        let best = best_verify_length(&cumulative, ratio, self.params.min_tokens(), max_tokens);
        if expected_throughput(&cumulative, best, ratio)
            > (1.0 + rule.switch_margin) * expected_throughput(&cumulative, state.length, ratio)
        {
            state.length = best;
        }
    }
}

#[cfg(test)]
impl ThroughputController {
    /// `A_j` of a sequence after `observed` verified drafts, to check the estimates themselves.
    pub(crate) fn cumulative_of(&self, seq_id: u64, observed: usize) -> Option<Vec<f64>> {
        self.seqs
            .get(&seq_id)
            .map(|state| Self::cumulative_acceptance(state, observed))
    }
}

impl VerifyWidthPolicy for ThroughputController {
    fn max_width(&self) -> usize {
        self.params.max_tokens()
    }

    fn width_for_batch(&self, seq_ids: &[u64]) -> usize {
        match seq_ids {
            [only] => self
                .seqs
                .get(only)
                .map_or(self.params.initial_tokens(), |s| s.length),
            _ => self.params.max_tokens(),
        }
    }

    fn observe_round(&mut self, seq_id: u64, accepted_drafts: usize, verified_drafts: usize) {
        // A forced length never moves, so it keeps no per-sequence state.
        let VerifyLengthRule::Throughput(rule) = self.params.rule() else {
            return;
        };
        if verified_drafts == 0 {
            return;
        }
        let mut state = self
            .seqs
            .remove(&seq_id)
            .unwrap_or_else(|| self.new_state(&rule));
        self.update(&mut state, &rule, verified_drafts, accepted_drafts);
        self.seqs.insert(seq_id, state);
    }

    fn remove_seq(&mut self, seq_id: u64) {
        self.seqs.remove(&seq_id);
    }
}
