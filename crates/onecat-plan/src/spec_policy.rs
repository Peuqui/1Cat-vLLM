// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Verify-length policy of a block drafter: the drafter always draws the full
// block, only the number of drafts the target verifies per round is chosen.

use anyhow::{Result, bail, ensure};
use serde::Deserialize;

/// V1 default of `ema_alpha` (`AdaptiveVerifyConfig`).
pub(crate) const DEFAULT_EMA_ALPHA: f64 = 0.28;
/// V1 default of `prior_conditional_acceptance`.
pub(crate) const DEFAULT_PRIOR_CONDITIONAL_ACCEPTANCE: f64 = 0.7;
/// V1 default of `prior_weight`.
pub(crate) const DEFAULT_PRIOR_WEIGHT: f64 = 2.0;
/// V1 default of `switch_margin`.
pub(crate) const DEFAULT_SWITCH_MARGIN: f64 = 0.02;

/// How the verify length `n` of one round is chosen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VerifyLengthRule {
    /// Calibration: a single sequence always verifies this many drafts.
    Forced(usize),
    /// `argmax_n (1 + sum_{j<=n} A_j) / (1 + verify_cost_ratio * n)` over per-position
    /// acceptance estimates.
    Throughput(ThroughputRule),
}

/// Constants of the throughput rule.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThroughputRule {
    /// EMA weight of the newest round per draft position, in `(0, 1]`.
    pub ema_alpha: f64,
    /// Conditional acceptance each position starts from, in `(0, 1)`.
    pub prior_conditional_acceptance: f64,
    /// Weight of that prior in rounds, `> 0`.
    pub prior_weight: f64,
    /// Round cost per verified draft token relative to the fixed round cost, measured for the
    /// model and the cards; it has no default.
    pub verify_cost_ratio: f64,
    /// A new length is taken only when it beats the current one by more than this fraction.
    pub switch_margin: f64,
}

/// Resolved verify-length policy: bounds plus the rule. Built only by
/// [`VerifyLengthConfig::resolve`], so its numbers are consistent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VerifyLengthParams {
    min_tokens: usize,
    max_tokens: usize,
    initial_tokens: usize,
    rule: VerifyLengthRule,
}

impl VerifyLengthParams {
    /// Shortest verify length (drafts per round).
    pub fn min_tokens(&self) -> usize {
        self.min_tokens
    }

    /// Longest verify length: the full draft block.
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Length of a sequence that has not finished a round yet.
    pub fn initial_tokens(&self) -> usize {
        self.initial_tokens
    }

    pub fn rule(&self) -> VerifyLengthRule {
        self.rule
    }
}

/// User-facing settings of the verify-length policy (all but the cost ratio have defaults).
#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct VerifyLengthConfig {
    pub min_tokens: Option<usize>,
    pub initial_tokens: Option<usize>,
    pub forced_tokens: Option<usize>,
    pub ema_alpha: Option<f64>,
    pub prior_conditional_acceptance: Option<f64>,
    pub prior_weight: Option<f64>,
    pub verify_cost_ratio: Option<f64>,
    pub switch_margin: Option<f64>,
}

impl VerifyLengthConfig {
    /// Resolves the settings for a drafter whose full block is `max_tokens` drafts. Fails loudly
    /// on out-of-range values and, unless `forced_tokens` is set, on a missing `verify_cost_ratio`.
    pub fn resolve(&self, max_tokens: usize) -> Result<VerifyLengthParams> {
        let min_tokens = self.min_tokens.unwrap_or(1);
        ensure!(
            min_tokens >= 1,
            "adaptive_verify.min_tokens must be at least 1"
        );
        ensure!(
            min_tokens <= max_tokens,
            "adaptive_verify.min_tokens ({min_tokens}) exceeds the draft block ({max_tokens})"
        );
        let initial_tokens = self.initial_tokens.unwrap_or(max_tokens);
        for (name, value) in [
            ("initial_tokens", Some(initial_tokens)),
            ("forced_tokens", self.forced_tokens),
        ] {
            if let Some(value) = value {
                ensure!(
                    (min_tokens..=max_tokens).contains(&value),
                    "adaptive_verify.{name} ({value}) is outside [{min_tokens}, {max_tokens}]"
                );
            }
        }
        let ema_alpha = self.ema_alpha.unwrap_or(DEFAULT_EMA_ALPHA);
        let prior_conditional_acceptance = self
            .prior_conditional_acceptance
            .unwrap_or(DEFAULT_PRIOR_CONDITIONAL_ACCEPTANCE);
        let prior_weight = self.prior_weight.unwrap_or(DEFAULT_PRIOR_WEIGHT);
        let switch_margin = self.switch_margin.unwrap_or(DEFAULT_SWITCH_MARGIN);
        ensure!(
            ema_alpha > 0.0 && ema_alpha <= 1.0,
            "adaptive_verify.ema_alpha ({ema_alpha}) must be in (0, 1]"
        );
        ensure!(
            prior_conditional_acceptance > 0.0 && prior_conditional_acceptance < 1.0,
            "adaptive_verify.prior_conditional_acceptance ({prior_conditional_acceptance}) must be in (0, 1)"
        );
        ensure!(
            prior_weight > 0.0,
            "adaptive_verify.prior_weight ({prior_weight}) must be positive"
        );
        ensure!(
            switch_margin >= 0.0,
            "adaptive_verify.switch_margin ({switch_margin}) must not be negative"
        );
        if let Some(ratio) = self.verify_cost_ratio {
            ensure!(
                ratio > 0.0,
                "adaptive_verify.verify_cost_ratio ({ratio}) must be positive"
            );
        }
        if let Some(forced) = self.forced_tokens {
            return Ok(VerifyLengthParams {
                min_tokens,
                max_tokens,
                initial_tokens: forced,
                rule: VerifyLengthRule::Forced(forced),
            });
        }
        let Some(verify_cost_ratio) = self.verify_cost_ratio else {
            bail!(
                "adaptive_verify.verify_cost_ratio is required: the round cost per verified draft \
                 token relative to the fixed round cost, measured for this model and these GPUs"
            );
        };
        Ok(VerifyLengthParams {
            min_tokens,
            max_tokens,
            initial_tokens,
            rule: VerifyLengthRule::Throughput(ThroughputRule {
                ema_alpha,
                prior_conditional_acceptance,
                prior_weight,
                verify_cost_ratio,
                switch_margin,
            }),
        })
    }
}
