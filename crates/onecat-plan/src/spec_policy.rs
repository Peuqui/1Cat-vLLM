// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Verify-length policy of a block drafter: the drafter always draws the full
// block, only the number of drafts the target verifies per round is chosen.

use anyhow::{Result, bail, ensure};

/// Default of `ema_alpha`.
pub(crate) const DEFAULT_EMA_ALPHA: f64 = 0.28;
/// Default of `prior_conditional_acceptance`.
pub(crate) const DEFAULT_PRIOR_CONDITIONAL_ACCEPTANCE: f64 = 0.7;
/// Default of `prior_weight`.
pub(crate) const DEFAULT_PRIOR_WEIGHT: f64 = 2.0;
/// Default of `switch_margin`.
pub(crate) const DEFAULT_SWITCH_MARGIN: f64 = 0.02;

/// How the verify length `n` of one round is chosen: `argmax_n (1 + sum_{j<=n} A_j) /
/// (1 + verify_cost_ratio * n)` over per-position acceptance estimates. These are its constants.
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
    rule: ThroughputRule,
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

    pub fn rule(&self) -> ThroughputRule {
        self.rule
    }
}

/// Settings of the verify-length policy as a model's runner gives them. A runner sets the cost
/// ratio it measured; the others are the constants of the rule with their defaults, settable so
/// that the tests run the rule against a reference value table over them. No user config reaches
/// them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VerifyLengthConfig {
    pub min_tokens: Option<usize>,
    pub initial_tokens: Option<usize>,
    pub ema_alpha: Option<f64>,
    pub prior_conditional_acceptance: Option<f64>,
    pub prior_weight: Option<f64>,
    pub verify_cost_ratio: Option<f64>,
    pub switch_margin: Option<f64>,
}

impl VerifyLengthConfig {
    /// Resolves the settings for a drafter whose full block is `max_tokens` drafts. Fails loudly
    /// on out-of-range values and on a missing `verify_cost_ratio`.
    pub fn resolve(&self, max_tokens: usize) -> Result<VerifyLengthParams> {
        let min_tokens = self.min_tokens.unwrap_or(1);
        ensure!(
            min_tokens >= 1,
            "verify length: min_tokens must be at least 1"
        );
        ensure!(
            min_tokens <= max_tokens,
            "verify length: min_tokens ({min_tokens}) exceeds the draft block ({max_tokens})"
        );
        let initial_tokens = self.initial_tokens.unwrap_or(max_tokens);
        ensure!(
            (min_tokens..=max_tokens).contains(&initial_tokens),
            "verify length: initial_tokens ({initial_tokens}) is outside [{min_tokens}, {max_tokens}]"
        );
        let ema_alpha = self.ema_alpha.unwrap_or(DEFAULT_EMA_ALPHA);
        let prior_conditional_acceptance = self
            .prior_conditional_acceptance
            .unwrap_or(DEFAULT_PRIOR_CONDITIONAL_ACCEPTANCE);
        let prior_weight = self.prior_weight.unwrap_or(DEFAULT_PRIOR_WEIGHT);
        let switch_margin = self.switch_margin.unwrap_or(DEFAULT_SWITCH_MARGIN);
        ensure!(
            ema_alpha > 0.0 && ema_alpha <= 1.0,
            "verify length: ema_alpha ({ema_alpha}) must be in (0, 1]"
        );
        ensure!(
            prior_conditional_acceptance > 0.0 && prior_conditional_acceptance < 1.0,
            "verify length: prior_conditional_acceptance ({prior_conditional_acceptance}) must be in (0, 1)"
        );
        ensure!(
            prior_weight.is_finite() && prior_weight > 0.0,
            "verify length: prior_weight ({prior_weight}) must be finite and positive"
        );
        ensure!(
            switch_margin.is_finite() && switch_margin >= 0.0,
            "verify length: switch_margin ({switch_margin}) must be finite and not negative"
        );
        let Some(verify_cost_ratio) = self.verify_cost_ratio else {
            bail!(
                "verify length: verify_cost_ratio is required: the round cost per verified draft \
                 token relative to the fixed round cost, measured for this model and these GPUs"
            );
        };
        ensure!(
            verify_cost_ratio.is_finite() && verify_cost_ratio > 0.0,
            "verify length: verify_cost_ratio ({verify_cost_ratio}) must be finite and positive"
        );
        Ok(VerifyLengthParams {
            min_tokens,
            max_tokens,
            initial_tokens,
            rule: ThroughputRule {
                ema_alpha,
                prior_conditional_acceptance,
                prior_weight,
                verify_cost_ratio,
                switch_margin,
            },
        })
    }
}
