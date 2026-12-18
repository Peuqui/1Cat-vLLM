// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for the verify-length policy settings (V1 AdaptiveVerifyConfig).

use super::{ThroughputRule, VerifyLengthConfig, VerifyLengthRule};
use crate::spec_policy::{
    DEFAULT_EMA_ALPHA, DEFAULT_PRIOR_CONDITIONAL_ACCEPTANCE, DEFAULT_PRIOR_WEIGHT,
    DEFAULT_SWITCH_MARGIN,
};

fn config_with_ratio(ratio: f64) -> VerifyLengthConfig {
    VerifyLengthConfig {
        verify_cost_ratio: Some(ratio),
        ..VerifyLengthConfig::default()
    }
}

#[test]
fn defaults_are_the_named_v1_settings() {
    let p = config_with_ratio(0.119).resolve(6).unwrap();
    assert_eq!(
        (p.min_tokens(), p.max_tokens(), p.initial_tokens()),
        (1, 6, 6)
    );
    assert_eq!(
        p.rule(),
        VerifyLengthRule::Throughput(ThroughputRule {
            ema_alpha: DEFAULT_EMA_ALPHA,
            prior_conditional_acceptance: DEFAULT_PRIOR_CONDITIONAL_ACCEPTANCE,
            prior_weight: DEFAULT_PRIOR_WEIGHT,
            verify_cost_ratio: 0.119,
            switch_margin: DEFAULT_SWITCH_MARGIN,
        })
    );
}

#[test]
fn missing_cost_ratio_fails_loudly_unless_forced() {
    let err = VerifyLengthConfig::default().resolve(6).unwrap_err();
    assert!(
        err.to_string().contains("verify_cost_ratio is required"),
        "{err}"
    );
    let forced = VerifyLengthConfig {
        forced_tokens: Some(3),
        ..VerifyLengthConfig::default()
    };
    let p = forced.resolve(6).unwrap();
    assert_eq!(
        (p.rule(), p.initial_tokens()),
        (VerifyLengthRule::Forced(3), 3)
    );
}

#[test]
fn out_of_range_values_are_rejected() {
    let ok = config_with_ratio(0.1);
    let with = |f: fn(&mut VerifyLengthConfig)| {
        let mut c = ok.clone();
        f(&mut c);
        c.resolve(6)
    };
    assert!(with(|c| c.min_tokens = Some(0)).is_err());
    assert!(with(|c| c.min_tokens = Some(7)).is_err());
    assert!(with(|c| c.initial_tokens = Some(7)).is_err());
    assert!(
        with(|c| {
            c.min_tokens = Some(2);
            c.initial_tokens = Some(1);
        })
        .is_err()
    );
    assert!(with(|c| c.forced_tokens = Some(0)).is_err());
    assert!(with(|c| c.ema_alpha = Some(0.0)).is_err());
    assert!(with(|c| c.ema_alpha = Some(1.5)).is_err());
    assert!(with(|c| c.prior_conditional_acceptance = Some(1.0)).is_err());
    assert!(with(|c| c.prior_weight = Some(0.0)).is_err());
    assert!(with(|c| c.switch_margin = Some(-0.1)).is_err());
    assert!(with(|c| c.verify_cost_ratio = Some(0.0)).is_err());
    assert!(with(|c| c.ema_alpha = Some(1.0)).is_ok());
}

#[test]
fn forced_settings_still_validate_every_given_value() {
    let forced = VerifyLengthConfig {
        forced_tokens: Some(3),
        ..VerifyLengthConfig::default()
    };
    let with = |f: fn(&mut VerifyLengthConfig)| {
        let mut c = forced.clone();
        f(&mut c);
        c.resolve(6)
    };
    assert!(with(|c| c.ema_alpha = Some(0.0)).is_err());
    assert!(with(|c| c.prior_conditional_acceptance = Some(1.0)).is_err());
    assert!(with(|c| c.prior_weight = Some(-1.0)).is_err());
    assert!(with(|c| c.switch_margin = Some(-0.1)).is_err());
    assert!(with(|c| c.verify_cost_ratio = Some(0.0)).is_err());
    assert!(with(|c| c.verify_cost_ratio = Some(0.1)).is_ok());
}

#[test]
fn json_settings_reject_unknown_fields() {
    let c: VerifyLengthConfig =
        serde_json::from_str(r#"{"verify_cost_ratio":0.108,"min_tokens":2}"#).unwrap();
    assert_eq!(c.min_tokens, Some(2));
    assert!(serde_json::from_str::<VerifyLengthConfig>(r#"{"verify_cost":0.1}"#).is_err());
}
