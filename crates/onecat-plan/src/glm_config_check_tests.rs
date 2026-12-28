// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The values of a GLM-5.3 config.json that are refused, and those that are taken.

use std::fs;
use std::path::PathBuf;

use serde_json::{Value, json};

use super::{Absent, RULES};
use crate::fixtures::{glm_config_json, glm_vision_config_json};
use crate::model_config::{ModelConfig, ModelFamily};

/// Per key: the object holding it, a value that is refused and what the error names as supported.
/// `""` is `text_config`.
fn refused_values() -> Vec<(&'static str, &'static str, Value, &'static str)> {
    let shared: Vec<&str> = (0..45)
        .map(|i| if i == 3 { "shared" } else { "full" })
        .collect();
    let attention: Vec<&str> = (0..45).map(|_| "full_attention").collect();
    let positive = "a positive integer";
    let number = "a positive number";
    vec![
        ("", "vocab_size", json!(0), positive),
        ("", "hidden_size", json!(4096.5), positive),
        ("", "intermediate_size", json!("12288"), positive),
        ("", "moe_intermediate_size", json!(0), positive),
        ("", "num_hidden_layers", json!(0), positive),
        ("", "num_attention_heads", json!(0), positive),
        ("", "num_key_value_heads", json!(0), positive),
        ("", "n_routed_experts", json!(-1), positive),
        ("", "n_shared_experts", json!(0), positive),
        ("", "num_experts_per_tok", json!(0), positive),
        ("", "max_position_embeddings", json!(0), positive),
        ("", "rms_norm_eps", json!(0.0), number),
        ("", "hc_eps", json!("1e-6"), number),
        ("", "hc_sinkhorn_iters", json!(0), positive),
        ("", "routed_scaling_factor", json!(0.0), number),
        ("", "swiglu_limit", json!(0.0), number),
        ("", "q_lora_rank", json!(0), positive),
        ("", "kv_lora_rank", json!(256), "512"),
        ("", "qk_nope_head_dim", json!(0), positive),
        ("", "v_head_dim", json!(0), positive),
        ("", "index_topk", json!(0), positive),
        ("", "index_head_dim", json!(64), "128"),
        ("", "index_n_heads", json!(16), "one of [4, 8, 32]"),
        ("", "index_kpool", json!(16), "one of [2, 4]"),
        ("", "layer_types", json!(attention), "linear_attention"),
        ("linear_attn_config", "num_heads", json!(0), positive),
        ("linear_attn_config", "head_dim", json!(64), "128"),
        (
            "linear_attn_config",
            "short_conv_kernel_size",
            json!(3),
            "4",
        ),
        (
            "linear_attn_config",
            "gate_lower_bound",
            json!(-6.0),
            "-5.4",
        ),
        ("", "indexer_types", json!(shared), "full"),
        ("", "index_kpool_always_select_tail", json!(false), "true"),
        ("", "index_kpool_compress", json!(false), "true"),
        ("", "n_group", json!(8), "1"),
        ("", "topk_group", json!(2), "1"),
        ("", "scoring_func", json!("softmax"), "\"sigmoid\""),
        ("", "attention_bias", json!(true), "false"),
        ("", "hidden_act", json!("gelu"), "\"silu\""),
        ("", "qk_rope_head_dim", json!(64), "0"),
        ("", "hc_mult", json!(2), "4"),
        ("", "mhc", json!(false), "true"),
        ("", "mla_use_nope", json!(false), "true"),
        ("", "tie_word_embeddings", json!(true), "false"),
        ("vision_config", "hidden_act", json!("gelu"), "\"silu\""),
        ("vision_config", "attention_bias", json!(false), "true"),
        ("vision_config", "in_channels", json!(1), "3"),
    ]
}

/// The config of the real checkpoint with its vision tower.
fn base() -> Value {
    let mut root = glm_config_json();
    root["vision_config"] = glm_vision_config_json();
    root
}

/// The object of `root` that `section` names.
fn object<'a>(root: &'a mut Value, section: &str) -> &'a mut serde_json::Map<String, Value> {
    let value = match section {
        "" => &mut root["text_config"],
        "linear_attn_config" => &mut root["text_config"]["linear_attn_config"],
        other => &mut root[other],
    };
    value.as_object_mut().unwrap()
}

fn error_of(root: &Value) -> String {
    match ModelConfig::from_json_value(root) {
        Ok(_) => "accepted".to_string(),
        Err(e) => format!("{e:#}"),
    }
}

fn path_of(section: &str, key: &str) -> String {
    if section.is_empty() {
        key.to_string()
    } else {
        format!("{section}.{key}")
    }
}

#[test]
fn the_config_of_the_checkpoint_is_taken() {
    let cfg = ModelConfig::from_json_value(&base()).unwrap();
    assert_eq!(cfg.family, ModelFamily::Glm5Next);
    // The reference's `qk_head_dim`: the NoPE width.
    assert_eq!(cfg.head_dim, 256);
}

#[test]
fn every_unsupported_value_is_refused_with_key_found_and_supported() {
    let mut wrong = Vec::new();
    for (section, key, bad, supported) in refused_values() {
        let mut root = base();
        object(&mut root, section).insert(key.to_string(), bad.clone());
        let error = error_of(&root);
        let named = format!("'{}' is {bad}", path_of(section, key));
        if !(error.contains(&named) && error.contains("supported: ") && error.contains(supported)) {
            wrong.push(format!("{}: {error}", path_of(section, key)));
        }
    }
    assert!(wrong.is_empty(), "{} keys: {wrong:#?}", wrong.len());
}

#[test]
fn a_missing_key_without_a_supported_default_is_refused() {
    let required = [
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "moe_intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "n_routed_experts",
        "n_shared_experts",
        "max_position_embeddings",
        "rms_norm_eps",
        "hc_eps",
        "hc_sinkhorn_iters",
        "routed_scaling_factor",
        "swiglu_limit",
        "q_lora_rank",
        "kv_lora_rank",
        "qk_nope_head_dim",
        "v_head_dim",
        "index_topk",
        "index_head_dim",
        "index_n_heads",
        "index_kpool",
        "layer_types",
        "linear_attn_config.num_heads",
        "linear_attn_config.head_dim",
        "linear_attn_config.short_conv_kernel_size",
        "linear_attn_config.gate_lower_bound",
    ];
    let mut wrong = Vec::new();
    for path in required {
        let (section, key) = path.rsplit_once('.').unwrap_or(("", path));
        for null in [false, true] {
            let mut root = base();
            if null {
                object(&mut root, section).insert(key.to_string(), Value::Null);
            } else {
                object(&mut root, section).remove(key);
            }
            let error = error_of(&root);
            if !error.contains(&format!("'{path}' is missing")) {
                wrong.push(format!("{path} (null: {null}): {error}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    // The list above is the whole table's.
    let refused = RULES.iter().filter(|r| r.absent == Absent::Refused).count();
    assert_eq!(refused, required.len());
}

#[test]
fn a_key_whose_reference_default_is_supported_may_be_absent() {
    let mut root = base();
    for rule in RULES.iter().filter(|r| r.absent == Absent::Allowed) {
        let section = rule.section.prefix().trim_end_matches('.');
        object(&mut root, section).remove(rule.key);
    }
    ModelConfig::from_json_value(&root).unwrap();
}

#[test]
fn every_rule_of_the_table_has_a_refused_value() {
    let cases = refused_values();
    assert_eq!(cases.len(), RULES.len());
    for rule in RULES {
        let section = rule.section.prefix().trim_end_matches('.');
        assert!(
            cases.iter().any(|c| c.0 == section && c.1 == rule.key),
            "no case for {section} {}",
            rule.key
        );
    }
}

#[test]
fn values_that_contradict_each_other_are_refused() {
    let cases: [(&str, Value, &str); 8] = [
        ("num_experts", json!(64), "288 (n_routed_experts)"),
        ("unpadded_vocab_size", json!(151552), "154880 (vocab_size)"),
        ("num_key_value_heads", json!(8), "64 (num_attention_heads)"),
        ("qk_head_dim", json!(320), "256 (qk_nope_head_dim"),
        (
            "shared_expert_intermediate_size",
            json!(512),
            "2048 (n_shared",
        ),
        ("index_topk", json!(2046), "multiple of index_kpool (4)"),
        ("index_topk_freq", json!(2), "1 (every layer full)"),
        ("index_topk_pattern", json!("FSFS"), "only \"F\""),
    ];
    for (key, bad, supported) in cases {
        let mut root = base();
        object(&mut root, "").insert(key.to_string(), bad.clone());
        let error = error_of(&root);
        assert!(
            error.contains(&format!("'{key}' is {bad}")) && error.contains(supported),
            "{key}: {error}"
        );
    }
    let mut root = base();
    root["tie_word_embeddings"] = json!(true);
    assert!(error_of(&root).contains("'tie_word_embeddings' is true"));
    // `top_k` stands in for a missing `num_experts_per_tok`; beside it, it is not read.
    let mut root = base();
    object(&mut root, "").insert("top_k".to_string(), json!(50));
    ModelConfig::from_json_value(&root).unwrap();
    object(&mut root, "").remove("num_experts_per_tok");
    assert!(error_of(&root).contains("'top_k' is 50"));
}

#[test]
fn a_shared_expert_width_that_overflows_is_refused() {
    let mut root = base();
    object(&mut root, "").insert("n_shared_experts".to_string(), json!(u64::MAX / 2));
    let error = error_of(&root);
    assert!(
        error.contains(&format!("'n_shared_experts' is {}", u64::MAX / 2))
            && error.contains("moe_intermediate_size (2048) fits"),
        "{error}"
    );
}

/// The reference reads `index_topk_pattern` before `index_topk_freq`.
#[test]
fn a_pattern_of_full_layers_outweighs_the_frequency() {
    let mut root = base();
    let text = object(&mut root, "");
    text.remove("indexer_types");
    text.insert("index_topk_pattern".to_string(), json!("FFFF"));
    text.insert("index_topk_freq".to_string(), json!(2));
    ModelConfig::from_json_value(&root).unwrap();
}

#[test]
fn a_flat_text_only_config_is_checked_too() {
    let mut flat = glm_config_json()["text_config"].clone();
    flat["architectures"] = json!(["Glm5NextForCausalLM"]);
    ModelConfig::from_json_value(&flat).unwrap();
    flat["n_group"] = json!(4);
    assert!(error_of(&flat).contains("'n_group' is 4"));
}

/// The lines that read these keys serve other families too: their configs keep their values and
/// their defaults.
#[test]
fn another_family_is_not_held_to_the_table() {
    let cfg = ModelConfig::from_json_value(&json!({
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "num_hidden_layers": 4, "n_routed_experts": 8, "head_dim": 512,
        "qk_nope_head_dim": 64, "n_group": 8, "topk_group": 4, "hidden_act": "gelu",
        "attention_bias": true, "index_head_dim": 64
    }))
    .unwrap();
    assert_eq!(cfg.family, ModelFamily::DeepseekV41);
    assert_eq!(cfg.head_dim, 512);
    assert_eq!(cfg.rms_norm_eps, 1e-6);
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str, config: &Value) -> Self {
        let dir = std::env::temp_dir().join(format!("glm-config-{}-{tag}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), config.to_string()).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Without an end token the loader would take Qwen's ids.
#[test]
fn a_config_without_any_end_token_is_refused() {
    let mut root = glm_config_json();
    object(&mut root, "").remove("eos_token_id");
    let dir = TempDir::new("eos", &root);
    let error = match ModelConfig::from_model_dir(&dir.0) {
        Ok(cfg) => format!("accepted with {:?}", cfg.eos_token_ids),
        Err(e) => e.to_string(),
    };
    assert!(error.contains("'eos_token_id' is missing"), "{error}");
    fs::write(
        dir.0.join("generation_config.json"),
        r#"{"eos_token_id": [154820]}"#,
    )
    .unwrap();
    let cfg = ModelConfig::from_model_dir(&dir.0).unwrap();
    assert_eq!(cfg.eos_token_ids, [154820]);
}
