// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GLM-5.3 (Glm5Next): the values of `config.json` this runtime supports.
//
// This build supports one variant of the architecture, and a config that describes another one
// would run without a message and compute something else. The values listed here, and the numbers
// whose absence would be filled by a default that differs from the reference's
// (`Glm5NextTextConfig` of transformers), are checked when the config is read.
// A key may be absent only if the reference's default for it is the supported value.
// `mlp_layer_types` is not listed: its parser (`layer_types.rs`) refuses it.

use anyhow::{Result, bail};
use serde_json::Value;

/// The object of `config.json` a key lives in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Section {
    /// `text_config`, or the top level of a flat text-only config.
    Text,
    /// `text_config.linear_attn_config`.
    LinearAttn,
    /// `vision_config`; its rules hold only for a config that has one.
    Vision,
}

/// What a key may hold.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Supported {
    Bool(bool),
    Word(&'static str),
    Int(u64),
    IntOf(&'static [u64]),
    PositiveInt,
    PositiveNumber,
    NumberIn(f64, f64),
    /// A list with one entry per decoder layer, each of them one of these.
    PerLayer(&'static [&'static str]),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Absent {
    /// The reference's default is the supported value.
    Allowed,
    Refused,
}

pub(crate) struct Rule {
    pub(crate) section: Section,
    pub(crate) key: &'static str,
    pub(crate) supported: Supported,
    pub(crate) absent: Absent,
}

const fn required(section: Section, key: &'static str, supported: Supported) -> Rule {
    Rule {
        section,
        key,
        supported,
        absent: Absent::Refused,
    }
}

const fn optional(section: Section, key: &'static str, supported: Supported) -> Rule {
    Rule {
        section,
        key,
        supported,
        absent: Absent::Allowed,
    }
}

use Section::{LinearAttn, Text, Vision};
use Supported::{Bool, Int, IntOf, NumberIn, PerLayer, PositiveInt, PositiveNumber, Word};

/// The supported values. The fixed ones are those of the released model: the KDA head (128), the
/// MLA latent (512), the Hadamard rotation of the indexer (128), its head counts and pool sizes,
/// the short convolution (4 taps) and the range of the KDA gate bound.
pub(crate) const RULES: &[Rule] = &[
    // Sizes and constants of the model; the code's own defaults for them are not the reference's.
    required(Text, "vocab_size", PositiveInt),
    required(Text, "hidden_size", PositiveInt),
    required(Text, "intermediate_size", PositiveInt),
    required(Text, "moe_intermediate_size", PositiveInt),
    required(Text, "num_hidden_layers", PositiveInt),
    required(Text, "num_attention_heads", PositiveInt),
    required(Text, "num_key_value_heads", PositiveInt),
    required(Text, "n_routed_experts", PositiveInt),
    required(Text, "n_shared_experts", PositiveInt),
    optional(Text, "num_experts_per_tok", PositiveInt),
    required(Text, "max_position_embeddings", PositiveInt),
    required(Text, "rms_norm_eps", PositiveNumber),
    required(Text, "hc_eps", PositiveNumber),
    required(Text, "hc_sinkhorn_iters", PositiveInt),
    required(Text, "routed_scaling_factor", PositiveNumber),
    required(Text, "swiglu_limit", PositiveNumber),
    required(Text, "q_lora_rank", PositiveInt),
    required(Text, "kv_lora_rank", Int(512)),
    required(Text, "qk_nope_head_dim", PositiveInt),
    required(Text, "v_head_dim", PositiveInt),
    required(Text, "index_topk", PositiveInt),
    required(Text, "index_head_dim", Int(128)),
    required(Text, "index_n_heads", IntOf(&[4, 8, 32])),
    required(Text, "index_kpool", IntOf(&[2, 4])),
    required(
        Text,
        "layer_types",
        PerLayer(&["linear_attention", "deepseek_sparse_attention"]),
    ),
    required(LinearAttn, "num_heads", PositiveInt),
    required(LinearAttn, "head_dim", Int(128)),
    required(LinearAttn, "short_conv_kernel_size", Int(4)),
    required(LinearAttn, "gate_lower_bound", NumberIn(-5.4, 0.0)),
    // Properties of the architecture the code presupposes without reading them.
    optional(Text, "indexer_types", PerLayer(&["full"])),
    optional(Text, "index_kpool_always_select_tail", Bool(true)),
    optional(Text, "index_kpool_compress", Bool(true)),
    optional(Text, "n_group", Int(1)),
    optional(Text, "topk_group", Int(1)),
    optional(Text, "scoring_func", Word("sigmoid")),
    optional(Text, "attention_bias", Bool(false)),
    optional(Text, "hidden_act", Word("silu")),
    optional(Text, "qk_rope_head_dim", Int(0)),
    optional(Text, "hc_mult", Int(4)),
    optional(Text, "mhc", Bool(true)),
    optional(Text, "mla_use_nope", Bool(true)),
    optional(Text, "tie_word_embeddings", Bool(false)),
    optional(Vision, "hidden_act", Word("silu")),
    optional(Vision, "attention_bias", Bool(true)),
    optional(Vision, "in_channels", Int(3)),
];

impl Section {
    fn prefix(self) -> &'static str {
        match self {
            Self::Text => "",
            Self::LinearAttn => "linear_attn_config.",
            Self::Vision => "vision_config.",
        }
    }
}

impl Supported {
    fn holds(self, value: &Value, layers: usize) -> bool {
        match self {
            Bool(b) => value.as_bool() == Some(b),
            Word(s) => value.as_str() == Some(s),
            Int(n) => value.as_u64() == Some(n),
            IntOf(set) => value.as_u64().is_some_and(|v| set.contains(&v)),
            PositiveInt => value.as_u64().is_some_and(|v| v > 0),
            PositiveNumber => value.as_f64().is_some_and(|v| v > 0.0),
            NumberIn(low, high) => value.as_f64().is_some_and(|v| v >= low && v <= high),
            PerLayer(set) => value.as_array().is_some_and(|list| {
                list.len() == layers
                    && list
                        .iter()
                        .all(|v| v.as_str().is_some_and(|s| set.contains(&s)))
            }),
        }
    }

    fn describe(self, layers: usize) -> String {
        match self {
            Bool(b) => b.to_string(),
            Word(s) => format!("\"{s}\""),
            Int(n) => n.to_string(),
            IntOf(set) => format!("one of {set:?}"),
            PositiveInt => "a positive integer".to_string(),
            PositiveNumber => "a positive number".to_string(),
            NumberIn(low, high) => format!("a number from {low} to {high}"),
            PerLayer(set) => format!("a list of {layers} entries, each one of {set:?}"),
        }
    }
}

/// The value of `key`; `null` states nothing, like an absent key.
fn stated<'a>(obj: Option<&'a Value>, key: &str) -> Option<&'a Value> {
    obj.and_then(|o| o.get(key)).filter(|v| !v.is_null())
}

fn refuse(key: &str, found: &str, supported: &str) -> Result<()> {
    bail!("Glm5Next config.json: '{key}' is {found}, supported: {supported}")
}

/// Refuses a GLM-5.3 config that states, or leaves to a default, a value this runtime does not
/// support. The error names the key, the value found and the supported one.
pub(crate) fn check_glm_config(root: &Value, text: &Value) -> Result<()> {
    let layers = stated(Some(text), "num_hidden_layers")
        .and_then(Value::as_u64)
        .map_or(0, |v| v as usize);
    let linear_attn = stated(Some(text), "linear_attn_config");
    let vision = stated(Some(root), "vision_config");
    for rule in RULES {
        let section = match rule.section {
            Text => Some(text),
            LinearAttn => linear_attn,
            Vision if vision.is_none() => continue,
            Vision => vision,
        };
        let value = stated(section, rule.key);
        let holds = match value {
            Some(v) => rule.supported.holds(v, layers),
            None => rule.absent == Absent::Allowed,
        };
        if !holds {
            refuse(
                &format!("{}{}", rule.section.prefix(), rule.key),
                &value.map_or_else(|| "missing".to_string(), Value::to_string),
                &rule.supported.describe(layers),
            )?;
        }
    }
    check_relations(root, text)
}

/// The values that are supported only in relation to another one.
fn check_relations(root: &Value, text: &Value) -> Result<()> {
    let number = |key: &str| stated(Some(text), key).and_then(Value::as_u64);
    let equal = |key: &str, wanted: Option<u64>, meaning: &str| match stated(Some(text), key) {
        Some(found) if found.as_u64() != wanted => refuse(
            key,
            &found.to_string(),
            &format!("{} ({meaning})", wanted.unwrap_or(0)),
        ),
        _ => Ok(()),
    };
    equal(
        "num_key_value_heads",
        number("num_attention_heads"),
        "num_attention_heads",
    )?;
    equal(
        "qk_head_dim",
        number("qk_nope_head_dim"),
        "qk_nope_head_dim, without RoPE",
    )?;
    // The shared experts are one block of this width.
    let shared_width = match number("moe_intermediate_size").zip(number("n_shared_experts")) {
        Some((size, count)) => match size.checked_mul(count) {
            Some(width) => Some(width),
            None => {
                return refuse(
                    "n_shared_experts",
                    &count.to_string(),
                    &format!("a count whose product with moe_intermediate_size ({size}) fits"),
                );
            }
        },
        None => None,
    };
    equal(
        "shared_expert_intermediate_size",
        shared_width,
        "n_shared_experts x moe_intermediate_size",
    )?;
    // Keys the loader reads in place of checked ones: they must not say something else.
    equal(
        "num_experts",
        number("n_routed_experts"),
        "n_routed_experts",
    )?;
    equal("unpadded_vocab_size", number("vocab_size"), "vocab_size")?;
    if number("num_experts_per_tok").is_none() {
        equal("top_k", Some(8), "the default of num_experts_per_tok")?;
    }
    if let Some((topk, pool)) = number("index_topk").zip(number("index_kpool"))
        && !topk.is_multiple_of(pool)
    {
        refuse(
            "index_topk",
            &topk.to_string(),
            &format!("a multiple of index_kpool ({pool})"),
        )?;
    }
    // A top level `tie_word_embeddings` counts like the one of `text_config`.
    if let Some(tied) = stated(Some(root), "tie_word_embeddings")
        && tied.as_bool() != Some(false)
    {
        refuse("tie_word_embeddings", &tied.to_string(), "false")?;
    }
    // Without `indexer_types` the reference derives them from the pattern, or else from the
    // frequency.
    if stated(Some(text), "indexer_types").is_none() {
        if let Some(pattern) = stated(Some(text), "index_topk_pattern") {
            if !pattern
                .as_str()
                .is_some_and(|p| p.chars().all(|c| c == 'F'))
            {
                refuse(
                    "index_topk_pattern",
                    &pattern.to_string(),
                    "only \"F\" (every layer full)",
                )?;
            }
        } else if let Some(freq) = stated(Some(text), "index_topk_freq")
            && freq.as_u64().is_none_or(|f| f > 1)
        {
            refuse("index_topk_freq", &freq.to_string(), "1 (every layer full)")?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "glm_config_check_tests.rs"]
mod tests;
