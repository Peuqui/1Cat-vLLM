// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Per-layer structure of a model config: attention kind and dense / sparse MLP.

use anyhow::{Result, bail};
use serde_json::Value;

use crate::model_config::{LayerKind, ModelFamily, get_usize};

pub(crate) fn parse_layer_types(
    root: &Value,
    text: &Value,
    num_layers: usize,
    family: ModelFamily,
    is_hybrid_qwen35: bool,
) -> Result<Vec<LayerKind>> {
    if let Some(arr) = text.get("layer_types").and_then(|v| v.as_array()) {
        if arr.len() != num_layers {
            bail!(
                "layer_types length {} does not match num_hidden_layers {}",
                arr.len(),
                num_layers
            );
        }
        let mut out = Vec::with_capacity(num_layers);
        for item in arr {
            let s = item.as_str().unwrap_or("full_attention");
            let kind = match s {
                "linear_attention" if family == ModelFamily::Glm5Next => LayerKind::KdaAttention,
                "linear_attention" | "gdn" | "gdp" => LayerKind::LinearAttention,
                "full_attention" | "attention" | "sliding_attention" => LayerKind::FullAttention,
                "qsa" | "qsa_attention" | "sparse_attention" | "dsa" | "dsa_attention" => {
                    LayerKind::QsaAttention
                }
                "deepseek_sparse_attention" if family == ModelFamily::Glm5Next => {
                    LayerKind::MlaAttention
                }
                "mla" | "mla_attention" | "indexed_attention" => LayerKind::MlaAttention,
                "moe_ffn" | "moe" => LayerKind::MoeFfn,
                "dense_ffn" | "ffn" | "mlp" => LayerKind::DenseFfn,
                other => bail!("unknown layer_type '{other}' in config.json"),
            };
            out.push(kind);
        }
        return Ok(out);
    }

    if family == ModelFamily::Mistral5
        && let Some(pat) = text
            .get("hybrid_layer_pattern")
            .or_else(|| root.get("hybrid_layer_pattern"))
            .and_then(Value::as_str)
        && !pat.is_empty()
    {
        return crate::mistral5_config::parse_hybrid_layer_pattern(pat, num_layers);
    }

    let interval = get_usize(text, "full_attention_interval", 4).max(1);
    Ok((0..num_layers)
        .map(|i| match (family, (i + 1).is_multiple_of(interval)) {
            (ModelFamily::Qwen35Dense, false) if is_hybrid_qwen35 => LayerKind::LinearAttention,
            (ModelFamily::Qwen4Moe | ModelFamily::Mistral5, true) => LayerKind::QsaAttention,
            (ModelFamily::Qwen4Moe | ModelFamily::Mistral5, false) => LayerKind::LinearAttention,
            (ModelFamily::DeepseekV41 | ModelFamily::GlmLoop, _) => LayerKind::MlaAttention,
            _ => LayerKind::FullAttention,
        })
        .collect())
}

/// Per layer `true` when its feed-forward block is dense (`mlp_layer_types` of GLM-5.3, whose first
/// layers are). The list names every layer `dense` or `sparse` (routed experts); a missing list or
/// any other entry is an error, never a guessed kind.
pub(crate) fn parse_dense_mlp_layers(text: &Value, num_layers: usize) -> Result<Vec<bool>> {
    let Some(kinds) = text.get("mlp_layer_types").and_then(|v| v.as_array()) else {
        bail!("config.json lists no mlp_layer_types: the kind of no layer is known");
    };
    if kinds.len() != num_layers {
        bail!(
            "mlp_layer_types length {} does not match num_hidden_layers {num_layers}",
            kinds.len()
        );
    }
    kinds
        .iter()
        .enumerate()
        .map(|(layer, kind)| match kind.as_str() {
            Some("dense") => Ok(true),
            Some("sparse") => Ok(false),
            _ => bail!(
                "mlp_layer_types names layer {layer} {kind}, which is neither \"dense\" nor \"sparse\""
            ),
        })
        .collect()
}
