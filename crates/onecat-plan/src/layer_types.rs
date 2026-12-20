// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Per-layer structure of a model config: attention kind and dense / sparse MLP.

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
                "mla" | "mla_attention" | "deepseek_sparse_attention" => LayerKind::MlaAttention,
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
    let mut out = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let kind = match family {
            ModelFamily::Qwen35Dense if is_hybrid_qwen35 => {
                if (i + 1) % interval == 0 {
                    LayerKind::FullAttention
                } else {
                    LayerKind::LinearAttention
                }
            }
            ModelFamily::Qwen35Dense => LayerKind::FullAttention,
            ModelFamily::Qwen4Moe | ModelFamily::Mistral5 => {
                if (i + 1) % interval == 0 {
                    LayerKind::QsaAttention
                } else {
                    LayerKind::LinearAttention
                }
            }
            ModelFamily::DeepseekV41 => LayerKind::MlaAttention,
            ModelFamily::Inkling2 | ModelFamily::Gemma4 | ModelFamily::MuseGlimmer => {
                LayerKind::FullAttention
            }
            ModelFamily::Glm5Next => {
                bail!("Glm5Next config.json without layer_types (KDA / sparse MLA pattern unknown)")
            }
        };
        out.push(kind);
    }
    Ok(out)
}

/// Per layer `true` when its feed-forward block is dense (`mlp_layer_types`, listed by GLM-5.3 for
/// its first layers); empty when the config has no such list. The list names a layer `dense` or
/// `sparse` (routed experts), as `pack_glm5` reads it; any other entry is an error, never a
/// guessed kind.
pub(crate) fn parse_dense_mlp_layers(text: &Value, num_layers: usize) -> Result<Vec<bool>> {
    let Some(kinds) = text.get("mlp_layer_types").and_then(|v| v.as_array()) else {
        return Ok(Vec::new());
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
