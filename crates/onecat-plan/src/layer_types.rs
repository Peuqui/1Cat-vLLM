// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Per-layer structure of a model config: attention kind and dense / sparse MLP.

use anyhow::{Result, bail};
use serde_json::Value;

use crate::model_config::{LayerKind, ModelFamily, get_usize};

pub(crate) fn parse_layer_types(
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
                "linear_attention" | "gdn" => LayerKind::LinearAttention,
                "full_attention" | "attention" | "sliding_attention" => LayerKind::FullAttention,
                "qsa" | "qsa_attention" | "sparse_attention" => LayerKind::QsaAttention,
                "mla" | "mla_attention" | "deepseek_sparse_attention" => LayerKind::MlaAttention,
                other => bail!("unknown layer_type '{other}' in config.json"),
            };
            out.push(kind);
        }
        return Ok(out);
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
            ModelFamily::Qwen4Moe => {
                if (i + 1) % interval == 0 {
                    LayerKind::QsaAttention
                } else {
                    LayerKind::LinearAttention
                }
            }
            ModelFamily::DeepseekV41 => LayerKind::MlaAttention,
            ModelFamily::Inkling2 | ModelFamily::Gemma4 => LayerKind::FullAttention,
            ModelFamily::Glm5Next => {
                bail!("Glm5Next config.json without layer_types (KDA / sparse MLA pattern unknown)")
            }
        };
        out.push(kind);
    }
    Ok(out)
}

/// Per layer `true` when its feed-forward block is dense (`mlp_layer_types`, listed by GLM-5.3 for
/// its first layers); empty when the config has no such list.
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
    Ok(kinds.iter().map(|k| k.as_str() == Some("dense")).collect())
}
