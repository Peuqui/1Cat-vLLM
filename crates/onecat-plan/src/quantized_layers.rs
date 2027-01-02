// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Per-module weight formats of a mixed-precision checkpoint
// (`quantization_config.quantized_layers` of `config.json`).
//
// GLM-5.3-Flash mixes NVFP4 experts, MXFP8 and block-128 FP8 linears and BF16 tensors in one
// checkpoint, and a pack holds each tensor in its own format. The planner sizes the stage weights
// from these formats, so a packer must read the same ones. The other model
// families describe their weights with the single `ModelConfig::quant_scheme`; their configs are
// not parsed here (they are neither mixed per module nor sized per tensor).

use std::collections::BTreeMap;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Source prefix of the text model's modules in the GLM-5.3 checkpoint.
pub(crate) const TEXT_MODEL_PREFIX: &str = "model.language_model";
/// Source name of the LM head module.
pub(crate) const LM_HEAD_MODULE: &str = "lm_head";

/// Values along K per MXFP8 scale (`weight_block_size` `[1, 32]`).
pub const MXFP8_BLOCK_K: usize = 32;
/// Edge of a block-128 FP8 scale block (`weight_block_size` `[128, 128]`), rows and columns.
pub const FP8_BLOCK: usize = 128;

/// Weight format of one linear module (or of the routed experts of a layer) in the packed model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinearFormat {
    /// Not listed in `quantized_layers`: a BF16 tensor, packed as FP16.
    Fp16,
    /// `MXFP8`, `weight_block_size` `[1, 32]`: FP8 weight, one scale per 1 x 32 values.
    Mxfp8,
    /// `FP8_PB_WO`, `weight_block_size` `[128, 128]`: FP8 weight, one scale per 128 x 128 values.
    Fp8Block128,
    /// `NVFP4`, `group_size` 16: FP4 weight, one FP8 scale per 16 values.
    Nvfp4,
}

/// The formats a checkpoint lists for the modules of its text model and LM head.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantizedLayers(BTreeMap<String, LinearFormat>);

impl QuantizedLayers {
    /// Reads `quantization_config.quantized_layers` (top level or `text_config`). Only the text
    /// model's decoder layers below `num_layers` and the LM head are kept: the vision tower and
    /// the MTP layer are not part of the packed stages. An unknown `quant_algo` or block size of a
    /// kept module is an error, not a guess.
    pub(crate) fn parse(root: &Value, text: &Value, num_layers: usize) -> Result<Self> {
        let listed = root
            .get("quantization_config")
            .or_else(|| text.get("quantization_config"))
            .and_then(|qc| qc.get("quantized_layers"))
            .and_then(Value::as_object);
        let mut formats = BTreeMap::new();
        for (module, spec) in listed.into_iter().flatten() {
            if is_packed_module(module, num_layers) {
                formats.insert(module.clone(), parse_format(module, spec)?);
            }
        }
        Ok(Self(formats))
    }

    /// Format of `module`; a module the checkpoint does not list is BF16 (packed as FP16).
    pub fn format_of(&self, module: &str) -> LinearFormat {
        self.0.get(module).copied().unwrap_or(LinearFormat::Fp16)
    }
}

/// True for `lm_head` and the modules of `model.language_model.layers.<i>` with `i < num_layers`.
fn is_packed_module(module: &str, num_layers: usize) -> bool {
    if module == LM_HEAD_MODULE {
        return true;
    }
    module
        .strip_prefix(TEXT_MODEL_PREFIX)
        .and_then(|rest| rest.strip_prefix(".layers."))
        .and_then(|rest| rest.split('.').next())
        .and_then(|index| index.parse::<usize>().ok())
        .is_some_and(|layer| layer < num_layers)
}

fn parse_format(module: &str, spec: &Value) -> Result<LinearFormat> {
    let algo = spec.get("quant_algo").and_then(Value::as_str).unwrap_or("");
    let block: Option<Vec<u64>> = spec
        .get("weight_block_size")
        .and_then(Value::as_array)
        .map(|sizes| sizes.iter().filter_map(Value::as_u64).collect());
    let group_size = spec.get("group_size").and_then(Value::as_u64);
    match (algo, block.as_deref(), group_size) {
        ("MXFP8", Some([1, 32]), _) | ("MXFP8", None, Some(32)) => Ok(LinearFormat::Mxfp8),
        ("FP8_PB_WO", Some([128, 128]), _) => Ok(LinearFormat::Fp8Block128),
        ("NVFP4", None, Some(16)) => Ok(LinearFormat::Nvfp4),
        _ => bail!(
            "'{module}': unsupported quantization {spec} (known: MXFP8 [1, 32] or group_size 32, \
             FP8_PB_WO [128, 128], NVFP4 group_size 16)"
        ),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn parse(listed: Value, num_layers: usize) -> Result<QuantizedLayers> {
        let root = json!({"quantization_config": {"quantized_layers": listed}});
        QuantizedLayers::parse(&root, &root, num_layers)
    }

    #[test]
    fn reads_every_known_format_and_treats_unlisted_modules_as_fp16() -> Result<()> {
        let layers = parse(
            json!({
                "model.language_model.layers.0.self_attn.q_proj":
                    {"quant_algo": "MXFP8", "weight_block_size": [1, 32]},
                "model.language_model.layers.3.self_attn.o_proj":
                    {"quant_algo": "FP8_PB_WO", "weight_block_size": [128, 128]},
                "model.language_model.layers.3.mlp.experts":
                    {"quant_algo": "NVFP4", "group_size": 16, "weight_scale_encoding": "csf_32x2_v1"},
                "lm_head": {"quant_algo": "MXFP8", "weight_block_size": [1, 32]},
            }),
            45,
        )?;
        let at = |module: &str| layers.format_of(module);
        assert_eq!(
            at("model.language_model.layers.0.self_attn.q_proj"),
            LinearFormat::Mxfp8
        );
        assert_eq!(
            at("model.language_model.layers.3.self_attn.o_proj"),
            LinearFormat::Fp8Block128
        );
        assert_eq!(
            at("model.language_model.layers.3.mlp.experts"),
            LinearFormat::Nvfp4
        );
        assert_eq!(at("lm_head"), LinearFormat::Mxfp8);
        assert_eq!(
            at("model.language_model.layers.3.self_attn.indexer.wk"),
            LinearFormat::Fp16
        );
        Ok(())
    }

    #[test]
    fn ignores_the_vision_tower_and_the_mtp_layer() -> Result<()> {
        let layers = parse(
            json!({
                "model.visual.blocks.0.mlp.up_proj": {"quant_algo": "W4A16_NVFP4", "group_size": 16},
                "model.language_model.layers.45.mlp.experts":
                    {"quant_algo": "W4A16_NVFP4", "group_size": 16},
            }),
            45,
        )?;
        assert_eq!(layers, QuantizedLayers::default());
        Ok(())
    }

    #[test]
    fn refuses_an_unknown_algorithm_or_block_size_of_a_packed_module() {
        for spec in [
            json!({"quant_algo": "W4A16_NVFP4", "group_size": 16}),
            json!({"quant_algo": "MXFP8", "weight_block_size": [1, 64]}),
            json!({"quant_algo": "FP8_PB_WO", "weight_block_size": [64, 64]}),
            json!({"quant_algo": "NVFP4", "group_size": 32}),
        ] {
            let err = parse(
                json!({"model.language_model.layers.2.mlp.up_proj": spec.clone()}),
                45,
            )
            .unwrap_err()
            .to_string();
            assert!(err.contains("layers.2.mlp.up_proj"), "{spec}: {err}");
        }
    }
}
