// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Model family and weight quantization scheme detected from a config.json.

use serde_json::Value;

use crate::model_config::{ModelFamily, QuantScheme};

/// The model family a `config.json` with this first architecture, model type and routed-expert
/// count belongs to (either name in any case).
pub fn detect_family(arch: &str, model_type: &str, num_experts: usize) -> ModelFamily {
    let a = arch.to_ascii_lowercase();
    let m = model_type.to_ascii_lowercase();
    if a.contains("mistral5")
        || m.contains("mistral5")
        || a.contains("nemochonk")
        || m.contains("nemochonk")
    {
        ModelFamily::Mistral5
    } else if a.contains("glm5next") || m.contains("glm5_next") {
        ModelFamily::Glm5Next
    } else if a.contains("gemma4") || m.contains("gemma4") {
        ModelFamily::Gemma4
    } else if a.contains("muse_glimmer")
        || a.contains("museglimmer")
        || m.contains("muse_glimmer")
        || m.contains("museglimmer")
    {
        ModelFamily::MuseGlimmer
    } else if a.contains("qwen4")
        || m.contains("qwen4")
        || ((a.contains("qwen3_5")
            || a.contains("qwen3_6")
            || m.contains("qwen3_5")
            || m.contains("qwen3_6"))
            && num_experts > 0)
    {
        ModelFamily::Qwen4Moe
    } else if a.contains("glm_loop") || a.contains("glmloop") || m.contains("glm_loop") {
        ModelFamily::GlmLoop
    } else if a.contains("deepseek") || m.contains("deepseek") {
        ModelFamily::DeepseekV41
    } else if a.contains("inkling") || m.contains("inkling") {
        ModelFamily::Inkling2
    } else {
        ModelFamily::Qwen35Dense
    }
}

pub(crate) fn detect_quant_scheme(root: &Value, text: &Value) -> (QuantScheme, f32) {
    let qc = root
        .get("quantization_config")
        .or_else(|| text.get("quantization_config"));
    let Some(qc) = qc else {
        return (QuantScheme::Fp16, 16.0);
    };
    let method = qc
        .get("quant_method")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let bits = qc.get("bits").and_then(Value::as_u64);
    let avg_bpw = qc
        .get("avg_bits_per_weight")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .filter(|&v| v > 0.0);

    match method.as_str() {
        "gguf" => return (QuantScheme::GgufNative, avg_bpw.unwrap_or(4.5)),
        "awq" => {
            return if bits == Some(8) {
                (QuantScheme::W8A16, 8.25)
            } else {
                (QuantScheme::Awq, 4.25)
            };
        }
        "gptq" | "gptq_v2" | "gptq_marlin" => {
            return if bits == Some(8) {
                (QuantScheme::W8A16, 8.25)
            } else {
                (QuantScheme::Gptq, 4.25)
            };
        }
        "w4a16" | "int4" => return (QuantScheme::W4A16, 4.25),
        "w8a16" => return (QuantScheme::W8A16, 8.25),
        _ => {}
    }

    let s = qc.to_string().to_ascii_lowercase();
    if s.contains("nvfp4") {
        let bpw = if detect_compressed_tensors_fp8(qc).is_some() {
            5.8
        } else {
            4.5
        };
        (QuantScheme::Nvfp4, bpw)
    } else if s.contains("mxfp4") || (s.contains("ue8m0") && s.contains("fp4")) {
        (QuantScheme::Mxfp4, 4.5)
    } else if s.contains("fp4") {
        (QuantScheme::Nvfp4, 4.5)
    } else if s.contains("fp8") || s.contains("float8") {
        (QuantScheme::Fp8Block, 8.16)
    } else if method == "compressed-tensors" {
        detect_compressed_tensors_wna16(qc)
            .or_else(|| detect_compressed_tensors_fp8(qc))
            .unwrap_or((QuantScheme::Fp16, 16.0))
    } else if s.contains("gguf") {
        (QuantScheme::GgufNative, avg_bpw.unwrap_or(4.5))
    } else if s.contains("awq") {
        (QuantScheme::Awq, 4.25)
    } else if s.contains("gptq") {
        if bits == Some(8) {
            (QuantScheme::W8A16, 8.25)
        } else {
            (QuantScheme::Gptq, 4.25)
        }
    } else {
        (QuantScheme::Fp16, 16.0)
    }
}

fn detect_compressed_tensors_wna16(qc: &Value) -> Option<(QuantScheme, f32)> {
    for group in qc.get("config_groups")?.as_object()?.values() {
        let Some(w) = group.get("weights").and_then(Value::as_object) else {
            continue;
        };
        if !w
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|t| t.eq_ignore_ascii_case("int"))
            || group.get("input_activations").is_some_and(|a| !a.is_null())
        {
            continue;
        }
        match w.get("num_bits").and_then(Value::as_u64) {
            Some(4) => return Some((QuantScheme::W4A16, 4.25)),
            Some(8) => return Some((QuantScheme::W8A16, 8.25)),
            _ => {}
        }
    }
    None
}

fn detect_compressed_tensors_fp8(qc: &Value) -> Option<(QuantScheme, f32)> {
    for group in qc.get("config_groups")?.as_object()?.values() {
        let Some(w) = group.get("weights").and_then(Value::as_object) else {
            continue;
        };
        if w.get("type")
            .and_then(Value::as_str)
            .is_some_and(|t| t.eq_ignore_ascii_case("float"))
            && w.get("num_bits").and_then(Value::as_u64) == Some(8)
        {
            return Some((QuantScheme::Fp8Block, 8.16));
        }
    }
    None
}
