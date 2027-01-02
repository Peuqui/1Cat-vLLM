// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Speculative drafter presence detection and Axis-5 routing consistency.

use std::fs;
use std::path::PathBuf;

use anyhow::{Result, bail};
use serde_json::Value;

use crate::config::EngineConfig;
use crate::model_config::{ModelConfig, ModelFamily};
use crate::spec_drafter::DrafterPlan;

use super::accel_draft_dir::locate_glm_draft_dir;
use super::pack_probe::{
    DrafterPresence, OnecwPackProbe, pack_has_int8_qpn8, probe_onecw_drafters, probe_onecw_pack,
};
use super::{AccelDecision, GemmAccelPolicy, SpecAccelPolicy, locate_dspark_dir};

/// Resolves whether DFlash2, native/standalone MTP, or DSpark weights are actually present
/// for this model/pack so planning manifests match runtime routing without model-name guessing.
pub(crate) fn resolve_drafter_presence(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
) -> DrafterPresence {
    let pack_dir = if !config.pack_dir.as_os_str().is_empty() {
        config.pack_dir.as_path()
    } else {
        model_cfg.sources.pack_dir.as_path()
    };
    let onecw = probe_onecw_drafters(pack_dir);
    let pack_meta = ModelConfig::pack_metadata(pack_dir);
    let meta_has_dflash2 = pack_meta
        .as_ref()
        .and_then(|m| m.get("has_dflash2"))
        .and_then(Value::as_bool);
    let meta_has_mtp = pack_meta
        .as_ref()
        .and_then(|m| m.get("has_mtp"))
        .and_then(Value::as_bool);
    let meta_has_dspark = pack_meta
        .as_ref()
        .and_then(|m| m.get("has_dspark"))
        .and_then(Value::as_bool);

    // A GLM pipeline pack keeps its drafter in a sidecar next to the stage directories; each stage
    // directory has its own `rank0.1cw` without drafter tensors, so the sidecar counts either way.
    let glm_sidecar = glm_sidecar_probe(config, model_cfg).map(|(_, probe)| probe.drafters);
    let has_dflash2 = glm_sidecar.is_some_and(|d| d.has_dflash2)
        || if let Some(p) = onecw {
            model_cfg.has_dflash2 || p.has_dflash2
        } else {
            model_cfg.has_dflash2 || meta_has_dflash2.unwrap_or(false)
        };
    let has_mtp = if let Some(p) = onecw {
        p.has_mtp
    } else {
        meta_has_mtp.unwrap_or_else(|| {
            model_cfg.mtp_num_hidden_layers > 0 || config_has_num_mtp_layers(config, model_cfg)
        })
    };
    let has_dspark = match model_cfg.family {
        ModelFamily::DeepseekV41 => {
            if let Some(v) = meta_has_dspark {
                v || locate_dspark_dir(pack_dir).is_some()
            } else if onecw.is_some()
                || (!pack_dir.as_os_str().is_empty()
                    && (pack_dir.join("rank0.1cw").is_file()
                        || pack_dir.join("stage_info.json").is_file()))
            {
                onecw.is_some_and(|p| p.has_dspark) || locate_dspark_dir(pack_dir).is_some()
            } else {
                true
            }
        }
        ModelFamily::Inkling2 => {
            if let Some(p) = onecw {
                p.has_dspark
            } else {
                meta_has_dspark.unwrap_or(model_cfg.mtp_num_hidden_layers > 0)
            }
        }
        _ => onecw.map_or_else(|| meta_has_dspark.unwrap_or(false), |p| p.has_dspark),
    };

    DrafterPresence {
        has_dflash2,
        has_dflash2_selector: onecw.is_some_and(|p| p.has_dflash2_selector)
            || glm_sidecar.is_some_and(|d| d.has_dflash2_selector),
        has_mtp,
        has_dspark,
    }
}

fn config_has_num_mtp_layers(config: &EngineConfig, model_cfg: &ModelConfig) -> bool {
    let model_dir = if !config.model_path.as_os_str().is_empty() {
        config.model_path.as_path()
    } else {
        model_cfg.sources.model_dir.as_path()
    };
    if model_dir.as_os_str().is_empty() {
        return false;
    }
    let Ok(raw) = fs::read_to_string(model_dir.join("config.json")) else {
        return false;
    };
    let Ok(root) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    let text = root.get("text_config").unwrap_or(&root);
    text.get("num_mtp_layers")
        .or_else(|| root.get("num_mtp_layers"))
        .and_then(Value::as_u64)
        .is_some_and(|n| n > 0)
}

/// The probed drafter sidecar of a GLM pipeline run, when it sits beside or inside the pack root.
fn glm_sidecar_probe(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
) -> Option<(PathBuf, OnecwPackProbe)> {
    if model_cfg.family != ModelFamily::Glm5Next {
        return None;
    }
    let (dir, probe) = match &config.drafter_manifest {
        Some(manifest) => (
            manifest.source.clone(),
            OnecwPackProbe::from_manifest(manifest),
        ),
        None => {
            let dir = locate_glm_draft_dir(&drafter_search_root(config, model_cfg))?;
            let probe = probe_onecw_pack(&dir)?;
            (dir, probe)
        }
    };
    probe.drafters.has_dflash2.then_some((dir, probe))
}

/// The drafter of a GLM pipeline run. It runs on the last stage, whose cards each load one rank of
/// its pack: a pack cut for another number of cards is refused, not recounted.
pub(crate) fn resolve_glm_drafter(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
) -> Result<Option<DrafterPlan>> {
    let Some((dir, probe)) = glm_sidecar_probe(config, model_cfg) else {
        return Ok(None);
    };
    let layout = &config.stage_layout;
    let last_width = layout.width(layout.num_stages() - 1)?;
    if probe.tp_size != last_width {
        bail!(
            "the drafter pack in '{}' is cut for {} card(s), but the last pipeline stage runs on \
             {last_width}",
            dir.display(),
            probe.tp_size
        );
    }
    DrafterPlan::from_probe(dir, &probe).transpose()
}

/// The pack root a drafter is looked up from.
fn drafter_search_root(config: &EngineConfig, model_cfg: &ModelConfig) -> PathBuf {
    if config.pack_dir.as_os_str().is_empty() {
        model_cfg.sources.pack_dir.clone()
    } else {
        config.pack_dir.clone()
    }
}

/// Returns true iff adaptive dynamic-K speculative scheduling is active for width `k`.
#[inline]
pub(crate) fn spec_dynamic_active(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    k: usize,
) -> bool {
    config.spec_dynamic && model_cfg.family.supports_dynamic_k() && k > 1
}

fn spec_mode_label(config: &EngineConfig, model_cfg: &ModelConfig, k: usize) -> String {
    if spec_dynamic_active(config, model_cfg, k) {
        format!("dynamic K<={k}")
    } else {
        format!("fixed K={k}")
    }
}

pub(super) fn spec_draft_label(spec_policy: SpecAccelPolicy) -> &'static str {
    match spec_policy {
        SpecAccelPolicy::DFlash2Parallel => "DFlash2",
        SpecAccelPolicy::MtpAutoregressive => "MTP",
        _ => "speculative",
    }
}

pub(super) fn resolve_int8_qpn8_gemm(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    is_sm70: bool,
) -> Option<AccelDecision<GemmAccelPolicy>> {
    if is_sm70 && pack_has_int8_qpn8(config, model_cfg) {
        let msg = "SM70 INT8-QPN8 K=128 HMMA884 decode + <=512-row tiled prefill";
        return Some(AccelDecision::active(GemmAccelPolicy::Int8Qpn8, msg));
    }
    None
}

/// Resolves Axis 5 (`SpecAccelPolicy` and effective draft steps) strictly from actual drafter
/// presence and runtime precedence (DFlash2 > native MTP > none/N-gram where supported).
pub(crate) fn resolve_spec(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    is_llama_qwen: bool,
    drafter: DrafterPresence,
) -> (AccelDecision<SpecAccelPolicy>, usize) {
    if config.mtp_steps == 0 {
        return (
            AccelDecision::fallback(
                SpecAccelPolicy::None,
                "disabled by EngineConfig (mtp_steps=0)",
            ),
            0,
        );
    }
    let k = config.mtp_steps.min(7);
    let n_layers = model_cfg.num_hidden_layers;
    match model_cfg.family {
        ModelFamily::Qwen4Moe => {
            if drafter.has_dflash2 {
                let mode = spec_mode_label(config, model_cfg, k);
                let verify = if n_layers > 1 {
                    format!(
                        "zero-bubble split L0/L1-{} ({n_layers}L) verify",
                        n_layers - 1
                    )
                } else {
                    format!("{n_layers}L target verify")
                };
                (
                    AccelDecision::active(
                        SpecAccelPolicy::DFlash2Parallel,
                        format!("DFlash2-{k} ({mode}) parallel block draft + {verify}"),
                    ),
                    k,
                )
            } else if drafter.has_mtp {
                let mk = k.min(5);
                let mode = spec_mode_label(config, model_cfg, mk);
                (
                    AccelDecision::active(
                        SpecAccelPolicy::MtpAutoregressive,
                        format!(
                            "native MTP-{mk} ({mode}) autoregressive draft + {n_layers}L target verify"
                        ),
                    ),
                    mk,
                )
            } else {
                (
                    AccelDecision::fallback(
                        SpecAccelPolicy::None,
                        "no DFlash2 or MTP drafter weights present in model/pack",
                    ),
                    0,
                )
            }
        }
        ModelFamily::Qwen35Dense if !is_llama_qwen => {
            if drafter.has_dflash2 {
                let mode = spec_mode_label(config, model_cfg, k);
                (
                    AccelDecision::active(
                        SpecAccelPolicy::DFlash2Parallel,
                        format!(
                            "DFlash2-{k} ({mode}) parallel block draft + {n_layers}L target verify"
                        ),
                    ),
                    k,
                )
            } else if drafter.has_mtp {
                let mode = spec_mode_label(config, model_cfg, k);
                (
                    AccelDecision::active(
                        SpecAccelPolicy::MtpAutoregressive,
                        format!(
                            "native MTP-{k} ({mode}) autoregressive draft + 3-in-1 GDN verify ({n_layers}L)"
                        ),
                    ),
                    k,
                )
            } else {
                (
                    AccelDecision::fallback(
                        SpecAccelPolicy::None,
                        "no DFlash2 or MTP drafter weights present in model/pack",
                    ),
                    0,
                )
            }
        }
        ModelFamily::Glm5Next => {
            if drafter.has_dflash2 {
                let mode = spec_mode_label(config, model_cfg, k);
                (
                    AccelDecision::active(
                        SpecAccelPolicy::DFlash2Parallel,
                        format!(
                            "DFlash2-{k} ({mode}) parallel block draft + {n_layers}L target verify"
                        ),
                    ),
                    k,
                )
            } else {
                (
                    AccelDecision::fallback(
                        SpecAccelPolicy::None,
                        "no DFlash2 drafter weights present in model/pack",
                    ),
                    0,
                )
            }
        }
        ModelFamily::DeepseekV41 => {
            if drafter.has_dspark {
                let dk = k.min(5);
                let mode = spec_mode_label(config, model_cfg, dk);
                (
                    AccelDecision::active(
                        SpecAccelPolicy::DSparkMarkov,
                        format!(
                            "DSpark-{dk} ({mode}) + persistent 5-step BF16 Markov drafter ({n_layers}L)"
                        ),
                    ),
                    dk,
                )
            } else {
                (
                    AccelDecision::fallback(
                        SpecAccelPolicy::None,
                        "no DSpark5 sidecar drafter pack present",
                    ),
                    0,
                )
            }
        }
        ModelFamily::GlmLoop => {
            if drafter.has_dflash2 {
                let mode = spec_mode_label(config, model_cfg, k);
                (
                    AccelDecision::active(
                        SpecAccelPolicy::DFlash2Parallel,
                        format!(
                            "DFlash2-{k} ({mode}) parallel block draft + PP4 loop verify ({n_layers}L/106eff)"
                        ),
                    ),
                    k,
                )
            } else {
                (
                    AccelDecision::fallback(
                        SpecAccelPolicy::None,
                        "no DFlash2 sidecar drafter pack present",
                    ),
                    0,
                )
            }
        }
        ModelFamily::Gemma4 if drafter.has_mtp => {
            let mk = k.min(5);
            let mode = spec_mode_label(config, model_cfg, mk);
            (
                AccelDecision::active(
                    SpecAccelPolicy::MtpAutoregressive,
                    format!(
                        "Q-only MTP-{mk} ({mode}) autoregressive draft reusing {n_layers}L backbone KV caches"
                    ),
                ),
                mk,
            )
        }
        ModelFamily::Inkling2 if drafter.has_dspark => {
            let mode = spec_mode_label(config, model_cfg, k);
            (
                AccelDecision::active(
                    SpecAccelPolicy::DSparkMarkov,
                    format!(
                        "DSpark-{k} ({mode}) parallel block draft + recurrent Markov head ({n_layers}L)"
                    ),
                ),
                k,
            )
        }
        ModelFamily::Mistral5 => {
            if drafter.has_dflash2 {
                (
                    AccelDecision::fallback(
                        SpecAccelPolicy::None,
                        "Mistral 5 uses built-in MTP3 and does not yet support external DFlash2 drafters",
                    ),
                    0,
                )
            } else if drafter.has_mtp {
                let max_depth = if model_cfg.mtp_depth > 0 {
                    model_cfg.mtp_depth
                } else {
                    3
                };
                let mk = k.min(max_depth).min(5);
                let mode = spec_mode_label(config, model_cfg, mk);
                (
                    AccelDecision::active(
                        SpecAccelPolicy::MtpAutoregressive,
                        format!(
                            "Mistral5 MTP-{mk} ({mode}, 1L depth={max_depth}) autoregressive draft + {n_layers}L verify"
                        ),
                    ),
                    mk,
                )
            } else {
                (
                    AccelDecision::fallback(
                        SpecAccelPolicy::None,
                        "no built-in MTP drafter weights present in model/pack",
                    ),
                    0,
                )
            }
        }
        ModelFamily::MuseGlimmer => {
            if drafter.has_dflash2 {
                let mode = spec_mode_label(config, model_cfg, k);
                (
                    AccelDecision::active(
                        SpecAccelPolicy::DFlash2Parallel,
                        format!("DFlash2-{k} ({mode}) parallel block draft + {n_layers}L verify"),
                    ),
                    k,
                )
            } else {
                (
                    AccelDecision::fallback(
                        SpecAccelPolicy::None,
                        "no DFlash2 sidecar drafter weights present in model/pack",
                    ),
                    0,
                )
            }
        }
        ModelFamily::Inkling2 | ModelFamily::Qwen35Dense | ModelFamily::Gemma4 => {
            let mode = spec_mode_label(config, model_cfg, k);
            (
                AccelDecision::active(
                    SpecAccelPolicy::NgramLookup,
                    format!(
                        "model-free N-gram prompt-lookup speculative drafter ({mode}, 0 extra VRAM)"
                    ),
                ),
                k,
            )
        }
    }
}
