// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — What the manifest of a `.1cw` pack says about its tensors, read without its payload.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use serde::Deserialize;
use serde_json::Value;

use crate::config::EngineConfig;
use crate::host_resident::EMBED_TOKENS_TENSOR;
use crate::model_config::ModelConfig;
use crate::qsa_index::QsaIndexer;

const ONECW_MAGIC: &[u8; 8] = b"1CW00001";
const ONECW_VERSION: u32 = 1;
const ONECW_HEADER_BYTES: u32 = 80;
const MAX_ONECW_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Deserialize)]
struct MinimalOnecwManifest {
    #[serde(default)]
    arena_bytes: u64,
    #[serde(default)]
    tp_size: usize,
    #[serde(default)]
    pp_size: usize,
    #[serde(default)]
    pp_stage: usize,
    #[serde(default)]
    tensors: Vec<MinimalTensorMeta>,
}

#[derive(Deserialize)]
struct MinimalTensorMeta {
    name: String,
    #[serde(default)]
    offset: u64,
    #[serde(default)]
    nbytes: u64,
    #[serde(default)]
    dtype: String,
    #[serde(default)]
    layout: String,
    #[serde(default)]
    shape: Vec<i64>,
}

/// Resolved speculative drafter availability from `.1cw` manifests, pack metadata, model config,
/// and sidecars.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DrafterPresence {
    pub(crate) has_dflash2: bool,
    pub(crate) has_dflash2_selector: bool,
    pub(crate) has_mtp: bool,
    pub(crate) has_dspark: bool,
}

/// Read-only `.1cw` manifest summary from `rank0.1cw` used by both speculative routing and
/// accurate pre-load VRAM budgeting without loading weights onto GPUs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct OnecwPackProbe {
    pub(crate) drafters: DrafterPresence,
    pub(crate) arena_bytes: u64,
    pub(crate) tp_size: usize,
    pub(crate) pp_size: usize,
    pub(crate) pp_stage: usize,
    pub(crate) use_hc: bool,
    pub(crate) qsa_indexer: QsaIndexer,
    pub(crate) mtp_kv_layers: usize,
    pub(crate) has_raw_nvfp4_moe: bool,
    pub(crate) has_fp8_block_moe: bool,
    /// True when `lm_head.weight` / `output.weight` is dense FP16/BF16 (eligible for QPN8/QPN4).
    pub(crate) has_fp16_lm_head: bool,
    /// True when `dflash2.fc.weight` is dense FP16/BF16 (eligible for FP16->INT8 M8 packing).
    pub(crate) has_fp16_dflash2: bool,
    /// Optional `(df_num_layers, df_kv_heads_total, df_head_dim)` read from `dflash2.config_meta`.
    pub(crate) df_kv_geom: Option<(usize, usize, usize)>,
    /// Optional DFlash2 sliding window (`meta[10]`) read from `dflash2.config_meta` when >= 44 B.
    pub(crate) df_sliding_window: Option<i32>,
    /// Optional vision sidecar (`vision_tp{N}/rank0.1cw`) GPU arena bytes when vision is enabled.
    pub(crate) vision_sidecar_bytes: u64,
    /// True when the main `rank0.1cw` pack contains active vision weights (vision enabled).
    pub(crate) has_vision_weights: bool,
    /// Embedding table bytes in `arena_bytes`; `--embed-on-host` keeps them out of the arena.
    pub(crate) embed_bytes: u64,
}

impl OnecwPackProbe {
    /// Returns `true` when this `.1cw` manifest matches the configured TP/PP topology and can
    /// replace analytic weight formulas with exact `arena_bytes`.
    #[inline]
    pub(crate) fn matches_pp_stage(&self, config: &EngineConfig) -> bool {
        if self.arena_bytes == 0 {
            return false;
        }
        if self.tp_size > 0 && self.tp_size != config.tp_size() {
            return false;
        }
        if config.pp_size() <= 1 {
            self.pp_size <= 1
        } else {
            self.pp_size == config.pp_size() && self.pp_stage < config.pp_size()
        }
    }

    /// On PP > 1 stages, external sidecar drafters (e.g. DeepSeek-V4.1 DSpark5 loaded separately
    /// on the final stage) are not embedded in `rank0.1cw`, so add `mtp_weight_bytes` only on the
    /// final stage when no drafter is already packed in `rank0.1cw`.
    #[inline]
    pub(crate) fn needs_pp_external_mtp(&self, config: &EngineConfig, mtp_steps: usize) -> bool {
        config.pp_size() > 1
            && self.pp_stage + 1 == config.pp_size()
            && mtp_steps > 0
            && !self.drafters.has_mtp
            && !self.drafters.has_dflash2
            && !self.drafters.has_dspark
    }
}

/// Inspects `rank0.1cw`'s 80-byte fixed header + JSON manifest when present to detect actual
/// packed speculative drafter weights, exact rank-0 arena size, and structural features without
/// requiring `pack_meta.json` or depending on `onecat-weights`.
pub(crate) fn probe_onecw_pack(pack_dir: &Path) -> Option<OnecwPackProbe> {
    if pack_dir.as_os_str().is_empty() {
        return None;
    }
    let mut file = fs::File::open(pack_dir.join("rank0.1cw")).ok()?;
    let mut hdr = [0u8; 80];
    file.read_exact(&mut hdr).ok()?;
    if &hdr[0..8] != ONECW_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
    let header_bytes = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
    if version != ONECW_VERSION || header_bytes != ONECW_HEADER_BYTES {
        return None;
    }
    let manifest_offset = u64::from_le_bytes([
        hdr[16], hdr[17], hdr[18], hdr[19], hdr[20], hdr[21], hdr[22], hdr[23],
    ]);
    let manifest_bytes = u64::from_le_bytes([
        hdr[24], hdr[25], hdr[26], hdr[27], hdr[28], hdr[29], hdr[30], hdr[31],
    ]);
    let data_offset = u64::from_le_bytes([
        hdr[32], hdr[33], hdr[34], hdr[35], hdr[36], hdr[37], hdr[38], hdr[39],
    ]);
    if manifest_bytes == 0 || manifest_bytes > MAX_ONECW_MANIFEST_BYTES {
        return None;
    }
    file.seek(SeekFrom::Start(manifest_offset)).ok()?;
    let mut buf = vec![0u8; manifest_bytes as usize];
    file.read_exact(&mut buf).ok()?;
    let manifest: MinimalOnecwManifest = serde_json::from_slice(&buf).ok()?;

    let mut has_df_meta = false;
    let mut df_meta_span: Option<(u64, u64)> = None;
    let mut has_df_fc = false;
    let mut has_sel_hp = false;
    let mut has_sel_pred = false;
    let mut has_sel_succ = false;
    let mut has_mtp_fc = false;
    let mut has_dspark_meta = false;
    let mut use_hc = false;
    let mut embed_bytes = 0;
    // QSA projection rows and norm width by main layer.
    let mut qsa_rows = BTreeMap::<usize, usize>::new();
    let mut qsa_dims = BTreeMap::<usize, usize>::new();
    let mut mtp_layer_mask: u16 = 0;
    let mut has_raw_nvfp4_moe = false;
    let mut has_fp8_block_moe = false;
    let mut has_fp16_lm_head = false;
    let mut has_fp16_dflash2 = false;
    let is_dense_f16 = |dtype: &str| {
        dtype.eq_ignore_ascii_case("fp16")
            || dtype.eq_ignore_ascii_case("f16")
            || dtype.eq_ignore_ascii_case("bf16")
    };
    for t in &manifest.tensors {
        let name = t.name.as_str();
        match name {
            "dflash2.meta" | "dflash2.config_meta" => {
                has_df_meta = true;
                if t.nbytes >= 24 && (df_meta_span.is_none() || name == "dflash2.config_meta") {
                    df_meta_span = Some((t.offset, t.nbytes));
                }
            }
            "dflash2.fc.weight" => {
                has_df_fc = true;
                if is_dense_f16(&t.dtype) {
                    has_fp16_dflash2 = true;
                }
            }
            "dflash2.fc.weight_packed" | "dflash2.fc.qweight" => {
                has_df_fc = true;
            }
            "lm_head.weight" | "output.weight" if is_dense_f16(&t.dtype) => {
                has_fp16_lm_head = true;
            }
            "dflash2.candidate_selector.hidden_projection.weight" => has_sel_hp = true,
            "dflash2.candidate_selector.predecessor_codebook" => has_sel_pred = true,
            "dflash2.candidate_selector.successor_codebook" => has_sel_succ = true,
            "mtp.fc.weight"
            | "mtp.fc.weight_packed"
            | "mtp.fc.qweight"
            | "mtp.fc_embedding.weight"
            | "mtp.fc_embedding.weight_packed"
            | "mtp.fc_embedding.qweight"
            | "mtp.pre_projection.weight"
            | "mtp.pre_projection.weight_packed"
            | "mtp.pre_projection.qweight"
            | "mtp.eh_proj.weight"
            | "mtp.eh_proj.weight_packed"
            | "mtp.eh_proj.qweight" => {
                has_mtp_fc = true;
            }
            "dspark.config_meta" => has_dspark_meta = true,
            EMBED_TOKENS_TENSOR => embed_bytes += t.nbytes,
            "hyper_connection_mixer.hc_norm.weight" => use_hc = true,
            _ => {}
        }
        if let Some((layer, part)) = name
            .strip_prefix("layers.")
            .and_then(|rest| rest.split_once(".self_attn.indexer."))
            && let Ok(layer) = layer.parse::<usize>()
        {
            let outer = t.shape.first().map_or(0, |&d| d.max(0) as usize);
            if part.starts_with("index_qk_proj.") {
                qsa_rows.insert(layer, outer);
            } else if part == "q_layernorm.weight" {
                qsa_dims.insert(layer, outer);
            }
        }
        if let Some(rest) = name.strip_prefix("mtp.layers.")
            && let Some((idx_str, suffix)) = rest.split_once('.')
            && matches!(
                suffix,
                "self_attn.q_proj.weight"
                    | "self_attn.q_proj.weight_packed"
                    | "self_attn.q_proj.qweight"
            )
            && let Ok(idx) = idx_str.parse::<usize>()
            && idx < 16
        {
            mtp_layer_mask |= 1u16 << idx;
        }
        if name.ends_with(".experts.w13.weight_packed")
            && t.layout.eq_ignore_ascii_case("nvfp4_raw")
        {
            has_raw_nvfp4_moe = true;
        }
        if name.ends_with(".experts.w13.weight")
            && t.dtype.eq_ignore_ascii_case("fp8_e4m3")
            && t.layout.eq_ignore_ascii_case("fp8_block32")
        {
            has_fp8_block_moe = true;
        }
    }
    let has_dflash2 = has_df_meta && has_df_fc;
    let (df_kv_geom, df_sliding_window) = if has_dflash2
        && let Some((off, nbytes)) = df_meta_span
        && let Some(pos) = data_offset.checked_add(off)
    {
        let read_len = (nbytes as usize).min(44);
        let mut raw = [0u8; 44];
        if read_len >= 24
            && file.seek(SeekFrom::Start(pos)).is_ok()
            && file.read_exact(&mut raw[..read_len]).is_ok()
        {
            let r = |i: usize| i32::from_le_bytes([raw[i], raw[i + 1], raw[i + 2], raw[i + 3]]);
            let (layers, kv_heads, head_dim) = (r(0), r(16), r(20));
            let geom = if layers > 0 && kv_heads > 0 && head_dim > 0 {
                Some((layers as usize, kv_heads as usize, head_dim as usize))
            } else {
                None
            };
            let win = (read_len >= 44).then(|| r(40)).filter(|&w| w > 0);
            (geom, win)
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };
    let mtp_kv_layers = mtp_layer_mask.trailing_ones() as usize;
    let vision_left_out = crate::vision_switch::vision_bytes_left_out(
        manifest.tensors.iter().map(|t| (t.name.as_str(), t.nbytes)),
    );
    let has_vision_in_manifest = manifest
        .tensors
        .iter()
        .any(|t| crate::vision_switch::is_vision_tensor(&t.name));
    let vision_sidecar_bytes = if crate::vision_switch::vision_switched_on() && manifest.tp_size > 0
    {
        probe_onecw_arena_bytes(&pack_dir.join(format!("vision_tp{}/rank0.1cw", manifest.tp_size)))
            .unwrap_or(0)
    } else {
        0
    };
    Some(OnecwPackProbe {
        drafters: DrafterPresence {
            has_dflash2,
            has_dflash2_selector: has_dflash2 && has_sel_hp && has_sel_pred && has_sel_succ,
            has_mtp: has_mtp_fc,
            has_dspark: has_dspark_meta,
        },
        // With `ONECAT_VISION` off the loader leaves the vision tensors out of the arena.
        arena_bytes: manifest.arena_bytes.saturating_sub(vision_left_out),
        tp_size: manifest.tp_size,
        pp_size: manifest.pp_size,
        pp_stage: manifest.pp_stage,
        use_hc,
        qsa_indexer: QsaIndexer::from_last_layer(
            qsa_rows
                .last_key_value()
                .map(|(layer, &rows)| (rows, qsa_dims.get(layer).copied().unwrap_or(0))),
        ),
        mtp_kv_layers,
        has_raw_nvfp4_moe,
        has_fp8_block_moe,
        has_fp16_lm_head,
        has_fp16_dflash2,
        df_kv_geom,
        df_sliding_window,
        vision_sidecar_bytes,
        has_vision_weights: (has_vision_in_manifest && vision_left_out == 0)
            || vision_sidecar_bytes > 0,
        embed_bytes,
    })
}

fn probe_onecw_arena_bytes(path: &Path) -> Option<u64> {
    let mut file = fs::File::open(path).ok()?;
    let mut hdr = [0u8; 80];
    file.read_exact(&mut hdr).ok()?;
    if &hdr[0..8] != ONECW_MAGIC {
        return None;
    }
    let manifest_offset = u64::from_le_bytes([
        hdr[16], hdr[17], hdr[18], hdr[19], hdr[20], hdr[21], hdr[22], hdr[23],
    ]);
    let manifest_bytes = u64::from_le_bytes([
        hdr[24], hdr[25], hdr[26], hdr[27], hdr[28], hdr[29], hdr[30], hdr[31],
    ]);
    if manifest_bytes == 0 || manifest_bytes > MAX_ONECW_MANIFEST_BYTES {
        return None;
    }
    file.seek(SeekFrom::Start(manifest_offset)).ok()?;
    let mut buf = vec![0u8; manifest_bytes as usize];
    file.read_exact(&mut buf).ok()?;
    let manifest: MinimalOnecwManifest = serde_json::from_slice(&buf).ok()?;
    Some(manifest.arena_bytes)
}

pub(crate) fn probe_onecw_drafters(pack_dir: &Path) -> Option<DrafterPresence> {
    probe_onecw_pack(pack_dir).map(|p| p.drafters)
}

/// Canonical DFlash2 presence check shared by `ModelConfig::load`, `onecat plan`, `bench`,
/// `serve`, and `OnecatEngine::start`. Prefers the actual `rank0.1cw` tensor manifest when
/// present so legacy packs lacking `pack_meta.json` (or carrying partial/stale metadata) always
/// match runtime loading.
pub fn pack_has_dflash2(pack_dir: &Path) -> bool {
    if let Some(p) = probe_onecw_drafters(pack_dir) {
        return p.has_dflash2;
    }
    ModelConfig::pack_metadata(pack_dir)
        .and_then(|meta| meta.get("has_dflash2").and_then(Value::as_bool))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::{DrafterPresence, OnecwPackProbe};
    use crate::EngineConfig;

    #[test]
    fn pp_stage_probe_matches_tp_and_avoids_dspark_double_count() {
        let cfg_pp4 = EngineConfig {
            stage_layout: crate::StageLayout::uniform(4, 4).unwrap(),
            ..EngineConfig::default()
        };
        let mut p = OnecwPackProbe {
            arena_bytes: 16 * 1024 * 1024 * 1024,
            tp_size: 4,
            pp_size: 4,
            pp_stage: 3,
            ..OnecwPackProbe::default()
        };
        assert!(p.matches_pp_stage(&cfg_pp4));
        assert!(p.needs_pp_external_mtp(&cfg_pp4, 5));

        // Non-final PP stages do not load the external sidecar drafter.
        for stage in 0..3 {
            p.pp_stage = stage;
            assert!(p.matches_pp_stage(&cfg_pp4));
            assert!(!p.needs_pp_external_mtp(&cfg_pp4, 5));
        }
        p.pp_stage = 3;

        // Embedded DSpark in rank0.1cw must NOT double-count external mtp_weight_bytes!
        p.drafters = DrafterPresence {
            has_dspark: true,
            ..DrafterPresence::default()
        };
        assert!(!p.needs_pp_external_mtp(&cfg_pp4, 5));

        // Mismatched TP or PP stage must fall back cleanly to formula weights.
        p.tp_size = 2;
        assert!(!p.matches_pp_stage(&cfg_pp4));
        p.tp_size = 4;
        p.pp_stage = 4;
        assert!(!p.matches_pp_stage(&cfg_pp4));
    }
}
