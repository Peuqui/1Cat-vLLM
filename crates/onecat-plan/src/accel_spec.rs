// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Speculative drafter presence detection and Axis-5 routing consistency.

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use serde::Deserialize;
use serde_json::Value;

use crate::config::EngineConfig;
use crate::glm_weights::{GLM5_DRAFTER_EMBEDDING, ONECW_TENSOR_ALIGN};
use crate::model_config::{ModelConfig, ModelFamily};
use crate::qsa_index::QsaIndexer;

use super::{AccelDecision, SpecAccelPolicy, locate_draft_dir};
use crate::spec_drafter::{
    DRAFTER_KV_PARTS, DRAFTER_LAYER_PREFIX, DraftRowProjection, DrafterPlan, dense_part,
};
use crate::vision_pack::{VisionTowerInPack, VisionTowerProbe};

const ONECW_MAGIC: &[u8; 8] = b"1CW00001";
const ONECW_VERSION: u32 = 1;
const ONECW_HEADER_BYTES: u32 = 80;
/// Byte offset of the `u32` `tp_size` in the fixed `.1cw` header: the one place that says it, for
/// this probe and for the header's reader and writer in `onecat-weights`.
pub const ONECW_TP_SIZE_OFFSET: usize = 64;
const MAX_ONECW_MANIFEST_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Deserialize)]
struct MinimalOnecwManifest {
    #[serde(default)]
    arena_bytes: u64,
    #[serde(default)]
    tp_size: usize,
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
    /// Cards of the stage the pack was cut for (`tp_size` of the fixed header).
    pub(crate) tp_size: usize,
    /// Arena bytes of the target embedding a GLM drafter pack carries (`GLM5_DRAFTER_EMBEDDING`,
    /// padded to the tensor alignment); 0 for a pack without one.
    pub(crate) df_embedding_bytes: u64,
    /// The dense FP16 tensors of each `DraftRowProjection` over the drafter's layers, in the order
    /// of `DraftRowProjection::ALL`.
    pub(crate) df_row_fp16: [DenseFp16Tensors; DraftRowProjection::COUNT],
    /// Layers of the drafter whose K and whose V projection is dense FP16.
    pub(crate) df_kv_fp16_layers: [usize; DRAFTER_KV_PARTS.len()],
    pub(crate) use_hc: bool,
    pub(crate) qsa_indexer: QsaIndexer,
    pub(crate) mtp_kv_layers: usize,
    pub(crate) has_raw_nvfp4_moe: bool,
    pub(crate) has_fp8_block_moe: bool,
    /// The vision tower the pack holds (its vision tensors); empty for a pack without one.
    pub(crate) vision_tower: VisionTowerInPack,
    /// Optional `(df_num_layers, df_kv_heads_total, df_head_dim)` read from `dflash2.config_meta`.
    pub(crate) df_kv_geom: Option<(usize, usize, usize)>,
    /// Optional DFlash2 sliding window (`meta[10]`) read from `dflash2.config_meta` when >= 44 B.
    pub(crate) df_sliding_window: Option<i32>,
    /// Optional vision sidecar (`vision_tp{N}/rank0.1cw`) GPU arena bytes when vision is enabled.
    pub(crate) vision_sidecar_bytes: u64,
    /// True when the main `rank0.1cw` pack contains active vision weights (vision enabled).
    pub(crate) has_vision_weights: bool,
    /// Rank (rows of `hidden_projection`) of the DFlash2 candidate selector; 0 when the pack has no
    /// complete selector.
    pub(crate) df_selector_rank: usize,
    /// The `dflash2.config_meta` tensor as `i32`s (layout of `DFlash2Meta`: layers, hidden, inter,
    /// heads, kv heads, head dim, block, mask token, conv taps, group size, window, tap count,
    /// tap layers ...); elements the pack does not carry are zero.
    pub(crate) df_meta: Option<[i32; DF_META_ELEMS]>,
}

/// Elements of the canonical `dflash2.config_meta` tensor.
pub(crate) const DF_META_ELEMS: usize = 22;

/// The dense FP16 tensors of one projection found over the layers of a drafter pack.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DenseFp16Tensors {
    /// Layers that store the projection so.
    pub(crate) layers: usize,
    /// Their arena bytes, each tensor padded to the tensor alignment.
    pub(crate) arena_bytes: u64,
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
    let tp_size = u32::from_le_bytes([
        hdr[ONECW_TP_SIZE_OFFSET],
        hdr[ONECW_TP_SIZE_OFFSET + 1],
        hdr[ONECW_TP_SIZE_OFFSET + 2],
        hdr[ONECW_TP_SIZE_OFFSET + 3],
    ]) as usize;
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
    let mut sel_rank = 0usize;
    let mut has_sel_pred = false;
    let mut has_sel_succ = false;
    let mut has_mtp_fc = false;
    let mut has_dspark_meta = false;
    let mut use_hc = false;
    // QSA projection rows and norm width by main layer.
    let mut qsa_rows = BTreeMap::<usize, usize>::new();
    let mut qsa_dims = BTreeMap::<usize, usize>::new();
    let mut mtp_layer_mask: u16 = 0;
    let mut has_raw_nvfp4_moe = false;
    let mut has_fp8_block_moe = false;
    let mut df_embedding_bytes = 0u64;
    let mut df_row_fp16 = [DenseFp16Tensors::default(); DraftRowProjection::COUNT];
    let mut df_kv_fp16_layers = [0usize; DRAFTER_KV_PARTS.len()];
    let mut vision_tower = VisionTowerProbe::default();
    for t in &manifest.tensors {
        let name = t.name.as_str();
        if let Some(rest) = name.strip_prefix(DRAFTER_LAYER_PREFIX)
            && let Some((_, layer_tensor)) = rest.split_once('.')
            && let Some(part) = dense_part(layer_tensor)
            && t.dtype.eq_ignore_ascii_case("fp16")
            // As the packers write a raw tensor; the loader takes no other into host RAM.
            && (t.layout.is_empty() || t.layout.eq_ignore_ascii_case("row_major"))
        {
            if let Some(projection) = DraftRowProjection::of_part(part) {
                let found = &mut df_row_fp16[projection as usize];
                found.layers += 1;
                found.arena_bytes += t.nbytes.next_multiple_of(ONECW_TENSOR_ALIGN);
            } else if let Some(kv) = DRAFTER_KV_PARTS.iter().position(|&kv| kv == part) {
                df_kv_fp16_layers[kv] += 1;
            }
        }
        vision_tower.add(name, t.nbytes);
        match name {
            "dflash2.meta" | "dflash2.config_meta" => {
                has_df_meta = true;
                if t.nbytes >= 24 && (df_meta_span.is_none() || name == "dflash2.config_meta") {
                    df_meta_span = Some((t.offset, t.nbytes));
                }
            }
            "dflash2.fc.weight" | "dflash2.fc.weight_packed" | "dflash2.fc.qweight" => {
                has_df_fc = true;
            }
            "dflash2.candidate_selector.hidden_projection.weight" => {
                has_sel_hp = true;
                sel_rank = t
                    .shape
                    .first()
                    .copied()
                    .and_then(|d| usize::try_from(d).ok())
                    .unwrap_or(0);
            }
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
            GLM5_DRAFTER_EMBEDDING => {
                df_embedding_bytes = t.nbytes.next_multiple_of(ONECW_TENSOR_ALIGN);
            }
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
    let df_meta = if has_dflash2
        && let Some((off, nbytes)) = df_meta_span
        && let Some(pos) = data_offset.checked_add(off)
    {
        let read_len = (nbytes as usize).min(4 * DF_META_ELEMS);
        let mut raw = [0u8; 4 * DF_META_ELEMS];
        (read_len >= 24
            && file.seek(SeekFrom::Start(pos)).is_ok()
            && file.read_exact(&mut raw[..read_len]).is_ok())
        .then(|| {
            let mut meta = [0i32; DF_META_ELEMS];
            for (value, bytes) in meta.iter_mut().zip(raw.chunks_exact(4)) {
                *value = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            }
            (meta, read_len)
        })
    } else {
        None
    };
    let df_kv_geom = df_meta.and_then(|(meta, _)| {
        let (layers, kv_heads, head_dim) = (meta[0], meta[4], meta[5]);
        (layers > 0 && kv_heads > 0 && head_dim > 0).then_some((
            layers as usize,
            kv_heads as usize,
            head_dim as usize,
        ))
    });
    let df_sliding_window = df_meta
        .filter(|&(_, read_len)| read_len >= 44)
        .map(|(meta, _)| meta[10])
        .filter(|&window| window > 0);
    let df_meta = df_meta.map(|(meta, _)| meta);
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
        tp_size,
        df_embedding_bytes,
        df_row_fp16,
        df_kv_fp16_layers,
        use_hc,
        qsa_indexer: QsaIndexer::from_last_layer(
            qsa_rows
                .last_key_value()
                .map(|(layer, &rows)| (rows, qsa_dims.get(layer).copied().unwrap_or(0))),
        ),
        mtp_kv_layers,
        has_raw_nvfp4_moe,
        has_fp8_block_moe,
        vision_tower: vision_tower.finish(),
        df_kv_geom,
        df_sliding_window,
        vision_sidecar_bytes,
        has_vision_weights: (has_vision_in_manifest && vision_left_out == 0)
            || vision_sidecar_bytes > 0,
        df_selector_rank: if has_dflash2 && has_sel_hp && has_sel_pred && has_sel_succ {
            sel_rank
        } else {
            0
        },
        df_meta,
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
                v || locate_draft_dir(model_cfg.family, pack_dir).is_some()
            } else if onecw.is_some()
                || (!pack_dir.as_os_str().is_empty()
                    && (pack_dir.join("rank0.1cw").is_file()
                        || pack_dir.join("stage_info.json").is_file()))
            {
                onecw.is_some_and(|p| p.has_dspark)
                    || locate_draft_dir(model_cfg.family, pack_dir).is_some()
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
    let dir = locate_draft_dir(model_cfg.family, &drafter_search_root(config, model_cfg))?;
    let probe = probe_onecw_pack(&dir)?;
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
