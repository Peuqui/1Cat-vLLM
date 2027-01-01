// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — What the manifest of a `.1cw` pack says about its tensors, read without its payload.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::Value;

use crate::config::EngineConfig;
use crate::glm_weights::{GLM5_DRAFTER_EMBEDDING, ONECW_TENSOR_ALIGN};
use crate::host_resident::EMBED_TOKENS_TENSOR;
use crate::model_config::ModelConfig;
use crate::pack_manifest::{DF_META_ELEMS, PackManifest};
use crate::qsa_index::QsaIndexer;
use crate::spec_drafter::{DRAFTER_KV_PARTS, DRAFTER_LAYER_PREFIX, DraftRowProjection, dense_part};
use crate::vision_pack::{VisionTowerInPack, VisionTowerProbe};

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
    /// True when `lm_head.weight` / `output.weight` is dense FP16/BF16 (eligible for QPN8/QPN4).
    pub(crate) has_fp16_lm_head: bool,
    /// True when `dflash2.fc.weight` is dense FP16/BF16 (eligible for FP16->INT8 M8 packing).
    pub(crate) has_fp16_dflash2: bool,
    /// Optional `(df_num_layers, df_kv_heads_total, df_head_dim)` read from `dflash2.config_meta`.
    pub(crate) df_kv_geom: Option<(usize, usize, usize)>,
    /// Optional DFlash2 sliding window (`meta[10]`) read from `dflash2.config_meta` when >= 44 B.
    pub(crate) df_sliding_window: Option<i32>,
    /// The vision tower the pack holds (its vision tensors); empty for a pack without one.
    pub(crate) vision_tower: VisionTowerInPack,
    /// Optional vision sidecar (`vision_tp{N}/rank0.1cw`) GPU arena bytes when vision is enabled.
    pub(crate) vision_sidecar_bytes: u64,
    /// True when the main `rank0.1cw` pack contains active vision weights (vision enabled).
    pub(crate) has_vision_weights: bool,
    /// Embedding table bytes in `arena_bytes`; `--embed-on-host` keeps them out of the arena.
    pub(crate) embed_bytes: u64,
    /// Rank (rows of `hidden_projection`) of the DFlash2 candidate selector; 0 when the pack has no
    /// complete selector.
    pub(crate) df_selector_rank: usize,
    /// The `dflash2.config_meta` tensor as `i32`s (layout of `DFlash2Meta`: layers, hidden, inter,
    /// heads, kv heads, head dim, block, mask token, conv taps, group size, window, tap count,
    /// tap layers ...); elements the pack does not carry are zero.
    pub(crate) df_meta: Option<[i32; DF_META_ELEMS]>,
}

/// The dense FP16 tensors of one projection found over the layers of a drafter pack.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DenseFp16Tensors {
    /// Layers that store the projection so.
    pub(crate) layers: usize,
    /// Their arena bytes, each tensor padded to the tensor alignment.
    pub(crate) arena_bytes: u64,
}

impl OnecwPackProbe {
    /// The probe of the pack `manifest` describes, without the sidecars of its directory.
    pub(crate) fn from_manifest(manifest: &PackManifest) -> Self {
        evaluate(manifest)
    }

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
    let manifest = PackManifest::read(&pack_dir.join("rank0.1cw"))?;
    let mut probe = OnecwPackProbe::from_manifest(&manifest);
    if crate::vision_switch::vision_switched_on() && manifest.tp_size > 0 {
        let sidecar = pack_dir.join(format!("vision_tp{}/rank0.1cw", manifest.tp_size));
        probe.vision_sidecar_bytes = PackManifest::read(&sidecar).map_or(0, |m| m.arena_bytes);
        probe.has_vision_weights |= probe.vision_sidecar_bytes > 0;
    }
    Some(probe)
}

/// What a tensor list says about the pack it describes.
fn evaluate(manifest: &PackManifest) -> OnecwPackProbe {
    let mut has_df_meta = false;
    let mut has_df_fc = false;
    let mut has_sel_hp = false;
    let mut sel_rank = 0usize;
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
    let mut df_embedding_bytes = 0u64;
    let mut df_row_fp16 = [DenseFp16Tensors::default(); DraftRowProjection::COUNT];
    let mut df_kv_fp16_layers = [0usize; DRAFTER_KV_PARTS.len()];
    let mut vision_tower = VisionTowerProbe::default();
    for t in &manifest.tensors {
        let name = t.name.as_str();
        vision_tower.add(name, t.nbytes);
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
        match name {
            "dflash2.meta" | "dflash2.config_meta" => has_df_meta = true,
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
            EMBED_TOKENS_TENSOR => embed_bytes += t.nbytes,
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
    // Elements the pack does not carry are zero; fewer than six name no geometry.
    let df_meta = (has_dflash2 && manifest.meta.len() >= 6).then(|| {
        let mut meta = [0i32; DF_META_ELEMS];
        for (value, &read) in meta.iter_mut().zip(&manifest.meta) {
            *value = read;
        }
        (meta, manifest.meta.len())
    });
    let df_kv_geom = df_meta.and_then(|(meta, _)| {
        let (layers, kv_heads, head_dim) = (meta[0], meta[4], meta[5]);
        (layers > 0 && kv_heads > 0 && head_dim > 0).then_some((
            layers as usize,
            kv_heads as usize,
            head_dim as usize,
        ))
    });
    let df_sliding_window = df_meta
        .filter(|&(_, elements)| elements >= 11)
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
    OnecwPackProbe {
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
        has_fp16_lm_head,
        has_fp16_dflash2,
        df_kv_geom,
        df_sliding_window,
        vision_tower: vision_tower.finish(),
        vision_sidecar_bytes: 0,
        has_vision_weights: has_vision_in_manifest && vision_left_out == 0,
        df_selector_rank: if has_dflash2 && has_sel_hp && has_sel_pred && has_sel_succ {
            sel_rank
        } else {
            0
        },
        df_meta,
        embed_bytes,
    }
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
