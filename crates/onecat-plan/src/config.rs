// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Strongly-typed EngineConfig (strictly <= 25 fields, zero env-var zoo).

use std::path::PathBuf;

use anyhow::Result;
use onecat_ops::{DeviceInfo, OnecatKvCodec};
use serde::{Deserialize, Serialize};

use crate::model_config::ModelFamily;
use crate::pack_manifest::PackManifest;
use crate::stage_layout::StageLayout;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCodecKind {
    Fp16,
    Int8PerTokenHead,
    Fp8E4m3,
    Nvfp4Planar,
    Tq4Nc,
}

impl KvCodecKind {
    pub fn to_ffi(self) -> OnecatKvCodec {
        match self {
            Self::Fp16 => OnecatKvCodec::ONECAT_KV_FP16,
            Self::Int8PerTokenHead => OnecatKvCodec::ONECAT_KV_INT8_PER_TOKEN_HEAD,
            Self::Fp8E4m3 => OnecatKvCodec::ONECAT_KV_FP8_E4M3,
            Self::Nvfp4Planar => OnecatKvCodec::ONECAT_KV_NVFP4_PLANAR,
            Self::Tq4Nc => OnecatKvCodec::ONECAT_KV_TQ4_NC,
        }
    }

    pub fn bytes_per_elem_x2(self) -> usize {
        // Numerator over 2 (so FP16 = 4/2 = 2B, INT8/FP8 = 2/2 = 1B, NVFP4/TQ4 = 1/2 = 0.5B).
        match self {
            Self::Fp16 => 4,
            Self::Int8PerTokenHead | Self::Fp8E4m3 => 2,
            Self::Nvfp4Planar | Self::Tq4Nc => 1,
        }
    }

    pub fn has_scales(self) -> bool {
        matches!(
            self,
            Self::Int8PerTokenHead | Self::Fp8E4m3 | Self::Nvfp4Planar | Self::Tq4Nc
        )
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Int8PerTokenHead => "int8_per_token_head",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Nvfp4Planar => "nvfp4_planar",
            Self::Tq4Nc => "tq4_nc",
        }
    }

    pub fn parse_str(s: &str) -> anyhow::Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "fp16" | "f16" => Ok(Self::Fp16),
            "int8" | "int8_per_token_head" | "i8" => Ok(Self::Int8PerTokenHead),
            "fp8" | "fp8_e4m3" | "e4m3" => Ok(Self::Fp8E4m3),
            "nvfp4" | "nvfp4_planar" | "fp4" => Ok(Self::Nvfp4Planar),
            "tq4" | "tq4_nc" | "turboquant_4bit_nc" => Ok(Self::Tq4Nc),
            other => {
                anyhow::bail!(
                    "unsupported kv_codec '{other}' (expected fp16, int8, fp8, nvfp4, tq4_nc)"
                )
            }
        }
    }
}

fn default_true() -> bool {
    true
}

/// Which parts of the engine's state live in host RAM instead of VRAM.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct HostMemory {
    /// L2 pinned CPU RAM HiCache capacity in GiB (`0.0` disables L2 offload).
    #[serde(default)]
    pub hicache_cpu_gb: f32,
    /// Keep the token embedding of the pipeline stage that holds it in host RAM (mapped, read over
    /// UVA by the gather kernel) instead of VRAM. The plan resolves whether it applies; see
    /// `SM70ExecutionPlan::embed_on_host`.
    #[serde(default)]
    pub embed_on_host: bool,
}

/// Strongly-typed 1Cat 2.0 Engine Configuration (25 fields; strictly <= 25).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineConfig {
    pub model_path: PathBuf,
    pub pack_dir: PathBuf,
    pub served_name: Option<String>,
    /// Tensor-parallel width of every pipeline stage and the stage this process runs
    /// (`stage_layout.own_stage()`): the one description of the run's shape.
    pub stage_layout: StageLayout,
    pub pp_master: Option<String>,
    pub devices: Vec<i32>,
    pub max_context: usize,
    pub max_concurrency: usize,
    pub prefill_chunk: usize,
    pub block_size: usize,
    pub kv_codec: KvCodecKind,
    pub gpu_memory_util: f32,
    pub strict_plan: bool,
    pub enable_cudagraph: bool,
    pub enable_prefix_cache: bool,
    pub min_sm_clock_mhz: i32,
    pub host: String,
    pub port: u16,
    pub loader_threads: usize,
    pub repack_qpn2_on_load: bool,
    /// Speculative draft steps (0 disables; 1..=7 supports MTP4, DSpark5, DFlash2-7).
    pub mtp_steps: usize,
    /// State kept in host RAM instead of VRAM (HiCache KV offload, token embedding).
    #[serde(default)]
    pub host_memory: HostMemory,
    /// Adaptive Speculative Decoding (dynamically adjusts active draft width `k` in `2..=mtp_steps`;
    /// `false` forces fixed `mtp_steps` for historical regression benchmarks).
    #[serde(default = "default_true")]
    pub spec_dynamic: bool,
    /// The tensor list of rank 0 of the drafter pack of a run that was given a GLM-5.3 drafter:
    /// every stage plans with it, whether its pack holds the drafter or not. `None`: the planner
    /// looks for the drafter pack beside the stage's pack.
    #[serde(default)]
    pub drafter_manifest: Option<PackManifest>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            pack_dir: PathBuf::new(),
            served_name: None,
            stage_layout: StageLayout::default(),
            pp_master: None,
            devices: Vec::new(),
            max_context: 32768,
            max_concurrency: 64,
            prefill_chunk: 4096,
            block_size: 16,
            kv_codec: KvCodecKind::Fp16,
            gpu_memory_util: 0.90,
            strict_plan: true,
            enable_cudagraph: true,
            enable_prefix_cache: true,
            min_sm_clock_mhz: 1200,
            host: "0.0.0.0".to_string(),
            port: 18000,
            loader_threads: 2,
            repack_qpn2_on_load: true,
            mtp_steps: 4,
            host_memory: HostMemory::default(),
            spec_dynamic: true,
            drafter_manifest: None,
        }
    }
}

impl EngineConfig {
    /// Cards of all stages together.
    pub fn world_size(&self) -> usize {
        self.stage_layout.world_size()
    }

    /// Number of pipeline stages.
    pub fn pp_size(&self) -> usize {
        self.stage_layout.num_stages()
    }

    /// The pipeline stage this process runs.
    pub fn pp_stage(&self) -> usize {
        self.stage_layout.own_stage()
    }

    /// Tensor-parallel width of this process's own stage.
    pub fn tp_size(&self) -> usize {
        self.stage_layout.own_width()
    }

    /// The same run seen from stage `stage`: `tp_size()` is then that stage's width.
    pub fn for_stage(&self, stage: usize) -> Result<Self> {
        Ok(Self {
            stage_layout: self.stage_layout.clone().at_stage(stage)?,
            ..self.clone()
        })
    }

    pub fn resolved_devices(&self) -> Vec<i32> {
        if self.devices.is_empty() {
            // Each pipeline stage node owns the cards of its own stage (multi-node PPxTP).
            (0..self.tp_size() as i32).collect()
        } else {
            self.devices.clone()
        }
    }

    /// The selected cards: as many as this process's stage or all stages need, each at most once per
    /// tensor-parallel group.
    pub(crate) fn validated_devices(&self) -> Result<Vec<i32>> {
        let selected_ids = self.resolved_devices();
        if selected_ids.len() != self.tp_size() && selected_ids.len() != self.world_size() {
            anyhow::bail!(
                "selected devices ({:?}) count {} != local tp_size ({}) or world_size ({})",
                selected_ids,
                selected_ids.len(),
                self.tp_size(),
                self.world_size()
            );
        }

        for group in self.tp_groups() {
            for (i, id) in group.iter().enumerate() {
                if group[..i].contains(id) {
                    anyhow::bail!("duplicate GPU device {id} in TP group {group:?}");
                }
            }
        }
        Ok(selected_ids)
    }

    /// The cards of every stage out of `all` when it lists the cards of all stages of a pipeline,
    /// `None` without pipeline parallelism or when `all` holds only this process's stage.
    pub(crate) fn stage_groups<'a, T>(&self, all: &'a [T]) -> Option<Vec<&'a [T]>> {
        if self.pp_size() <= 1 {
            return None;
        }
        self.stage_layout.split_cards(all).ok()
    }

    /// True when the stage planner sizes this run: a pipeline of a family that is not looped (a
    /// looped one, GLM-5.4, budgets its stages from its own config). Such a plan is computed from the
    /// cards' total VRAM (`total * gpu_memory_util`), not from what happens to be free in the
    /// process that plans; each stage checks before loading that its own cards have free what it
    /// cannot run without.
    pub(crate) fn plans_by_stage(&self, family: ModelFamily) -> bool {
        self.pp_size() > 1 && !family.uses_looped_pp()
    }

    /// The cards this process's pipeline stage runs on: its own stage's entries when the list
    /// covers all stages, the whole list otherwise. Free memory is measured on these cards only;
    /// the layer split depends only on the number of stages.
    pub fn stage_devices(&self) -> Vec<i32> {
        let all = self.resolved_devices();
        match self.stage_groups(&all) {
            Some(groups) => groups[self.pp_stage()].to_vec(),
            None => all,
        }
    }

    /// The card of the audio tower: the requested one, else the last card of this process's
    /// pipeline stage.
    pub fn audio_tower_device(&self, requested: Option<i32>) -> i32 {
        requested.unwrap_or_else(|| self.stage_devices().last().copied().unwrap_or(0))
    }

    /// The card groups whose members exchange tensor-parallel collectives: one group per pipeline
    /// stage when the list covers all stages, otherwise the whole list (no pipeline parallelism, or
    /// only the cards of this process's stage).
    pub fn tp_groups(&self) -> Vec<Vec<i32>> {
        let all = self.resolved_devices();
        match self.stage_groups(&all) {
            Some(groups) => groups.into_iter().map(<[i32]>::to_vec).collect(),
            None => vec![all],
        }
    }

    /// Whether every tensor-parallel group is fully NVLink-meshed (or, for eight cards, a 2x4
    /// dual-island bridge). Collectives run inside one stage, so the cards of different stages need
    /// no link between them.
    pub fn nvlink_full_mesh(&self, hw_infos: &[DeviceInfo]) -> bool {
        if self.stage_layout.uniform_width() == Some(1) {
            return true;
        }
        self.tp_groups().iter().all(|group| {
            let members: Vec<&DeviceInfo> = group
                .iter()
                .filter_map(|&id| hw_infos.iter().find(|h| h.device_id == id))
                .collect();
            crate::topology::has_nvlink_p2p_topology(&members, group)
        })
    }

    pub fn effective_served_name(&self) -> String {
        if let Some(ref name) = self.served_name {
            return name.clone();
        }
        self.model_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("1cat-model")
            .to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_codec_parsing_and_geometry_invariants() {
        assert_eq!(KvCodecKind::parse_str("fp16").unwrap(), KvCodecKind::Fp16);
        assert_eq!(KvCodecKind::parse_str("F16").unwrap(), KvCodecKind::Fp16);
        assert_eq!(
            KvCodecKind::parse_str("int8").unwrap(),
            KvCodecKind::Int8PerTokenHead
        );
        assert_eq!(
            KvCodecKind::parse_str("int8_per_token_head").unwrap(),
            KvCodecKind::Int8PerTokenHead
        );
        assert_eq!(KvCodecKind::parse_str("fp8").unwrap(), KvCodecKind::Fp8E4m3);
        assert_eq!(
            KvCodecKind::parse_str("nvfp4").unwrap(),
            KvCodecKind::Nvfp4Planar
        );
        assert_eq!(
            KvCodecKind::parse_str("fp4").unwrap(),
            KvCodecKind::Nvfp4Planar
        );
        assert!(KvCodecKind::parse_str("int2").is_err());

        assert_eq!(KvCodecKind::Fp16.bytes_per_elem_x2(), 4);
        assert!(!KvCodecKind::Fp16.has_scales());
        assert_eq!(KvCodecKind::Int8PerTokenHead.bytes_per_elem_x2(), 2);
        assert!(KvCodecKind::Int8PerTokenHead.has_scales());
        assert_eq!(KvCodecKind::Fp8E4m3.bytes_per_elem_x2(), 2);
        assert!(KvCodecKind::Fp8E4m3.has_scales());
        assert_eq!(KvCodecKind::Nvfp4Planar.bytes_per_elem_x2(), 1);
        assert!(KvCodecKind::Nvfp4Planar.has_scales());
        assert_eq!(
            KvCodecKind::parse_str("tq4_nc").unwrap(),
            KvCodecKind::Tq4Nc
        );
        assert_eq!(KvCodecKind::parse_str("tq4").unwrap(), KvCodecKind::Tq4Nc);
        assert_eq!(KvCodecKind::Tq4Nc.bytes_per_elem_x2(), 1);
        assert!(KvCodecKind::Tq4Nc.has_scales());
        assert_eq!(KvCodecKind::Tq4Nc.to_ffi(), OnecatKvCodec::ONECAT_KV_TQ4_NC);

        assert_eq!(KvCodecKind::Fp16.to_ffi(), OnecatKvCodec::ONECAT_KV_FP16);
        assert_eq!(
            KvCodecKind::Int8PerTokenHead.to_ffi(),
            OnecatKvCodec::ONECAT_KV_INT8_PER_TOKEN_HEAD
        );
        assert_eq!(
            KvCodecKind::Fp8E4m3.to_ffi(),
            OnecatKvCodec::ONECAT_KV_FP8_E4M3
        );
        assert_eq!(
            KvCodecKind::Nvfp4Planar.to_ffi(),
            OnecatKvCodec::ONECAT_KV_NVFP4_PLANAR
        );
    }

    #[test]
    fn engine_config_defaults_and_topology_helpers() {
        let mut cfg = EngineConfig::default();
        assert_eq!(cfg.tp_size(), 4);
        assert_eq!(cfg.pp_size(), 1);
        assert_eq!(cfg.prefill_chunk, 4096);
        assert!(cfg.enable_prefix_cache);
        assert_eq!(cfg.host_memory, HostMemory::default());
        assert_eq!(cfg.host_memory.hicache_cpu_gb, 0.0);
        assert!(!cfg.host_memory.embed_on_host);
        assert!(cfg.spec_dynamic);
        assert_eq!(cfg.world_size(), 4);
        assert_eq!(cfg.resolved_devices(), vec![0, 1, 2, 3]);
        assert_eq!(cfg.effective_served_name(), "1cat-model");

        cfg.stage_layout = StageLayout::uniform(4, 4).unwrap();
        assert_eq!(cfg.world_size(), 16);
        assert_eq!(cfg.resolved_devices(), vec![0, 1, 2, 3]);

        cfg.devices = vec![2, 3];
        assert_eq!(cfg.resolved_devices(), vec![2, 3]);

        cfg.model_path = PathBuf::from("/mnt/models/Qwen4-35B-A3B-FP8");
        assert_eq!(cfg.effective_served_name(), "Qwen4-35B-A3B-FP8");
        cfg.served_name = Some("custom-qwen4".to_string());
        assert_eq!(cfg.effective_served_name(), "custom-qwen4");
    }

    #[test]
    fn a_config_always_runs_a_stage_of_its_layout() {
        let layout = StageLayout::parse("1,2,2").unwrap();
        assert!(layout.clone().at_stage(3).is_err());
        let cfg = EngineConfig {
            stage_layout: layout.at_stage(2).unwrap(),
            ..EngineConfig::default()
        };
        assert_eq!((cfg.pp_stage(), cfg.tp_size()), (2, 2));
        let first = cfg.for_stage(0).unwrap();
        assert_eq!((first.pp_stage(), first.tp_size()), (0, 1));
        assert_eq!(first.stage_layout.widths(), cfg.stage_layout.widths());
        assert!(cfg.for_stage(3).is_err());
    }

    #[test]
    fn stages_of_different_widths_take_their_cards_and_groups_from_the_layout() {
        let cfg = EngineConfig {
            stage_layout: StageLayout::parse("1,2,2").unwrap(),
            devices: vec![1, 3, 4, 0, 2],
            ..EngineConfig::default()
        };
        assert_eq!(cfg.tp_groups(), vec![vec![1], vec![3, 4], vec![0, 2]]);
        for (stage, cards) in [(0, vec![1]), (1, vec![3, 4]), (2, vec![0, 2])] {
            assert_eq!(cfg.for_stage(stage).unwrap().stage_devices(), cards);
        }
        // A node that lists only the cards of its own stage runs on exactly those.
        let node = EngineConfig {
            stage_layout: StageLayout::parse("1,2,2").unwrap().at_stage(1).unwrap(),
            devices: vec![6, 7],
            ..EngineConfig::default()
        };
        assert_eq!(node.tp_groups(), vec![vec![6, 7]]);
        assert_eq!(node.stage_devices(), vec![6, 7]);
    }

    #[test]
    fn audio_tower_takes_the_last_card_of_the_own_stage() {
        let cfg = EngineConfig {
            stage_layout: StageLayout::parse("1,2,2").unwrap().at_stage(1).unwrap(),
            devices: vec![1, 3, 4, 0, 2],
            ..EngineConfig::default()
        };
        assert_eq!(cfg.audio_tower_device(None), 4);
        assert_eq!(cfg.audio_tower_device(Some(0)), 0);
    }
}
