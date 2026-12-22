// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Hardware/model facts shared by all acceleration axes (`accel.rs`).
//
// Architecture is never compared against (major, minor) literals here: the SM70 family
// membership and the NVLink LL capability both come from `backend.rs`.

use onecat_ops::DeviceInfo;

use crate::backend::{ArchBackend, BackendCapabilities};
use crate::config::EngineConfig;
use crate::model_config::{ModelConfig, ModelFamily};

pub(super) struct AccelContext {
    /// All selected devices are served by one native kernel set: the SM70 family library (Volta
    /// and Turing) or the SM86 library.
    pub is_native: bool,
    /// All selected devices are Volta (`sm_70`): the HCX collectives and fused paths exist there.
    pub is_sm70_hcx: bool,
    /// Architecture label of the native kernel set in reasons (`SM70` or `SM86`).
    pub arch: &'static str,
    /// At least one selected device is Turing (`sm_75`): ptxas lowers the Volta m8n8k4 tensor ops
    /// to HMMA.884 there, so only kernels with an `sm_75` CTest may be selected for it.
    pub has_turing: bool,
    /// Every selected backend advertises `NVLINK_P2P_LL`.
    pub nvlink_ll: bool,
    pub nvlink_full_mesh: bool,
    pub is_tp4_nvlink: bool,
    pub is_tp2_or_4_nvlink: bool,
    pub is_llama_qwen: bool,
    pub vocab_sharded: bool,
    pub vocab_owned: bool,
    /// Names of selected backends without `NVLINK_P2P_LL` (e.g. `sm75`), for fallback reasons.
    pub backends_without_ll: String,
}

impl AccelContext {
    pub(super) fn probe(
        config: &EngineConfig,
        hw_infos: &[DeviceInfo],
        model_cfg: &ModelConfig,
    ) -> Self {
        let selected_ids = config.resolved_devices();
        let selected_hw: Vec<&DeviceInfo> = selected_ids
            .iter()
            .filter_map(|&dev_id| hw_infos.iter().find(|h| h.device_id == dev_id))
            .collect();

        let backends: Option<Vec<ArchBackend>> = selected_hw
            .iter()
            .map(|h| ArchBackend::from_compute_capability(h.sm_major, h.sm_minor))
            .collect();
        let backends = backends.unwrap_or_default();
        let is_sm70_family =
            !backends.is_empty() && backends.iter().all(|backend| backend.is_sm70_family());
        let is_sm86 = !backends.is_empty() && backends.iter().all(|b| *b == ArchBackend::Sm86);
        let is_native = is_sm70_family || is_sm86;
        let is_sm70_hcx = !backends.is_empty() && backends.iter().all(|b| *b == ArchBackend::Sm70);
        let arch = if is_sm86 { "SM86" } else { "SM70" };

        let has_turing = backends.contains(&ArchBackend::Sm75);
        let lacking_ll: Vec<&str> = backends
            .iter()
            .filter(|b| !BackendCapabilities::baseline_for_arch(**b).has_nvlink_p2p_ll())
            .map(|b| b.arch_name())
            .collect();
        let nvlink_ll = is_native && lacking_ll.is_empty();
        let mut backends_without_ll = lacking_ll;
        backends_without_ll.sort_unstable();
        backends_without_ll.dedup();

        let nvlink_full_mesh = config.tp_size <= 1
            || (selected_hw.len() >= config.tp_size
                && has_nvlink_p2p_topology(&selected_hw, &selected_ids));

        let vocab_sharded = config.tp_size > 1
            && !model_cfg.tie_word_embeddings
            && model_cfg.vocab_size > 0
            && model_cfg.vocab_size.is_multiple_of(config.tp_size);
        let vocab_owned = vocab_sharded || (config.tp_size == 1 && model_cfg.vocab_size > 0);
        let nvlink_paths = nvlink_ll && nvlink_full_mesh;
        Self {
            is_native,
            is_sm70_hcx,
            arch,
            has_turing,
            nvlink_ll,
            nvlink_full_mesh,
            is_tp4_nvlink: nvlink_paths && matches!(config.tp_size, 4 | 8),
            is_tp2_or_4_nvlink: nvlink_paths && (config.tp_size == 2 || config.tp_size == 4),
            is_llama_qwen: model_cfg.family == ModelFamily::Qwen35Dense
                && model_cfg.num_gdn_layers() == 0,
            vocab_sharded,
            vocab_owned,
            backends_without_ll: backends_without_ll.join("/"),
        }
    }
}

/// Returns `true` when `selected_hw` forms either a full-mesh NVLink clique or an 8-GPU
/// 2x4 Dual-Island NVLink bridge (`0..4` and `4..8` full-mesh + direct `i <-> i ^ 4` bridges).
pub(crate) fn has_nvlink_p2p_topology(selected_hw: &[&DeviceInfo], selected_ids: &[i32]) -> bool {
    let has_link = |info: &DeviceInfo, peer_id: i32| -> bool {
        peer_id == info.device_id
            || (info.nvlink_peers_mask & 1u32.checked_shl(peer_id as u32).unwrap_or(0)) != 0
    };
    if selected_hw.len() < selected_ids.len() {
        return false;
    }
    if selected_hw
        .iter()
        .all(|info| selected_ids.iter().all(|&p| has_link(info, p)))
    {
        return true;
    }
    selected_ids.len() == 8
        && selected_hw.iter().enumerate().all(|(i, info)| {
            let island = i & !3;
            (0..4).all(|j| has_link(info, selected_ids[island + j]))
                && has_link(info, selected_ids[i ^ 4])
        })
}
