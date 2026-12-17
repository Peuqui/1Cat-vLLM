// SPDX-License-Identifier: Apache-2.0
// Hardware/model facts shared by all acceleration axes (`accel.rs`).
//
// Architecture is never compared against (major, minor) literals here: the SM70 family
// membership and the NVLink LL capability both come from `backend.rs`.

use onecat_ops::DeviceInfo;

use crate::backend::{ArchBackend, BackendCapabilities};
use crate::config::EngineConfig;
use crate::model_config::{ModelConfig, ModelFamily};

pub(super) struct AccelContext {
    /// All selected devices are served by the SM70 family library (Volta and Turing).
    pub sm70_family: bool,
    /// At least one selected device is Turing (`sm_75`): m8n8k4 tensor ops are emulated there and
    /// only kernels with an `sm_75` CTest may be selected for it.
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

        let family_backends: Option<Vec<ArchBackend>> = selected_hw
            .iter()
            .map(|h| ArchBackend::sm70_family_from_compute_capability(h.sm_major, h.sm_minor))
            .collect();
        let family_backends = family_backends.filter(|backends| !backends.is_empty());
        let sm70_family = family_backends.is_some();
        let backends = family_backends.unwrap_or_default();

        let has_turing = backends.contains(&ArchBackend::Sm75);
        let lacking_ll: Vec<&str> = backends
            .iter()
            .filter(|b| !BackendCapabilities::baseline_for_arch(**b).has_nvlink_p2p_ll())
            .map(|b| b.arch_name())
            .collect();
        let nvlink_ll = sm70_family && lacking_ll.is_empty();
        let mut backends_without_ll = lacking_ll;
        backends_without_ll.sort_unstable();
        backends_without_ll.dedup();

        let nvlink_full_mesh = if config.tp_size <= 1 {
            true
        } else if selected_hw.len() < config.tp_size {
            false
        } else {
            selected_hw.iter().all(|info| {
                selected_ids.iter().all(|&peer_id| {
                    if peer_id == info.device_id {
                        true
                    } else {
                        let bit = 1u32.checked_shl(peer_id as u32).unwrap_or(0);
                        (info.nvlink_peers_mask & bit) != 0
                    }
                })
            })
        };

        let vocab_sharded = config.tp_size > 1
            && !model_cfg.tie_word_embeddings
            && model_cfg.vocab_size > 0
            && model_cfg.vocab_size.is_multiple_of(config.tp_size);
        let vocab_owned = vocab_sharded || (config.tp_size == 1 && model_cfg.vocab_size > 0);
        let nvlink_paths = nvlink_ll && nvlink_full_mesh;
        Self {
            sm70_family,
            has_turing,
            nvlink_ll,
            nvlink_full_mesh,
            is_tp4_nvlink: nvlink_paths && config.tp_size == 4,
            is_tp2_or_4_nvlink: nvlink_paths && (config.tp_size == 2 || config.tp_size == 4),
            is_llama_qwen: model_cfg.family == ModelFamily::Qwen35Dense
                && model_cfg.num_gdn_layers() == 0,
            vocab_sharded,
            vocab_owned,
            backends_without_ll: backends_without_ll.join("/"),
        }
    }
}
