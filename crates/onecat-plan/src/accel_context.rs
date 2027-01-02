// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Hardware and model facts shared by all acceleration axes (`accel.rs`).

use onecat_ops::DeviceInfo;

use crate::ArchBackend;
use crate::config::EngineConfig;
use crate::model_config::{ModelConfig, ModelFamily};

pub(super) struct AccelContext {
    pub is_native: bool,
    pub is_sm70_hcx: bool,
    pub arch: &'static str,
    pub nvlink_full_mesh: bool,
    pub is_tp4_nvlink: bool,
    pub is_tp2_or_4_nvlink: bool,
    pub is_llama_qwen: bool,
    pub vocab_sharded: bool,
    pub vocab_owned: bool,
}

impl AccelContext {
    pub(super) fn probe(
        config: &EngineConfig,
        hw_infos: &[DeviceInfo],
        model_cfg: &ModelConfig,
    ) -> Self {
        // The cards this process runs, so its own library: other pipeline stages may be of
        // another architecture.
        let selected_ids = config.stage_devices();
        let selected_hw: Vec<&DeviceInfo> = selected_ids
            .iter()
            .filter_map(|&dev_id| hw_infos.iter().find(|h| h.device_id == dev_id))
            .collect();

        let cc = |h: &DeviceInfo| ArchBackend::from_compute_capability(h.sm_major, h.sm_minor);
        let first = selected_hw.first().copied().and_then(cc);
        let is_native = first.is_some_and(ArchBackend::is_native_cuda)
            && selected_hw.iter().all(|h| cc(h) == first);
        let arch = first.map_or("SM70", ArchBackend::upper_arch_name);
        let is_sm70_hcx = is_native && first == Some(ArchBackend::Sm70);

        let nvlink_full_mesh = config.tp_size() <= 1 || config.nvlink_full_mesh(hw_infos);

        let vocab_sharded = config.tp_size() > 1
            && !model_cfg.tie_word_embeddings
            && model_cfg.vocab_size > 0
            && model_cfg.vocab_size.is_multiple_of(config.tp_size());
        let vocab_owned = vocab_sharded || (config.tp_size() == 1 && model_cfg.vocab_size > 0);
        Self {
            is_native,
            is_sm70_hcx,
            arch,
            nvlink_full_mesh,
            is_tp4_nvlink: is_native && matches!(config.tp_size(), 4 | 8) && nvlink_full_mesh,
            is_tp2_or_4_nvlink: is_native
                && (config.tp_size() == 2 || config.tp_size() == 4)
                && nvlink_full_mesh,
            is_llama_qwen: model_cfg.family == ModelFamily::Qwen35Dense
                && model_cfg.num_gdn_layers() == 0,
            vocab_sharded,
            vocab_owned,
        }
    }
}
