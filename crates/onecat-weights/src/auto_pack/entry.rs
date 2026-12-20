// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// What one pack cache entry of a Safetensors model holds.

use std::path::Path;

use anyhow::Result;
use onecat_plan::GLM5_DRAFTER_SIDECAR;

use super::detect::is_glm5_checkpoint;
use super::{HfPackOptions, PackSummary, pack_hf_safetensors_with_options};

/// Packs the cache entry of a Safetensors model. A GLM drafter is a pack of its own: the entry of
/// the last stage holds the stage and, in `dflash2`, the drafter, where the plan and the stage
/// loader look for it; the entries of the other stages hold the stage only.
pub(super) fn pack_safetensors_entry(
    model_path: &Path,
    entry_dir: &Path,
    opts: &HfPackOptions,
) -> Result<PackSummary> {
    let cfg_dir = if model_path.is_file() {
        model_path.parent().unwrap_or_else(|| Path::new("."))
    } else {
        model_path
    };
    if opts.dflash2_dir.is_none() || !is_glm5_checkpoint(cfg_dir)? {
        return pack_hf_safetensors_with_options(model_path, entry_dir, opts);
    }
    let stage_opts = HfPackOptions {
        dflash2_dir: None,
        ..opts.clone()
    };
    let mut summary = pack_hf_safetensors_with_options(model_path, entry_dir, &stage_opts)?;
    if opts.pp_stage + 1 == opts.pp_size {
        let drafter_opts = HfPackOptions {
            pp_size: 1,
            pp_stage: 0,
            layer_split: None,
            ..opts.clone()
        };
        let sidecar = entry_dir.join(GLM5_DRAFTER_SIDECAR);
        let drafter = pack_hf_safetensors_with_options(model_path, &sidecar, &drafter_opts)?;
        summary.total_disk_bytes += drafter.total_disk_bytes;
        summary.elapsed_s += drafter.elapsed_s;
        summary.has_dflash2 = true;
    }
    Ok(summary)
}
