// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — What one cache entry of a Safetensors model holds.

use std::path::Path;

use anyhow::Result;
use onecat_plan::GLM5_DRAFTER_SIDECAR;

use super::detect::is_glm5_checkpoint;
use super::{HfPackOptions, PackSummary, pack_hf_safetensors_with_options};

/// Packs the cache entry of a Safetensors model. The drafter of a GLM pipeline run is a pack of its
/// own (`pack_hf_safetensors_with_options` makes either the stage or the drafter): the entry of the
/// last stage holds the stage pack and, in `dflash2`, the drafter pack, where the plan finds it.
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
        draft_sequences: None,
        ..opts.clone()
    };
    let stage = pack_hf_safetensors_with_options(model_path, entry_dir, &stage_opts)?;
    if opts.pp_stage + 1 == opts.pp_size {
        let drafter_opts = HfPackOptions {
            pp_size: 1,
            pp_stage: 0,
            layer_split: None,
            ..opts.clone()
        };
        pack_hf_safetensors_with_options(
            model_path,
            &entry_dir.join(GLM5_DRAFTER_SIDECAR),
            &drafter_opts,
        )?;
    }
    Ok(stage)
}
