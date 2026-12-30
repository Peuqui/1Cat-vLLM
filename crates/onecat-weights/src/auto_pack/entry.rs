// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// What one pack cache entry of a Safetensors model is called and takes on disk.

use std::borrow::Cow;
use std::path::Path;

use anyhow::Result;

use super::HfPackOptions;
use super::detect::is_glm5_checkpoint;
use crate::cache::source_weight_bytes;
use crate::pack_glm5::{GLM5_PACK_CACHE_TAG, Glm5PackOptions, planned_stage_bytes};
use crate::pack_wna16::detect_wna16_config;
use crate::source::SourceFormat;

/// Weight bytes the entry of a Safetensors model takes on disk, for the space check before packing.
/// A GLM entry is priced from the planner's tensor list of its own stage; every other model at
/// the size of its source weights.
pub(crate) fn entry_weight_bytes(model_path: &Path, opts: &HfPackOptions) -> Result<u64> {
    let cfg_dir = config_dir(model_path);
    if !is_glm5_checkpoint(cfg_dir)? {
        return Ok(source_weight_bytes(model_path));
    }
    let stage = Glm5PackOptions {
        tp: opts.tp_size,
        pp_size: opts.pp_size,
        pp_stage: opts.pp_stage,
        layer_split: opts.layer_split.clone(),
        ..Glm5PackOptions::default()
    };
    planned_stage_bytes(cfg_dir, &stage)
}

pub(super) fn config_dir(model_path: &Path) -> &Path {
    if model_path.is_file() {
        model_path.parent().unwrap_or_else(|| Path::new("."))
    } else {
        model_path
    }
}

/// The options an auto-pack entry is named and packed with. `onecat serve` asks for prepacked
/// QPN2 planes unless told otherwise. The GLM-5.3 packer builds none, so for its entries the wish
/// is dropped here: it names no second, identical entry and refuses no start.
pub(super) fn entry_options<'a>(
    fmt: SourceFormat,
    cfg_dir: &Path,
    opts: &'a HfPackOptions,
) -> Result<Cow<'a, HfPackOptions>> {
    if fmt == SourceFormat::Safetensors && opts.prepack_qpn2 && is_glm5_checkpoint(cfg_dir)? {
        return Ok(Cow::Owned(HfPackOptions {
            prepack_qpn2: false,
            ..opts.clone()
        }));
    }
    Ok(Cow::Borrowed(opts))
}

/// The tag the cache key of an entry starts from: one per packer family and format.
pub(super) fn base_cache_tag(fmt: SourceFormat, cfg_dir: &Path) -> Result<&'static str> {
    Ok(match fmt {
        SourceFormat::Safetensors if detect_wna16_config(cfg_dir)?.is_some() => "auto_v21_wna16",
        SourceFormat::Safetensors if is_glm5_checkpoint(cfg_dir)? => GLM5_PACK_CACHE_TAG,
        SourceFormat::Safetensors => "auto_v2_st",
        SourceFormat::Gguf => "auto_v23_gguf",
        SourceFormat::Onecw => unreachable!(),
    })
}
