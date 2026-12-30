// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// What one pack cache entry of a Safetensors model holds.

use std::borrow::Cow;
use std::path::Path;

use anyhow::Result;
use onecat_plan::GLM5_DRAFTER_SIDECAR;

use super::detect::is_glm5_checkpoint;
use super::{HfPackOptions, PackSummary, pack_hf_safetensors_with_options};
use crate::cache::source_weight_bytes;
use crate::pack_glm5::{GLM5_PACK_CACHE_TAG, Glm5PackOptions, planned_stage_bytes};
use crate::pack_glm5_drafter::planned_drafter_bytes;
use crate::pack_wna16::detect_wna16_config;
use crate::source::SourceFormat;

/// Whether the entry of this stage holds the drafter beside the stage: the last stage's does.
fn entry_holds_drafter(opts: &HfPackOptions) -> bool {
    opts.pp_stage + 1 == opts.pp_size
}

/// What to say before an entry with a layer split of its own is packed; `None` for the packer's
/// default split. Flags that change the planned split name another entry, so a start that looks
/// like the last one can pack a whole set again.
pub(super) fn new_split_notice(opts: &HfPackOptions) -> Option<String> {
    let split = opts.layer_split.as_deref()?;
    Some(format!(
        "no cache entry holds stage {} of {} at the layer split {split}: packing it. The split is \
         part of the cache key, so what changes the planned split (the cards, --max-concurrency, \
         --prefill-chunk, --gpu-memory-util and other runtime flags) packs a new set",
        opts.pp_stage, opts.pp_size
    ))
}

/// The options that decide what the entry holds, which its cache key follows. A GLM drafter only
/// goes into the last stage's entry, so switching it does not repack the other stages.
pub(super) fn entry_key_options<'a>(
    cfg_dir: &Path,
    opts: &'a HfPackOptions,
) -> Result<Cow<'a, HfPackOptions>> {
    if opts.dflash2_dir.is_none() || entry_holds_drafter(opts) || !is_glm5_checkpoint(cfg_dir)? {
        return Ok(Cow::Borrowed(opts));
    }
    Ok(Cow::Owned(HfPackOptions {
        dflash2_dir: None,
        ..opts.clone()
    }))
}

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
    let mut bytes = planned_stage_bytes(cfg_dir, &stage)?;
    if let Some(drafter_dir) = &opts.dflash2_dir
        && entry_holds_drafter(opts)
    {
        bytes += planned_drafter_bytes(drafter_dir, cfg_dir, opts.tp_size)?;
    }
    Ok(bytes)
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

/// Packs the cache entry of a Safetensors model. A GLM drafter is a pack of its own: the entry of
/// the last stage holds the stage and, in its subfolder `dflash2`, the drafter; the entries of the
/// other stages hold the stage only.
pub(super) fn pack_safetensors_entry(
    model_path: &Path,
    entry_dir: &Path,
    opts: &HfPackOptions,
) -> Result<PackSummary> {
    let cfg_dir = config_dir(model_path);
    if opts.dflash2_dir.is_none() || !is_glm5_checkpoint(cfg_dir)? {
        return pack_hf_safetensors_with_options(model_path, entry_dir, opts);
    }
    let stage_opts = HfPackOptions {
        dflash2_dir: None,
        ..opts.clone()
    };
    let mut summary = pack_hf_safetensors_with_options(model_path, entry_dir, &stage_opts)?;
    if entry_holds_drafter(opts) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_entry_of_an_own_split_says_why_it_is_packed() {
        assert_eq!(new_split_notice(&HfPackOptions::default()), None);
        let opts = HfPackOptions {
            pp_size: 3,
            pp_stage: 2,
            layer_split: Some("10,14,21".to_string()),
            ..HfPackOptions::default()
        };
        let notice = new_split_notice(&opts).unwrap();
        for said in ["stage 2 of 3", "layer split 10,14,21", "--max-concurrency"] {
            assert!(notice.contains(said), "{notice}");
        }
    }
}
