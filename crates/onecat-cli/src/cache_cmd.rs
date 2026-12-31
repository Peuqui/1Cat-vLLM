// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Pure-Rust `onecat pack` and `onecat cache ls|clear` CLI subcommands.

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use onecat_ops::{BackendInfo, DeviceInfo};
use onecat_plan::{ModelConfig, StageLayout, VALID_TP_WIDTHS, backend_mismatch};
use onecat_weights::{
    GgufPackSidecars, HfPackOptions, OnecwHeader, PackCache, RebalanceStageRequest, SourceFormat,
    pack_gguf_to_onecw_with_sidecars, pack_hf_safetensors_with_options, rebalance_onecw_pp4,
    recorded_layer_split, refresh_gguf_tokenizer_in_pack, resolve_or_prepare_pack_dir_with_options,
    tree_file_bytes,
};
use serde_json::Value;

/// Optional drafter / embedding / vision-projector overlays for transparent auto-packing in
/// `serve` / `bench` / `plan`.
#[derive(Debug, Clone, Default)]
pub(crate) struct PackOverlayArgs {
    pub(crate) dflash2_dir: Option<PathBuf>,
    pub(crate) dspark_dir: Option<PathBuf>,
    pub(crate) embed_from: Option<PathBuf>,
    pub(crate) mmproj: Option<PathBuf>,
    pub(crate) prepack_qpn2: bool,
    pub(crate) shard_embed: bool,
}

/// Auto-detects tensor-parallel size when `--tp` is omitted:
/// 1. Explicit `--devices` length if provided.
/// 2. Existing `.1cw` pack header (`rank0.1cw`) `tp_size` if pointing at a packed directory.
/// 3. Largest valid width (`VALID_TP_WIDTHS`) <= the number of GPUs the loaded backend library
///    serves (fallback `1`).
pub(crate) fn resolve_auto_tp(
    explicit_tp: Option<usize>,
    devices: &[i32],
    model: &Path,
    pack_dir: Option<&Path>,
) -> usize {
    if let Some(tp) = explicit_tp {
        return tp;
    }
    if !devices.is_empty() {
        return devices.len();
    }
    for cand in [pack_dir, Some(model)].into_iter().flatten() {
        let rank0 = if cand.is_file() && cand.file_name().is_some_and(|n| n == "rank0.1cw") {
            cand.to_path_buf()
        } else {
            cand.join("rank0.1cw")
        };
        if let Ok(mut f) = File::open(&rank0) {
            let mut hdr_buf = [0u8; 80];
            if f.read_exact(&mut hdr_buf).is_ok()
                && let Ok(hdr) = OnecwHeader::from_bytes(&hdr_buf)
                && StageLayout::is_valid_width(hdr.tp_size as usize)
            {
                return hdr.tp_size as usize;
            }
        }
    }
    if let (Ok(gpus), Ok(backend)) = (
        onecat_ops::probe_all_devices(),
        onecat_ops::query_backend_info(),
    ) {
        return auto_tp_for_gpus(&gpus, &backend);
    }
    1
}

/// Largest valid TP width (`VALID_TP_WIDTHS`) <= the number of GPUs the loaded backend library
/// serves; the same check as the planner (`backend_mismatch`), so a mixed host counts only the
/// cards of the library's architecture.
fn auto_tp_for_gpus(gpus: &[DeviceInfo], backend: &BackendInfo) -> usize {
    let served = gpus
        .iter()
        .filter(|g| backend_mismatch(backend, g).is_none())
        .count();
    VALID_TP_WIDTHS
        .into_iter()
        .rev()
        .find(|&tp| served >= tp)
        .unwrap_or(1)
}

/// Only apply the DFlash2 default when the caller omitted the draft width.
pub(crate) fn resolve_mtp_steps(
    requested: Option<usize>,
    pack: &Path,
    fallback: usize,
) -> Result<usize> {
    if let Some(k) = requested {
        anyhow::ensure!(k <= 7, "--mtp-steps must be in 0..=7");
        return Ok(k);
    }
    Ok(if onecat_plan::pack_has_dflash2(pack) {
        7
    } else {
        fallback
    })
}

/// Resolves `(effective_model_dir, pack_dir, effective_served_name)` transparently across
/// `.1cw` packs, raw HuggingFace Safetensors directories, and standalone `.gguf` files. A pack made
/// here holds the layout's own stage at that stage's width and the layers `layer_split` gives it
/// (`None`: the packer's default split).
pub(crate) fn resolve_model_and_pack(
    model: &Path,
    explicit_pack_dir: Option<&Path>,
    cache_dir: Option<&Path>,
    served_name: Option<String>,
    layout: &StageLayout,
    layer_split: Option<String>,
    overlays: PackOverlayArgs,
) -> Result<(PathBuf, PathBuf, Option<String>)> {
    if let Some(pack_dir) = explicit_pack_dir
        && pack_dir.join("rank0.diw").is_file()
    {
        let effective_model_dir = if model.is_dir() && model.join("config.json").is_file() {
            model.to_path_buf()
        } else if pack_dir.join("config.json").is_file() {
            pack_dir.to_path_buf()
        } else {
            model.to_path_buf()
        };
        let effective_served_name = if served_name.is_some() {
            served_name
        } else if effective_model_dir.as_path() != model {
            model.file_name().and_then(|n| n.to_str()).map(String::from)
        } else {
            None
        };
        return Ok((
            effective_model_dir,
            pack_dir.to_path_buf(),
            effective_served_name,
        ));
    }
    let tp = layout.own_width();
    let opts = HfPackOptions {
        tp_size: tp,
        pp_size: layout.num_stages(),
        pp_stage: layout.own_stage(),
        layer_split,
        dflash2_dir: overlays.dflash2_dir,
        dspark_dir: overlays.dspark_dir,
        embed_from: overlays.embed_from,
        mmproj: overlays.mmproj,
        prepack_qpn2: overlays.prepack_qpn2,
        dedup_replicated: true,
        shard_embed_tokens: overlays.shard_embed,
        quant_int8_qpn8: false,
    };
    let resolved_pack =
        resolve_or_prepare_pack_dir_with_options(model, explicit_pack_dir, cache_dir, &opts)?;
    {
        use onecat_weights::pack_muse_glimmer_vision as mgv;
        if layout.num_stages() == 1
            && mgv::vision_switched_on()
            && mgv::muse_glimmer_has_vision(model)
        {
            // A failure here only leaves pictures off; the text model still starts.
            if let Err(e) = mgv::ensure_muse_glimmer_vision_pack(model, &resolved_pack, tp.max(1)) {
                tracing::warn!(error = %e, "Muse-Glimmer vision sidecar could not be packed; pictures are refused");
            }
        }
    }
    let effective_model_dir = if model.is_dir() && model.join("config.json").is_file() {
        model.to_path_buf()
    } else if resolved_pack.join("config.json").is_file() {
        resolved_pack.clone()
    } else {
        model.to_path_buf()
    };
    let effective_served_name = if served_name.is_some() {
        served_name
    } else if effective_model_dir.as_path() != model {
        model.file_name().and_then(|n| n.to_str()).map(String::from)
    } else {
        None
    };
    Ok((effective_model_dir, resolved_pack, effective_served_name))
}

/// `layout` with the layers of every stage as the pack at `pack_dir` records them, so the plan
/// prices the layers the stages run. A family whose split only the pack knows (its stages recount
/// their KV blocks from the plan's numbers for exactly these layers) cannot run from a pack without
/// the record; for every other family the plan's split is the packer's default.
pub(crate) fn bind_layout_to_pack(
    layout: StageLayout,
    pack_dir: &Path,
    model_cfg: &ModelConfig,
) -> Result<StageLayout> {
    if layout.num_stages() == 1 {
        return Ok(layout);
    }
    match recorded_layer_split(pack_dir)? {
        Some(counts) => layout.with_layer_split(counts),
        None if model_cfg.family.capabilities().pp_stage_recounts_kv => bail!(
            "the weight pack '{}' does not record the layer split of its pipeline; pack the model \
             again with this version",
            pack_dir.display()
        ),
        None => Ok(layout),
    }
}

pub(crate) struct PackCliArgs {
    pub(crate) model: PathBuf,
    pub(crate) out: PathBuf,
    /// The pipeline shape; the pack holds its own stage at that stage's width.
    pub(crate) layout: StageLayout,
    pub(crate) layer_split: Option<String>,
    pub(crate) dflash2_dir: Option<PathBuf>,
    pub(crate) dspark_dir: Option<PathBuf>,
    pub(crate) embed_from: Option<PathBuf>,
    pub(crate) mmproj: Option<PathBuf>,
    pub(crate) qpn2: bool,
    pub(crate) int8_qpn8: bool,
    pub(crate) dedup_replicated: bool,
    pub(crate) shard_embed: bool,
    pub(crate) refresh_tokenizer: bool,
}

pub(crate) fn run_pack(args: PackCliArgs) -> Result<()> {
    let fmt = SourceFormat::detect(&args.model)?;
    if args.refresh_tokenizer {
        if fmt != SourceFormat::Gguf {
            bail!(
                "--refresh-tokenizer only applies to GGUF sources (got {})",
                fmt.as_str()
            );
        }
        if args.dflash2_dir.is_some()
            || args.dspark_dir.is_some()
            || args.embed_from.is_some()
            || args.mmproj.is_some()
            || args.layer_split.is_some()
            || args.layout.num_stages() != 1
            || args.qpn2
            || args.int8_qpn8
            || args.shard_embed
        {
            bail!(
                "--refresh-tokenizer only refreshes tokenizer metadata in-place and cannot be combined with weight-packing options (--dflash2-dir, --dspark-dir, --embed-from, --mmproj, --layer-split, --pp, --pp-stage, --qpn2, --int8-qpn8, --shard-embed)"
            );
        }
        let profile = refresh_gguf_tokenizer_in_pack(&args.model, &args.out)?;
        println!(
            "[onecat pack] REFRESHED GGUF tokenizer (profile={profile}) in {}",
            args.out.display()
        );
        return Ok(());
    }
    let tp = args.layout.own_width();
    let pp = args.layout.num_stages();
    let summary = match fmt {
        SourceFormat::Safetensors => pack_hf_safetensors_with_options(
            &args.model,
            &args.out,
            &HfPackOptions {
                tp_size: tp,
                pp_size: pp,
                pp_stage: args.layout.own_stage(),
                layer_split: args.layer_split,
                dflash2_dir: args.dflash2_dir,
                dspark_dir: args.dspark_dir,
                embed_from: args.embed_from,
                mmproj: args.mmproj,
                prepack_qpn2: args.qpn2,
                dedup_replicated: args.dedup_replicated,
                shard_embed_tokens: args.shard_embed,
                quant_int8_qpn8: args.int8_qpn8,
            },
        )?,
        SourceFormat::Gguf => {
            if args.shard_embed {
                bail!(
                    "--shard-embed is only supported for Mistral 5 and Qwen4-MoE Safetensors models (got gguf)"
                );
            }
            if args.int8_qpn8 {
                bail!(
                    "--int8-qpn8 is only supported for Muse-Glimmer Safetensors models (got gguf)"
                );
            }
            pack_gguf_to_onecw_with_sidecars(
                &args.model,
                &args.out,
                tp,
                pp,
                args.dedup_replicated,
                GgufPackSidecars {
                    dflash2_dir: args.dflash2_dir.as_deref(),
                    mmproj: args.mmproj.as_deref(),
                },
            )?
        }
        SourceFormat::Onecw => {
            bail!(
                "'{}' is already a .1cw weight pack (no re-packing needed)",
                args.model.display()
            );
        }
    };
    println!("{}", format_pack_done_line(&summary));
    Ok(())
}

pub(crate) fn format_pack_done_line(summary: &onecat_weights::PackSummary) -> String {
    format!(
        "[onecat pack] DONE in {:.2}s | arch={} | tp={} pp={} | disk={:.2} GB | arena={:.2} GB | rep={:.2} GB | mtp={} dflash2={} | out={}",
        summary.elapsed_s,
        summary.model_arch,
        summary.tp_size,
        summary.pp_size,
        summary.total_disk_bytes as f64 / 1e9,
        summary.arena_bytes as f64 / 1e9,
        summary.replicated_bytes as f64 / 1e9,
        summary.has_mtp,
        summary.has_dflash2,
        summary.out_dir.display(),
    )
}

pub(crate) fn run_rebalance_pp(req: RebalanceStageRequest) -> Result<()> {
    let summary = rebalance_onecw_pp4(&req)?;
    for info in &summary.ranks {
        println!(
            "[rebalance] stage={} rank={} layers=[{}..{}) tensors={} data={:.2}GB arena={:.2}GB",
            summary.pp_stage,
            info.rank,
            summary.start_layer,
            summary.end_layer,
            info.num_tensors,
            info.data_bytes as f64 / 1e9,
            info.arena_bytes as f64 / 1e9,
        );
    }
    println!(
        "[rebalance] DONE stage={} in {:.2}s -> {}",
        summary.pp_stage,
        summary.elapsed_s,
        summary.out_dir.display()
    );
    Ok(())
}

pub(crate) fn run_cache_ls(cache_dir: Option<&Path>) -> Result<()> {
    let cache = match cache_dir {
        Some(r) => PackCache::new(r),
        None => PackCache::default_location(),
    };
    let root = cache.root();
    println!("Pack cache root: {}", root.display());
    if !root.is_dir() {
        println!("(empty — directory does not exist yet)");
        return Ok(());
    }

    let mut entries: Vec<(String, u64, usize, String, String)> = Vec::new();
    let mut grand_total = 0u64;
    for p in cache.entries()? {
        let name = p
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let (bytes, ranks) = dir_pack_stats(&p)?;
        grand_total += bytes;
        let (arch, src) = read_pack_meta_info(&p);
        entries.push((name, bytes, ranks, arch, src));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    if entries.is_empty() {
        println!("(empty)");
        return Ok(());
    }
    println!(
        "{:<34} {:<6} {:<10} {:<30} SOURCE",
        "FINGERPRINT", "RANKS", "SIZE (GB)", "ARCH"
    );
    for (name, bytes, ranks, arch, src) in &entries {
        println!(
            "{:<34} {:<6} {:<10.2} {:<30} {}",
            name,
            ranks,
            *bytes as f64 / 1e9,
            arch,
            src
        );
    }
    println!(
        "\nTotal: {} cached pack(s), {:.2} GB",
        entries.len(),
        grand_total as f64 / 1e9
    );
    Ok(())
}

pub(crate) fn run_cache_clear(cache_dir: Option<&Path>) -> Result<()> {
    let cache = match cache_dir {
        Some(r) => PackCache::new(r),
        None => PackCache::default_location(),
    };
    let root = cache.root();
    if !root.is_dir() {
        println!(
            "Cache directory '{}' does not exist (0 bytes freed).",
            root.display()
        );
        return Ok(());
    }
    let (removed, freed, busy) = cache.clear()?;
    if busy > 0 {
        eprintln!("Skipped {busy} cache entries being packed.");
    }
    println!(
        "Cleared {} cached pack(s) from '{}' ({:.2} GB freed).",
        removed,
        root.display(),
        freed as f64 / 1e9
    );
    Ok(())
}

/// Bytes of a cache entry, counted as `cache clear` counts what it frees, and its rank files.
fn dir_pack_stats(dir: &Path) -> Result<(u64, usize)> {
    let mut ranks = 0usize;
    for entry in fs::read_dir(dir)? {
        let p = entry?.path();
        if p.is_file()
            && p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("1cw"))
        {
            ranks += 1;
        }
    }
    Ok((tree_file_bytes(dir)?, ranks))
}

fn read_pack_meta_info(dir: &Path) -> (String, String) {
    let val = onecat_plan::ModelConfig::pack_metadata(dir).unwrap_or_default();
    let arch = val
        .get("model_arch")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_string();
    let src = val
        .get("source_model")
        .and_then(Value::as_str)
        .unwrap_or("-")
        .to_string();
    (arch, src)
}

#[cfg(test)]
#[path = "cache_cmd_tests.rs"]
mod tests;
