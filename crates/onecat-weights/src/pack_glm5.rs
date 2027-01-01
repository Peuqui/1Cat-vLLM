// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Pure-Rust streaming per-PP-stage `.1cw` packer for the text model of GLM-5.3-Flash (34 KDA +
// 11 sparse-MLA layers, 4-stream mHC, 3 dense + 42 NVFP4 MoE layers). One `rank{r}.1cw` per card
// of a stage; a stage of width 1 is the pipeline over single cards. The frame (writers, headers,
// `stage_info.json`) follows the stage width; the per-tensor cuts of a wider stage follow the
// `onecat_plan::TpSplit` of each tensor.

use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use onecat_plan::{
    GLM_EXPERT_SCALES, GlmTpDims, ModelConfig, STAGE_INFO_STAGE, STAGE_INFO_VISION_TOWER,
    glm_arena_bytes, glm_embedding_tensor, glm_head_tensors, glm_layer_tensors,
};
use serde_json::json;
use tracing::info;

use crate::auto_pack::PackSummary;
use crate::fp8_block128::ensure_fp16_finite;
use crate::glm_layer_plan::{LayerPlan, Phase};
use crate::glm_tp_cut::{CutEntry, RankBytes};
use crate::pack_dsv41::{compute_stage_layer_range, resolve_pp_partition};
use crate::pack_dsv41_layers::{emit_rep_bytes, finalize_and_verify};
use crate::pack_glm5_layers::{prepare_glm5_head_entries, prepare_glm5_layer_entries};
use crate::pack_glm5_vision::{GlmVisionSpec, emit_vision_tensors, planned_vision_tower};
use crate::pack_qwen4::pack_qwen4_moe::{
    ensure_gate_up_share_scale, prepare_moe_or_dense_mlp, write_moe_payload_for_rank,
};
use crate::pack_qwen4_aux::{packer_threads, run_ordered_pipeline, write_ranks_parallel};
use crate::pack_staging::PackStaging;
use crate::st_reader::RawSafetensorsStore;
use crate::stage_split::{PP_PARTITION_KEY, STAGE_INFO_FILE};
use crate::stream_writer::{
    StreamingOnecwWriter, bytes_to_fp16_raw, copy_support_files_with_compat,
};

/// Base tag of the auto-pack cache entries of GLM checkpoints. Raise its number
/// with every change of what the packer writes that a loader of this build does not read as before:
/// older entries are then packed again instead of being refused at every start.
pub(crate) const GLM5_PACK_CACHE_TAG: &str = "auto_glm5_v2";

/// Source tensor-name prefix of the checkpoint's text model.
pub(crate) const GLM5_TEXT_PREFIX: &str = "model.language_model";

/// Routed experts of one layer are ~2 GiB prepared; keep two in flight.
const EXPERT_PIPELINE_DEPTH: usize = 2;

#[derive(Debug, Clone)]
pub struct Glm5PackOptions {
    /// Cards of the stage: one `rank{r}.1cw` each.
    pub tp: usize,
    pub pp_size: usize,
    pub pp_stage: usize,
    pub layer_split: Option<String>,
    /// Records a hash of every tensor, the routed experts included, which the loader checks while
    /// it reads the pack. A pack without hashes loads unchecked.
    pub checksum: bool,
}

impl Default for Glm5PackOptions {
    fn default() -> Self {
        Self {
            tp: 1,
            pp_size: 1,
            pp_stage: 0,
            layer_split: None,
            checksum: true,
        }
    }
}

/// Source name of the text model's token embedding.
fn target_embedding_key() -> String {
    format!("{GLM5_TEXT_PREFIX}.embed_tokens.weight")
}

/// The embedding is copied, not cut: its shape is checked against the config, which the tensor
/// list sizes it and the head from.
pub(crate) fn ensure_embedding_shape(store: &RawSafetensorsStore, cfg: &ModelConfig) -> Result<()> {
    let key = target_embedding_key();
    let shape = store.meta(&key).map(|meta| meta.shape.clone());
    let listed = [cfg.vocab_size, cfg.hidden_size];
    ensure!(
        shape.as_deref() == Some(&listed[..]),
        "'{key}' has the shape {shape:?}, the config states {listed:?}"
    );
    Ok(())
}

/// The target's token embedding in FP16 with its shape, as the first stage and the drafter pack
/// store it. A value FP16 cannot hold is an error: it would reach every token as Inf.
pub(crate) fn target_embedding_fp16(
    store: &RawSafetensorsStore,
    cfg: &ModelConfig,
) -> Result<(Vec<u8>, Vec<i64>)> {
    let key = target_embedding_key();
    let meta = store
        .meta(&key)
        .with_context(|| format!("the checkpoint has no '{key}'"))?;
    ensure_embedding_shape(store, cfg)?;
    let fp16 = bytes_to_fp16_raw(meta.dtype, &store.read_tensor(&key)?)?;
    ensure_fp16_finite(&key, &fp16)?;
    Ok((fp16, meta.shape.iter().map(|&d| d as i64).collect()))
}

/// Where a stage sits in its pipeline and how wide it is: what every rank file's header records.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StageFrame {
    pub(crate) width: usize,
    pub(crate) pp_size: usize,
    pub(crate) pp_stage: usize,
    pub(crate) first_layer: usize,
    pub(crate) end_layer: usize,
}

/// One writer per rank of the stage: `rank{r}.1cw` with `rank == r`, `world_size == tp_size ==
/// width`, and the stage in the header's `reserved` field. The width is one the packer has checked.
pub(crate) fn open_rank_writers(
    out_dir: &Path,
    arch: &str,
    frame: &StageFrame,
) -> Result<Vec<StreamingOnecwWriter>> {
    (0..frame.width)
        .map(|rank| {
            StreamingOnecwWriter::create(
                out_dir.join(format!("rank{rank}.1cw")),
                rank as u32,
                frame.width as u32,
                frame.width as u32,
                frame.pp_size as u32,
                frame.pp_stage as u32,
                Some(frame.first_layer),
                Some(frame.end_layer),
                arch,
                false,
            )
        })
        .collect()
}

/// Writes `entry` into every rank's file: whole where every rank holds it whole, else each rank
/// its own slice.
fn emit_cut_entry(
    writers: &mut [StreamingOnecwWriter],
    entry: &CutEntry,
    checksum: bool,
) -> Result<()> {
    match &entry.bytes {
        RankBytes::Whole(bytes) => emit_rep_bytes(
            writers,
            &entry.name,
            bytes,
            entry.dtype,
            entry.layout,
            entry.shape.clone(),
            checksum,
        ),
        RankBytes::PerRank(_) => write_ranks_parallel(writers, |rank, writer| {
            let bytes = entry.bytes.of(rank)?;
            writer.add_tensor(
                &entry.name,
                Some(bytes),
                entry.dtype,
                entry.layout,
                entry.shape.clone(),
                bytes.len() as u64,
                false,
                1.0,
                checksum,
            )
        }),
    }
}

/// Bytes the rank files of the stage `opts` names take, from the planner's tensor list, the one the
/// packer checks every layer it writes against.
pub(crate) fn planned_stage_bytes(model_dir: &Path, opts: &Glm5PackOptions) -> Result<u64> {
    let cfg = ModelConfig::from_model_dir(model_dir)?;
    let dims = GlmTpDims::new(&cfg, opts.tp)?;
    let (start, end) = compute_stage_layer_range(
        cfg.num_hidden_layers,
        opts.pp_size,
        opts.pp_stage,
        opts.layer_split.as_deref(),
    )?;
    let mut rank = 0;
    for layer in start..end {
        rank += glm_arena_bytes(&glm_layer_tensors(&cfg, &dims, layer)?);
    }
    if opts.pp_stage == 0 {
        rank += glm_arena_bytes(&[glm_embedding_tensor(&cfg)]);
        let store = RawSafetensorsStore::open(model_dir)?;
        let vision = GlmVisionSpec::of_model_dir(model_dir)?;
        rank += planned_vision_tower(&store, vision.as_ref())?.arena_bytes;
    }
    if opts.pp_stage + 1 == opts.pp_size {
        rank += glm_arena_bytes(&glm_head_tensors(&cfg, &dims)?);
    }
    // Every rank file holds the replicated tensors whole.
    Ok(rank * opts.tp as u64)
}

/// Packs one GLM-5.3-Flash pipeline stage into `rank0.1cw` .. `rank{tp-1}.1cw`.
pub fn pack_glm5_stage(
    model_dir: &Path,
    out_dir: &Path,
    opts: &Glm5PackOptions,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    // The one check of the width, before anything is read or written: it names a width no
    // all-reduce exists for and the model dimension a width does not divide.
    let cfg = ModelConfig::from_model_dir(model_dir)?;
    let dims = GlmTpDims::new(&cfg, opts.tp)?;
    let (pp, stage) = (opts.pp_size, opts.pp_stage);
    let (start_layer, end_layer) = compute_stage_layer_range(
        cfg.num_hidden_layers,
        pp,
        stage,
        opts.layer_split.as_deref(),
    )?;
    let pp_counts = resolve_pp_partition(cfg.num_hidden_layers, pp, opts.layer_split.as_deref())?;
    let (is_first, is_last) = (stage == 0, stage + 1 == pp);
    info!(
        model = %model_dir.display(), arch = %cfg.architecture, pp, stage, start_layer, end_layer,
        experts = cfg.num_experts, workers = packer_threads(),
        "packing GLM-5.3-Flash PP stage to .1cw in pure Rust"
    );

    let store = RawSafetensorsStore::open(model_dir)?;
    // Every stage records the tower the first stage holds: each plans the first stage from it.
    let vision = GlmVisionSpec::of_model_dir(model_dir)?;
    let vision_tower = planned_vision_tower(&store, vision.as_ref())?;
    let mut moe_layers = Vec::new();
    for l in start_layer..end_layer {
        if !cfg.glm_dense_mlp(l)? {
            let mlp = format!("{GLM5_TEXT_PREFIX}.layers.{l}.mlp");
            ensure_gate_up_share_scale(&store, &mlp, cfg.num_experts)?;
            moe_layers.push(l);
        }
    }
    let frame = StageFrame {
        width: opts.tp,
        pp_size: pp,
        pp_stage: stage,
        first_layer: start_layer,
        end_layer,
    };
    let staging = PackStaging::new(out_dir)?;
    let mut writers = open_rank_writers(staging.path(), &cfg.architecture, &frame)?;

    // The writer takes the tensors every rank holds whole first, then the sliced ones.
    if is_first {
        let (fp16, shape) = target_embedding_fp16(&store, &cfg)?;
        emit_rep_bytes(
            &mut writers,
            "embed_tokens.weight",
            &fp16,
            "fp16",
            "row_major",
            shape,
            opts.checksum,
        )?;
        store.release_shard(&target_embedding_key());
    }
    // The vision tower lives on stage 0 only; the planner returns nothing for the other stages.
    emit_vision_tensors(&mut writers, &store, vision.as_ref(), stage, opts.checksum)?;
    let layers = end_layer - start_layer;
    let head_plan = LayerPlan::head(&cfg, &dims)?;
    for phase in [Phase::Whole, Phase::Sliced] {
        if is_last {
            for entry in &prepare_glm5_head_entries(&store, &head_plan, phase)? {
                emit_cut_entry(&mut writers, entry, opts.checksum)?;
            }
        }
        run_ordered_pipeline(
            layers,
            4,
            packer_threads().min(4),
            |off| {
                let layer = start_layer + off;
                let plan = LayerPlan::new(&cfg, &dims, layer)?;
                prepare_glm5_layer_entries(&store, &cfg, &plan, layer, phase)
            },
            |_, entries| {
                for entry in &entries {
                    emit_cut_entry(&mut writers, entry, opts.checksum)?;
                }
                Ok(())
            },
        )?;
        if phase == Phase::Whole {
            for writer in &mut writers {
                writer.finish_replicated_phase()?;
            }
        }
    }

    run_ordered_pipeline(
        moe_layers.len(),
        EXPERT_PIPELINE_DEPTH,
        EXPERT_PIPELINE_DEPTH,
        |i| {
            let l = moe_layers[i];
            let payload = prepare_moe_or_dense_mlp(
                &store,
                &format!("{GLM5_TEXT_PREFIX}.layers.{l}.mlp"),
                &format!("layers.{l}.mlp"),
                cfg.num_experts,
                cfg.hidden_size,
                cfg.moe_intermediate_size,
                opts.tp,
                packer_threads(),
                GLM_EXPERT_SCALES,
            )?;
            LayerPlan::new(&cfg, &dims, l)?.check_experts(&payload)?;
            Ok(payload)
        },
        |_, payload| {
            write_ranks_parallel(&mut writers, |rank, writer| {
                write_moe_payload_for_rank(writer, &payload, rank, opts.checksum)?;
                writer.flush_data()
            })
        },
    )?;

    let stats = finalize_and_verify(writers, false)?;
    let copied = copy_support_files_with_compat(model_dir, staging.path())?;
    let elapsed_s = t0.elapsed().as_secs_f64();
    let total_disk_bytes: u64 = stats.iter().map(|s| s.file_bytes).sum();
    let stage_meta = json!({
        STAGE_INFO_VISION_TOWER: vision_tower,
        "model_arch": cfg.architecture,
        "model_dir": model_dir.display().to_string(),
        "pp_size": pp,
        "tp_size": opts.tp,
        STAGE_INFO_STAGE: stage,
        "start_layer": start_layer,
        "end_layer": end_layer,
        (PP_PARTITION_KEY): pp_counts,
        "num_experts": cfg.num_experts,
        "total_disk_bytes": total_disk_bytes,
        "pack_elapsed_s": (elapsed_s * 1000.0).round() / 1000.0,
        "copied_files": copied,
    });
    fs::write(
        staging.path().join(STAGE_INFO_FILE),
        serde_json::to_vec_pretty(&stage_meta)?,
    )?;
    staging.publish()?;
    Ok(PackSummary {
        out_dir: out_dir.to_path_buf(),
        model_arch: cfg.architecture,
        tp_size: opts.tp,
        pp_size: pp,
        total_disk_bytes,
        arena_bytes: stats[0].arena_bytes,
        replicated_bytes: stats[0].replicated_bytes,
        elapsed_s,
        has_mtp: false,
        has_dflash2: false,
    })
}

#[cfg(test)]
#[path = "pack_glm5_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "pack_glm5_frame_tests.rs"]
mod frame_tests;

#[cfg(test)]
#[path = "pack_glm5_cut_tests.rs"]
mod cut_tests;

#[cfg(test)]
#[path = "pack_glm5_real_cut_tests.rs"]
mod real_cut_tests;
