// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Packs the GLM-5.3-Flash DFlash2 drafter for the last pipeline stage.
//
// The drafter has no embedding of its own: it embeds the anchor token and the mask tokens with the
// target's table. Only the first pipeline stage holds that table, and the drafter runs on the last,
// so the drafter pack carries a FP16 copy (about 1.27 GB). The drafter's LM head is the target's,
// which the last stage holds already. Nothing loads this pack yet.
//
// On a last stage of several cards every rank holds a slice of the drafter: the projections
// and the codebooks are cut the way the DFlash2 packer cuts them for any tensor-parallel width
// (`pack_dflash2_sharded_phase`), the rest, the embedding copy included, is replicated and stored
// whole in every rank. One `rank{r}.1cw` per rank sits in the sidecar directory.

use std::path::Path;
use std::time::Instant;

use anyhow::{Result, ensure};
use onecat_plan::{
    GLM5_DRAFTER_EMBEDDING, ModelConfig, PackManifest, PackTensor, StageLayout,
    glm_embedding_tensor,
};

use crate::auto_pack::PackSummary;
use crate::onecw_writer::OnecwWriter;
use crate::pack_dflash2::{
    dflash2_codebook_rows, emit_rep_raw, inspect_dflash2_spec, pack_dflash2_replicated_phase,
    pack_dflash2_sharded_phase, planned_dflash2_ranks,
};
use crate::pack_glm5::{ensure_embedding_shape, target_embedding_fp16};
use crate::pack_staging::PackStaging;
use crate::st_reader::RawSafetensorsStore;
use crate::stage_split::STAGE_INFO_FILE;

/// Refuses a drafter that does not fit the model, from the headers of both, before the caller
/// writes a file.
fn check_drafter(drafter_dir: &Path, model_dir: &Path, cfg: &ModelConfig) -> Result<()> {
    ensure_embedding_shape(&RawSafetensorsStore::open(model_dir)?, cfg)?;
    let drafter = inspect_dflash2_spec(drafter_dir)?;
    ensure!(
        drafter.hidden_size == cfg.hidden_size,
        "the drafter's hidden size {} is not the model's {}",
        drafter.hidden_size,
        cfg.hidden_size
    );
    let layers = cfg.num_hidden_layers;
    ensure!(
        drafter
            .target_layer_ids
            .iter()
            .all(|&id| usize::try_from(id).is_ok_and(|id| id < layers)),
        "the drafter reads the layers {:?}, the model has {layers}",
        drafter.target_layer_ids
    );
    ensure!(
        usize::try_from(drafter.mask_token_id).is_ok_and(|id| id < cfg.vocab_size),
        "the drafter's mask token {} is outside the model's vocabulary of {}",
        drafter.mask_token_id,
        cfg.vocab_size
    );
    for rows in dflash2_codebook_rows(drafter_dir)? {
        ensure!(
            rows == cfg.vocab_size,
            "a codebook of the drafter has {rows} rows, the model's vocabulary {}",
            cfg.vocab_size
        );
    }
    Ok(())
}

/// What `rank{r}.1cw` of the drafter pack of a last stage of `tp` cards will list, from the
/// headers: the drafter's tensors in FP16, cut as the packer cuts them, and the target's embedding
/// in every rank. Refuses what the pack would refuse from the headers. The planner of a run that
/// is given the drafter checkpoint plans with this list before anything is packed.
pub fn planned_glm5_drafter_ranks(
    drafter_dir: &Path,
    model_dir: &Path,
    tp: usize,
) -> Result<Vec<PackManifest>> {
    let cfg = ModelConfig::from_model_dir(model_dir)?;
    check_drafter(drafter_dir, model_dir, &cfg)?;
    let mut ranks = planned_dflash2_ranks(drafter_dir, tp)?;
    let embedding = PackTensor {
        name: GLM5_DRAFTER_EMBEDDING.to_string(),
        offset: 0,
        nbytes: glm_embedding_tensor(&cfg).nbytes,
        dtype: "fp16".to_string(),
        layout: "row_major".to_string(),
        shape: vec![cfg.vocab_size as i64, cfg.hidden_size as i64],
    };
    for rank in &mut ranks {
        rank.push(embedding.clone());
    }
    Ok(ranks)
}

/// Arena bytes the rank files of the drafter pack of a last stage of `tp` cards take.
pub(crate) fn planned_drafter_bytes(
    drafter_dir: &Path,
    model_dir: &Path,
    tp: usize,
) -> Result<u64> {
    let ranks = planned_glm5_drafter_ranks(drafter_dir, model_dir, tp)?;
    Ok(ranks.iter().map(|rank| rank.arena_bytes).sum())
}

/// Packs the drafter checkpoint `drafter_dir` and the embedding of the GLM checkpoint `model_dir`
/// into `out_dir/rank{r}.1cw` for the `tp` ranks of the last pipeline stage, the sidecar it loads.
/// `onecat pack --dflash2-dir` of a GLM checkpoint and the auto-pack end here.
pub fn pack_glm5_drafter(
    drafter_dir: &Path,
    model_dir: &Path,
    out_dir: &Path,
    tp: usize,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    StageLayout::check_width(tp)?;
    let cfg = ModelConfig::from_model_dir(model_dir)?;
    check_drafter(drafter_dir, model_dir, &cfg)?;
    // The call of other families writes model and drafter into one folder. This one writes the
    // drafter alone, and publishing it would replace the rank files of a stage.
    ensure!(
        !out_dir.join(STAGE_INFO_FILE).exists(),
        "'{}' holds a stage pack: write the drafter pack into a folder of its own",
        out_dir.display()
    );
    let staging = PackStaging::new(out_dir)?;
    let width = tp as u32;
    let mut writers = (0..width)
        .map(|rank| {
            OnecwWriter::create(
                staging.path().join(format!("rank{rank}.1cw")),
                rank,
                width,
                width,
                1,
                "dflash2",
                // Every rank loads its own file and gets no broadcast: replicated tensors are
                // written whole into each, as in the stage packs.
                false,
                false,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    // The writer takes replicated tensors first, then the sharded ones.
    pack_dflash2_replicated_phase(drafter_dir, &mut writers, tp)?;
    let (fp16, shape) = target_embedding_fp16(&RawSafetensorsStore::open(model_dir)?, &cfg)?;
    emit_rep_raw(&mut writers, GLM5_DRAFTER_EMBEDDING, &fp16, "fp16", shape)?;
    pack_dflash2_sharded_phase(drafter_dir, &mut writers, tp)?;
    let stats = writers
        .into_iter()
        .map(OnecwWriter::finish)
        .collect::<Result<Vec<_>>>()?;
    staging.publish()?;
    Ok(PackSummary {
        out_dir: out_dir.to_path_buf(),
        model_arch: format!("{} drafter", cfg.architecture),
        tp_size: tp,
        pp_size: 1,
        total_disk_bytes: stats.iter().map(|s| s.file_bytes).sum(),
        arena_bytes: stats[0].arena_bytes,
        replicated_bytes: stats[0].replicated_bytes,
        elapsed_s: t0.elapsed().as_secs_f64(),
        has_mtp: false,
        has_dflash2: true,
    })
}

#[cfg(test)]
#[path = "pack_glm5_drafter_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "pack_glm5_drafter_cut_tests.rs"]
mod cut_tests;

#[cfg(test)]
#[path = "pack_glm5_drafter_entry_tests.rs"]
mod entry_tests;

#[cfg(test)]
#[path = "pack_glm5_drafter_list_tests.rs"]
mod list_tests;
