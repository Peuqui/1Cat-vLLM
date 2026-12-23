// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Packs the GLM-5.3-Flash DFlash2 drafter for the last pipeline stage.
//
// The drafter has no embedding of its own: it embeds the anchor token and the mask tokens with the
// target's table. Only the first pipeline stage holds that table, and the drafter runs on the last,
// so the drafter pack carries a FP16 copy (about 1.27 GB). The planner counts it with the pack's
// other bytes (`arena_bytes`) unless the plan keeps it in host RAM (`--embed-on-host`, see
// `DrafterPlan::embedding_bytes`). The drafter's LM head is the target's, which the last stage
// holds already.
//
// On a last stage of `tp` cards (width 2) every rank holds a slice of the drafter: the projections
// and the codebooks are cut the way the DFlash2 packer cuts them for any tensor-parallel width
// (`pack_dflash2_sharded_phase`), the rest, the embedding copy included, is replicated and stored
// whole in every rank. One `rank{r}.1cw` per rank sits in the sidecar directory.

use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use onecat_plan::{GLM5_DRAFTER_EMBEDDING, StageLayout};

use crate::auto_pack::PackSummary;
use crate::onecw_writer::OnecwWriter;
use crate::pack_dflash2::{
    emit_rep_raw, inspect_dflash2_spec, pack_dflash2_replicated_phase, pack_dflash2_sharded_phase,
};
use crate::pack_glm5::parse_glm5_spec;
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::bytes_to_fp16_raw;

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
    fs::create_dir_all(out_dir)?;
    let spec = parse_glm5_spec(model_dir)?;
    let drafter = inspect_dflash2_spec(drafter_dir)?;
    anyhow::ensure!(
        drafter.hidden_size == spec.hidden_size,
        "the drafter's hidden size {} is not the model's {}",
        drafter.hidden_size,
        spec.hidden_size
    );
    let width = tp as u32;
    let mut writers = (0..width)
        .map(|rank| {
            OnecwWriter::create(
                out_dir.join(format!("rank{rank}.1cw")),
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
    let key = format!("{}.embed_tokens.weight", spec.prefix);
    let store = RawSafetensorsStore::open(model_dir)?;
    let meta = store
        .meta(&key)
        .with_context(|| format!("the checkpoint has no '{key}'"))?;
    let fp16 = bytes_to_fp16_raw(meta.dtype, &store.read_tensor(&key)?)?;
    let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
    emit_rep_raw(&mut writers, GLM5_DRAFTER_EMBEDDING, &fp16, "fp16", shape)?;
    pack_dflash2_sharded_phase(drafter_dir, &mut writers, tp)?;
    let stats = writers
        .into_iter()
        .map(OnecwWriter::finish)
        .collect::<Result<Vec<_>>>()?;
    Ok(PackSummary {
        out_dir: out_dir.to_path_buf(),
        model_arch: format!("{} drafter", spec.arch),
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
