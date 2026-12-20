// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Packs the GLM-5.3-Flash DFlash2 drafter for the last pipeline stage.
//
// The drafter has no embedding of its own: it embeds the anchor token and the mask tokens with the
// target's table. Only the first pipeline stage holds that table, and the drafter runs on the last,
// so the drafter pack carries a FP16 copy (about 1.27 GB), which the planner counts with the
// pack's other bytes (`arena_bytes`). The drafter's LM head is the target's, which the last stage
// holds already.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};

use crate::onecw_writer::OnecwWriter;
use crate::pack_dflash2::{
    emit_rep_raw, inspect_dflash2_spec, pack_dflash2_replicated_phase, pack_dflash2_sharded_phase,
};
use crate::pack_glm5::parse_glm5_spec;
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::bytes_to_fp16_raw;

/// Name of the target's embedding table inside the drafter pack.
pub const GLM5_DRAFTER_EMBEDDING: &str = "dflash2.target_embed_tokens.weight";

/// Packs the drafter checkpoint `drafter_dir` and the embedding of the GLM checkpoint `model_dir`
/// into `out_dir/rank0.1cw`, the sidecar the last pipeline stage loads.
pub fn pack_glm5_drafter(drafter_dir: &Path, model_dir: &Path, out_dir: &Path) -> Result<()> {
    fs::create_dir_all(out_dir)?;
    let spec = parse_glm5_spec(model_dir)?;
    let drafter = inspect_dflash2_spec(drafter_dir)?;
    anyhow::ensure!(
        drafter.hidden_size == spec.hidden_size,
        "the drafter's hidden size {} is not the model's {}",
        drafter.hidden_size,
        spec.hidden_size
    );
    let mut writers = vec![OnecwWriter::create(
        out_dir.join("rank0.1cw"),
        0,
        1,
        1,
        1,
        "dflash2",
        true,
        false,
    )?];
    // The writer takes replicated tensors first, then the sharded ones.
    pack_dflash2_replicated_phase(drafter_dir, &mut writers, 1)?;
    let key = format!("{}.embed_tokens.weight", spec.prefix);
    let store = RawSafetensorsStore::open(model_dir)?;
    let meta = store
        .meta(&key)
        .with_context(|| format!("the checkpoint has no '{key}'"))?;
    let fp16 = bytes_to_fp16_raw(meta.dtype, &store.read_tensor(&key)?)?;
    let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
    emit_rep_raw(&mut writers, GLM5_DRAFTER_EMBEDDING, &fp16, "fp16", shape)?;
    pack_dflash2_sharded_phase(drafter_dir, &mut writers, 1)?;
    for writer in writers {
        writer.finish()?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "pack_glm5_drafter_tests.rs"]
mod tests;
