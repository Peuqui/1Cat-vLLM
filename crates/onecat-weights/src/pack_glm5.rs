// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Pure-Rust streaming per-PP-stage `.1cw` packer for GLM-5.3-Flash (34 KDA +
// 11 sparse-MLA layers, 4-stream mHC, 3 dense + 42 NVFP4 MoE layers). TP1 only: the model runs
// as a pipeline over single cards.

use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use onecat_plan::GLM_EXPERT_SCALES;
use serde_json::{Value, json};
use tracing::{info, warn};

use crate::auto_pack::PackSummary;
use crate::pack_dsv41::compute_stage_layer_range;
use crate::pack_dsv41_layers::{emit_rep_bytes, emit_rep_fp16, finalize_and_verify};
use crate::pack_glm5_layers::{prepare_fp8_linear, prepare_glm5_layer_entries};
use crate::pack_glm5_vision::{GlmVisionSpec, emit_vision_tensors};
use crate::pack_qwen4::pack_qwen4_moe::{prepare_moe_or_dense_mlp, write_moe_payload_for_rank};
use crate::pack_qwen4_aux::{packer_threads, run_ordered_pipeline};
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::{StreamingOnecwWriter, copy_support_files_with_compat};

/// Routed experts of one layer are ~2 GiB prepared; keep two in flight.
const EXPERT_PIPELINE_DEPTH: usize = 2;

#[derive(Debug, Clone)]
pub struct Glm5PackOptions {
    pub pp_size: usize,
    pub pp_stage: usize,
    pub layer_split: Option<String>,
    pub checksum: bool,
    pub skip_verify: bool,
}

impl Default for Glm5PackOptions {
    fn default() -> Self {
        Self {
            pp_size: 5,
            pp_stage: 0,
            layer_split: None,
            checksum: false,
            skip_verify: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Glm5AttentionKind {
    Kda,
    SparseMla,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Glm5MlpKind {
    Dense,
    Moe,
}

pub(crate) struct Glm5Spec {
    pub(crate) arch: String,
    /// Source tensor-name prefix of the text model (`model.language_model`).
    pub(crate) prefix: String,
    pub(crate) num_layers: usize,
    pub(crate) hidden_size: usize,
    pub(crate) num_experts: usize,
    pub(crate) moe_inter: usize,
    /// MLA geometry: query heads, per-head `nope` and value width.
    pub(crate) num_heads: usize,
    pub(crate) qk_nope_head_dim: usize,
    pub(crate) v_head_dim: usize,
    pub(crate) attention_kinds: Vec<Glm5AttentionKind>,
    pub(crate) mlp_kinds: Vec<Glm5MlpKind>,
    /// The vision tower (`vision_config`); `None` for a text-only checkpoint.
    pub(crate) vision: Option<GlmVisionSpec>,
}

pub(crate) fn config_usize(text: &Value, key: &str) -> Result<usize> {
    text.get(key)
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .ok_or_else(|| anyhow::anyhow!("GLM-5 config.json lacks integer '{key}'"))
}

fn config_strings<'a>(text: &'a Value, key: &str, count: usize) -> Result<Vec<&'a str>> {
    let list: Vec<&str> = text
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("GLM-5 config.json lacks list '{key}'"))?
        .iter()
        .map(|v| v.as_str().unwrap_or(""))
        .collect();
    if list.len() != count {
        bail!("GLM-5 '{key}' has {} entries, expected {count}", list.len());
    }
    Ok(list)
}

pub(crate) fn parse_glm5_spec(model_dir: &Path) -> Result<Glm5Spec> {
    let raw = fs::read_to_string(model_dir.join("config.json"))
        .with_context(|| format!("failed reading config.json in '{}'", model_dir.display()))?;
    let root: Value = serde_json::from_str(&raw)?;
    let text = root.get("text_config").unwrap_or(&root);
    let num_layers = config_usize(text, "num_hidden_layers")?;
    let attention_kinds = config_strings(text, "layer_types", num_layers)?
        .into_iter()
        .map(|t| match t {
            "linear_attention" => Ok(Glm5AttentionKind::Kda),
            "deepseek_sparse_attention" => Ok(Glm5AttentionKind::SparseMla),
            other => bail!("unknown GLM-5 layer type '{other}'"),
        })
        .collect::<Result<Vec<_>>>()?;
    let mlp_kinds = config_strings(text, "mlp_layer_types", num_layers)?
        .into_iter()
        .map(|t| match t {
            "dense" => Ok(Glm5MlpKind::Dense),
            "sparse" => Ok(Glm5MlpKind::Moe),
            other => bail!("unknown GLM-5 MLP type '{other}'"),
        })
        .collect::<Result<Vec<_>>>()?;
    let arch = root
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .ok_or_else(|| anyhow::anyhow!("GLM-5 config.json lacks 'architectures'"))?
        .to_string();
    Ok(Glm5Spec {
        arch,
        prefix: "model.language_model".to_string(),
        num_layers,
        hidden_size: config_usize(text, "hidden_size")?,
        num_experts: config_usize(text, "n_routed_experts")?,
        moe_inter: config_usize(text, "moe_intermediate_size")?,
        num_heads: config_usize(text, "num_attention_heads")?,
        qk_nope_head_dim: config_usize(text, "qk_nope_head_dim")?,
        v_head_dim: config_usize(text, "v_head_dim")?,
        attention_kinds,
        mlp_kinds,
        vision: GlmVisionSpec::parse(&root)?,
    })
}

/// The warning of a pipeline pack without `--layer-split`: its stages get equal layer counts,
/// while the planner splits the layers by the memory of the cards.
fn even_split_warning(pp_size: usize, layer_split: Option<&str>) -> Option<String> {
    (pp_size > 1 && layer_split.is_none()).then(|| {
        format!(
            "no --layer-split: the layers are split evenly over {pp_size} stages. The plan splits \
             them by the memory of the cards, so on cards of different sizes an even pack gives \
             up context; pass the layer counts `onecat plan` prints"
        )
    })
}

/// Packs one GLM-5.3-Flash pipeline stage into a TP1 `rank0.1cw`.
pub fn pack_glm5_stage(
    model_dir: &Path,
    out_dir: &Path,
    opts: &Glm5PackOptions,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    fs::create_dir_all(out_dir)?;
    let spec = parse_glm5_spec(model_dir)?;
    let (pp, stage) = (opts.pp_size, opts.pp_stage);
    let (start_layer, end_layer) =
        compute_stage_layer_range(spec.num_layers, pp, stage, opts.layer_split.as_deref())?;
    if let Some(warning) = even_split_warning(pp, opts.layer_split.as_deref()) {
        warn!("{warning}");
    }
    let (is_first, is_last) = (stage == 0, stage + 1 == pp);
    info!(
        model = %model_dir.display(), arch = %spec.arch, pp, stage, start_layer, end_layer,
        experts = spec.num_experts, workers = packer_threads(),
        "packing GLM-5.3-Flash PP stage to .1cw in pure Rust"
    );

    let store = RawSafetensorsStore::open(model_dir)?;
    let mut writers = vec![StreamingOnecwWriter::create(
        out_dir.join("rank0.1cw"),
        0,
        1,
        1,
        pp as u32,
        stage as u32,
        Some(start_layer),
        Some(end_layer),
        &spec.arch,
        false,
    )?];

    // TP1: every non-expert tensor is trivially replicated; the experts follow as sharded data.
    if is_first {
        let key = format!("{}.embed_tokens.weight", spec.prefix);
        emit_rep_fp16(
            &mut writers,
            &store,
            &key,
            "embed_tokens.weight",
            opts.checksum,
        )?;
        store.release_shard(&key);
    }
    // The vision tower lives on stage 0 only; the planner returns nothing for the other stages.
    emit_vision_tensors(&mut writers, &store, &spec, stage, opts.checksum)?;
    if is_last {
        let norm_key = format!("{}.norm.weight", spec.prefix);
        emit_rep_fp16(
            &mut writers,
            &store,
            &norm_key,
            "norm.weight",
            opts.checksum,
        )?;
        for e in prepare_fp8_linear(&store, "lm_head", "lm_head")? {
            emit_rep_bytes(
                &mut writers,
                &e.name,
                &e.bytes,
                e.dtype,
                e.layout,
                e.shape,
                opts.checksum,
            )?;
        }
    }
    run_ordered_pipeline(
        end_layer - start_layer,
        4,
        packer_threads().min(4),
        |off| prepare_glm5_layer_entries(&store, &spec, start_layer + off),
        |_, entries| {
            for e in entries {
                emit_rep_bytes(
                    &mut writers,
                    &e.name,
                    &e.bytes,
                    e.dtype,
                    e.layout,
                    e.shape,
                    opts.checksum,
                )?;
            }
            Ok(())
        },
    )?;
    writers[0].finish_replicated_phase()?;

    let moe_layers: Vec<usize> = (start_layer..end_layer)
        .filter(|&l| spec.mlp_kinds[l] == Glm5MlpKind::Moe)
        .collect();
    run_ordered_pipeline(
        moe_layers.len(),
        EXPERT_PIPELINE_DEPTH,
        EXPERT_PIPELINE_DEPTH,
        |i| {
            let l = moe_layers[i];
            prepare_moe_or_dense_mlp(
                &store,
                &format!("{}.layers.{l}.mlp", spec.prefix),
                &format!("layers.{l}.mlp"),
                spec.num_experts,
                spec.hidden_size,
                spec.moe_inter,
                1,
                packer_threads(),
                GLM_EXPERT_SCALES,
            )
        },
        |_, payload| {
            write_moe_payload_for_rank(&mut writers[0], &payload, 0)?;
            writers[0].flush_data()
        },
    )?;

    let stats = finalize_and_verify(writers, opts.skip_verify)?;
    let copied = copy_support_files_with_compat(model_dir, out_dir)?;
    let elapsed_s = t0.elapsed().as_secs_f64();
    let stage_meta = json!({
        "model_arch": spec.arch,
        "model_dir": model_dir.display().to_string(),
        "pp_size": pp,
        "tp_size": 1,
        "pp_stage": stage,
        "start_layer": start_layer,
        "end_layer": end_layer,
        "num_experts": spec.num_experts,
        "total_disk_bytes": stats[0].file_bytes,
        "pack_elapsed_s": (elapsed_s * 1000.0).round() / 1000.0,
        "copied_files": copied,
    });
    fs::write(
        out_dir.join("stage_info.json"),
        serde_json::to_vec_pretty(&stage_meta)?,
    )?;
    Ok(PackSummary {
        out_dir: out_dir.to_path_buf(),
        model_arch: spec.arch,
        tp_size: 1,
        pp_size: pp,
        total_disk_bytes: stats[0].file_bytes,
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
