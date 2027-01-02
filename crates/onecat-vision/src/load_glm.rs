// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Strict resolver of GLM vision metadata: every value comes from the checkpoint's `config.json`
// and `processor_config.json`; a missing or inconsistent key is an error, never a default
// (`resize_mode` aside, which the checkpoints leave out).

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use onecat_plan::VisionWorkspaceCapacity;
use serde_json::Value;

use crate::arch::{ResizeMode, VisionArch};
use crate::load::{VisionModelMetadata, read_json_either};

/// Resolves a GLM checkpoint with a `vision_config` strictly from its config files when a vision
/// tower is loaded; returns `Ok(None)` otherwise.
pub(crate) fn try_load_glm_metadata(
    model_dir: &Path,
    pack_dir: &Path,
    has_vision_tower: bool,
) -> Result<Option<VisionModelMetadata>> {
    if !has_vision_tower {
        return Ok(None);
    }
    let Some(root) = read_json_either(model_dir, pack_dir, "config.json") else {
        return Ok(None);
    };
    if VisionArch::from_config_json(&root) != VisionArch::GlmVl
        || root.get("vision_config").is_none()
    {
        return Ok(None);
    }
    let dirs = [model_dir, pack_dir];
    let processor = read_required_json(&dirs, "processor_config.json")?;
    glm_metadata_from_json(&root, &processor).map(Some)
}

/// Reads `file` from the first of `dirs` that has it; a present but unparsable file is an error.
fn read_required_json(dirs: &[&Path], file: &str) -> Result<Value> {
    for dir in dirs.iter().filter(|d| !d.as_os_str().is_empty()) {
        let path = dir.join(file);
        if path.is_file() {
            let raw = fs::read_to_string(&path)
                .with_context(|| format!("failed to read {}", path.display()))?;
            return serde_json::from_str(&raw)
                .with_context(|| format!("failed to parse {}", path.display()));
        }
    }
    bail!("{file} not found in the model or pack directory")
}

fn required<'a>(obj: &'a Value, key: &str, owner: &str) -> Result<&'a Value> {
    obj.get(key)
        .with_context(|| format!("{owner} is missing required key '{key}'"))
}

fn required_usize(obj: &Value, key: &str, owner: &str) -> Result<usize> {
    let value = required(obj, key, owner)?
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&v| v > 0)
        .with_context(|| format!("{owner}.{key} must be a positive integer"))?;
    Ok(value)
}

fn required_token_id(config: &Value, key: &str) -> Result<i32> {
    required(config, key, "config.json")?
        .as_i64()
        .and_then(|v| i32::try_from(v).ok())
        .filter(|&v| v >= 0)
        .with_context(|| format!("config.json.{key} must be a non-negative token id"))
}

/// Both files must agree on the geometry the tower and the preprocessor share.
fn matching_usize(
    vision_config: &Value,
    vision_key: &str,
    processor: &Value,
    processor_key: &str,
) -> Result<usize> {
    let from_model = required_usize(vision_config, vision_key, "config.json vision_config")?;
    let from_processor = required_usize(
        processor,
        processor_key,
        "processor_config.json image_processor",
    )?;
    if from_model != from_processor {
        bail!(
            "vision_config.{vision_key} ({from_model}) != image_processor.{processor_key} ({from_processor})"
        );
    }
    Ok(from_model)
}

/// Builds the metadata of a GLM checkpoint from its parsed `config.json` and `processor_config.json`.
pub(crate) fn glm_metadata_from_json(
    config: &Value,
    processor_config: &Value,
) -> Result<VisionModelMetadata> {
    let vision_config = required(config, "vision_config", "config.json")?;
    let model_type = required(vision_config, "model_type", "config.json vision_config")?
        .as_str()
        .context("config.json vision_config.model_type must be a string")?;
    if VisionArch::from_model_hint(model_type) != VisionArch::GlmVl {
        bail!("vision_config.model_type '{model_type}' is not a GLM vision architecture");
    }
    let processor = required(processor_config, "image_processor", "processor_config.json")?;

    let patch_size = matching_usize(vision_config, "patch_size", processor, "patch_size")?;
    let temporal_patch_size = matching_usize(
        vision_config,
        "temporal_patch_size",
        processor,
        "temporal_patch_size",
    )?;
    let merge_size = matching_usize(vision_config, "spatial_merge_size", processor, "merge_size")?;
    let owner = "processor_config.json image_processor";
    let patch_expand_factor = required_usize(processor, "patch_expand_factor", owner)?;
    let min_tokens = required_usize(processor, "min_image_tokens", owner)?;
    let max_image_tokens = required_usize(processor, "max_image_tokens", owner)?;
    if min_tokens > max_image_tokens {
        bail!("min_image_tokens ({min_tokens}) must be <= max_image_tokens ({max_image_tokens})");
    }
    let resize_mode = match processor.get("resize_mode") {
        Some(value) => ResizeMode::parse(value.as_str().context("resize_mode must be a string")?)?,
        // Absent in the checkpoints: the GLM processor pads unless told otherwise.
        None => ResizeMode::Pad,
    };

    // One merged token covers temporal_patch_size * (patch_size * merge_size)^2 pixels.
    let pixels_per_token = merge_size
        .checked_mul(patch_size)
        .and_then(|cell| cell.checked_mul(cell))
        .and_then(|area| area.checked_mul(temporal_patch_size))
        .context("pixels per vision token overflow")?;
    let budget = |tokens: usize| {
        tokens
            .checked_mul(pixels_per_token)
            .context("vision pixel budget overflow")
    };

    Ok(VisionModelMetadata {
        arch: VisionArch::GlmVl,
        patch_size,
        temporal_patch_size,
        merge_size,
        min_pixels: budget(min_tokens)?,
        max_pixels: budget(max_image_tokens)?,
        max_image_tokens,
        max_wh_ratio: None,
        // The edge cap and the break token are Mistral5's; GLM bounds by tokens and has no break.
        max_image_edge: 0,
        vision_start_token_id: required_token_id(config, "image_start_token_id")?,
        vision_end_token_id: required_token_id(config, "image_end_token_id")?,
        image_token_id: required_token_id(config, "image_token_id")?,
        image_break_token_id: -1,
        patch_expand_factor,
        resize_mode,
    })
}

/// The values of the GLM tower that the weights do not carry: its number of blocks, the epsilon of
/// its RMS norms, the SwiGLU clamp and the normalisation of the pixels. Resolved strictly like the
/// metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlmTowerParams {
    /// `vision_config.depth`: the blocks the tower has, which the binder holds the weights to.
    pub depth: usize,
    /// `vision_config.rms_norm_eps`: the block norms and the post norm.
    pub rms_norm_eps: f32,
    /// `vision_config.swiglu_limit`: the clamp of the block MLPs and of the merger.
    pub swiglu_limit: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
}

fn required_f32(obj: &Value, key: &str, owner: &str) -> Result<f32> {
    required(obj, key, owner)?
        .as_f64()
        .map(|v| v as f32)
        .filter(|v| v.is_finite() && *v > 0.0)
        .with_context(|| format!("{owner}.{key} must be a positive number"))
}

/// Three finite numbers.
fn required_triple(obj: &Value, key: &str, owner: &str) -> Result<[f32; 3]> {
    let values = required(obj, key, owner)?
        .as_array()
        .with_context(|| format!("{owner}.{key} must be an array"))?;
    let numbers: Vec<f32> = values
        .iter()
        .map(|v| v.as_f64().map(|f| f as f32).filter(|f| f.is_finite()))
        .collect::<Option<_>>()
        .with_context(|| format!("{owner}.{key} must hold finite numbers"))?;
    <[f32; 3]>::try_from(numbers)
        .map_err(|v| anyhow::anyhow!("{owner}.{key} must hold 3 values, has {}", v.len()))
}

impl GlmTowerParams {
    pub fn from_model_dirs(model_dir: &Path, pack_dir: &Path) -> Result<Self> {
        let dirs = [model_dir, pack_dir];
        Self::from_json(
            &read_required_json(&dirs, "config.json")?,
            &read_required_json(&dirs, "processor_config.json")?,
        )
    }

    pub(crate) fn from_json(config: &Value, processor_config: &Value) -> Result<Self> {
        let vision_config = required(config, "vision_config", "config.json")?;
        let owner = "config.json vision_config";
        let processor = required(processor_config, "image_processor", "processor_config.json")?;
        let processor_owner = "processor_config.json image_processor";
        let image_std = required_triple(processor, "image_std", processor_owner)?;
        // The pixels are divided by it.
        if image_std.iter().any(|&v| v <= 0.0) {
            bail!("{processor_owner}.image_std must be positive, is {image_std:?}");
        }
        Ok(Self {
            depth: VisionWorkspaceCapacity::glm_depth(config)?,
            rms_norm_eps: required_f32(vision_config, "rms_norm_eps", owner)?,
            swiglu_limit: required_f32(vision_config, "swiglu_limit", owner)?,
            image_mean: required_triple(processor, "image_mean", processor_owner)?,
            image_std,
        })
    }
}

#[cfg(test)]
#[path = "load_glm_tests.rs"]
mod tests;
