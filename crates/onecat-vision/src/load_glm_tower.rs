// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Binds the GLM-5.3 vision tower (`visual.*`, written by the stage packer) from a weight arena.
// Shapes come from the tensors, everything else from `GlmTowerParams` and the metadata of the
// checkpoint; the tower checks every linear against them (`VisionTower::new`).

use anyhow::{Context, Result, bail};
use onecat_ops::DevicePtr;
use onecat_plan::VISION_TOWER_PREFIX;
use onecat_weights::{LinearWeight, WeightArena};
use tracing::info;

use crate::arch::VisionArch;
use crate::load::VisionModelMetadata;
use crate::load_glm::GlmTowerParams;
use crate::tower::{
    VISION_ROWS_PER_CHUNK, VisionBlockWeights, VisionGatedMerger, VisionLayerNormWeights,
    VisionLinear, VisionMlpWeights, VisionProjector, VisionQkNormWeights, VisionTower,
    VisionTowerConfig, VisionTowerWeights,
};

/// Rotary base of the tower's 2D RoPE (`get_rope` default of the reference tower).
const ROPE_THETA: f64 = 10000.0;
/// Epsilon of the per-head q/k RMSNorm; the reference hard-codes it, apart from the block norms.
const QK_NORM_EPS: f32 = 1e-5;
/// Epsilon of the merger LayerNorm: the PyTorch default the reference tower leaves unchanged.
const MERGER_NORM_EPS: f32 = 1e-5;

/// Whether `arena` holds a GLM tower: the q/k norms of its first block exist in no other tower.
pub fn has_glm_vision_weights(arena: &WeightArena) -> bool {
    arena.has(&format!("{VISION_TOWER_PREFIX}blocks.0.attn.q_norm.weight"))
}

fn vector(arena: &WeightArena, name: &str, len: usize) -> Result<DevicePtr> {
    let (meta, ptr) = arena.get(name)?;
    if meta.shape != [len as i64] {
        bail!(
            "vision tensor '{name}' has shape {:?}, expected [{len}]",
            meta.shape
        );
    }
    Ok(DevicePtr::from_raw(ptr))
}

/// Whether the reference tower builds a linear with a bias. The bias is part of the tower: a pack
/// that lacks one the reference has, or holds one it has not, is refused.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Bias {
    Required,
    Absent,
}

fn linear(arena: &WeightArena, prefix: &str, bias: Bias) -> Result<VisionLinear> {
    let mut linear = VisionLinear {
        weight: LinearWeight::resolve(arena, prefix)
            .with_context(|| format!("vision linear '{prefix}'"))?,
        bias: None,
    };
    let bias_name = format!("{prefix}.bias");
    match bias {
        Bias::Required => {
            let len = usize::try_from(linear.out_features())?;
            linear.bias = Some(vector(arena, &bias_name, len)?);
        }
        Bias::Absent if arena.has(&bias_name) => bail!(
            "vision tensor '{bias_name}' is not part of the tower: '{prefix}' has no bias in the \
             reference"
        ),
        Bias::Absent => {}
    }
    Ok(linear)
}

fn rms_norm(arena: &WeightArena, prefix: &str, len: usize) -> Result<VisionLayerNormWeights> {
    Ok(VisionLayerNormWeights {
        gamma: vector(arena, &format!("{prefix}.weight"), len)?,
        beta: None,
    })
}

fn block(
    arena: &WeightArena,
    index: usize,
    hidden: usize,
    head_dim: usize,
    limit: f32,
    eps: f32,
) -> Result<VisionBlockWeights> {
    let b = format!("{VISION_TOWER_PREFIX}blocks.{index}");
    Ok(VisionBlockWeights {
        norm1: rms_norm(arena, &format!("{b}.norm1"), hidden)?,
        qkv: linear(arena, &format!("{b}.attn.qkv"), Bias::Required)?,
        qk_norm: Some(VisionQkNormWeights {
            q: vector(arena, &format!("{b}.attn.q_norm.weight"), head_dim)?,
            k: vector(arena, &format!("{b}.attn.k_norm.weight"), head_dim)?,
            eps,
        }),
        out_proj: linear(arena, &format!("{b}.attn.proj"), Bias::Required)?,
        norm2: rms_norm(arena, &format!("{b}.norm2"), hidden)?,
        mlp: VisionMlpWeights::SwiGlu {
            gate_proj: linear(arena, &format!("{b}.mlp.gate_proj"), Bias::Required)?,
            up_proj: linear(arena, &format!("{b}.mlp.up_proj"), Bias::Required)?,
            down_proj: linear(arena, &format!("{b}.mlp.down_proj"), Bias::Required)?,
            limit,
        },
    })
}

fn merger(arena: &WeightArena, limit: f32) -> Result<VisionGatedMerger> {
    let norm = format!("{VISION_TOWER_PREFIX}merger.post_projection_norm");
    let merger_linear = |name: &str| {
        linear(
            arena,
            &format!("{VISION_TOWER_PREFIX}merger.{name}"),
            Bias::Absent,
        )
    };
    let proj = merger_linear("proj")?;
    let text_hidden = proj.out_features() as usize;
    Ok(VisionGatedMerger {
        downsample: linear(
            arena,
            &format!("{VISION_TOWER_PREFIX}downsample"),
            Bias::Required,
        )?,
        proj,
        norm: VisionLayerNormWeights {
            gamma: vector(arena, &format!("{norm}.weight"), text_hidden)?,
            beta: Some(vector(arena, &format!("{norm}.bias"), text_hidden)?),
        },
        norm_eps: MERGER_NORM_EPS,
        gate_proj: merger_linear("gate_proj")?,
        up_proj: merger_linear("up_proj")?,
        down_proj: merger_linear("down_proj")?,
        limit,
    })
}

impl VisionTower {
    /// The GLM tower of `arena`, or `None` for a pack without one. A pack with a tower that does not
    /// fit `meta` and `params` is an error.
    pub fn from_glm_arena(
        arena: &WeightArena,
        meta: &VisionModelMetadata,
        params: &GlmTowerParams,
    ) -> Result<Option<Self>> {
        if !has_glm_vision_weights(arena) {
            return Ok(None);
        }
        if meta.arch != VisionArch::GlmVl {
            bail!(
                "the pack holds a GLM vision tower but the metadata is {:?}",
                meta.arch
            );
        }
        let (patch_meta, _) =
            arena.get(&format!("{VISION_TOWER_PREFIX}patch_embed.proj.weight"))?;
        let hidden = usize::try_from(*patch_meta.shape.first().context("empty patch embedding")?)?;
        let (q_norm, _) =
            arena.get(&format!("{VISION_TOWER_PREFIX}blocks.0.attn.q_norm.weight"))?;
        let head_dim = usize::try_from(*q_norm.shape.first().context("empty q norm")?)?;
        if head_dim == 0 || hidden % head_dim != 0 {
            bail!("vision hidden size {hidden} is not a multiple of the head size {head_dim}");
        }
        let mut num_layers = 0;
        while arena.has(&format!(
            "{VISION_TOWER_PREFIX}blocks.{num_layers}.attn.q_norm.weight"
        )) {
            num_layers += 1;
        }
        let blocks = (0..num_layers)
            .map(|i| block(arena, i, hidden, head_dim, params.swiglu_limit, QK_NORM_EPS))
            .collect::<Result<Vec<_>>>()?;
        let first_gate = linear(
            arena,
            &format!("{VISION_TOWER_PREFIX}blocks.0.mlp.gate_proj"),
            Bias::Required,
        )?;
        let intermediate_size = first_gate.out_features() as usize;
        let merger = merger(arena, params.swiglu_limit)?;
        let text_hidden = merger.proj.out_features() as usize;
        let config = VisionTowerConfig {
            hidden_size: hidden,
            intermediate_size,
            num_layers,
            num_heads: hidden / head_dim,
            head_dim,
            patch_size: meta.patch_size,
            temporal_patch_size: meta.temporal_patch_size,
            merge_size: meta.merge_size,
            projector_hidden_size: merger.gate_proj.out_features() as usize,
            text_hidden_size: text_hidden,
            layer_norm_eps: params.rms_norm_eps,
            rope_theta: ROPE_THETA,
            neox_rope: true,
            merge_grouped_patches: true,
            dst_channel_first_patches: true,
            image_mean: params.image_mean,
            image_std: params.image_std,
            min_pixels: meta.min_pixels,
            max_pixels: meta.max_pixels,
            rows_per_chunk: VISION_ROWS_PER_CHUNK,
        };
        let weights = VisionTowerWeights {
            patch_embed: linear(
                arena,
                &format!("{VISION_TOWER_PREFIX}patch_embed.proj"),
                Bias::Required,
            )?,
            pos_embed: None,
            blocks,
            post_norm: Some(rms_norm(
                arena,
                &format!("{VISION_TOWER_PREFIX}post_layernorm"),
                hidden,
            )?),
            projector: VisionProjector::GatedMerger(Box::new(merger)),
        };
        let tower = Self::new(config, weights)?;
        info!(
            layers = num_layers,
            hidden, head_dim, text_hidden, "bound the GLM vision tower"
        );
        Ok(Some(tower))
    }
}

#[cfg(test)]
#[path = "load_glm_tower_tests.rs"]
mod tests;
