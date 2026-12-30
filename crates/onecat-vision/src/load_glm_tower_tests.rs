// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of the GLM tower's binder (device 0; pick the card with CUDA_VISIBLE_DEVICES): a small
// pack with the tower's tensor set binds; a pack that lacks a bias the reference tower has, holds a
// bias it has not, or does not hold the blocks of `vision_config.depth` is refused by the tensor's
// name.

use std::path::PathBuf;

use anyhow::Result;
use onecat_ops::Session;
use onecat_weights::{LoadOptions, OnecwWriter, WeightArena};

use crate::glm_fixture::{config_json, metadata, processor_config_json};
use crate::load_glm::GlmTowerParams;
use crate::load_glm_tower::has_glm_vision_weights;
use crate::tower::VisionTower;

const HIDDEN: usize = 32;
const HEAD_DIM: usize = 16;
const INTER: usize = 64;
const OUT_HIDDEN: usize = 64;
const PROJ_INTER: usize = 128;
const FP16_BYTES: usize = 2;

/// The biases of the reference tower (below `visual.`): every linear of a block, the patch
/// embedding and the downsample convolution.
const BIASES: [&str; 7] = [
    "patch_embed.proj.bias",
    "blocks.0.attn.qkv.bias",
    "blocks.0.attn.proj.bias",
    "blocks.0.mlp.gate_proj.bias",
    "blocks.0.mlp.up_proj.bias",
    "blocks.0.mlp.down_proj.bias",
    "downsample.bias",
];
/// The linears of the gated merger, which the reference builds without a bias.
const MERGER_LINEARS: [(&str, usize); 4] = [
    ("merger.proj", OUT_HIDDEN),
    ("merger.gate_proj", PROJ_INTER),
    ("merger.up_proj", PROJ_INTER),
    ("merger.down_proj", OUT_HIDDEN),
];

/// The tensors of a tower of `blocks` blocks as `(name below visual., shape)`, all FP16.
fn tower_tensors(patch_dim: usize, merge: usize, blocks: usize) -> Vec<(String, Vec<usize>)> {
    let t = |name: &str, shape: &[usize]| (name.to_string(), shape.to_vec());
    let linear = |name: &str, out: usize, inn: usize| {
        [
            (format!("{name}.weight"), vec![out, inn]),
            (format!("{name}.bias"), vec![out]),
        ]
    };
    let mut tensors = Vec::new();
    tensors.extend(linear("patch_embed.proj", HIDDEN, patch_dim));
    for index in 0..blocks {
        let b = format!("blocks.{index}");
        tensors.push(t(&format!("{b}.norm1.weight"), &[HIDDEN]));
        tensors.extend(linear(&format!("{b}.attn.qkv"), 3 * HIDDEN, HIDDEN));
        tensors.push(t(&format!("{b}.attn.q_norm.weight"), &[HEAD_DIM]));
        tensors.push(t(&format!("{b}.attn.k_norm.weight"), &[HEAD_DIM]));
        tensors.extend(linear(&format!("{b}.attn.proj"), HIDDEN, HIDDEN));
        tensors.push(t(&format!("{b}.norm2.weight"), &[HIDDEN]));
        tensors.extend(linear(&format!("{b}.mlp.gate_proj"), INTER, HIDDEN));
        tensors.extend(linear(&format!("{b}.mlp.up_proj"), INTER, HIDDEN));
        tensors.extend(linear(&format!("{b}.mlp.down_proj"), HIDDEN, INTER));
    }
    tensors.push(t("post_layernorm.weight", &[HIDDEN]));
    tensors.extend(linear("downsample", OUT_HIDDEN, merge * merge * HIDDEN));
    tensors.push(t("merger.proj.weight", &[OUT_HIDDEN, OUT_HIDDEN]));
    tensors.push(t("merger.post_projection_norm.weight", &[OUT_HIDDEN]));
    tensors.push(t("merger.post_projection_norm.bias", &[OUT_HIDDEN]));
    tensors.push(t("merger.gate_proj.weight", &[PROJ_INTER, OUT_HIDDEN]));
    tensors.push(t("merger.up_proj.weight", &[PROJ_INTER, OUT_HIDDEN]));
    tensors.push(t("merger.down_proj.weight", &[OUT_HIDDEN, PROJ_INTER]));
    tensors
}

/// Removes the pack directory when the test ends.
struct Pack(PathBuf);

impl Drop for Pack {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// What a test changes on the tower of the fixture's checkpoint values.
struct Variant<'a> {
    /// Blocks the pack holds.
    blocks: usize,
    /// `vision_config.depth` the binder is told.
    depth: usize,
    /// A tensor (below `visual.`) left out of the pack.
    without: Option<&'a str>,
    /// An FP16 vector the pack holds on top.
    extra: Option<(&'a str, usize)>,
    rms_norm_eps: Option<f32>,
}

const ONE_BLOCK: Variant = Variant {
    blocks: 1,
    depth: 1,
    without: None,
    extra: None,
    rms_norm_eps: None,
};

/// Writes the tower's pack and loads it.
fn load(sess: &Session, tag: &str, variant: &Variant) -> Result<WeightArena> {
    let meta = metadata()?;
    let patch_dim = 3 * meta.temporal_patch_size * meta.patch_size * meta.patch_size;
    let mut tensors = tower_tensors(patch_dim, meta.merge_size, variant.blocks);
    tensors.retain(|(name, _)| Some(name.as_str()) != variant.without);
    if let Some((name, len)) = variant.extra {
        tensors.push((name.to_string(), vec![len]));
    }

    let dir = std::env::temp_dir().join(format!("onecat_glm_binder_{}_{tag}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let pack = Pack(dir);
    let mut writer = OnecwWriter::create(
        WeightArena::rank_file_path(&pack.0, 0),
        0,
        1,
        1,
        1,
        "test",
        false,
        false,
    )?;
    for (name, shape) in tensors {
        let data = vec![0u8; shape.iter().product::<usize>() * FP16_BYTES];
        writer.add_tensor(
            format!("{}{name}", onecat_plan::VISION_TOWER_PREFIX),
            Some(&data),
            "fp16",
            "row_major",
            shape.iter().map(|&d| d as i64).collect(),
            data.len() as u64,
            false,
            1.0,
            false,
        )?;
    }
    writer.finish()?;
    WeightArena::load_rank(sess, None, &pack.0, 0, 1, &LoadOptions::default())
}

/// Binds the tower of `arena` with the checkpoint's values and those of `variant`.
fn tower_of(arena: &WeightArena, variant: &Variant) -> Result<VisionTower> {
    let mut params = GlmTowerParams::from_json(&config_json()?, &processor_config_json()?)?;
    params.depth = variant.depth;
    params.rms_norm_eps = variant.rms_norm_eps.unwrap_or(params.rms_norm_eps);
    VisionTower::from_glm_arena(arena, &metadata()?, &params)
}

fn bind(sess: &Session, tag: &str, variant: &Variant) -> Result<VisionTower> {
    tower_of(&load(sess, tag, variant)?, variant)
}

/// The error of a pack that must not bind, which has to name `visual.` + `tensor`.
fn refused(sess: &Session, tag: &str, variant: &Variant, tensor: &str) -> Result<String> {
    let arena = load(sess, tag, variant)?;
    assert!(
        has_glm_vision_weights(&arena),
        "{tag}: a broken tower is not taken for a pack without one"
    );
    let name = format!("{}{tensor}", onecat_plan::VISION_TOWER_PREFIX);
    let Err(err) = tower_of(&arena, variant) else {
        panic!("{tag}: the pack was bound");
    };
    let err = format!("{err:#}");
    assert!(err.contains(&name), "{tag}: {err}");
    Ok(err)
}

#[test]
#[ignore = "needs a GPU: loads a small pack into a weight arena"]
fn the_binder_refuses_a_missing_bias_and_a_bias_the_reference_has_not() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    bind(&sess, "complete", &ONE_BLOCK)?;

    // The q/k norms take the checkpoint's epsilon, as the reference's do.
    let eps = Variant {
        rms_norm_eps: Some(1e-6),
        ..ONE_BLOCK
    };
    let tower = bind(&sess, "eps", &eps)?;
    let qk_norm = tower.weights.blocks[0].qk_norm.as_ref().expect("q/k norms");
    assert_eq!(qk_norm.eps, 1e-6);

    for (index, bias) in BIASES.iter().enumerate() {
        let without = Variant {
            without: Some(bias),
            ..ONE_BLOCK
        };
        refused(&sess, &format!("without-{index}"), &without, bias)?;
    }

    for (index, (linear, out)) in MERGER_LINEARS.iter().enumerate() {
        let bias = format!("{linear}.bias");
        let extra = Variant {
            extra: Some((&bias, *out)),
            ..ONE_BLOCK
        };
        let err = refused(&sess, &format!("extra-{index}"), &extra, &bias)?;
        assert!(
            err.contains("has no bias in the reference"),
            "{bias}: {err}"
        );
    }
    Ok(())
}

const THREE_BLOCKS: Variant = Variant {
    blocks: 3,
    depth: 3,
    ..ONE_BLOCK
};

#[test]
#[ignore = "needs a GPU: loads a small pack into a weight arena"]
fn the_binder_refuses_a_tensor_missing_inside_the_tower() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let tower = bind(&sess, "three", &THREE_BLOCKS)?;
    assert_eq!(tower.config().num_layers, 3);
    let tensor = "blocks.1.attn.q_norm.weight";
    let variant = Variant {
        without: Some(tensor),
        ..THREE_BLOCKS
    };
    refused(&sess, "gap-inside", &variant, tensor)?;
    // The last block is absent altogether: the depth still asks for it.
    let short = Variant {
        blocks: 2,
        ..THREE_BLOCKS
    };
    refused(&sess, "short", &short, "blocks.2.")?;
    Ok(())
}

#[test]
#[ignore = "needs a GPU: loads a small pack into a weight arena"]
fn the_binder_refuses_a_tensor_missing_in_the_first_block() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let tensor = "blocks.0.attn.q_norm.weight";
    let variant = Variant {
        without: Some(tensor),
        ..THREE_BLOCKS
    };
    refused(&sess, "gap-first", &variant, tensor)?;
    Ok(())
}

#[test]
#[ignore = "needs a GPU: loads a small pack into a weight arena"]
fn the_binder_refuses_more_blocks_than_the_depth() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let variant = Variant {
        depth: 2,
        ..THREE_BLOCKS
    };
    let err = refused(&sess, "beyond", &variant, "blocks.2.")?;
    assert!(err.contains("vision_config.depth is 2"), "{err}");
    Ok(())
}
