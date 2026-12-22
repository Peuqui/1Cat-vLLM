// SPDX-License-Identifier: Apache-2.0
// GPU test of the GLM tower's binder (device 0; pick the card with CUDA_VISIBLE_DEVICES): a small
// pack with the tower's tensor set binds; a pack that lacks a bias the reference tower has, or holds
// a bias it has not, is refused by the tensor's name.

use std::path::PathBuf;

use anyhow::Result;
use onecat_ops::Session;
use onecat_weights::{LoadOptions, OnecwWriter, WeightArena};

use crate::glm_fixture::{config_json, metadata, processor_config_json};
use crate::load_glm::GlmTowerParams;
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

/// The tensors of a one-block tower as `(name below visual., shape)`, all FP16.
fn tower_tensors(patch_dim: usize, merge: usize) -> Vec<(String, Vec<usize>)> {
    let t = |name: &str, shape: &[usize]| (name.to_string(), shape.to_vec());
    let linear = |name: &str, out: usize, inn: usize| {
        [
            (format!("{name}.weight"), vec![out, inn]),
            (format!("{name}.bias"), vec![out]),
        ]
    };
    let mut tensors = Vec::new();
    tensors.extend(linear("patch_embed.proj", HIDDEN, patch_dim));
    tensors.push(t("blocks.0.norm1.weight", &[HIDDEN]));
    tensors.extend(linear("blocks.0.attn.qkv", 3 * HIDDEN, HIDDEN));
    tensors.push(t("blocks.0.attn.q_norm.weight", &[HEAD_DIM]));
    tensors.push(t("blocks.0.attn.k_norm.weight", &[HEAD_DIM]));
    tensors.extend(linear("blocks.0.attn.proj", HIDDEN, HIDDEN));
    tensors.push(t("blocks.0.norm2.weight", &[HIDDEN]));
    tensors.extend(linear("blocks.0.mlp.gate_proj", INTER, HIDDEN));
    tensors.extend(linear("blocks.0.mlp.up_proj", INTER, HIDDEN));
    tensors.extend(linear("blocks.0.mlp.down_proj", HIDDEN, INTER));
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

/// Writes the tower's pack without the tensor `without` and with the FP16 vector `extra`, loads it
/// and binds the tower.
fn bind(
    sess: &Session,
    tag: &str,
    without: Option<&str>,
    extra: Option<(&str, usize)>,
) -> Result<Option<VisionTower>> {
    let meta = metadata()?;
    let params = GlmTowerParams::from_json(&config_json(), &processor_config_json())?;
    let patch_dim = 3 * meta.temporal_patch_size * meta.patch_size * meta.patch_size;
    let mut tensors = tower_tensors(patch_dim, meta.merge_size);
    tensors.retain(|(name, _)| Some(name.as_str()) != without);
    if let Some((name, len)) = extra {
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
    let arena = WeightArena::load_rank(sess, None, &pack.0, 0, 1, &LoadOptions::default())?;
    VisionTower::from_glm_arena(&arena, &meta, &params)
}

#[test]
#[ignore = "needs a GPU: loads a small pack into a weight arena"]
fn the_binder_refuses_a_missing_bias_and_a_bias_the_reference_has_not() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    assert!(
        bind(&sess, "complete", None, None)?.is_some(),
        "the tower's tensor set binds"
    );

    for (index, bias) in BIASES.iter().enumerate() {
        let name = format!("{}{bias}", onecat_plan::VISION_TOWER_PREFIX);
        let Err(err) = bind(&sess, &format!("without-{index}"), Some(bias), None) else {
            panic!("a pack without '{name}' was bound");
        };
        let err = format!("{err:#}");
        assert!(err.contains(&name), "{bias}: {err}");
    }

    for (index, (linear, out)) in MERGER_LINEARS.iter().enumerate() {
        let bias = format!("{linear}.bias");
        let Err(err) = bind(&sess, &format!("extra-{index}"), None, Some((&bias, *out))) else {
            panic!("a pack with '{bias}' was bound");
        };
        let err = format!("{err:#}");
        assert!(
            err.contains(&bias) && err.contains("has no bias in the reference"),
            "{bias}: {err}"
        );
    }
    Ok(())
}
