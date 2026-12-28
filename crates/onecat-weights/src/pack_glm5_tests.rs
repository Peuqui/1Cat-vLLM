// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Tests of the GLM-5.3-Flash packer. Those on the real checkpoint are `#[ignore]`d; run them with
// `GLM_CHECKPOINT_DIR` (and `GLM_PACKS_DIR` for the finished packs) set and `--include-ignored`.

use std::path::{Path, PathBuf};

use onecat_plan::test_env;

use super::*;
use crate::auto_pack::{
    HfPackOptions, entry_weight_bytes, pack_hf_safetensors_with_options,
    resolve_or_prepare_pack_dir_with_options,
};
use crate::cache::{PackCacheKey, pack_tag};
use crate::finished_packs_tests::{FinishedStage, assembled_expert_scales, finished_stages};
use crate::format::ONECW_VERSION;
use crate::onecw_writer::OnecwFile;
use crate::safetensors::bf16_to_fp16_vec;
use crate::tiny_glm_checkpoint_tests::TinyGlm;

fn checkpoint() -> PathBuf {
    test_env::require_path("GLM_CHECKPOINT_DIR").unwrap()
}

/// Removes the pack directory when the test ends.
struct PackDir(PathBuf);

impl Drop for PackDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn pack(model: &Path, split: &str, stage: usize, tag: &str) -> (OnecwFile, PackDir) {
    let out = std::env::temp_dir().join(format!("glm5-pack-test-{}-{tag}", std::process::id()));
    let opts = Glm5PackOptions {
        pp_size: split.split(',').count(),
        pp_stage: stage,
        layer_split: Some(split.to_string()),
        ..Glm5PackOptions::default()
    };
    let guard = PackDir(out.clone());
    pack_glm5_stage(model, &out, &opts).unwrap();
    (OnecwFile::open(&out.join("rank0.1cw")).unwrap(), guard)
}

fn shape_of(file: &OnecwFile, name: &str) -> Vec<i64> {
    file.tensor(name)
        .unwrap_or_else(|| panic!("missing '{name}'"))
        .shape
        .clone()
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint"]
fn spec_matches_the_real_config() {
    let model = checkpoint();
    let cfg = onecat_plan::ModelConfig::from_model_dir(&model).unwrap();
    assert_eq!(cfg.num_hidden_layers, 45);
    let kda = cfg
        .layer_types
        .iter()
        .filter(|&&k| k == onecat_plan::LayerKind::KdaAttention)
        .count();
    assert_eq!(kda, 34);
    assert_eq!(cfg.layer_types[3], onecat_plan::LayerKind::MlaAttention);
    let dense = (0..45).filter(|&l| cfg.glm_dense_mlp(l).unwrap()).count();
    assert_eq!(dense, 3);
    assert_eq!(
        (cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size),
        (288, 2048, 4096)
    );
    assert_eq!(
        (
            cfg.num_attention_heads,
            cfg.mla_qk_nope_head_dim,
            cfg.mla_v_head_dim
        ),
        (64, 256, 256)
    );
}

/// Stage 0 of `1,1,43`: embedding + layer 0 (KDA + dense MLP, MXFP8 linears).
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint"]
fn first_stage_packs_embedding_and_a_kda_dense_layer() {
    let model = checkpoint();
    let (file, _dir) = pack(&model, "1,1,43", 0, "kda");
    // 1 embedding + 19 attention/norm/mHC tensors + 4 dense MLP tensors (gate_up, down).
    assert_eq!(file.tensor_names().len(), 24);
    assert_eq!(shape_of(&file, "embed_tokens.weight"), [154880, 4096]);
    assert_eq!(shape_of(&file, "layers.0.hc_attn_fn"), [24, 16384]);
    assert_eq!(
        shape_of(&file, "layers.0.self_attn.in_proj_qkv.weight_scale_inv"),
        [3 * 8192, 128]
    );
    assert_eq!(
        shape_of(&file, "layers.0.self_attn.in_proj_qkv.weight"),
        [3 * 8192, 4096]
    );
    assert_eq!(
        shape_of(&file, "layers.0.self_attn.in_proj_bfg_a.weight"),
        [64 + 128 + 128, 4096]
    );
    assert_eq!(
        shape_of(&file, "layers.0.mlp.down_proj.weight_scale_inv"),
        [4096, 384]
    );
    assert_eq!(
        shape_of(&file, "layers.0.self_attn.qkv_conv1d.weight"),
        [3 * 8192, 4]
    );

    let store = RawSafetensorsStore::open(&model).unwrap();
    // q, k and v are stacked row-wise into in_proj_qkv, weights and E8M0 scale bytes verbatim.
    let attn = "model.language_model.layers.0.self_attn";
    let (mut expected_weight, mut expected_scale) = (Vec::new(), Vec::new());
    for proj in ["q_proj", "k_proj", "v_proj"] {
        expected_weight.extend(store.read_tensor(&format!("{attn}.{proj}.weight")).unwrap());
        expected_scale.extend(
            store
                .read_tensor(&format!("{attn}.{proj}.weight_scale"))
                .unwrap(),
        );
    }
    let weight = file
        .read_tensor_bytes("layers.0.self_attn.in_proj_qkv.weight")
        .unwrap()
        .unwrap();
    assert_eq!(weight, expected_weight);
    let scale = file
        .read_tensor_bytes("layers.0.self_attn.in_proj_qkv.weight_scale_inv")
        .unwrap()
        .unwrap();
    assert_eq!(scale, expected_scale);
    let meta = file
        .tensor("layers.0.self_attn.in_proj_qkv.weight_scale_inv")
        .unwrap();
    assert_eq!(
        (meta.dtype.as_str(), meta.layout.as_str()),
        ("uint8", "fp8_mx32")
    );
    let meta = file
        .tensor("layers.0.self_attn.in_proj_qkv.weight")
        .unwrap();
    assert_eq!(meta.layout, "fp8_mx32");

    // gate_proj and up_proj are stacked row-wise into gate_up_proj.
    assert_eq!(
        shape_of(&file, "layers.0.mlp.gate_up_proj.weight"),
        [24576, 4096]
    );
    let gate_up = file
        .read_tensor_bytes("layers.0.mlp.gate_up_proj.weight")
        .unwrap()
        .unwrap();
    let mlp = "model.language_model.layers.0.mlp";
    let mut expected = store
        .read_tensor(&format!("{mlp}.gate_proj.weight"))
        .unwrap();
    expected.extend(store.read_tensor(&format!("{mlp}.up_proj.weight")).unwrap());
    assert_eq!(gate_up, expected);

    let embedding = file
        .read_tensor_bytes("embed_tokens.weight")
        .unwrap()
        .unwrap();
    let source = store
        .read_tensor("model.language_model.embed_tokens.weight")
        .unwrap();
    assert_eq!(embedding, bf16_to_fp16_vec(&source).unwrap());
    let non_finite = embedding
        .as_chunks::<2>()
        .0
        .iter()
        .filter(|c| u16::from_le_bytes([c[0], c[1]]) & 0x7c00 == 0x7c00)
        .count();
    assert_eq!(non_finite, 0, "BF16 embedding overflows FP16");
}

/// Stage 1 of `3,1,41`: layer 3 (sparse MLA + indexer + MoE with shared expert).
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint"]
fn middle_stage_packs_a_sparse_mla_moe_layer() {
    let model = checkpoint();
    let (file, _dir) = pack(&model, "3,1,41", 1, "mla");
    assert_eq!(
        shape_of(&file, "layers.3.self_attn.o_proj.weight_scale_inv"),
        [32, 128]
    );
    let meta = file
        .tensor("layers.3.self_attn.o_proj.weight_scale_inv")
        .unwrap();
    assert_eq!(
        (meta.dtype.as_str(), meta.layout.as_str()),
        ("fp32", "fp8_block32")
    );
    assert_eq!(
        shape_of(&file, "layers.3.self_attn.kv_b_proj_uk.weight"),
        [64, 256, 512]
    );
    assert_eq!(
        shape_of(&file, "layers.3.self_attn.kv_b_proj_uv.weight"),
        [64, 512, 256]
    );
    assert!(!file.has_tensor("layers.3.self_attn.kv_b_proj.weight"));
    assert_eq!(
        shape_of(&file, "layers.3.self_attn.indexer.wq_b.weight"),
        [4096, 1536]
    );
    assert_eq!(shape_of(&file, "layers.3.mlp.gate.weight"), [288, 4096]);
    assert_eq!(
        shape_of(
            &file,
            "layers.3.mlp.shared_experts.down_proj.weight_scale_inv"
        ),
        [32, 16]
    );
    assert_eq!(
        shape_of(
            &file,
            "layers.3.mlp.shared_experts.gate_up_proj.weight_scale_inv"
        ),
        [32, 32]
    );
    let experts = file
        .tensor_names()
        .into_iter()
        .filter(|n| n.starts_with("layers.3.mlp.experts."))
        .count();
    assert_eq!(experts, 6, "w13/w2 codes, scales and global scales");
    assert!(!file.has_tensor("embed_tokens.weight") && !file.has_tensor("lm_head.weight"));
}

/// Last stage of `44,1`: layer 44, final norm and the MXFP8 LM head.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint"]
fn last_stage_packs_norm_and_lm_head() {
    let model = checkpoint();
    let (file, _dir) = pack(&model, "44,1", 1, "last");
    assert_eq!(shape_of(&file, "norm.weight"), [4096]);
    assert_eq!(shape_of(&file, "lm_head.weight"), [154880, 4096]);
    assert_eq!(shape_of(&file, "lm_head.weight_scale_inv"), [154880, 128]);
    let meta = file.tensor("lm_head.weight_scale_inv").unwrap();
    assert_eq!(
        (meta.dtype.as_str(), meta.layout.as_str()),
        ("uint8", "fp8_mx32")
    );
}

/// The `pack` entry point (CLI and auto-pack) reaches the GLM packer and hands it the split.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint"]
fn the_pack_entry_point_routes_glm_with_the_given_split() {
    let model = checkpoint();
    let out = std::env::temp_dir().join(format!("glm5-pack-test-{}-entry", std::process::id()));
    let _guard = PackDir(out.clone());
    let opts = crate::auto_pack::HfPackOptions {
        tp_size: 1,
        pp_size: 2,
        pp_stage: 1,
        layer_split: Some("44,1".to_string()),
        ..crate::auto_pack::HfPackOptions::default()
    };
    crate::auto_pack::pack_hf_safetensors_with_options(&model, &out, &opts).unwrap();
    let file = OnecwFile::open(&out.join("rank0.1cw")).unwrap();
    let names = file.tensor_names();
    let layers = crate::layer_range::layer_range_of(names.iter().copied()).unwrap();
    assert_eq!(layers, 44..45);

    let tp3 = crate::auto_pack::HfPackOptions { tp_size: 3, ..opts };
    let err = crate::auto_pack::pack_hf_safetensors_with_options(&model, &out, &tp3)
        .unwrap_err()
        .to_string();
    assert!(err.contains("width 3"), "{err}");
}

/// Tensors the planner expects in the pack of one rank of a stage of `width` cards that holds
/// `layers` (plus the embedding / head).
fn planned_tensors(
    model: &Path,
    layers: std::ops::Range<usize>,
    embedding: bool,
    head: bool,
    width: usize,
) -> Vec<onecat_plan::GlmPackedTensor> {
    let cfg = onecat_plan::ModelConfig::from_model_dir(model).unwrap();
    let tp = onecat_plan::GlmTpDims::new(&cfg, width).unwrap();
    let mut tensors = Vec::new();
    if embedding {
        tensors.push(onecat_plan::glm_embedding_tensor(&cfg));
    }
    if head {
        tensors.extend(onecat_plan::glm_head_tensors(&cfg, &tp).unwrap());
    }
    for layer in layers {
        tensors.extend(onecat_plan::glm_layer_tensors(&cfg, &tp, layer).unwrap());
    }
    tensors
}

/// Every tensor of the pack has the planner's name and byte count, none is missing or extra, and
/// the arena is what the planner counts: the aligned sum of the tensors. Returns (pack arena,
/// planned arena).
fn assert_planner_matches(
    file: &OnecwFile,
    planned: &[onecat_plan::GlmPackedTensor],
) -> (u64, u64) {
    let mut expected: Vec<(&str, u64)> = planned
        .iter()
        .map(|t| (t.name.as_str(), t.nbytes))
        .collect();
    let manifest = file.manifest();
    let mut held: Vec<(&str, u64)> = manifest
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t.nbytes))
        .collect();
    expected.sort_unstable();
    held.sort_unstable();
    assert_eq!(held, expected, "tensor names or byte counts differ");
    let planned_arena = onecat_plan::glm_arena_bytes(planned);
    assert_eq!(manifest.arena_bytes, planned_arena);
    (manifest.arena_bytes, planned_arena)
}

/// `1,44` stage 0: embedding and layer 0 (KDA with dense MLP, MXFP8 linears).
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint"]
fn planner_sizes_the_embedding_and_a_dense_kda_layer_as_packed() {
    let model = checkpoint();
    let (file, _dir) = pack(&model, "1,44", 0, "plan-dense");
    assert_planner_matches(&file, &planned_tensors(&model, 0..1, true, false, 1));
}

/// `3,1,41` stage 1: layer 3 (sparse MLA with block-128 FP8 projections, MoE).
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint"]
fn planner_sizes_a_sparse_mla_moe_layer_as_packed() {
    let model = checkpoint();
    let (file, _dir) = pack(&model, "3,1,41", 1, "plan-mla");
    assert_planner_matches(&file, &planned_tensors(&model, 3..4, false, false, 1));
}

/// `10,1,34` stage 1: layer 10 (KDA with MoE, NVFP4 experts).
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint"]
fn planner_sizes_a_kda_moe_layer_as_packed() {
    let model = checkpoint();
    let (file, _dir) = pack(&model, "10,1,34", 1, "plan-kda-moe");
    assert_planner_matches(&file, &planned_tensors(&model, 10..11, false, false, 1));
}

/// `44,1` stage 1: layer 44, final norm and the MXFP8 LM head.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint"]
fn planner_sizes_the_final_norm_and_lm_head_as_packed() {
    let model = checkpoint();
    let (file, _dir) = pack(&model, "44,1", 1, "plan-head");
    assert_planner_matches(&file, &planned_tensors(&model, 44..45, false, true, 1));
}

/// The finished packs of a pipeline split (`GLM_PACKS_DIR`, read-only): every layer of `model` in
/// one stage, every rank of every stage.
fn finished_packs(model: &Path) -> Vec<FinishedStage> {
    let packs = test_env::require_path("GLM_PACKS_DIR").unwrap();
    let cfg = onecat_plan::ModelConfig::from_model_dir(model).unwrap();
    finished_stages(&packs, cfg.layer_types.len()).unwrap()
}

/// Finished packs of a pipeline split (manifests only): every rank of every stage matches the
/// planner for the layers it holds and the width of its stage.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM_PACKS_DIR: the checkpoint and its finished packs (stage<N>/rank<R>.1cw)"]
fn planner_sizes_every_stage_of_finished_packs_as_packed() {
    let model = checkpoint();
    for (stage, FinishedStage { ranks, layers }) in finished_packs(&model).iter().enumerate() {
        for (rank, file) in ranks.iter().enumerate() {
            let planned = planned_tensors(
                &model,
                layers.clone(),
                file.has_tensor("embed_tokens.weight"),
                file.has_tensor("lm_head.weight"),
                ranks.len(),
            );
            let (arena, planned_arena) = assert_planner_matches(file, &planned);
            eprintln!(
                "stage {stage} rank {rank} of {} layers {layers:?}: pack arena {arena} B, planner {planned_arena} B",
                ranks.len()
            );
        }
    }
}

/// FP8 block scales `[experts][rows][groups]` of the routed experts of `layer` as the checkpoint
/// holds them: per expert, the `gate_proj` rows before the `up_proj` rows for `w13`.
fn checkpoint_expert_scales(
    store: &RawSafetensorsStore,
    layer: usize,
    name: &str,
    experts: usize,
) -> Vec<u8> {
    use crate::pack_qwen4::pack_qwen4_moe::read_nvfp4_block_scales;

    let parts: &[&str] = if name == "w13" {
        &["gate_proj", "up_proj"]
    } else {
        &["down_proj"]
    };
    let mut out = Vec::new();
    for expert in 0..experts {
        for part in parts {
            let prefix = format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{part}");
            let codes = store.meta(&format!("{prefix}.weight")).unwrap();
            let (scales, _) = read_nvfp4_block_scales(store, &prefix, &codes.shape).unwrap();
            out.extend(scales);
        }
    }
    out
}

/// The routed-expert scales of finished packs are what the GLM packer writes from the checkpoint:
/// the manifest dtype and shape of [`GLM_EXPERT_SCALES`] for the planner's shape of the matrix, and
/// bytes that decode to exactly the checkpoint's block scales of every expert. Layer 43 holds the
/// widest row span of all GLM-5.3 expert scale tensors, layer 3 narrow ones; the stage that holds a
/// layer is looked up, so any split of the layers works.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM_PACKS_DIR: the checkpoint and its finished packs (stage<N>/rank0.1cw); reads the expert scales of two layers from both"]
fn finished_packs_hold_the_checkpoint_expert_scales() {
    let model = checkpoint();
    let cfg = onecat_plan::ModelConfig::from_model_dir(&model).unwrap();
    let store = RawSafetensorsStore::open(&model).unwrap();
    let packs = finished_packs(&model);
    for layer in [43, 3] {
        let stage = packs
            .iter()
            .find(|stage| stage.layers.contains(&layer))
            .unwrap_or_else(|| panic!("no finished pack holds layer {layer}"));
        for name in ["w13", "w2"] {
            let tensor = format!("layers.{layer}.mlp.experts.{name}.weight_scale");
            // `w13` is `2 * inter` rows of `hidden` values, `w2` is `hidden` rows of `inter`; a
            // scale covers 16 values.
            let experts = cfg.num_experts;
            let (rows, groups) = if name == "w13" {
                (2 * cfg.moe_intermediate_size, cfg.hidden_size / 16)
            } else {
                (cfg.hidden_size, cfg.moe_intermediate_size / 16)
            };
            let decoded = assembled_expert_scales(stage, &tensor, (experts, rows, groups));
            assert!(
                decoded == checkpoint_expert_scales(&store, layer, name, experts),
                "'{tensor}' decodes to other scales than the checkpoint holds"
            );
            eprintln!(
                "{tensor}: {experts} x {rows} x {groups} of {} rank(s) equal to the checkpoint",
                stage.ranks.len()
            );
        }
    }
}

#[test]
fn a_failed_repack_leaves_the_pack_in_the_folder_as_it_was() {
    let model = TinyGlm::write("repack");
    let out = model.dir().join("pack");
    // Without hashes first, so that the repack writes other rank files.
    let opts = |checksum| Glm5PackOptions {
        tp: 2,
        pp_size: 1,
        checksum,
        ..Glm5PackOptions::default()
    };
    pack_glm5_stage(model.dir(), &out, &opts(false)).unwrap();
    let files = || {
        ["rank0.1cw", "rank1.1cw", "stage_info.json"]
            .map(|name| std::fs::read(out.join(name)).unwrap())
    };
    let before = files();
    // The last expert of the last layer is gone: the repack fails late, when the dense tensors
    // of every layer are written.
    let late = "model.language_model.layers.3.mlp.experts.3.down_proj.weight";
    model.remove_tensor(late);
    let error = pack_glm5_stage(model.dir(), &out, &opts(true))
        .unwrap_err()
        .to_string();
    assert!(error.contains(late), "{error}");
    assert!(files() == before);
    let mut entries = std::fs::read_dir(&out).unwrap();
    assert!(entries.all(|entry| entry.unwrap().path().is_file()));
}

/// The published checkpoint stores the block scales of its experts as `csf_32x2_v1`: gate, up and
/// down come out as from plain `weight_scale` tensors, byte for byte.
#[test]
fn compressed_block_scales_pack_to_the_bytes_of_plain_ones() {
    let plain = TinyGlm::write("plain-scales");
    let compressed = TinyGlm::write_csf32("csf32-scales");
    for tp in [1, 2] {
        let pack = |model: &TinyGlm| {
            let out = model.dir().join(format!("pack-{tp}"));
            let opts = Glm5PackOptions {
                tp,
                pp_size: 1,
                ..Glm5PackOptions::default()
            };
            pack_glm5_stage(model.dir(), &out, &opts).unwrap();
            (0..tp)
                .map(|rank| std::fs::read(out.join(format!("rank{rank}.1cw"))).unwrap())
                .collect::<Vec<_>>()
        };
        assert!(pack(&plain) == pack(&compressed), "TP{tp}");
    }
}

/// The embedding is copied, not cut: its shape is checked against the config before.
#[test]
fn an_embedding_of_another_shape_than_the_config_states_is_refused() {
    let model = TinyGlm::write("vocab");
    model.set_config("vocab_size", 512);
    let opts = Glm5PackOptions {
        pp_size: 2,
        pp_stage: 0,
        ..Glm5PackOptions::default()
    };
    let error = pack_glm5_stage(model.dir(), &model.dir().join("pack"), &opts)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("embed_tokens.weight' has the shape"),
        "{error}"
    );
}

/// What the GLM packer has no use for is refused, not ignored; the auto-pack, which `serve` asks
/// for QPN2 planes by default, drops that wish and names one entry for both.
#[test]
fn flags_without_an_effect_are_refused_and_name_no_second_entry() {
    let model = TinyGlm::write("flags");
    let out = model.dir().join("pack");
    let other = Some(model.dir().to_path_buf());
    let base = || run_options(1, 0);
    for (flag, options) in [
        (
            "--dflash2-dir",
            HfPackOptions {
                dflash2_dir: other.clone(),
                ..base()
            },
        ),
        (
            "--dspark-dir",
            HfPackOptions {
                dspark_dir: other.clone(),
                ..base()
            },
        ),
        (
            "--embed-from",
            HfPackOptions {
                embed_from: other.clone(),
                ..base()
            },
        ),
        (
            "--qpn2",
            HfPackOptions {
                prepack_qpn2: true,
                ..base()
            },
        ),
        (
            "--no-dedup-replicated",
            HfPackOptions {
                dedup_replicated: false,
                ..base()
            },
        ),
    ] {
        let error = pack_hf_safetensors_with_options(model.dir(), &out, &options)
            .unwrap_err()
            .to_string();
        assert!(error.contains(&format!("leave out {flag}")), "{error}");
        assert!(!out.join("rank0.1cw").exists(), "{flag}");
    }
    let cache = model.dir().join("cache");
    let entry = |prepack_qpn2| {
        let options = HfPackOptions {
            prepack_qpn2,
            ..base()
        };
        resolve_or_prepare_pack_dir_with_options(model.dir(), None, Some(&cache), &options).unwrap()
    };
    assert_eq!(entry(true), entry(false));
}

/// Gate and up are stored under one global scale per expert. Where the checkpoint's two differ,
/// the pack would have to round the block scales of one of them: refused, and nothing is written.
#[test]
fn experts_whose_gate_and_up_scales_differ_are_refused() {
    let model = TinyGlm::write_with_up_share("unshared", 0.5);
    let out = model.dir().join("pack");
    let opts = Glm5PackOptions {
        pp_size: 1,
        ..Glm5PackOptions::default()
    };
    let error = pack_glm5_stage(model.dir(), &out, &opts)
        .unwrap_err()
        .to_string();
    assert!(error.contains("layers.1.mlp.experts.0'"), "{error}");
    assert!(error.contains("global scale"), "{error}");
    assert!(!out.exists());
}

#[test]
fn a_refused_layer_split_leaves_no_folder() {
    let model = TinyGlm::write("bad-split");
    let out = model.dir().join("pack");
    let opts = Glm5PackOptions {
        pp_size: 2,
        layer_split: Some("1,1".to_string()),
        ..Glm5PackOptions::default()
    };
    assert!(pack_glm5_stage(model.dir(), &out, &opts).is_err());
    assert!(!out.exists());
}

/// An aborted auto-pack leaves its temporary folder, staging folder included. The next run of the
/// entry removes it before it asks for space, so that it cannot fill the disk run by run.
#[test]
fn what_an_aborted_auto_pack_left_is_removed_by_the_next_run() {
    let model = TinyGlm::write("aborted");
    let cache = model.dir().join("cache");
    let run = || {
        resolve_or_prepare_pack_dir_with_options(
            model.dir(),
            None,
            Some(&cache),
            &run_options(1, 0),
        )
        .unwrap()
    };
    let entry = run();
    let hex = entry.file_name().unwrap().to_str().unwrap().to_string();
    std::fs::remove_dir_all(&entry).unwrap();
    let left = cache.join(format!(".tmp-{hex}-1-0"));
    std::fs::create_dir_all(left.join(".packing")).unwrap();
    std::fs::write(left.join(".packing/rank0.1cw"), "half").unwrap();
    assert_eq!(run(), entry);
    assert!(!left.exists());
    let mut names: Vec<_> = std::fs::read_dir(&entry)
        .unwrap()
        .map(|file| file.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    assert_eq!(
        names,
        ["config.json", "rank0.1cw", "rank1.1cw", "stage_info.json"]
    );
}

/// The space an aborted run of the entry occupies is free again when the next one asks for space.
#[test]
fn leftovers_are_removed_before_a_run_is_refused_for_space() {
    let model = TinyGlm::write("full-disk");
    let root = model.dir().join("other");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::write(root.join("config.json"), "{}").unwrap();
    // A sparse file larger than any test disk has free.
    std::fs::File::create(root.join("model.safetensors"))
        .unwrap()
        .set_len(1 << 43)
        .unwrap();
    let cache = model.dir().join("cache");
    let run = || {
        resolve_or_prepare_pack_dir_with_options(&root, None, Some(&cache), &run_options(1, 0))
            .unwrap_err()
            .to_string()
    };
    assert!(run().contains("insufficient disk space"));
    let hex = std::fs::read_dir(&cache)
        .unwrap()
        .find_map(|file| {
            let name = file.unwrap().file_name().into_string().unwrap();
            name.strip_prefix(".lock-").map(str::to_string)
        })
        .expect("the lock file of the key");
    let left = cache.join(format!(".tmp-{hex}-1-0"));
    std::fs::create_dir_all(&left).unwrap();
    assert!(run().contains("insufficient disk space"));
    assert!(!left.exists());
}

/// A pack as a run asks for it: stage `pp_stage` of `pp_size` stages of two cards.
fn run_options(pp_size: usize, pp_stage: usize) -> HfPackOptions {
    HfPackOptions {
        tp_size: 2,
        pp_size,
        pp_stage,
        ..HfPackOptions::default()
    }
}

#[test]
fn a_glm_folder_goes_to_the_glm_packer() {
    let model = TinyGlm::write("route");
    let out = model.dir().join("pack");
    pack_hf_safetensors_with_options(model.dir(), &out, &run_options(1, 0)).unwrap();
    let file = OnecwFile::open(&out.join("rank0.1cw")).unwrap();
    assert!(file.has_tensor("layers.0.hc_attn_fn"));
}

/// The packer takes the family the planner recognises and no other: a `glm5` checkpoint that is not
/// GLM-5.3 is sized like any other folder, by its source weights.
#[test]
fn a_glm5_folder_of_another_family_is_not_taken_for_glm_5_3() {
    let model = TinyGlm::write("other-glm5");
    std::fs::write(
        model.dir().join("config.json"),
        r#"{"architectures": ["Glm5ForCausalLM"], "model_type": "glm5"}"#,
    )
    .unwrap();
    assert_eq!(
        entry_weight_bytes(model.dir(), &run_options(1, 0)).unwrap(),
        crate::cache::source_weight_bytes(model.dir())
    );
}

/// A GLM entry has a name of its own, which carries the version of what the packer writes, and
/// the space asked for it is what the rank files of its own stage hold, not the whole checkpoint.
#[test]
fn a_glm_cache_entry_has_its_own_name_and_the_size_of_its_stage() {
    let model = TinyGlm::write("entry");
    let cache = model.dir().join("cache");
    for stage in 0..2 {
        let options = run_options(2, stage);
        let entry =
            resolve_or_prepare_pack_dir_with_options(model.dir(), None, Some(&cache), &options)
                .unwrap();
        let held: u64 = (0..2)
            .map(|rank| {
                let file = OnecwFile::open(&entry.join(format!("rank{rank}.1cw"))).unwrap();
                file.manifest().arena_bytes
            })
            .sum();
        assert_eq!(entry_weight_bytes(model.dir(), &options).unwrap(), held);
        let generic = PackCacheKey {
            model_path: std::fs::canonicalize(model.dir()).unwrap(),
            tp_size: 2,
            pp_size: 2,
            pp_stage: stage as u32,
            quant_tag: pack_tag("auto_v2_st", &options).unwrap(),
            format_version: ONECW_VERSION,
        };
        let name = entry.file_name().unwrap().to_str().unwrap();
        assert_ne!(name, generic.fingerprint_hex().unwrap());
    }
}
