// SPDX-License-Identifier: Apache-2.0
// Real-data tests of the GLM-5.3-Flash packer. They are `#[ignore]`d; run them with
// `GLM_CHECKPOINT_DIR` (and `GLM_PACKS_DIR` for the finished packs) set and `--include-ignored`.

use std::path::{Path, PathBuf};

use onecat_plan::test_env;

use super::*;
use crate::onecw_writer::OnecwFile;
use crate::safetensors::bf16_to_fp16_vec;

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
    let spec = parse_glm5_spec(&model).unwrap();
    assert_eq!(spec.num_layers, 45);
    let kda = spec
        .attention_kinds
        .iter()
        .filter(|&&k| k == Glm5AttentionKind::Kda)
        .count();
    assert_eq!(kda, 34);
    assert_eq!(spec.attention_kinds[3], Glm5AttentionKind::SparseMla);
    let dense = spec
        .mlp_kinds
        .iter()
        .filter(|&&k| k == Glm5MlpKind::Dense)
        .count();
    assert_eq!(dense, 3);
    assert_eq!(
        (spec.num_experts, spec.moe_inter, spec.hidden_size),
        (288, 2048, 4096)
    );
    assert_eq!(
        (spec.num_heads, spec.qk_nope_head_dim, spec.v_head_dim),
        (64, 256, 256)
    );
}

/// Stage 0 of `1,1,43`: embedding + layer 0 (KDA + dense MLP, MXFP8 linears).
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint"]
fn first_stage_packs_embedding_and_a_kda_dense_layer() {
    let model = checkpoint();
    let (file, _dir) = pack(&model, "1,1,43", 0, "kda");
    // 1 embedding + 19 attention/norm/mHC tensors + 4 dense MLP tensors (gate_up, down); stage 0
    // also holds the vision tower, which `pack_glm5_vision_*` check.
    let text_tensors = file
        .tensor_names()
        .into_iter()
        .filter(|n| !n.starts_with("visual."))
        .count();
    assert_eq!(text_tensors, 24);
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

/// Tensors the planner expects in a pack that holds `layers` (plus the embedding / head).
fn planned_tensors(
    model: &Path,
    layers: std::ops::Range<usize>,
    embedding: bool,
    head: bool,
) -> Vec<onecat_plan::GlmPackedTensor> {
    let cfg = onecat_plan::ModelConfig::from_model_dir(model).unwrap();
    let mut tensors = Vec::new();
    if embedding {
        tensors.push(onecat_plan::glm_embedding_tensor(&cfg));
    }
    if head {
        tensors.extend(
            onecat_plan::glm_head_tensors(&cfg, &onecat_plan::GlmTpDims::new(&cfg, 1).unwrap())
                .unwrap(),
        );
    }
    for layer in layers {
        tensors.extend(
            onecat_plan::glm_layer_tensors(
                &cfg,
                &onecat_plan::GlmTpDims::new(&cfg, 1).unwrap(),
                layer,
            )
            .unwrap(),
        );
    }
    tensors
}

/// Every text tensor a GLM load puts into the arena has the planner's name and byte count, none
/// is missing or extra; the vision tower of a stage 0 pack is held exactly when the load takes it
/// (`vision_switched_on`), and the arena is what the planner counts: the aligned sum of its text
/// tensors and, for such a load, the tower of the pack. Returns (loaded arena, planned arena).
fn assert_planner_matches(
    file: &OnecwFile,
    planned: &[onecat_plan::GlmPackedTensor],
) -> (u64, u64) {
    use crate::loader_vision::is_vision_tensor;

    let mut expected: Vec<(&str, u64)> = planned
        .iter()
        .map(|t| (t.name.as_str(), t.nbytes))
        .collect();
    let mut loaded = file.manifest().clone();
    let payload_bytes = loaded.data_bytes;
    let load_vision = onecat_plan::vision_switch::vision_switched_on();
    let tower_in_pack = onecat_plan::vision_tower_of_tensors(
        loaded.tensors.iter().map(|t| (t.name.as_str(), t.nbytes)),
    )
    .arena_bytes;
    let tower_tensors = loaded
        .tensors
        .iter()
        .filter(|t| is_vision_tensor(&t.name))
        .count();
    crate::loader_vision::drop_for_load(&mut loaded, payload_bytes, 0, load_vision);
    let (tower_held, mut held): (Vec<_>, Vec<_>) = loaded
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t.nbytes))
        .partition(|(name, _)| is_vision_tensor(name));
    expected.sort_unstable();
    held.sort_unstable();
    assert_eq!(held, expected, "tensor names or byte counts differ");
    assert_eq!(
        tower_held.len(),
        if load_vision { tower_tensors } else { 0 }
    );
    let planned_arena =
        onecat_plan::glm_arena_bytes(planned) + if load_vision { tower_in_pack } else { 0 };
    assert_eq!(loaded.arena_bytes, planned_arena);
    (loaded.arena_bytes, planned_arena)
}

/// `1,44` stage 0: embedding and layer 0 (KDA with dense MLP, MXFP8 linears).
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint"]
fn planner_sizes_the_embedding_and_a_dense_kda_layer_as_packed() {
    let model = checkpoint();
    let (file, _dir) = pack(&model, "1,44", 0, "plan-dense");
    assert_planner_matches(&file, &planned_tensors(&model, 0..1, true, false));
}

/// `3,1,41` stage 1: layer 3 (sparse MLA with block-128 FP8 projections, MoE).
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint"]
fn planner_sizes_a_sparse_mla_moe_layer_as_packed() {
    let model = checkpoint();
    let (file, _dir) = pack(&model, "3,1,41", 1, "plan-mla");
    assert_planner_matches(&file, &planned_tensors(&model, 3..4, false, false));
}

/// `10,1,34` stage 1: layer 10 (KDA with MoE, NVFP4 experts).
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint"]
fn planner_sizes_a_kda_moe_layer_as_packed() {
    let model = checkpoint();
    let (file, _dir) = pack(&model, "10,1,34", 1, "plan-kda-moe");
    assert_planner_matches(&file, &planned_tensors(&model, 10..11, false, false));
}

/// `44,1` stage 1: layer 44, final norm and the MXFP8 LM head.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint"]
fn planner_sizes_the_final_norm_and_lm_head_as_packed() {
    let model = checkpoint();
    let (file, _dir) = pack(&model, "44,1", 1, "plan-head");
    assert_planner_matches(&file, &planned_tensors(&model, 44..45, false, true));
}

/// The finished packs of a pipeline split (`GLM_PACKS_DIR/stage<N>/rank0.1cw`, read-only) in stage
/// order, each with the layers it holds.
fn finished_packs() -> Vec<(OnecwFile, std::ops::Range<usize>)> {
    let packs = test_env::require_path("GLM_PACKS_DIR").unwrap();
    let stages: Vec<_> = (0..)
        .map(|stage| packs.join(format!("stage{stage}/rank0.1cw")))
        .take_while(|pack| pack.exists())
        .map(|pack| {
            let file = OnecwFile::open(&pack).unwrap();
            let layers =
                crate::layer_range::layer_range_of(file.tensor_names().iter().copied()).unwrap();
            (file, layers)
        })
        .collect();
    assert!(
        !stages.is_empty(),
        "no stage<N>/rank0.1cw in {}",
        packs.display()
    );
    stages
}

/// Finished packs of a pipeline split (manifests only): every stage matches the planner for the
/// layers it holds.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM_PACKS_DIR: the checkpoint and its finished PP5 packs (stage<N>/rank0.1cw)"]
fn planner_sizes_every_stage_of_finished_packs_as_packed() {
    let model = checkpoint();
    for (stage, (file, layers)) in finished_packs().iter().enumerate() {
        let planned = planned_tensors(
            &model,
            layers.clone(),
            file.has_tensor("embed_tokens.weight"),
            file.has_tensor("lm_head.weight"),
        );
        let (arena, planned_arena) = assert_planner_matches(file, &planned);
        eprintln!(
            "stage {stage} layers {layers:?}: pack arena {arena} B, planner {planned_arena} B"
        );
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
    use onecat_plan::glm_expert_scale_shape;

    use crate::nvfp4_layout::expert_scale_tag;
    use crate::scale_planes::decode_scale_planes;

    let model = checkpoint();
    let cfg = onecat_plan::ModelConfig::from_model_dir(&model).unwrap();
    let store = RawSafetensorsStore::open(&model).unwrap();
    let packs = finished_packs();
    for layer in [43, 3] {
        let (file, _) = packs
            .iter()
            .find(|(_, layers)| layers.contains(&layer))
            .unwrap_or_else(|| panic!("no finished pack holds layer {layer}"));
        for name in ["w13", "w2"] {
            let tensor = format!("layers.{layer}.mlp.experts.{name}.weight_scale");
            let meta = file
                .tensor(&tensor)
                .unwrap_or_else(|| panic!("missing '{tensor}'"));
            let (experts, rows, groups) = glm_expert_scale_shape(&cfg, name).unwrap();
            let (dtype, shape) =
                expert_scale_tag(GLM_EXPERT_SCALES, experts, rows, groups).unwrap();
            assert_eq!(
                (meta.dtype.as_str(), &meta.shape),
                (dtype, &shape),
                "'{tensor}' is not stored as {GLM_EXPERT_SCALES:?}"
            );
            let stored = file.read_tensor_bytes(&tensor).unwrap().unwrap();
            let decoded = decode_scale_planes(&stored, experts, rows, groups).unwrap();
            assert!(
                decoded == checkpoint_expert_scales(&store, layer, name, experts),
                "'{tensor}' decodes to other scales than the checkpoint holds"
            );
            eprintln!("{tensor}: {experts} x {rows} x {groups} equal to the checkpoint");
        }
    }
}

/// The vision tower of the checkpoint, planned from safetensors headers only (no tensor data is
/// read): stage 0 gets all 547 `visual.*` tensors (372.5 MiB), stages 1 to 4 none.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint (reads headers only)"]
fn pack_glm5_vision_stage0_only() {
    use crate::pack_glm5_vision::plan_vision_for_stage;
    use crate::pack_glm5_vision::tests::{PlanTotals, totals};

    let model = checkpoint();
    let spec = parse_glm5_spec(&model).unwrap();
    let store = RawSafetensorsStore::open(&model).unwrap();
    let source_bytes: usize = store
        .keys()
        .iter()
        .filter(|k| crate::pack_vision::is_vision_key(k))
        .map(|k| store.meta(k).unwrap().byte_len)
        .sum();

    let stage0 = totals(&plan_vision_for_stage(&store, &spec, 0).unwrap());
    // 76 NVFP4 linears hold their `weight_scale_2` (4 bytes) in the tensor header, not as a tensor.
    assert_eq!(
        stage0,
        PlanTotals {
            source_tensors: 547,
            packed_tensors: 547 - 76,
            packed_bytes: source_bytes - 76 * 4,
            mxfp8_linears: 48,
            nvfp4_linears: 76,
        }
    );
    assert_eq!(
        (source_bytes as f64 / (1024.0 * 1024.0) * 10.0).round() / 10.0,
        372.5
    );
    for stage in 1..5 {
        assert!(
            plan_vision_for_stage(&store, &spec, stage)
                .unwrap()
                .is_empty()
        );
    }
}

/// Stage 0 and stage 1 of `1,1,1,1,41` packed from the real checkpoint: only stage 0 holds
/// `visual.*`. Reads the embedding, layers 0 and 1 and the 372.5 MiB tower from the checkpoint
/// (heavy on a spinning disk).
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint (reads the tower, the embedding and two layers)"]
fn pack_glm5_vision_real_packs_hold_the_tower_on_stage_zero_only() {
    let model = checkpoint();
    let split = "1,1,1,1,41";
    let (stage0, dir0) = pack(&model, split, 0, "vision-s0");
    let names = stage0.tensor_names();
    assert_eq!(
        names.iter().filter(|n| n.starts_with("visual.")).count(),
        547 - 76
    );
    let codes = stage0
        .tensor("visual.blocks.0.mlp.gate_proj.weight_packed")
        .unwrap();
    assert_eq!(
        (codes.layout.as_str(), codes.shape.clone()),
        ("nvfp4_raw", vec![4096, 512])
    );
    assert!(codes.global_scale > 0.0 && codes.global_scale != 1.0);
    assert_eq!(
        shape_of(&stage0, "visual.patch_embed.proj.weight"),
        [1024, 1176]
    );
    assert_eq!(
        shape_of(&stage0, "visual.downsample.weight"),
        [4096, 4 * 1024]
    );
    let store = RawSafetensorsStore::open(&model).unwrap();
    assert_eq!(
        stage0
            .read_tensor_bytes("visual.blocks.0.attn.qkv.weight")
            .unwrap()
            .unwrap(),
        store
            .read_tensor("model.visual.blocks.0.attn.qkv.weight")
            .unwrap()
    );
    let tower = onecat_plan::vision_tower_of_tensors(
        stage0
            .manifest()
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t.nbytes)),
    );
    assert_eq!(tower.blocks, 24);
    drop(stage0);
    let (stage1, dir1) = pack(&model, split, 1, "vision-s1");
    assert!(
        !stage1
            .tensor_names()
            .iter()
            .any(|n| n.starts_with("visual."))
    );
    // Both stages record the tower stage 0 holds, so stage 1 plans the first stage from its own
    // pack.
    for dir in [&dir0, &dir1] {
        let info: Value =
            serde_json::from_slice(&std::fs::read(dir.0.join("stage_info.json")).unwrap()).unwrap();
        let recorded: onecat_plan::VisionTowerInPack =
            serde_json::from_value(info[onecat_plan::STAGE_INFO_VISION_TOWER].clone()).unwrap();
        assert_eq!(recorded, tower);
    }
}
