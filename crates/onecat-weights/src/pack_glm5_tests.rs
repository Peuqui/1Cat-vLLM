// SPDX-License-Identifier: Apache-2.0
// Real-data tests of the GLM-5.3-Flash packer: set `GLM_CHECKPOINT_DIR` (skipped otherwise).

use std::path::{Path, PathBuf};

use super::*;
use crate::onecw_writer::OnecwFile;
use crate::safetensors::bf16_to_fp16_vec;
use crate::stream_writer::e8m0_to_fp32_bytes;

fn checkpoint() -> Option<PathBuf> {
    std::env::var_os("GLM_CHECKPOINT_DIR").map(PathBuf::from)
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
fn spec_matches_the_real_config() {
    let Some(model) = checkpoint() else { return };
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
fn first_stage_packs_embedding_and_a_kda_dense_layer() {
    let Some(model) = checkpoint() else { return };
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
    // q, k and v are stacked row-wise into in_proj_qkv, weights verbatim, scales as FP32.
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
    assert_eq!(scale, e8m0_to_fp32_bytes(&expected_scale));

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
fn middle_stage_packs_a_sparse_mla_moe_layer() {
    let Some(model) = checkpoint() else { return };
    let (file, _dir) = pack(&model, "3,1,41", 1, "mla");
    assert_eq!(
        shape_of(&file, "layers.3.self_attn.o_proj.weight_scale_inv"),
        [32, 128]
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
fn last_stage_packs_norm_and_lm_head() {
    let Some(model) = checkpoint() else { return };
    let (file, _dir) = pack(&model, "44,1", 1, "last");
    assert_eq!(shape_of(&file, "norm.weight"), [4096]);
    assert_eq!(shape_of(&file, "lm_head.weight"), [154880, 4096]);
    assert_eq!(shape_of(&file, "lm_head.weight_scale_inv"), [154880, 128]);
}

/// The `pack` entry point (CLI and auto-pack) reaches the GLM packer and hands it the split.
#[test]
fn the_pack_entry_point_routes_glm_with_the_given_split() {
    let Some(model) = checkpoint() else { return };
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

    let tp4 = crate::auto_pack::HfPackOptions { tp_size: 4, ..opts };
    let err = crate::auto_pack::pack_hf_safetensors_with_options(&model, &out, &tp4)
        .unwrap_err()
        .to_string();
    assert!(err.contains("--tp 1"), "{err}");
}
