// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Auto-packing of a dense target together with its DFlash2 drafter (moved out of `auto_pack/mod.rs`).

use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

use super::*;
use crate::format::ONECW_FLAG_REPLICATED_OMITTED;
use crate::onecw_writer::OnecwFile;

struct TmpGuard(PathBuf);
impl TmpGuard {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("onecat_dense_df2_{tag}_{}_{n}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for TmpGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bf16_zeros(n: usize) -> Vec<u8> {
    vec![0u8; n * 2]
}

fn write_st(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let mut hdr = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        hdr.insert(
            (*name).to_string(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()]}),
        );
    }
    let hb = serde_json::to_vec(&Value::Object(hdr)).unwrap();
    let mut f = File::create(path).unwrap();
    f.write_all(&(hb.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hb).unwrap();
    f.write_all(&payload).unwrap();
}

fn build_synthetic_dflash2(dir: &Path, h: usize) {
    fs::create_dir_all(dir).unwrap();
    let hd = 16usize;
    let q_dim = 2 * hd;
    let cfg = json!({
        "architectures": ["Qwen3DFlash2ForCausalLM"],
        "model_type": "dflash",
        "num_hidden_layers": 1,
        "hidden_size": h,
        "intermediate_size": h,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": hd,
        "is_causal": false,
        "rope_theta": 1000000.0,
        "dflash_config": {
            "target_layer_ids": [0],
            "block_size": 8,
            "mask_token_id": 248077,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "sliding_window": 2048
        }
    });
    fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let num_groups = h / 16;
    let delta_rows = 2 * 2 * num_groups;
    let tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
        ("fc.weight", "BF16", vec![h, h], bf16_zeros(h * h)),
        ("hidden_norm.weight", "BF16", vec![h], bf16_zeros(h)),
        ("norm.weight", "BF16", vec![h], bf16_zeros(h)),
        (
            "layers.0.input_layernorm.weight",
            "BF16",
            vec![h],
            bf16_zeros(h),
        ),
        (
            "layers.0.post_attention_layernorm.weight",
            "BF16",
            vec![h],
            bf16_zeros(h),
        ),
        (
            "layers.0.self_attn.q_norm.weight",
            "BF16",
            vec![hd],
            bf16_zeros(hd),
        ),
        (
            "layers.0.self_attn.k_norm.weight",
            "BF16",
            vec![hd],
            bf16_zeros(hd),
        ),
        (
            "layers.0.attention_conv.base_kernel",
            "BF16",
            vec![2, 2, h],
            bf16_zeros(4 * h),
        ),
        (
            "layers.0.attention_conv.kernel_projection.weight",
            "BF16",
            vec![delta_rows, h],
            bf16_zeros(delta_rows * h),
        ),
        (
            "layers.0.mlp_conv.base_kernel",
            "BF16",
            vec![2, 2, h],
            bf16_zeros(4 * h),
        ),
        (
            "layers.0.mlp_conv.kernel_projection.weight",
            "BF16",
            vec![delta_rows, h],
            bf16_zeros(delta_rows * h),
        ),
        (
            "layers.0.self_attn.q_proj.weight",
            "BF16",
            vec![q_dim, h],
            bf16_zeros(q_dim * h),
        ),
        (
            "layers.0.self_attn.k_proj.weight",
            "BF16",
            vec![q_dim, h],
            bf16_zeros(q_dim * h),
        ),
        (
            "layers.0.self_attn.v_proj.weight",
            "BF16",
            vec![q_dim, h],
            bf16_zeros(q_dim * h),
        ),
        (
            "layers.0.self_attn.o_proj.weight",
            "BF16",
            vec![h, q_dim],
            bf16_zeros(h * q_dim),
        ),
        (
            "layers.0.mlp.gate_proj.weight",
            "BF16",
            vec![h, h],
            bf16_zeros(h * h),
        ),
        (
            "layers.0.mlp.up_proj.weight",
            "BF16",
            vec![h, h],
            bf16_zeros(h * h),
        ),
        (
            "layers.0.mlp.down_proj.weight",
            "BF16",
            vec![h, h],
            bf16_zeros(h * h),
        ),
    ];
    write_st(&dir.join("model.safetensors"), &tensors);
}

#[test]
fn dense_hf_packer_embeds_dflash2_sidecar_and_validates_hidden_size() {
    let tmp = TmpGuard::new("tp2");
    let model_dir = tmp.0.join("Qwen38-Dense-Tiny");
    let df_dir = tmp.0.join("DFlash2-Tiny");
    let df_bad_dir = tmp.0.join("DFlash2-BadHidden");
    let out_dir = tmp.0.join("out_1cw");
    fs::create_dir_all(&model_dir).unwrap();

    let cfg = json!({
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 32,
        "intermediate_size": 32,
        "vocab_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "tie_word_embeddings": false
    });
    fs::write(
        model_dir.join("config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();
    let dense_tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.embed_tokens.weight",
            "BF16",
            vec![8, 32],
            bf16_zeros(8 * 32),
        ),
        ("lm_head.weight", "BF16", vec![8, 32], bf16_zeros(8 * 32)),
        ("model.norm.weight", "BF16", vec![32], bf16_zeros(32)),
        (
            "model.layers.0.input_layernorm.weight",
            "BF16",
            vec![32],
            bf16_zeros(32),
        ),
        (
            "model.layers.0.post_attention_layernorm.weight",
            "BF16",
            vec![32],
            bf16_zeros(32),
        ),
        (
            "model.layers.0.self_attn.q_proj.weight",
            "BF16",
            vec![32, 32],
            bf16_zeros(32 * 32),
        ),
        (
            "model.layers.0.self_attn.k_proj.weight",
            "BF16",
            vec![32, 32],
            bf16_zeros(32 * 32),
        ),
        (
            "model.layers.0.self_attn.v_proj.weight",
            "BF16",
            vec![32, 32],
            bf16_zeros(32 * 32),
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            "BF16",
            vec![32, 32],
            bf16_zeros(32 * 32),
        ),
        (
            "model.layers.0.mlp.gate_proj.weight",
            "BF16",
            vec![32, 32],
            bf16_zeros(32 * 32),
        ),
        (
            "model.layers.0.mlp.up_proj.weight",
            "BF16",
            vec![32, 32],
            bf16_zeros(32 * 32),
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            "BF16",
            vec![32, 32],
            bf16_zeros(32 * 32),
        ),
    ];
    write_st(&model_dir.join("model.safetensors"), &dense_tensors);

    build_synthetic_dflash2(&df_dir, 32);
    let summary = pack_hf_safetensors_with_options(
        &model_dir,
        &out_dir,
        &HfPackOptions {
            tp_size: 2,
            dflash2_dir: Some(df_dir),
            dedup_replicated: true,
            ..HfPackOptions::default()
        },
    )
    .unwrap();
    assert!(!summary.has_mtp);
    assert!(summary.has_dflash2);

    let meta_raw = fs::read(out_dir.join("pack_meta.json")).unwrap();
    let meta_json: Value = serde_json::from_slice(&meta_raw).unwrap();
    assert_eq!(meta_json["has_dflash2"], json!(true));
    assert_eq!(meta_json["has_mtp"], json!(false));

    let f0 = OnecwFile::open(&out_dir.join("rank0.1cw")).unwrap();
    let f1 = OnecwFile::open(&out_dir.join("rank1.1cw")).unwrap();
    assert_ne!(f0.header().flags & ONECW_FLAG_REPLICATED_OMITTED, 0);
    assert_ne!(f1.header().flags & ONECW_FLAG_REPLICATED_OMITTED, 0);
    assert_eq!(f1.read_tensor_bytes("dflash2.meta").unwrap(), None);

    let df_meta_bytes = f0.read_tensor_bytes("dflash2.meta").unwrap().unwrap();
    assert_eq!(df_meta_bytes.len(), 22 * 4);
    let df_meta: Vec<i32> = df_meta_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect();
    assert_eq!(df_meta[0], 1); // num_layers
    assert_eq!(df_meta[1], 32); // hidden_size
    assert_eq!(df_meta[6], 8); // block_size
    assert_eq!(df_meta[20], 0); // is_causal == false (bidirectional)
    assert!(f0.tensor("dflash2.fc.weight").unwrap().replicated);
    assert!(f1.tensor("dflash2.fc.weight").unwrap().replicated);
    assert_eq!(
        f0.tensor("dflash2.layers.0.self_attn.q_proj.weight")
            .unwrap()
            .shape,
        vec![16, 32]
    );
    assert_eq!(
        f1.tensor("dflash2.layers.0.mlp.gate_up_proj.weight")
            .unwrap()
            .shape,
        vec![32, 32]
    );

    // Hidden-size mismatch must fail fast with a clear error.
    build_synthetic_dflash2(&df_bad_dir, 64);
    let err = pack_hf_safetensors_with_options(
        &model_dir,
        &tmp.0.join("out_bad"),
        &HfPackOptions {
            tp_size: 2,
            dflash2_dir: Some(df_bad_dir),
            ..HfPackOptions::default()
        },
    );
    assert!(err.is_err());
}
