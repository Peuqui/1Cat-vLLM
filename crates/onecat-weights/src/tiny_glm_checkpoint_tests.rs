// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// A small GLM-5.3-Flash checkpoint for the packer tests: the real tensor names, element types and
// quantization formats (MXFP8, block-128 FP8, NVFP4 experts with plain or `csf_32x2_v1` scales) at
// dimensions small enough to write in a test, yet large enough that stages of 2, 4 and 8 cards cut
// every tensor on a whole MXFP8 block, block-128 block and NVFP4 scale group.
//
// Four layers: 0 KDA + dense MLP, 1 and 2 KDA + MoE, 3 sparse MLA + MoE. Every tensor holds
// bytes that differ at every position, so a slice that lands in the wrong place cannot match.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

pub(crate) const HIDDEN: usize = 256;
pub(crate) const VOCAB: usize = 256;
pub(crate) const LAYERS: usize = 4;
pub(crate) const EXPERTS: usize = 4;
/// KDA value heads and their width: 8 heads of 128 give the 1024 channels of one q, k or v part.
pub(crate) const KDA_HEADS: usize = 8;
pub(crate) const KDA_HEAD_DIM: usize = 128;
pub(crate) const KDA_INNER: usize = KDA_HEADS * KDA_HEAD_DIM;
pub(crate) const MLA_HEADS: usize = 8;
pub(crate) const NOPE: usize = 128;
pub(crate) const VALUE_DIM: usize = 128;
pub(crate) const Q_RANK: usize = 256;
pub(crate) const LATENT: usize = 512;
pub(crate) const DENSE_INTER: usize = 512;
pub(crate) const MOE_INTER: usize = 512;
/// Shared experts per layer, each of the width of a routed one.
const SHARED_EXPERTS: usize = 2;
const SHARED_INTER: usize = SHARED_EXPERTS * MOE_INTER;
const INDEX_HEADS: usize = 4;
const INDEX_DIM: usize = 128;
const INDEX_KPOOL: usize = 4;
const CONV_WIDTH: usize = 4;
/// Rows of the two low-rank gate projections of a KDA layer, as in the real model.
pub(crate) const GATE_RANK: usize = 128;

/// How the checkpoint stores the block scales of its experts.
#[derive(Clone, Copy)]
enum ScaleForm {
    Plain,
    Csf32,
}

/// A checkpoint directory in the temp dir, removed on drop.
pub(crate) struct TinyGlm {
    dir: PathBuf,
}

impl TinyGlm {
    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }

    pub(crate) fn write(tag: &str) -> Self {
        Self::create(tag, 1.0, ScaleForm::Plain)
    }

    /// The checkpoint with the block scales of every expert in the `csf_32x2_v1` form.
    pub(crate) fn write_csf32(tag: &str) -> Self {
        Self::create(tag, 1.0, ScaleForm::Csf32)
    }

    /// The checkpoint with the global scale of every expert's `up_proj` at `up_share` of that of
    /// its `gate_proj`.
    pub(crate) fn write_with_up_share(tag: &str, up_share: f32) -> Self {
        Self::create(tag, up_share, ScaleForm::Plain)
    }

    /// Rewrites the weights without the tensor `name`.
    pub(crate) fn remove_tensor(&self, name: &str) {
        let mut all = tensors(1.0, ScaleForm::Plain);
        let count = all.len();
        all.retain(|tensor| tensor.0 != name);
        assert_eq!(all.len(), count - 1, "{name}");
        write_safetensors(&self.dir.join("model.safetensors"), &all);
    }

    /// Rewrites `config.json` with `value` for `text_config.<key>`.
    pub(crate) fn set_config(&self, key: &str, value: usize) {
        let mut config = config();
        config["text_config"][key] = json!(value);
        fs::write(
            self.dir.join("config.json"),
            serde_json::to_vec_pretty(&config).unwrap(),
        )
        .unwrap();
    }

    fn create(tag: &str, up_share: f32, scales: ScaleForm) -> Self {
        let dir = std::env::temp_dir().join(format!("tiny-glm-{}-{tag}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&config()).unwrap(),
        )
        .unwrap();
        write_safetensors(&dir.join("model.safetensors"), &tensors(up_share, scales));
        Self { dir }
    }

    /// Sets the first value of the token embedding to BF16 infinity.
    pub(crate) fn poison_embedding(&self) {
        let path = self.dir.join("model.safetensors");
        let mut file = fs::read(&path).unwrap();
        let header_len = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&file[8..8 + header_len]).unwrap();
        let start = header["model.language_model.embed_tokens.weight"]["data_offsets"][0]
            .as_u64()
            .unwrap() as usize;
        let at = 8 + header_len + start;
        file[at..at + 2].copy_from_slice(&0x7F80u16.to_le_bytes());
        fs::write(&path, file).unwrap();
    }
}

impl Drop for TinyGlm {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn layer_types() -> Vec<&'static str> {
    (0..LAYERS)
        .map(|i| {
            if i % 4 == 3 {
                "deepseek_sparse_attention"
            } else {
                "linear_attention"
            }
        })
        .collect()
}

fn mlp_types() -> Vec<&'static str> {
    (0..LAYERS)
        .map(|i| if i < 1 { "dense" } else { "sparse" })
        .collect()
}

fn quantized_layers() -> Value {
    let mxfp8 = json!({"quant_algo": "MXFP8", "weight_block_size": [1, 32]});
    let block128 = json!({"quant_algo": "FP8_PB_WO", "weight_block_size": [128, 128]});
    let nvfp4 =
        json!({"quant_algo": "NVFP4", "group_size": 16, "weight_scale_encoding": "csf_32x2_v1"});
    let mut listed = Map::new();
    for (layer, (attention, mlp)) in layer_types().iter().zip(mlp_types()).enumerate() {
        let at = |module: &str| format!("model.language_model.layers.{layer}.{module}");
        if *attention == "linear_attention" {
            for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                listed.insert(at(&format!("self_attn.{proj}")), mxfp8.clone());
            }
        } else {
            for proj in ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj"] {
                listed.insert(at(&format!("self_attn.{proj}")), block128.clone());
            }
        }
        if mlp == "dense" {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                listed.insert(at(&format!("mlp.{proj}")), mxfp8.clone());
            }
        } else {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                listed.insert(at(&format!("mlp.shared_experts.{proj}")), block128.clone());
            }
            listed.insert(at("mlp.experts"), nvfp4.clone());
        }
    }
    listed.insert("lm_head".to_string(), mxfp8);
    Value::Object(listed)
}

fn config() -> Value {
    json!({
        "architectures": ["Glm5NextForConditionalGeneration"],
        "model_type": "glm5_next",
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
            "quantized_layers": quantized_layers()},
        "text_config": {
            "model_type": "glm5_next_text", "vocab_size": VOCAB, "hidden_size": HIDDEN,
            "intermediate_size": DENSE_INTER, "num_hidden_layers": LAYERS,
            "num_attention_heads": MLA_HEADS, "num_key_value_heads": MLA_HEADS, "head_dim": 0,
            "layer_types": layer_types(), "mlp_layer_types": mlp_types(),
            "max_position_embeddings": 1048576, "rms_norm_eps": 1e-5, "hc_eps": 1e-6,
            "hc_sinkhorn_iters": 20, "routed_scaling_factor": 2.5, "swiglu_limit": 10.0,
            "n_routed_experts": EXPERTS, "n_shared_experts": SHARED_EXPERTS, "num_experts_per_tok": 2,
            "moe_intermediate_size": MOE_INTER, "q_lora_rank": Q_RANK, "kv_lora_rank": LATENT,
            "qk_nope_head_dim": NOPE, "v_head_dim": VALUE_DIM,
            "index_n_heads": INDEX_HEADS, "index_head_dim": INDEX_DIM, "index_topk": 16,
            "index_kpool": INDEX_KPOOL,
            "linear_attn_config": {"num_heads": KDA_HEADS, "head_dim": KDA_HEAD_DIM,
                "short_conv_kernel_size": CONV_WIDTH, "gate_lower_bound": -5.0},
            "eos_token_id": [1]
        }
    })
}

/// One checkpoint tensor: name, safetensors dtype, shape, bytes.
type Tensor = (String, &'static str, Vec<usize>, Vec<u8>);

/// Bytes that differ at every position: a mix of the tensor's seed and the position.
fn mixed(seed: u64, index: usize) -> u64 {
    let mut x = seed ^ (index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 29;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 32)
}

fn seed_of(name: &str) -> u64 {
    name.bytes().fold(0xCBF2_9CE4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01B3)
    })
}

fn raw(name: &str, bytes: usize) -> Vec<u8> {
    let seed = seed_of(name);
    (0..bytes).map(|i| mixed(seed, i) as u8).collect()
}

/// E8M0 and FP8 weight bytes: any value.
fn fp8(name: &str, shape: &[usize]) -> Tensor {
    (
        name.to_string(),
        "F8_E4M3",
        shape.to_vec(),
        raw(name, shape.iter().product()),
    )
}

/// MXFP8 scale bytes `[rows, cols]`.
fn e8m0(name: &str, rows: usize, cols: usize) -> Tensor {
    (
        name.to_string(),
        "U8",
        vec![rows, cols],
        raw(name, rows * cols),
    )
}

/// Block-128 scales `[rows, 1, cols, 1]` as small positive floats, all different.
fn block_scales(name: &str, rows: usize, cols: usize) -> Tensor {
    let seed = seed_of(name);
    let bytes = (0..rows * cols)
        .flat_map(|i| (0.25 + (mixed(seed, i) % 1000) as f32 / 1000.0).to_le_bytes())
        .collect();
    (name.to_string(), "F32", vec![rows, 1, cols, 1], bytes)
}

fn bf16(name: &str, shape: &[usize]) -> Tensor {
    let seed = seed_of(name);
    let bytes = (0..shape.iter().product::<usize>())
        .flat_map(|i| (0x3C00u16 + (mixed(seed, i) % 512) as u16).to_le_bytes())
        .collect();
    (name.to_string(), "BF16", shape.to_vec(), bytes)
}

fn f32s(name: &str, shape: &[usize]) -> Tensor {
    let seed = seed_of(name);
    let bytes = (0..shape.iter().product::<usize>())
        .flat_map(|i| (1.0 + (mixed(seed, i) % 4096) as f32 / 4096.0).to_le_bytes())
        .collect();
    (name.to_string(), "F32", shape.to_vec(), bytes)
}

fn mxfp8_linear(out: &mut Vec<Tensor>, prefix: &str, rows: usize, cols: usize) {
    out.push(fp8(&format!("{prefix}.weight"), &[rows, cols]));
    out.push(e8m0(&format!("{prefix}.weight_scale"), rows, cols / 32));
}

fn block_linear(out: &mut Vec<Tensor>, prefix: &str, rows: usize, cols: usize) {
    out.push(fp8(&format!("{prefix}.weight"), &[rows, cols]));
    out.push(block_scales(
        &format!("{prefix}.weight_scale"),
        rows / 128,
        cols / 128,
    ));
}

fn kda(out: &mut Vec<Tensor>, p: &str) {
    for proj in ["q_proj", "k_proj", "v_proj"] {
        mxfp8_linear(out, &format!("{p}.self_attn.{proj}"), KDA_INNER, HIDDEN);
    }
    mxfp8_linear(out, &format!("{p}.self_attn.o_proj"), HIDDEN, KDA_INNER);
    out.push(bf16(
        &format!("{p}.self_attn.b_proj.weight"),
        &[KDA_HEADS, HIDDEN],
    ));
    for proj in ["f_a_proj", "g_a_proj"] {
        out.push(bf16(
            &format!("{p}.self_attn.{proj}.weight"),
            &[GATE_RANK, HIDDEN],
        ));
    }
    for proj in ["f_b_proj", "g_b_proj"] {
        out.push(bf16(
            &format!("{p}.self_attn.{proj}.weight"),
            &[KDA_INNER, GATE_RANK],
        ));
    }
    for conv in ["q_conv1d", "k_conv1d", "v_conv1d"] {
        out.push(bf16(
            &format!("{p}.self_attn.{conv}.weight"),
            &[KDA_INNER, 1, CONV_WIDTH],
        ));
    }
    out.push(bf16(
        &format!("{p}.self_attn.o_norm.weight"),
        &[KDA_HEAD_DIM],
    ));
    out.push(f32s(&format!("{p}.self_attn.A_log"), &[KDA_HEADS]));
    out.push(f32s(&format!("{p}.self_attn.dt_bias"), &[KDA_INNER]));
}

fn mla(out: &mut Vec<Tensor>, p: &str) {
    let a = format!("{p}.self_attn");
    block_linear(out, &format!("{a}.q_a_proj"), Q_RANK, HIDDEN);
    block_linear(out, &format!("{a}.q_b_proj"), MLA_HEADS * NOPE, Q_RANK);
    block_linear(out, &format!("{a}.kv_a_proj_with_mqa"), LATENT, HIDDEN);
    block_linear(out, &format!("{a}.o_proj"), HIDDEN, MLA_HEADS * VALUE_DIM);
    out.push(bf16(&format!("{a}.q_a_layernorm.weight"), &[Q_RANK]));
    out.push(bf16(&format!("{a}.kv_a_layernorm.weight"), &[LATENT]));
    out.push(bf16(
        &format!("{a}.kv_b_proj.weight"),
        &[MLA_HEADS * (NOPE + VALUE_DIM), LATENT],
    ));
    out.push(bf16(
        &format!("{a}.indexer.index_kpool_compress_ape"),
        &[INDEX_KPOOL, INDEX_DIM],
    ));
    out.push(bf16(
        &format!("{a}.indexer.index_kpool_compress_gate"),
        &[INDEX_DIM, HIDDEN],
    ));
    out.push(bf16(&format!("{a}.indexer.k_norm.weight"), &[INDEX_DIM]));
    out.push(bf16(&format!("{a}.indexer.k_norm.bias"), &[INDEX_DIM]));
    out.push(bf16(
        &format!("{a}.indexer.weights_proj.weight"),
        &[INDEX_HEADS, HIDDEN],
    ));
    out.push(bf16(
        &format!("{a}.indexer.wk.weight"),
        &[INDEX_DIM, HIDDEN],
    ));
    out.push(bf16(
        &format!("{a}.indexer.wq_b.weight"),
        &[INDEX_HEADS * INDEX_DIM, Q_RANK],
    ));
}

/// NVFP4 e4m3 scale bytes in `0x20..0x5F`: finite, positive and within the six-bit span.
pub(super) fn expert_scales(name: &str, rows: usize, groups: usize) -> Tensor {
    let seed = seed_of(name);
    let bytes = (0..rows * groups)
        .map(|i| 0x20 + (mixed(seed, i) % 0x40) as u8)
        .collect();
    (name.to_string(), "F8_E4M3", vec![rows, groups], bytes)
}

fn moe(out: &mut Vec<Tensor>, p: &str, up_share: f32, scales: ScaleForm) {
    for proj in ["gate_proj", "up_proj", "down_proj"] {
        let (rows, cols) = if proj == "down_proj" {
            (HIDDEN, SHARED_INTER)
        } else {
            (SHARED_INTER, HIDDEN)
        };
        block_linear(out, &format!("{p}.mlp.shared_experts.{proj}"), rows, cols);
    }
    out.push(bf16(&format!("{p}.mlp.gate.weight"), &[EXPERTS, HIDDEN]));
    out.push(f32s(
        &format!("{p}.mlp.gate.e_score_correction_bias"),
        &[EXPERTS],
    ));
    for expert in 0..EXPERTS {
        // With an `up_share` of 1 gate and up share their global scale, as the GLM packer
        // requires.
        let global = 0.5 * (expert + 1) as f32;
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            let (rows, cols) = if proj == "down_proj" {
                (HIDDEN, MOE_INTER)
            } else {
                (MOE_INTER, HIDDEN)
            };
            let e = format!("{p}.mlp.experts.{expert}.{proj}");
            out.push((
                format!("{e}.weight"),
                "U8",
                vec![rows, cols / 2],
                raw(&format!("{e}.weight"), rows * cols / 2),
            ));
            let plain = expert_scales(&format!("{e}.weight_scale"), rows, cols / 16);
            match scales {
                ScaleForm::Plain => out.push(plain),
                ScaleForm::Csf32 => compressed(out, &plain.0, &plain.3, rows, cols / 16),
            }
            out.push((
                format!("{e}.weight_scale_2"),
                "F32",
                vec![],
                if proj == "up_proj" {
                    global * up_share
                } else {
                    global
                }
                .to_le_bytes()
                .to_vec(),
            ));
            out.push((
                format!("{e}.input_scale"),
                "F32",
                vec![],
                1.0f32.to_le_bytes().to_vec(),
            ));
        }
    }
}

/// The five `csf_32x2_v1` parts of the scale matrix `name`.
fn compressed(out: &mut Vec<Tensor>, name: &str, scale: &[u8], rows: usize, cols: usize) {
    let parts = crate::csf32::encode::encode(scale, rows, cols);
    for (part, dtype, element, bytes) in [
        ("bases", "U8", 1, parts.bases),
        ("codes", "U8", 1, parts.codes),
        ("page_bases", "U32", 4, parts.page_bases),
        ("offsets", "U16", 2, parts.offsets),
        ("exceptions", "U16", 2, parts.exceptions),
    ] {
        out.push((
            format!("{name}.csf32_{part}"),
            dtype,
            vec![bytes.len() / element],
            bytes,
        ));
    }
}

fn tensors(up_share: f32, scales: ScaleForm) -> Vec<Tensor> {
    let mut out = vec![
        bf16("model.language_model.embed_tokens.weight", &[VOCAB, HIDDEN]),
        bf16("model.language_model.norm.weight", &[HIDDEN]),
    ];
    mxfp8_linear(&mut out, "lm_head", VOCAB, HIDDEN);
    for layer in 0..LAYERS {
        let p = format!("model.language_model.layers.{layer}");
        out.push(bf16(&format!("{p}.input_layernorm.weight"), &[HIDDEN]));
        out.push(f32s(
            &format!("{p}.post_attention_layernorm.weight"),
            &[HIDDEN],
        ));
        for hc in ["hc_attn", "hc_ffn"] {
            out.push(bf16(&format!("{p}.{hc}_fn"), &[24, 4 * HIDDEN]));
            out.push(f32s(&format!("{p}.{hc}_base"), &[24]));
            out.push(f32s(&format!("{p}.{hc}_scale"), &[3]));
        }
        if layer % 4 == 3 {
            mla(&mut out, &p);
        } else {
            kda(&mut out, &p);
        }
        if layer < 1 {
            for proj in ["gate_proj", "up_proj"] {
                mxfp8_linear(&mut out, &format!("{p}.mlp.{proj}"), DENSE_INTER, HIDDEN);
            }
            mxfp8_linear(&mut out, &format!("{p}.mlp.down_proj"), HIDDEN, DENSE_INTER);
        } else {
            moe(&mut out, &p, up_share, scales);
        }
    }
    out
}

fn write_safetensors(path: &Path, tensors: &[Tensor]) {
    let mut header = Map::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = payload.len();
        payload.extend_from_slice(bytes);
        header.insert(
            name.clone(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, payload.len()]}),
        );
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&header);
    file.extend_from_slice(&payload);
    fs::write(path, file).unwrap();
}
