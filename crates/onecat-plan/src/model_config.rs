// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — HuggingFace config.json / Mistral params.json parser across all V2 model families.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config_detect::{detect_family, detect_quant_scheme};
use crate::glm_config_check::check_glm_config;
use crate::layer_types::{parse_dense_mlp_layers, parse_layer_types};
use crate::quantized_layers::QuantizedLayers;
use crate::vision_workspace::VisionWorkspaceCapacity;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFamily {
    Qwen35Dense,
    Qwen4Moe,
    DeepseekV41,
    GlmLoop,
    Inkling2,
    Gemma4,
    Mistral5,
    MuseGlimmer,
    /// GLM-5.3-Flash: Kimi Delta Attention + sparse MLA (NoPE) hybrid with mHC and MoE.
    Glm5Next,
}

impl ModelFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Qwen35Dense => "qwen35_dense",
            Self::Qwen4Moe => "qwen4_moe",
            Self::DeepseekV41 => "deepseek_v41",
            Self::GlmLoop => "glm_loop",
            Self::Inkling2 => "inkling2",
            Self::Gemma4 => "gemma4",
            Self::Mistral5 => "mistral5",
            Self::MuseGlimmer => "muse_glimmer",
            Self::Glm5Next => "glm5_next",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerKind {
    LinearAttention,
    FullAttention,
    QsaAttention,
    MlaAttention,
    MoeFfn,
    DenseFfn,
    /// Kimi Delta Attention (`linear_attention` of GLM-5.3): gated delta rule with a per-channel gate.
    KdaAttention,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantScheme {
    Fp16,
    Nvfp4,
    Fp8Block,
    Mxfp4,
    Awq,
    Gptq,
    W4A16,
    W8A16,
    GgufNative,
}

impl QuantScheme {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Nvfp4 => "nvfp4_group16",
            Self::Fp8Block => "fp8_e4m3_block",
            Self::Mxfp4 => "mxfp4_ue8m0",
            Self::Awq => "awq_w4a16",
            Self::Gptq => "gptq_w4a16",
            Self::W4A16 => "w4a16",
            Self::W8A16 => "w8a16",
            Self::GgufNative => "gguf_native",
        }
    }
}

/// Source locations shared by ranks of one engine, never serialized into model metadata.
#[derive(Debug, Default)]
pub struct ModelSources {
    pub model_dir: PathBuf,
    pub pack_dir: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    #[serde(skip)]
    pub sources: Arc<ModelSources>,
    #[serde(skip)]
    pub qsa_indexer: crate::QsaIndexer,
    #[serde(default)]
    pub glm_loop: crate::GlmLoopConfig,
    #[serde(default)]
    pub has_dflash2: bool,
    /// Bytes the vision tower the load holds takes in VRAM (on the first pipeline stage); 0 for a
    /// load without vision (`vision_switch::vision_switched_on`) and for a pack without a tower: the
    /// pack, not `config.json`, says whether the model has one, so a text-only pack of a vision
    /// checkpoint is a text model. The plan `onecat-cli` makes of a GLM checkpoint before it is
    /// packed counts the checkpoint's tower whatever the switch says, because the pack holds it and
    /// is cut by that plan. The GLM stage planner refuses a tower without a workspace
    /// shape (`GlmWeightLayout::new`) instead of leaving it out.
    #[serde(default)]
    pub vision_tower_bytes: u64,
    /// The shape and the largest batch of the GLM tower's encode (`config.json` and
    /// `processor_config.json`), from which its workspace is sized; `None` exactly when the load
    /// holds no tower.
    #[serde(default)]
    pub vision_workspace: Option<VisionWorkspaceCapacity>,
    pub family: ModelFamily,
    pub architecture: String,
    pub model_type: String,
    pub quant_scheme: QuantScheme,
    #[serde(default)]
    pub quant_bits_per_weight: f32,
    /// Per-module weight formats of the checkpoint (`quantization_config.quantized_layers`).
    /// Read for GLM-5.3 only, whose pack holds each tensor in its own format; empty for the
    /// other families, which `quant_scheme` describes as a whole.
    #[serde(default)]
    pub quantized_layers: QuantizedLayers,
    pub vocab_size: usize,
    #[serde(default)]
    pub unpadded_vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    #[serde(default)]
    pub loop_extra_kv_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub rotary_dim: usize,
    pub yarn_factor: f64,
    #[serde(default)]
    pub yarn_original_max_position_embeddings: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_scaling: Option<Value>,
    #[serde(default)]
    pub mrope_section: Option<[i32; 3]>,
    #[serde(default)]
    pub mrope_interleaved: Option<bool>,
    pub attn_output_gate: bool,
    pub gemma_rms_norm: bool,
    pub layer_types: Vec<LayerKind>,

    // GDN / Linear attention parameters
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    /// mHC (`hc_eps`) epsilon and Sinkhorn iterations (`hc_sinkhorn_iters`); 0 without mHC.
    #[serde(default)]
    pub hc_eps: f32,
    #[serde(default)]
    pub hc_sinkhorn_iters: usize,
    /// Floor of the KDA decay gate (`linear_attn_config.gate_lower_bound`; 0.0 for other families).
    #[serde(default)]
    pub kda_gate_lower_bound: f32,
    /// MLA geometry (`q_lora_rank`, `kv_lora_rank`, `qk_nope_head_dim`, `v_head_dim`; 0 for
    /// families without MLA).
    #[serde(default)]
    pub mla_q_lora_rank: usize,
    #[serde(default)]
    pub mla_kv_lora_rank: usize,
    #[serde(default)]
    pub mla_qk_nope_head_dim: usize,
    #[serde(default)]
    pub mla_v_head_dim: usize,
    /// Sparse indexer of the MLA layers (`index_topk`, `index_head_dim`, `index_n_heads`,
    /// `index_kpool`: tokens per pooled key; 0 when absent).
    #[serde(default)]
    pub index_topk: usize,
    #[serde(default)]
    pub index_head_dim: usize,
    #[serde(default)]
    pub index_n_heads: usize,
    #[serde(default)]
    pub index_kpool: usize,

    // MoE parameters
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
    /// SwiGLU clamp limit of routed and shared experts (`swiglu_limit`; 0.0 = no clamp).
    #[serde(default)]
    pub swiglu_limit: f32,
    pub decoder_sparse_step: usize,
    /// Per layer: `true` when the feed-forward block is dense (`mlp_layer_types` of GLM-5.3 lists
    /// its first layers as dense). Read for GLM-5.3 only; empty for the other families, whose
    /// layers follow `num_experts`.
    #[serde(default)]
    pub dense_mlp_layers: Vec<bool>,
    /// Enables default MoE Decode Context Parallelism (DCP) when `num_kv_heads < tp_size`.
    /// Defaults to `true`; can be explicitly disabled via `"dcp_enabled": false` in config.json.
    #[serde(default = "default_dcp_enabled")]
    pub dcp_enabled: bool,

    // MTP speculative decoding parameters
    pub mtp_num_hidden_layers: usize,

    // Mistral 5 hybrid pattern, GDP, LatentMoE, wide-residual, DSA & MTP depth parameters
    #[serde(default)]
    pub hybrid_layer_pattern: String,
    #[serde(default)]
    pub gdp_householder_rank: usize,
    #[serde(default)]
    pub moe_latent_dim: usize,
    #[serde(default)]
    pub moe_routed_scale: f32,
    #[serde(default)]
    pub moe_act_tanh_clamp: f32,
    #[serde(default)]
    pub shortcut_moe_pos1: bool,
    #[serde(default)]
    pub wide_residual_streams: usize,
    #[serde(default)]
    pub wide_residual_max_forget: f32,
    #[serde(default)]
    pub mtp_depth: usize,
    #[serde(default)]
    pub dsa_topk: usize,
    #[serde(default)]
    pub dsa_num_heads: usize,
    #[serde(default)]
    pub dsa_head_dim: usize,
    #[serde(default)]
    pub dsa_norm_eps: f32,

    // Token IDs
    pub bos_token_id: Option<i32>,
    pub eos_token_ids: Vec<i32>,
}

impl ModelConfig {
    pub fn from_engine_config(config: &crate::EngineConfig) -> Result<Self> {
        Self::load(&config.model_path, &config.pack_dir)
    }

    pub fn pack_metadata(dir: &Path) -> Option<Value> {
        if dir.as_os_str().is_empty() {
            return None;
        }
        serde_json::from_slice(&fs::read(dir.join("pack_meta.json")).ok()?).ok()
    }

    pub fn from_model_dir(model_dir: &Path) -> Result<Self> {
        Self::load(model_dir, model_dir)
    }

    fn load(model_dir: &Path, pack_dir: &Path) -> Result<Self> {
        let cfg_path = model_dir.join("config.json");
        let params_path = model_dir.join("params.json");
        let mut cfg = if !cfg_path.exists() && params_path.exists() {
            crate::mistral5_config::load_from_mistral_params(&params_path, model_dir)?
        } else {
            let raw_text = fs::read_to_string(&cfg_path)
                .with_context(|| format!("failed to read {}", cfg_path.display()))?;
            let root: Value = serde_json::from_str(&raw_text)
                .with_context(|| format!("failed to parse JSON in {}", cfg_path.display()))?;
            let mut cfg = Self::from_json_value(&root)?;
            if cfg.family == ModelFamily::Glm5Next {
                (cfg.vision_tower_bytes, cfg.vision_workspace) =
                    VisionWorkspaceCapacity::of_glm_pack(
                        &root,
                        model_dir,
                        pack_dir,
                        crate::vision_switch::vision_switched_on(),
                    )?;
            }
            cfg
        };
        cfg.sources = Arc::new(ModelSources {
            model_dir: model_dir.to_owned(),
            pack_dir: pack_dir.to_owned(),
        });
        cfg.has_dflash2 = crate::accel::pack_has_dflash2(pack_dir);

        // Merge EOS token IDs from generation_config.json when present.
        let gen_cfg_path = model_dir.join("generation_config.json");
        if gen_cfg_path.exists()
            && let Ok(gen_text) = fs::read_to_string(&gen_cfg_path)
            && let Ok(gen_val) = serde_json::from_str::<Value>(&gen_text)
        {
            for id in parse_token_ids(gen_val.get("eos_token_id")) {
                if !cfg.eos_token_ids.contains(&id) {
                    cfg.eos_token_ids.push(id);
                }
            }
        }
        if cfg.eos_token_ids.is_empty() {
            cfg.eos_token_ids = match cfg.family {
                ModelFamily::Mistral5 => vec![2],
                ModelFamily::MuseGlimmer => vec![200_001, 200_008],
                ModelFamily::Glm5Next => bail!(
                    "Glm5Next: 'eos_token_id' is missing in config.json and generation_config.json"
                ),
                // Safe Qwen3.5/3.8 defaults (<|im_end|>, <|endoftext|>)
                _ => vec![248046, 248044, 151645, 151643],
            };
        }
        Ok(cfg)
    }

    pub fn from_json_value(root: &Value) -> Result<Self> {
        let text = root.get("text_config").unwrap_or(root);

        let architecture = root
            .get("architectures")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .and_then(|v| v.as_str())
            .unwrap_or("Qwen3_5ForConditionalGeneration")
            .to_string();

        let model_type = text
            .get("model_type")
            .or_else(|| root.get("model_type"))
            .and_then(|v| v.as_str())
            .unwrap_or("qwen3_5_text")
            .to_string();

        let num_experts = get_usize(text, "num_experts", get_usize(text, "n_routed_experts", 0));
        let family = detect_family(&architecture, &model_type, num_experts);
        if family == ModelFamily::Glm5Next {
            check_glm_config(root, text)?;
        }
        let arch_lc = architecture.to_ascii_lowercase();
        let mt_lc = model_type.to_ascii_lowercase();
        let is_hybrid_qwen35 = family == ModelFamily::Qwen35Dense
            && (arch_lc.contains("qwen3_5")
                || arch_lc.contains("qwen3_6")
                || arch_lc.contains("qwen3_8")
                || mt_lc.contains("qwen3_5")
                || mt_lc.contains("qwen3_6")
                || mt_lc.contains("qwen3_8")
                || text.get("linear_num_key_heads").is_some()
                || text.get("full_attention_interval").is_some());

        let raw_vocab_size = get_usize(text, "vocab_size", 248320);
        let unpadded_vocab_size = get_usize(text, "unpadded_vocab_size", raw_vocab_size);
        // Muse-Glimmer's 202,048 vocab leaves 50,512 (not % 32) rows/rank on TP=4; pad to 256.
        let vocab_size = if family == ModelFamily::MuseGlimmer {
            raw_vocab_size.next_multiple_of(256)
        } else {
            raw_vocab_size
        };
        let hidden_size = get_usize(text, "hidden_size", 5120);
        let intermediate_size = get_usize(text, "intermediate_size", 17408);
        let num_hidden_layers = get_usize(text, "num_hidden_layers", 64);
        let loop_extra_kv_layers =
            text.get("loop_config")
                .and_then(|v| v.as_object())
                .map_or(0, |lc| {
                    let cs = lc.get("core_start").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let ce = lc.get("core_end").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let np = lc.get("num_passes").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
                    ce.saturating_sub(cs) * np.saturating_sub(1)
                });
        let num_attention_heads = get_usize(text, "num_attention_heads", 24);
        let num_key_value_heads = get_usize(text, "num_key_value_heads", 4);
        let head_dim = if family == ModelFamily::Glm5Next {
            // MLA: `head_dim` is 0 in the checkpoint. The per-head query/key width is the NoPE
            // width, as the reference derives `qk_head_dim` (no RoPE part).
            get_usize(text, "qk_nope_head_dim", 0)
        } else {
            get_usize(
                text,
                "head_dim",
                hidden_size.checked_div(num_attention_heads).unwrap_or(256),
            )
        };
        let rms_norm_eps = get_f64(text, "rms_norm_eps", 1e-6) as f32;
        let max_position_embeddings = get_usize(text, "max_position_embeddings", 262144);
        let tie_word_embeddings = text
            .get("tie_word_embeddings")
            .or_else(|| root.get("tie_word_embeddings"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let rope_params = text
            .get("rope_parameters")
            .or_else(|| text.get("rope_scaling"));
        let rope_theta = rope_params
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .or_else(|| text.get("rope_theta").and_then(|v| v.as_f64()))
            .unwrap_or(10_000_000.0);

        let partial_rotary_factor = rope_params
            .and_then(|rp| rp.get("partial_rotary_factor"))
            .and_then(|v| v.as_f64())
            .or_else(|| text.get("partial_rotary_factor").and_then(|v| v.as_f64()))
            .unwrap_or(if family == ModelFamily::Mistral5 {
                0.0
            } else if is_hybrid_qwen35 || family == ModelFamily::Qwen4Moe {
                0.25
            } else {
                1.0
            });

        let rotary_dim = if family == ModelFamily::Glm5Next {
            // NoPE: positions never enter the attention (`qk_rope_head_dim` 0).
            get_usize(text, "qk_rope_head_dim", 0)
        } else if partial_rotary_factor <= 0.0 {
            0
        } else {
            let raw = ((head_dim as f64) * partial_rotary_factor).round() as usize;
            raw.clamp(2, head_dim) & !1
        };

        let yarn_factor = rope_params
            .and_then(|rp| rp.get("factor"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0);
        let yarn_original_max_position_embeddings = rope_params
            .and_then(|rp| rp.get("original_max_position_embeddings"))
            .or_else(|| text.get("original_max_position_embeddings"))
            .or_else(|| root.get("original_max_position_embeddings"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(0);

        let mrope_section = rope_params
            .and_then(|rp| rp.get("mrope_section"))
            .or_else(|| text.get("mrope_section"))
            .or_else(|| root.get("mrope_section"))
            .and_then(|v| v.as_array())
            .and_then(|arr| {
                if arr.len() == 3 {
                    Some([
                        arr[0].as_i64()? as i32,
                        arr[1].as_i64()? as i32,
                        arr[2].as_i64()? as i32,
                    ])
                } else {
                    None
                }
            });
        let mrope_interleaved = rope_params
            .and_then(|rp| {
                rp.get("mrope_interleaved")
                    .or_else(|| rp.get("interleaved_mrope"))
            })
            .or_else(|| text.get("mrope_interleaved"))
            .or_else(|| root.get("mrope_interleaved"))
            .and_then(|v| v.as_bool());

        let attn_output_gate = text
            .get("attn_output_gate")
            .and_then(|v| v.as_bool())
            .unwrap_or(
                is_hybrid_qwen35
                    || matches!(family, ModelFamily::Qwen4Moe | ModelFamily::MuseGlimmer),
            );

        // Gemma 4 uses standard `x * w` RMSNorm (NOT Gemma2/3 `1 + w`), whereas Qwen3.5/3.8,
        // Qwen4, and Muse-Glimmer layer sandwich norms use `(1 + w)`.
        let gemma_rms_norm =
            is_hybrid_qwen35 || matches!(family, ModelFamily::Qwen4Moe | ModelFamily::MuseGlimmer);

        let layer_types =
            parse_layer_types(root, text, num_hidden_layers, family, is_hybrid_qwen35)?;

        // GLM-5.3 keeps its KDA numbers in `linear_attn_config`: key and value heads are the same.
        let kda = text
            .get("linear_attn_config")
            .filter(|_| family == ModelFamily::Glm5Next);
        let linear_source = kda.unwrap_or(text);
        let (heads_key, heads_value, dim_key, dim_value, conv_key) = if kda.is_some() {
            (
                "num_heads",
                "num_heads",
                "head_dim",
                "head_dim",
                "short_conv_kernel_size",
            )
        } else {
            (
                "linear_num_key_heads",
                "linear_num_value_heads",
                "linear_key_head_dim",
                "linear_value_head_dim",
                "linear_conv_kernel_dim",
            )
        };
        let linear_num_key_heads = get_usize(linear_source, heads_key, 16);
        let linear_num_value_heads = get_usize(linear_source, heads_value, 48);
        let linear_key_head_dim = get_usize(linear_source, dim_key, 128);
        let linear_value_head_dim = get_usize(linear_source, dim_value, 128);
        let linear_conv_kernel_dim = get_usize(linear_source, conv_key, 4);
        let kda_gate_lower_bound = get_f64(linear_source, "gate_lower_bound", 0.0) as f32;
        let hc_eps = get_f64(text, "hc_eps", 0.0) as f32;
        let hc_sinkhorn_iters = get_usize(text, "hc_sinkhorn_iters", 0);
        let swiglu_limit = get_f64(text, "swiglu_limit", 0.0) as f32;
        let mla_q_lora_rank = get_usize(text, "q_lora_rank", 0);
        let mla_kv_lora_rank = get_usize(text, "kv_lora_rank", 0);
        let mla_qk_nope_head_dim = get_usize(text, "qk_nope_head_dim", 0);
        let mla_v_head_dim = get_usize(text, "v_head_dim", 0);
        let index_topk = get_usize(text, "index_topk", 0);
        let index_head_dim = get_usize(text, "index_head_dim", 0);
        let index_n_heads = get_usize(text, "index_n_heads", 0);
        let index_kpool = get_usize(text, "index_kpool", 0);

        let num_experts_per_tok =
            get_usize(text, "num_experts_per_tok", get_usize(text, "top_k", 8));
        let moe_intermediate_size = get_usize(
            text,
            "moe_intermediate_size",
            if num_experts > 0 {
                intermediate_size
            } else {
                512
            },
        );
        // A GLM-5.3 checkpoint states its shared experts as a count of `moe_intermediate_size`
        // blocks. Every other family keeps the default it had: a DeepSeek-V4 config carries
        // `n_shared_experts` too, and its plans must not change with this key.
        let glm_shared_experts = text
            .get("n_shared_experts")
            .and_then(|v| v.as_u64())
            .filter(|_| family == ModelFamily::Glm5Next);
        let default_shared_inter = match glm_shared_experts {
            Some(n) => moe_intermediate_size * n as usize,
            None => 512,
        };
        let shared_expert_intermediate_size = get_usize(
            text,
            "shared_expert_intermediate_size",
            default_shared_inter,
        );
        let norm_topk_prob = text
            .get("norm_topk_prob")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let decoder_sparse_step = get_usize(text, "decoder_sparse_step", 1);
        let dense_mlp_layers = if family == ModelFamily::Glm5Next {
            parse_dense_mlp_layers(text, num_hidden_layers)?
        } else {
            Vec::new()
        };
        let dcp_enabled = text
            .get("dcp_enabled")
            .or_else(|| root.get("dcp_enabled"))
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let mut mtp_num_hidden_layers = text
            .get("mtp_num_hidden_layers")
            .or_else(|| text.get("num_nextn_predict_layers"))
            .or_else(|| root.get("mtp_num_hidden_layers"))
            .or_else(|| root.get("num_nextn_predict_layers"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(0);
        if mtp_num_hidden_layers == 0
            && let Some(mc) = root.get("mtp_config").or_else(|| text.get("mtp_config"))
        {
            mtp_num_hidden_layers = get_usize(mc, "num_hidden_layers", 0);
            if mtp_num_hidden_layers == 0 {
                mtp_num_hidden_layers = mc
                    .get("local_layer_ids")
                    .and_then(|v| v.as_array())
                    .map_or(3, |a| a.len().max(1));
            }
        }

        let (quant_scheme, quant_bits_per_weight) = detect_quant_scheme(root, text);
        let quantized_layers = if family == ModelFamily::Glm5Next {
            QuantizedLayers::parse(root, text, num_hidden_layers)?
        } else {
            QuantizedLayers::default()
        };

        let bos_token_id = text
            .get("bos_token_id")
            .or_else(|| root.get("bos_token_id"))
            .and_then(|v| v.as_i64())
            .map(|v| v as i32);

        let mut eos_token_ids = parse_token_ids(
            text.get("eos_token_id")
                .or_else(|| root.get("eos_token_id")),
        );
        if eos_token_ids.is_empty()
            && let Some(root_eos) = root.get("eos_token_id")
        {
            eos_token_ids = parse_token_ids(Some(root_eos));
        }

        let mut cfg = Self {
            sources: Arc::default(),
            qsa_indexer: Default::default(),
            glm_loop: if family == ModelFamily::GlmLoop {
                crate::GlmLoopConfig::from_json(text, num_hidden_layers)
            } else {
                Default::default()
            },
            has_dflash2: false,
            vision_tower_bytes: 0,
            vision_workspace: None,
            family,
            architecture,
            model_type,
            quant_scheme,
            quant_bits_per_weight,
            quantized_layers,
            vocab_size,
            unpadded_vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            loop_extra_kv_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            max_position_embeddings,
            tie_word_embeddings,
            rope_theta,
            partial_rotary_factor,
            rotary_dim,
            yarn_factor,
            yarn_original_max_position_embeddings,
            rope_scaling: crate::qwen4_rope::explicit_scaling(root, text, family),
            mrope_section,
            mrope_interleaved,
            attn_output_gate,
            gemma_rms_norm,
            layer_types,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            hc_eps,
            hc_sinkhorn_iters,
            kda_gate_lower_bound,
            mla_q_lora_rank,
            mla_kv_lora_rank,
            mla_qk_nope_head_dim,
            mla_v_head_dim,
            index_topk,
            index_head_dim,
            index_n_heads,
            index_kpool,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            norm_topk_prob,
            swiglu_limit,
            decoder_sparse_step,
            dense_mlp_layers,
            dcp_enabled,
            mtp_num_hidden_layers,
            hybrid_layer_pattern: String::new(),
            gdp_householder_rank: 0,
            moe_latent_dim: 0,
            moe_routed_scale: text
                .get("routed_scaling_factor")
                .and_then(Value::as_f64)
                .map_or(0.0, |v| v as f32),
            moe_act_tanh_clamp: 0.0,
            shortcut_moe_pos1: false,
            wide_residual_streams: 0,
            wide_residual_max_forget: 0.0,
            mtp_depth: 0,
            dsa_topk: 0,
            dsa_num_heads: 0,
            dsa_head_dim: 0,
            dsa_norm_eps: 0.0,
            bos_token_id,
            eos_token_ids,
        };
        crate::mistral5_config::apply_mistral5_json_overrides(&mut cfg, root, text);
        // The overrides above read `moe_routed_scale` from the Mistral keys only.
        if family == ModelFamily::Glm5Next {
            cfg.moe_routed_scale = get_f64(text, "routed_scaling_factor", 1.0) as f32;
        }
        Ok(cfg)
    }

    pub fn num_full_attention_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&k| {
                matches!(
                    k,
                    LayerKind::FullAttention | LayerKind::QsaAttention | LayerKind::MlaAttention
                )
            })
            .count()
    }

    pub fn num_kv_layers(&self) -> usize {
        self.num_full_attention_layers() + self.loop_extra_kv_layers
    }

    pub fn num_kda_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&k| k == LayerKind::KdaAttention)
            .count()
    }

    pub fn num_gdn_layers(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&k| k == LayerKind::LinearAttention)
            .count()
    }

    pub fn has_qsa_layers(&self) -> bool {
        self.layer_types.contains(&LayerKind::QsaAttention)
    }

    pub fn gdn_qkv_dim(&self) -> usize {
        2 * self.linear_num_key_heads * self.linear_key_head_dim
            + self.linear_num_value_heads * self.linear_value_head_dim
    }

    pub fn gdn_v_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }
}

fn default_dcp_enabled() -> bool {
    true
}

pub(crate) fn get_usize(v: &Value, key: &str, default: usize) -> usize {
    v.get(key)
        .and_then(Value::as_u64)
        .map_or(default, |x| x as usize)
}

fn get_f64(v: &Value, key: &str, default: f64) -> f64 {
    v.get(key).and_then(Value::as_f64).unwrap_or(default)
}

fn parse_token_ids(v: Option<&Value>) -> Vec<i32> {
    match v {
        Some(Value::Number(n)) => n.as_i64().map(|x| vec![x as i32]).unwrap_or_default(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_i64().map(|n| n as i32))
            .collect(),
        _ => Vec::new(),
    }
}
