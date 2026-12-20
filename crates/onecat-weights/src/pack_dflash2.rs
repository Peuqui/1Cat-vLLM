// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Standalone pure-Rust DFlash2 (Safetensors + GGUF) & DMTP sidecar packer.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::Value;

pub use self::pack_dmtp::{
    DmtpSpec, detect_dmtp_source, pack_dmtp_replicated_phase, pack_dmtp_sharded_phase,
    pack_dmtp_sidecar,
};
use crate::fp8_block128::{Fp8Block128Weight, ensure_fp16_finite};
use crate::gguf::{GgufMetadata, GgufSource, GgufValue};
use crate::onecw_writer::OnecwWriter;
use crate::source::WeightSource;
use crate::st_reader::{RawSafetensorsStore, RawStDtype};
use crate::stream_writer::{StreamingOnecwWriter, bytes_to_fp16_raw};

#[path = "pack_dflash2_m8.rs"]
mod pack_dflash2_m8;
#[path = "pack_dflash2_shard.rs"]
mod pack_dflash2_shard;
#[path = "pack_dmtp.rs"]
mod pack_dmtp;

use self::pack_dflash2_m8::{emit_m8_meta, emit_m8_replicated, keeps_fp16};
use self::pack_dflash2_shard::{Shard2d, emit_2d, emit_fused_gu_2d};
use crate::dflash2_int8::DraftTensor;

/// Canonical `dflash2.meta` / `dflash2.config_meta` `i32` length (22 elements = 88 bytes).
pub const DFLASH2_META_LEN: usize = 22;

/// Source format detected for a DFlash2 sidecar draft checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlash2SourceKind {
    Safetensors,
    Gguf,
}

/// Parsed DFlash2 architectural specification normalized across Safetensors and GGUF checkpoints.
#[derive(Debug, Clone, PartialEq)]
pub struct DFlash2Spec {
    pub source_kind: DFlash2SourceKind,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub mask_token_id: i32,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub sliding_window: usize,
    /// 0-based target decoder layer indices (GGUF 1-based `dflash.target_layers` normalized).
    pub target_layer_ids: Vec<i32>,
    /// `true` for causal DFlash2 (Qwen4), `false` for bidirectional DFlash2 (Qwen3.8-27B).
    pub is_causal: bool,
    /// Optional explicit RoPE base frequency (`None` inherits host model's `rope_theta`).
    pub rope_theta: Option<f64>,
}

impl DFlash2Spec {
    /// Encodes canonical 22-element `i32` metadata (`[0..20]` matches legacy Qwen4;
    /// `[20] = is_causal`, `[21] = (rope_theta as f32).to_bits()`).
    pub fn encode_meta_i32(&self) -> Vec<i32> {
        let mut m = vec![
            self.num_layers as i32,
            self.hidden_size as i32,
            self.intermediate_size as i32,
            self.num_attention_heads as i32,
            self.num_key_value_heads as i32,
            self.head_dim as i32,
            self.block_size as i32,
            self.mask_token_id,
            self.conv_kernel_size as i32,
            self.conv_group_size as i32,
            self.sliding_window as i32,
            self.target_layer_ids.len().min(8) as i32,
        ];
        m.resize(DFLASH2_META_LEN, 0);
        for (i, &id) in self.target_layer_ids.iter().take(8).enumerate() {
            m[12 + i] = id;
        }
        m[20] = i32::from(self.is_causal);
        m[21] = self
            .rope_theta
            .filter(|t| t.is_finite() && *t > 0.0)
            .map_or(0i32, |t| (t as f32).to_bits() as i32);
        m
    }

    /// Parses DFlash2 config from HuggingFace Safetensors `config.json`.
    pub fn from_safetensors_config(cfg: &Value) -> Result<Self> {
        let root = cfg.get("text_config").unwrap_or(cfg);
        let dcfg = cfg
            .get("dflash_config")
            .or_else(|| root.get("dflash_config"))
            .unwrap_or(root);
        let (num_layers, hidden_size) = (
            req_u(root, "num_hidden_layers")?,
            req_u(root, "hidden_size")?,
        );
        let (intermediate_size, num_attention_heads) = (
            req_u(root, "intermediate_size")?,
            req_u(root, "num_attention_heads")?,
        );
        let num_key_value_heads = opt_u(root, "num_key_value_heads").unwrap_or(num_attention_heads);
        let head_dim = opt_u(root, "head_dim")
            .unwrap_or_else(|| hidden_size.checked_div(num_attention_heads).unwrap_or(128));
        let target_layer_ids: Vec<i32> = dcfg
            .get("target_layer_ids")
            .or_else(|| root.get("target_layer_ids"))
            .and_then(Value::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_i64().map(|x| x as i32))
                    .collect()
            })
            .unwrap_or_default();
        if target_layer_ids.is_empty() || target_layer_ids.len() > 8 {
            bail!("DFlash2 Safetensors invalid target_layer_ids ({target_layer_ids:?})");
        }
        // Mirror of v1.6.1 `qwen3_dflash.py:_dflash_layer_causal`.
        let dc = dcfg
            .get("causal")
            .or_else(|| dcfg.get("is_causal"))
            .and_then(Value::as_bool);
        let is_causal = root
            .get("is_causal")
            .and_then(Value::as_bool)
            .or(dc)
            .unwrap_or_else(|| {
                root.get("layer_types")
                    .and_then(Value::as_array)
                    .is_some_and(|lt| {
                        !lt.is_empty() && lt.iter().all(|v| v.as_str() == Some("sliding_attention"))
                    })
            });
        let rope_theta = root.get("rope_theta").and_then(Value::as_f64).or_else(|| {
            root.get("rope_parameters")
                .and_then(|rp| rp.get("rope_theta"))
                .and_then(Value::as_f64)
        });
        let opt = |k| opt_u(root, k).or_else(|| opt_u(dcfg, k));
        let mask_token_id = dcfg
            .get("mask_token_id")
            .or_else(|| root.get("mask_token_id"))
            .and_then(Value::as_i64)
            .unwrap_or(248_077) as i32;
        Ok(Self {
            source_kind: DFlash2SourceKind::Safetensors,
            num_layers,
            hidden_size,
            intermediate_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            block_size: opt("block_size").unwrap_or(8),
            mask_token_id,
            conv_kernel_size: opt("conv_kernel_size").unwrap_or(2),
            conv_group_size: opt("conv_group_size").unwrap_or(16),
            sliding_window: opt("sliding_window").unwrap_or(2048),
            target_layer_ids,
            is_causal,
            rope_theta,
        })
    }

    /// Parses DFlash2 config from GGUF metadata (1-based `dflash.target_layers` -> 0-based).
    pub fn from_gguf_metadata(meta: &GgufMetadata) -> Result<Self> {
        let arch = meta.arch().unwrap_or("dflash");
        let get = |s: &str| {
            meta.get(&format!("{arch}.{s}"))
                .or_else(|| meta.get(&format!("dflash.{s}")))
        };
        let gu = |s: &str| get(s).and_then(GgufValue::as_usize);
        let req = |s: &str| gu(s).ok_or_else(|| anyhow::anyhow!("GGUF missing '{arch}.{s}'"));
        let (num_layers, hidden_size) = (req("block_count")?, req("embedding_length")?);
        let (intermediate_size, num_attention_heads) =
            (req("feed_forward_length")?, req("attention.head_count")?);
        let num_key_value_heads = gu("attention.head_count_kv").unwrap_or(num_attention_heads);
        let head_dim = gu("attention.key_length")
            .unwrap_or_else(|| hidden_size.checked_div(num_attention_heads).unwrap_or(128));
        let no_swa = get("attention.sliding_window_pattern")
            .and_then(GgufValue::as_array)
            .is_some_and(|a| !a.is_empty() && a.iter().all(|v| v.as_bool() == Some(false)));
        let sliding_window = if no_swa {
            0
        } else {
            gu("attention.sliding_window").unwrap_or(2048)
        };
        let raw_t = get("target_layers")
            .and_then(GgufValue::as_array)
            .ok_or_else(|| anyhow::anyhow!("GGUF missing '{arch}.target_layers'"))?;
        if raw_t.is_empty() || raw_t.len() > 8 {
            bail!("GGUF target_layers len {} out of 1..=8", raw_t.len());
        }
        let mut target_layer_ids = Vec::with_capacity(raw_t.len());
        let mut prev = -1i32;
        for val in raw_t {
            let ob = val
                .as_i64()
                .ok_or_else(|| anyhow::anyhow!("non-integer GGUF target_layers entry"))?;
            if ob <= 0 || (ob - 1) as i32 <= prev {
                bail!("GGUF target_layers must be strictly increasing 1-based ints");
            }
            prev = (ob - 1) as i32;
            target_layer_ids.push(prev);
        }
        let mask_token_id = meta
            .get("tokenizer.ggml.mask_token_id")
            .or_else(|| get("mask_token_id"))
            .and_then(GgufValue::as_i64)
            .unwrap_or(248_070) as i32;
        Ok(Self {
            source_kind: DFlash2SourceKind::Gguf,
            num_layers,
            hidden_size,
            intermediate_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            block_size: gu("block_size").unwrap_or(8),
            mask_token_id,
            conv_kernel_size: gu("conv_kernel_size").unwrap_or(2),
            conv_group_size: gu("conv_group_size").unwrap_or(16),
            sliding_window,
            target_layer_ids,
            is_causal: get("attention.causal")
                .and_then(GgufValue::as_bool)
                .unwrap_or(false),
            rope_theta: get("rope.freq_base").and_then(GgufValue::as_f64),
        })
    }
}

/// Unified `.1cw` tensor sink implemented for both [`OnecwWriter`] and [`StreamingOnecwWriter`].
pub trait OnecwTensorSink {
    fn omits_replicated_bytes(&self) -> bool;
    fn add_row_major(
        &mut self,
        name: &str,
        data: Option<&[u8]>,
        dtype: &str,
        shape: Vec<i64>,
        nbytes: u64,
        replicated: bool,
    ) -> Result<()>;
}

macro_rules! impl_onecw_sink {
    ($($ty:ty),+) => {$(
        impl OnecwTensorSink for $ty {
            #[inline]
            fn omits_replicated_bytes(&self) -> bool { <$ty>::omits_replicated_bytes(self) }
            fn add_row_major(
                &mut self,
                n: &str,
                d: Option<&[u8]>,
                dt: &str,
                s: Vec<i64>,
                nb: u64,
                rep: bool,
            ) -> Result<()> {
                self.add_tensor(n, d, dt, "row_major", s, nb, rep, 1.0, true)
            }
        }
    )+};
}
impl_onecw_sink!(OnecwWriter, StreamingOnecwWriter);

/// Detects whether `path` is a DFlash2 sidecar (Safetensors directory or GGUF file/dir).
pub fn detect_dflash2_source(path: &Path) -> Result<Option<DFlash2SourceKind>> {
    if !path.exists() {
        return Ok(None);
    }
    if path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
    {
        let ok = is_gguf_dflash2(GgufSource::open(path)?.metadata());
        return Ok(ok.then_some(DFlash2SourceKind::Gguf));
    }
    if !path.is_dir() {
        return Ok(None);
    }
    let cfg_path = path.join("config.json");
    if cfg_path.is_file() {
        let cfg = read_json(&cfg_path)?;
        let is_df = |s: &str| s.to_ascii_lowercase().contains("dflash");
        let tagged = cfg.get("dflash_config").is_some()
            || cfg
                .get("text_config")
                .and_then(|t| t.get("dflash_config"))
                .is_some()
            || cfg
                .get("model_type")
                .and_then(Value::as_str)
                .is_some_and(is_df)
            || cfg
                .get("architectures")
                .and_then(Value::as_array)
                .is_some_and(|a| a.iter().any(|v| v.as_str().is_some_and(is_df)));
        if tagged {
            return Ok(Some(DFlash2SourceKind::Safetensors));
        }
        if let Ok(st) = RawSafetensorsStore::open(path) {
            let conv = st.has("layers.0.attention_conv.base_kernel")
                || st.has("model.layers.0.attention_conv.base_kernel");
            let fc = (st.has("fc.weight") && st.has("hidden_norm.weight"))
                || (st.has("model.fc.weight") && st.has("model.hidden_norm.weight"));
            if conv && fc {
                return Ok(Some(DFlash2SourceKind::Safetensors));
            }
        }
        return Ok(None);
    }
    let ok = GgufSource::open(path)
        .ok()
        .is_some_and(|g| is_gguf_dflash2(g.metadata()));
    Ok(ok.then_some(DFlash2SourceKind::Gguf))
}

/// Loads and normalizes [`DFlash2Spec`] without writing any tensors.
pub fn inspect_dflash2_spec(dflash2_path: &Path) -> Result<DFlash2Spec> {
    Ok(DFlash2Reader::open(dflash2_path)?.spec)
}

/// Emits replicated DFlash2 tensors (`dflash2.meta`, `dflash2.config_meta`, `dflash2.m8.meta`, `fc`,
/// norms, convs, and the INT8 copies). `max_draft_rows` is the most draft rows the pack serves
/// (`dflash2_int8::UNBOUNDED_DRAFT_ROWS` keeps every FP16 tensor).
pub fn pack_dflash2_replicated_phase<W: OnecwTensorSink>(
    p: &Path,
    ws: &mut [W],
    tp: usize,
    max_draft_rows: usize,
) -> Result<DFlash2Spec> {
    validate_writers(ws, tp)?;
    let r = DFlash2Reader::open(p)?;
    r.emit_replicated(ws, max_draft_rows)?;
    Ok(r.spec)
}

/// Emits TP-sharded DFlash2 tensors (`q/k/v/o_proj`, fused `gate_up_proj`, `down_proj`, codebooks) and their
/// INT8 copies; `max_draft_rows` as in [`pack_dflash2_replicated_phase`].
pub fn pack_dflash2_sharded_phase<W: OnecwTensorSink>(
    p: &Path,
    ws: &mut [W],
    tp: usize,
    max_draft_rows: usize,
) -> Result<DFlash2Spec> {
    validate_writers(ws, tp)?;
    let r = DFlash2Reader::open(p)?;
    r.emit_sharded(ws, tp, max_draft_rows)?;
    Ok(r.spec)
}

/// Packs a standalone DFlash2 sidecar (Safetensors dir or `.gguf` file) into `out_writers`.
pub fn pack_dflash2_sidecar<W: OnecwTensorSink>(
    p: &Path,
    ws: &mut [W],
    tp: usize,
    max_draft_rows: usize,
) -> Result<DFlash2Spec> {
    validate_writers(ws, tp)?;
    let r = DFlash2Reader::open(p)?;
    r.emit_replicated(ws, max_draft_rows)?;
    r.emit_sharded(ws, tp, max_draft_rows)?;
    Ok(r.spec)
}

enum DFlash2Backend {
    Safetensors {
        store: RawSafetensorsStore,
        prefix: &'static str,
    },
    Gguf(GgufSource),
}

struct DFlash2Reader {
    backend: DFlash2Backend,
    spec: DFlash2Spec,
}

impl DFlash2Reader {
    fn open(path: &Path) -> Result<Self> {
        match detect_dflash2_source(path)? {
            Some(DFlash2SourceKind::Safetensors) => {
                let cfg = read_json(&path.join("config.json"))?;
                let spec = DFlash2Spec::from_safetensors_config(&cfg)?;
                let store = RawSafetensorsStore::open(path)?;
                let prefix = if store.has("fc.weight") {
                    ""
                } else if store.has("model.fc.weight") {
                    "model"
                } else {
                    bail!("DFlash2 safetensors missing 'fc.weight' / 'model.fc.weight'");
                };
                Ok(Self {
                    backend: DFlash2Backend::Safetensors { store, prefix },
                    spec,
                })
            }
            Some(DFlash2SourceKind::Gguf) => {
                let gguf = GgufSource::open(path)?;
                let spec = DFlash2Spec::from_gguf_metadata(gguf.metadata())?;
                Ok(Self {
                    backend: DFlash2Backend::Gguf(gguf),
                    spec,
                })
            }
            None => bail!("'{}' is not a recognized DFlash2 source", path.display()),
        }
    }

    fn read_fp16(&self, st: &str, gg: &str) -> Result<(Vec<u8>, Vec<usize>)> {
        match &self.backend {
            DFlash2Backend::Safetensors { store, prefix } => {
                read_st_fp16(store, &join_pfx(prefix, st))
            }
            DFlash2Backend::Gguf(g) => read_gguf_fp16(g, gg),
        }
    }

    fn has_pair(&self, st: &str, gg: &str) -> bool {
        match &self.backend {
            DFlash2Backend::Safetensors { store, prefix } => store.has(&join_pfx(prefix, st)),
            DFlash2Backend::Gguf(g) => g.meta(gg).is_some(),
        }
    }

    fn emit_replicated<W: OnecwTensorSink>(&self, ws: &mut [W], max_rows: usize) -> Result<()> {
        let meta = self.spec.encode_meta_i32();
        let mb: Vec<u8> = meta.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sh = vec![meta.len() as i64];
        emit_rep_raw(ws, "dflash2.meta", &mb, "int32", sh.clone())?;
        emit_rep_raw(ws, "dflash2.config_meta", &mb, "int32", sh)?;
        emit_m8_meta(ws, max_rows)?;
        // A projection (`Some((tensor, INT8 prefix))`) is written as its INT8 copy and, where
        // `keeps_fp16` says so, as FP16.
        let mut rep = |st: &str,
                       gg: &str,
                       dst: &str,
                       projection: Option<(DraftTensor, &str)>|
         -> Result<()> {
            let (fp16, shape) = self.read_fp16(st, gg)?;
            if let Some((tensor, int8_prefix)) = projection {
                let &[n, k] = shape.as_slice() else {
                    bail!("'{dst}' is not a 2D tensor: {shape:?}");
                };
                let has_int8 = emit_m8_replicated(ws, int8_prefix, &fp16, n, k)?;
                if !keeps_fp16(tensor, max_rows, has_int8) {
                    return Ok(());
                }
            }
            emit_rep_raw(
                ws,
                dst,
                &fp16,
                "fp16",
                shape.iter().map(|&d| d as i64).collect(),
            )
        };
        for (st, gg, dst, projection) in [
            (
                "fc.weight",
                "fc.weight",
                "dflash2.fc.weight",
                Some((DraftTensor::Fc, "dflash2.m8.fc")),
            ),
            (
                "hidden_norm.weight",
                "enc.output_norm.weight",
                "dflash2.hidden_norm.weight",
                None,
            ),
            (
                "norm.weight",
                "output_norm.weight",
                "dflash2.norm.weight",
                None,
            ),
        ] {
            rep(st, gg, dst, projection)?;
        }
        /// Checkpoint name, GGUF name and the INT8 copy (tensor kind, name suffix) of a replicated layer tensor.
        type LayerTensor = (
            &'static str,
            &'static str,
            Option<(DraftTensor, &'static str)>,
        );
        const L_REP: [LayerTensor; 8] = [
            ("input_layernorm.weight", "attn_norm.weight", None),
            ("post_attention_layernorm.weight", "ffn_norm.weight", None),
            ("self_attn.q_norm.weight", "attn_q_norm.weight", None),
            ("self_attn.k_norm.weight", "attn_k_norm.weight", None),
            ("attention_conv.base_kernel", "attn_conv_base", None),
            (
                "attention_conv.kernel_projection.weight",
                "attn_conv_proj.weight",
                Some((DraftTensor::AttnConv, "m8.attn_conv")),
            ),
            ("mlp_conv.base_kernel", "ffn_conv_base", None),
            (
                "mlp_conv.kernel_projection.weight",
                "ffn_conv_proj.weight",
                Some((DraftTensor::MlpConv, "m8.mlp_conv")),
            ),
        ];
        for d in 0..self.spec.num_layers {
            for (st_s, gg_s, projection) in L_REP {
                let rel = format!("layers.{d}.{st_s}");
                let int8_prefix =
                    projection.map(|(t, suffix)| (t, format!("dflash2.layers.{d}.{suffix}")));
                rep(
                    &rel,
                    &format!("blk.{d}.{gg_s}"),
                    &format!("dflash2.{rel}"),
                    int8_prefix
                        .as_ref()
                        .map(|(t, prefix)| (*t, prefix.as_str())),
                )?;
            }
        }
        let (sc, gc) = (
            "candidate_selector.hidden_projection.weight",
            "selector_hidden.weight",
        );
        if self.has_pair(sc, gc) {
            rep(sc, gc, &format!("dflash2.{sc}"), None)?;
        }
        Ok(())
    }
}

fn read_json(p: &Path) -> Result<Value> {
    let raw = fs::read(p)?;
    serde_json::from_slice(&raw).with_context(|| format!("failed parsing '{}'", p.display()))
}
fn is_gguf_dflash2(m: &GgufMetadata) -> bool {
    m.arch() == Some("dflash")
        || m.get("dflash.target_layers").is_some()
        || m.get("dflash.block_count").is_some()
}
fn validate_writers<W: OnecwTensorSink>(ws: &[W], tp: usize) -> Result<()> {
    if tp == 0 || ws.len() != tp {
        bail!("pack_dflash2: out_writers len {} != tp_size {tp}", ws.len());
    }
    Ok(())
}
fn join_pfx(prefix: &str, rel: &str) -> String {
    if prefix.is_empty() {
        rel.to_string()
    } else {
        format!("{prefix}.{rel}")
    }
}
fn req_u(v: &Value, k: &str) -> Result<usize> {
    opt_u(v, k).ok_or_else(|| anyhow::anyhow!("missing integer config key '{k}'"))
}
fn opt_u(v: &Value, k: &str) -> Option<usize> {
    v.get(k).and_then(Value::as_u64).map(|x| x as usize)
}
/// Reads a safetensors tensor as FP16 bytes. `F8_E4M3` weights are dequantized with their
/// 128x128 block scales; every narrowing result must stay finite (no silent clamping).
fn read_st_fp16(store: &RawSafetensorsStore, k: &str) -> Result<(Vec<u8>, Vec<usize>)> {
    let m = store
        .meta(k)
        .ok_or_else(|| anyhow::anyhow!("missing safetensors '{k}'"))?;
    let fp16 = if m.dtype == RawStDtype::Fp8E4m3 {
        Fp8Block128Weight::read(store, k)?.dequant_fp16(k)?
    } else {
        let fp16 = bytes_to_fp16_raw(m.dtype, &store.read_tensor(k)?)?;
        ensure_fp16_finite(k, &fp16)?;
        fp16
    };
    Ok((fp16, m.shape.clone()))
}
fn read_gguf_fp16(g: &GgufSource, k: &str) -> Result<(Vec<u8>, Vec<usize>)> {
    let m = g
        .meta(k)
        .ok_or_else(|| anyhow::anyhow!("missing GGUF tensor '{k}'"))?;
    let bytes: Vec<u8> = g
        .read_tensor_f16(k)?
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect();
    Ok((bytes, m.shape.clone()))
}
pub(crate) fn emit_rep_raw<W: OnecwTensorSink>(
    ws: &mut [W],
    name: &str,
    data: &[u8],
    dtype: &str,
    shape: Vec<i64>,
) -> Result<()> {
    let nb = data.len() as u64;
    for w in ws.iter_mut() {
        let p = (!w.omits_replicated_bytes()).then_some(data);
        w.add_row_major(name, p, dtype, shape.clone(), nb, true)?;
    }
    Ok(())
}
fn emit_rank<W: OnecwTensorSink>(
    w: &mut W,
    name: &str,
    data: &[u8],
    r: usize,
    c: usize,
) -> Result<()> {
    w.add_row_major(
        name,
        Some(data),
        "fp16",
        vec![r as i64, c as i64],
        data.len() as u64,
        false,
    )
}

#[cfg(test)]
#[path = "pack_dflash2_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "pack_dflash2_m8_tests.rs"]
mod m8_tests;

#[cfg(test)]
#[path = "pack_dflash2_glm_tests.rs"]
mod glm_tests;

#[cfg(test)]
#[path = "pack_dflash2_extra_tests.rs"]
mod extra_tests;

#[cfg(test)]
#[path = "pack_dflash2_fp8_tests.rs"]
mod fp8_tests;
