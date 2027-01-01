// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GLM-5.3-Flash vision tower (`model.visual.*`) for the stage packer.
//
// The tower runs on pipeline stage 0 only, so only stage 0 holds its tensors. They stay in the
// checkpoint's formats: MXFP8 linears as FP8 weight plus E8M0 scale bytes (layout `fp8_mx32`, the
// text model's `prepare_fp8_linear`), W4A16-NVFP4 linears as FP4 codes plus FP8 block scales with
// `weight_scale_2` as the tensor's global scale (layout `nvfp4_raw`, the dense NVFP4 linear
// convention of the Qwen4 packer), everything else BF16 -> FP16. The patch embedding is flattened
// to `[hidden, channels * time * patch * patch]`; the downsample convolution is reordered into the
// GEMM over a merge group. The expected tensor set follows from `vision_config`; any missing,
// unknown or differently quantized tensor is an error.
//
// Planning reads only safetensors headers; tensor data is read when an item is prepared.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, bail};
use onecat_plan::{
    MXFP8_BLOCK_K, VisionTowerInPack, VisionWorkspaceCapacity, vision_tower_of_tensors,
};
use serde_json::Value;

use crate::fp8_block128::ensure_fp16_finite;
use crate::pack_dsv41_layers::{
    PreparedRepEntry, emit_rep_bytes_with_global_scale, prepare_rep_fp16_entry,
};
use crate::pack_glm5_layers::prepare_fp8_linear;
use crate::pack_qwen4::pack_qwen4_linear::nvfp4_linear_info;
use crate::pack_vision::{canonicalize_vision_name, is_vision_key, normalize_vision_shape};
use crate::st_reader::{RawSafetensorsStore, RawStDtype};
use crate::stream_writer::StreamingOnecwWriter;

/// Source name prefix of the vision tower in the GLM-5.3 checkpoint.
const VISION_SOURCE_PREFIX: &str = "model.visual";
/// Values along K per NVFP4 scale.
const NVFP4_GROUP: usize = 16;
/// FP4 codes per byte.
const NVFP4_CODES_PER_BYTE: usize = 2;
/// The only pipeline stage that holds the tower.
const VISION_STAGE: usize = 0;
const FP16_BYTES: usize = 2;

/// Quantized weight format of one tower linear; a linear not listed in `quantized_layers` is a
/// BF16 tensor, packed as FP16.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VisionFormat {
    /// `MXFP8`: FP8 weight, one E8M0 scale byte per 1 x 32 values.
    Mxfp8,
    /// `W4A16_NVFP4`: FP4 codes, one FP8 scale per 16 values, one FP32 `weight_scale_2`.
    Nvfp4,
}

/// Geometry of the tower from `vision_config` plus the formats `quantized_layers` declares for it.
#[derive(Debug, Clone)]
pub(crate) struct GlmVisionSpec {
    depth: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_heads: usize,
    out_hidden_size: usize,
    projection_intermediate_size: usize,
    in_channels: usize,
    temporal_patch_size: usize,
    patch_size: usize,
    merge_size: usize,
    /// Declared format per source module (`model.visual.blocks.0.attn.qkv`).
    declared: BTreeMap<String, VisionFormat>,
}

fn config_usize(vision: &Value, key: &str) -> Result<usize> {
    vision
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| anyhow::anyhow!("GLM config.json vision_config lacks integer '{key}'"))
}

fn checkpoint_config(model_dir: &Path) -> Result<Value> {
    let path = model_dir.join("config.json");
    let text =
        fs::read_to_string(&path).with_context(|| format!("failed to read {}", path.display()))?;
    serde_json::from_str(&text)
        .with_context(|| format!("failed to parse JSON in {}", path.display()))
}

impl GlmVisionSpec {
    /// [`GlmVisionSpec::parse`] of the checkpoint's `config.json`.
    pub(crate) fn of_model_dir(model_dir: &Path) -> Result<Option<Self>> {
        Self::parse(&checkpoint_config(model_dir)?)
    }

    /// `None` when the checkpoint has no `vision_config` or a null one (a text-only checkpoint).
    pub(crate) fn parse(root: &Value) -> Result<Option<Self>> {
        let Some(vision) = root.get("vision_config").filter(|v| !v.is_null()) else {
            return Ok(None);
        };
        let text = root.get("text_config").unwrap_or(root);
        let listed = root
            .get("quantization_config")
            .or_else(|| text.get("quantization_config"))
            .and_then(|qc| qc.get("quantized_layers"))
            .and_then(Value::as_object);
        let mut declared = BTreeMap::new();
        for (module, spec) in listed.into_iter().flatten() {
            if module.starts_with(VISION_SOURCE_PREFIX) {
                declared.insert(module.clone(), parse_declared_format(module, spec)?);
            }
        }
        Ok(Some(Self {
            depth: config_usize(vision, "depth")?,
            hidden_size: config_usize(vision, "hidden_size")?,
            intermediate_size: config_usize(vision, "intermediate_size")?,
            num_heads: config_usize(vision, "num_heads")?,
            out_hidden_size: config_usize(vision, "out_hidden_size")?,
            projection_intermediate_size: config_usize(vision, "projection_intermediate_size")?,
            in_channels: config_usize(vision, "in_channels")?,
            temporal_patch_size: config_usize(vision, "temporal_patch_size")?,
            patch_size: config_usize(vision, "patch_size")?,
            merge_size: config_usize(vision, "spatial_merge_size")?,
            declared,
        }))
    }

    fn head_dim(&self) -> Result<usize> {
        if self.num_heads == 0 || !self.hidden_size.is_multiple_of(self.num_heads) {
            bail!(
                "vision hidden_size {} is not divisible by num_heads {}",
                self.hidden_size,
                self.num_heads
            );
        }
        Ok(self.hidden_size / self.num_heads)
    }
}

fn parse_declared_format(module: &str, spec: &Value) -> Result<VisionFormat> {
    let algo = spec.get("quant_algo").and_then(Value::as_str).unwrap_or("");
    let group_size = spec.get("group_size").and_then(Value::as_u64);
    match (algo, group_size) {
        ("MXFP8", Some(32)) => Ok(VisionFormat::Mxfp8),
        ("W4A16_NVFP4", Some(16)) => Ok(VisionFormat::Nvfp4),
        _ => bail!(
            "'{module}': unsupported vision quantization {spec} (known: MXFP8 group_size 32, \
             W4A16_NVFP4 group_size 16)"
        ),
    }
}

/// One unit of the packed tower, planned from headers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum VisionItem {
    /// BF16/FP16/FP32 tensor packed as FP16 in `shape` (the patch embedding is flattened).
    Fp16 {
        src_key: String,
        canon: String,
        shape: Vec<i64>,
    },
    /// Quantized linear `[out, inn]`; its bias is a separate `Fp16` item.
    Linear {
        src_prefix: String,
        canon_prefix: String,
        format: VisionFormat,
        out: usize,
        inn: usize,
    },
    /// Downsample convolution `[out, channels, merge, merge]` as the GEMM weight
    /// `[out, merge * merge * channels]` over a merge group.
    Downsample {
        src_key: String,
        canon: String,
        out: usize,
        channels: usize,
        merge: usize,
    },
}

impl VisionItem {
    /// The tensors `prepare_vision_item` writes for the item, as `(name, bytes)`, from the plan
    /// alone: what every stage's pack records of the tower without reading it.
    fn packed_tensors(&self) -> Vec<(String, u64)> {
        let sized = |name: String, bytes: usize| (name, bytes as u64);
        match self {
            Self::Fp16 { canon, shape, .. } => {
                let elements: usize = shape.iter().map(|&d| d as usize).product();
                vec![sized(canon.clone(), elements * FP16_BYTES)]
            }
            Self::Downsample {
                canon,
                out,
                channels,
                merge,
                ..
            } => vec![sized(
                canon.clone(),
                out * merge * merge * channels * FP16_BYTES,
            )],
            Self::Linear {
                canon_prefix,
                format,
                out,
                inn,
                ..
            } => match format {
                VisionFormat::Mxfp8 => vec![
                    sized(format!("{canon_prefix}.weight"), out * inn),
                    sized(
                        format!("{canon_prefix}.weight_scale_inv"),
                        out * (inn / MXFP8_BLOCK_K),
                    ),
                ],
                VisionFormat::Nvfp4 => vec![
                    sized(
                        format!("{canon_prefix}.weight_packed"),
                        out * (inn / NVFP4_CODES_PER_BYTE),
                    ),
                    sized(
                        format!("{canon_prefix}.weight_scale"),
                        out * (inn / NVFP4_GROUP),
                    ),
                ],
            },
        }
    }
}

/// A tensor to write with the tensor-wide scale of its header.
pub(crate) struct PreparedVisionEntry {
    pub(crate) entry: PreparedRepEntry,
    pub(crate) global_scale: f32,
}

impl PreparedVisionEntry {
    fn plain(entry: PreparedRepEntry) -> Self {
        Self {
            entry,
            global_scale: 1.0,
        }
    }
}

struct Planner<'a> {
    store: &'a RawSafetensorsStore,
    spec: &'a GlmVisionSpec,
    items: Vec<VisionItem>,
    consumed: BTreeSet<String>,
}

impl Planner<'_> {
    fn src(rel: &str) -> String {
        format!("{VISION_SOURCE_PREFIX}.{rel}")
    }

    /// Marks `key` as consumed and returns its header; a missing tensor is an error.
    fn take(&mut self, key: &str) -> Result<&crate::st_reader::RawStMeta> {
        let meta = self
            .store
            .meta(key)
            .ok_or_else(|| anyhow::anyhow!("vision tensor '{key}' is missing in the checkpoint"))?;
        self.consumed.insert(key.to_string());
        Ok(meta)
    }

    /// A float tensor (`rel` below `model.visual.`) of exactly `shape`, packed as FP16.
    fn fp16(&mut self, rel: &str, shape: &[usize]) -> Result<()> {
        let src_key = Self::src(rel);
        let meta = self.take(&src_key)?;
        if !matches!(
            meta.dtype,
            RawStDtype::Bf16 | RawStDtype::F16 | RawStDtype::F32
        ) {
            bail!(
                "vision tensor '{src_key}' is {:?}, expected BF16, FP16 or FP32",
                meta.dtype
            );
        }
        if meta.shape != shape {
            bail!(
                "vision tensor '{src_key}' has shape {:?}, expected {shape:?}",
                meta.shape
            );
        }
        let canon = canonicalize_vision_name(&src_key);
        let shape = normalize_vision_shape(&canon, shape)?;
        self.items.push(VisionItem::Fp16 {
            src_key,
            canon,
            shape,
        });
        Ok(())
    }

    fn linear(&mut self, rel: &str, out: usize, inn: usize, bias: bool) -> Result<()> {
        let src_prefix = Self::src(rel);
        match self.spec.declared.get(&src_prefix).copied() {
            None => self.unquantized_linear(rel, out, inn)?,
            Some(VisionFormat::Mxfp8) => self.mxfp8_linear(rel, out, inn)?,
            Some(VisionFormat::Nvfp4) => self.nvfp4_linear(rel, out, inn)?,
        }
        if bias {
            self.fp16(&format!("{rel}.bias"), &[out])?;
        }
        Ok(())
    }

    fn unquantized_linear(&mut self, rel: &str, out: usize, inn: usize) -> Result<()> {
        let src_prefix = Self::src(rel);
        for suffix in ["weight_scale", "weight_scale_2"] {
            let key = format!("{src_prefix}.{suffix}");
            if self.store.has(&key) {
                bail!(
                    "'{src_prefix}' is not listed in quantized_layers but the checkpoint holds '{key}'"
                );
            }
        }
        self.fp16(&format!("{rel}.weight"), &[out, inn])
    }

    fn mxfp8_linear(&mut self, rel: &str, out: usize, inn: usize) -> Result<()> {
        let src_prefix = Self::src(rel);
        let (weight_key, scale_key) = (
            format!("{src_prefix}.weight"),
            format!("{src_prefix}.weight_scale"),
        );
        let weight = self.take(&weight_key)?;
        if weight.dtype != RawStDtype::Fp8E4m3 || weight.shape != [out, inn] {
            bail!(
                "'{weight_key}' is declared MXFP8 but is {:?} {:?}, expected F8_E4M3 [{out}, {inn}]",
                weight.dtype,
                weight.shape
            );
        }
        if !inn.is_multiple_of(MXFP8_BLOCK_K) {
            bail!("'{weight_key}': K = {inn} is not a multiple of {MXFP8_BLOCK_K}");
        }
        let scale = self.take(&scale_key)?;
        if !matches!(scale.dtype, RawStDtype::Fp8E8m0 | RawStDtype::U8)
            || scale.shape != [out, inn / MXFP8_BLOCK_K]
        {
            bail!(
                "'{scale_key}' is {:?} {:?}, expected E8M0 bytes [{out}, {}]",
                scale.dtype,
                scale.shape,
                inn / MXFP8_BLOCK_K
            );
        }
        let scale2_key = format!("{src_prefix}.weight_scale_2");
        if self.store.has(&scale2_key) {
            bail!("MXFP8 linear '{src_prefix}' has an unexpected '{scale2_key}'");
        }
        self.push_linear(rel, VisionFormat::Mxfp8, out, inn);
        Ok(())
    }

    fn nvfp4_linear(&mut self, rel: &str, out: usize, inn: usize) -> Result<()> {
        let src_prefix = Self::src(rel);
        let (weight_key, scale_key, scale2_key) = (
            format!("{src_prefix}.weight"),
            format!("{src_prefix}.weight_scale"),
            format!("{src_prefix}.weight_scale_2"),
        );
        let code_cols = inn / NVFP4_CODES_PER_BYTE;
        let weight = self.take(&weight_key)?;
        if weight.dtype != RawStDtype::U8 || weight.shape != [out, code_cols] {
            bail!(
                "'{weight_key}' is declared NVFP4 but is {:?} {:?}, expected packed U8 [{out}, {code_cols}]",
                weight.dtype,
                weight.shape
            );
        }
        if !inn.is_multiple_of(NVFP4_GROUP) {
            bail!("'{weight_key}': K = {inn} is not a multiple of {NVFP4_GROUP}");
        }
        let scale = self.take(&scale_key)?;
        if scale.dtype != RawStDtype::Fp8E4m3 || scale.shape != [out, inn / NVFP4_GROUP] {
            bail!(
                "'{scale_key}' is {:?} {:?}, expected F8_E4M3 [{out}, {}]",
                scale.dtype,
                scale.shape,
                inn / NVFP4_GROUP
            );
        }
        let scale2 = self.take(&scale2_key)?;
        if scale2.dtype != RawStDtype::F32 || !scale2.shape.is_empty() {
            bail!(
                "'{scale2_key}' is {:?} {:?}, expected a scalar F32",
                scale2.dtype,
                scale2.shape
            );
        }
        self.push_linear(rel, VisionFormat::Nvfp4, out, inn);
        Ok(())
    }

    fn push_linear(&mut self, rel: &str, format: VisionFormat, out: usize, inn: usize) {
        let src_prefix = Self::src(rel);
        let canon_prefix = canonicalize_vision_name(&src_prefix);
        self.items.push(VisionItem::Linear {
            src_prefix,
            canon_prefix,
            format,
            out,
            inn,
        });
    }

    fn downsample(&mut self) -> Result<()> {
        let (out, channels, merge) = (
            self.spec.out_hidden_size,
            self.spec.hidden_size,
            self.spec.merge_size,
        );
        let src_key = Self::src("downsample.weight");
        let meta = self.take(&src_key)?;
        if meta.dtype != RawStDtype::Bf16 && meta.dtype != RawStDtype::F16 {
            bail!(
                "vision tensor '{src_key}' is {:?}, expected BF16 or FP16",
                meta.dtype
            );
        }
        if meta.shape != [out, channels, merge, merge] {
            bail!(
                "vision tensor '{src_key}' has shape {:?}, expected {:?}",
                meta.shape,
                [out, channels, merge, merge]
            );
        }
        self.items.push(VisionItem::Downsample {
            canon: canonicalize_vision_name(&src_key),
            src_key,
            out,
            channels,
            merge,
        });
        self.fp16("downsample.bias", &[out])
    }

    fn block(&mut self, i: usize) -> Result<()> {
        let s = self.spec;
        let (hidden, inter) = (s.hidden_size, s.intermediate_size);
        let head_dim = s.head_dim()?;
        let b = format!("blocks.{i}");
        self.fp16(&format!("{b}.norm1.weight"), &[hidden])?;
        self.linear(&format!("{b}.attn.qkv"), 3 * hidden, hidden, true)?;
        self.fp16(&format!("{b}.attn.q_norm.weight"), &[head_dim])?;
        self.fp16(&format!("{b}.attn.k_norm.weight"), &[head_dim])?;
        self.linear(&format!("{b}.attn.proj"), hidden, hidden, true)?;
        self.fp16(&format!("{b}.norm2.weight"), &[hidden])?;
        self.linear(&format!("{b}.mlp.gate_proj"), inter, hidden, true)?;
        self.linear(&format!("{b}.mlp.up_proj"), inter, hidden, true)?;
        self.linear(&format!("{b}.mlp.down_proj"), hidden, inter, true)
    }

    fn plan(mut self) -> Result<Vec<VisionItem>> {
        let s = self.spec;
        let (hidden, out_hidden, proj_inter) = (
            s.hidden_size,
            s.out_hidden_size,
            s.projection_intermediate_size,
        );
        self.fp16(
            "patch_embed.proj.weight",
            &[
                hidden,
                s.in_channels,
                s.temporal_patch_size,
                s.patch_size,
                s.patch_size,
            ],
        )?;
        self.fp16("patch_embed.proj.bias", &[hidden])?;
        for i in 0..s.depth {
            self.block(i)?;
        }
        self.fp16("post_layernorm.weight", &[hidden])?;
        self.downsample()?;
        self.linear("merger.proj", out_hidden, out_hidden, false)?;
        self.fp16("merger.post_projection_norm.weight", &[out_hidden])?;
        self.fp16("merger.post_projection_norm.bias", &[out_hidden])?;
        self.linear("merger.gate_proj", proj_inter, out_hidden, false)?;
        self.linear("merger.up_proj", proj_inter, out_hidden, false)?;
        self.linear("merger.down_proj", out_hidden, proj_inter, false)?;
        if let Some(unknown) = self
            .store
            .keys()
            .iter()
            .find(|k| is_vision_key(k) && !self.consumed.contains(k.as_str()))
        {
            bail!("unexpected vision tensor '{unknown}' (not part of the GLM vision tower)");
        }
        Ok(self.items)
    }
}

/// The tower's items for pipeline `stage`: all of them on stage 0, none elsewhere. Errors when the
/// checkpoint holds `visual.*` tensors without a `vision_config`, or when the tensors do not match
/// the `vision_config` and `quantized_layers`.
pub(crate) fn plan_vision_for_stage(
    store: &RawSafetensorsStore,
    vision: Option<&GlmVisionSpec>,
    stage: usize,
) -> Result<Vec<VisionItem>> {
    let Some(vision) = vision else {
        if let Some(key) = store.keys().iter().find(|k| is_vision_key(k)) {
            bail!("checkpoint holds '{key}' but config.json has no vision_config");
        }
        return Ok(Vec::new());
    };
    if stage != VISION_STAGE {
        return Ok(Vec::new());
    }
    Planner {
        store,
        spec: vision,
        items: Vec::new(),
        consumed: BTreeSet::new(),
    }
    .plan()
}

/// The tower of the checkpoint as the planner counts it (`onecat_plan::vision_tower_of_tensors` of
/// the tensors the tower's stage packs), from headers only. The packer records it in the
/// `stage_info.json` of every stage, so each stage plans the first stage's tower from its own
/// pack; a text-only checkpoint records an empty tower.
pub(crate) fn planned_vision_tower(
    store: &RawSafetensorsStore,
    vision: Option<&GlmVisionSpec>,
) -> Result<VisionTowerInPack> {
    let tensors: Vec<(String, u64)> = plan_vision_for_stage(store, vision, VISION_STAGE)?
        .iter()
        .flat_map(VisionItem::packed_tensors)
        .collect();
    Ok(vision_tower_of_tensors(
        tensors.iter().map(|(name, bytes)| (name.as_str(), *bytes)),
    ))
}

/// What a run that starts from the GLM checkpoint `model_dir` plans for the tower before anything
/// is packed: the arena bytes its pack of stage 0 will hold, from the safetensors headers, and the
/// workspace shape from `config.json` and `processor_config.json`; `None` for a text-only
/// checkpoint. Whatever `ONECAT_VISION` says: the pack holds the tower either way.
pub fn planned_glm5_vision_tower(
    model_dir: &Path,
) -> Result<Option<(u64, VisionWorkspaceCapacity)>> {
    let config = checkpoint_config(model_dir)?;
    let Some(spec) = GlmVisionSpec::parse(&config)? else {
        return Ok(None);
    };
    let tower = planned_vision_tower(&RawSafetensorsStore::open(model_dir)?, Some(&spec))?;
    let workspace = VisionWorkspaceCapacity::glm_from_dirs(&config, model_dir, model_dir)?;
    Ok(Some((tower.arena_bytes, workspace)))
}

/// Reorders the downsample convolution weight `[out, channels, merge, merge]` (FP16 bytes) into the
/// GEMM weight `[out, merge * merge * channels]`. A merge group is laid out `[sub][channel]` with
/// `sub = kh * merge + kw`, so `W'[o][sub * channels + c] = W[o][c][kh][kw]`.
pub(crate) fn downsample_to_gemm_order(
    weight: &[u8],
    out: usize,
    channels: usize,
    merge: usize,
) -> Result<Vec<u8>> {
    let kernel = merge * merge;
    if weight.len() != out * channels * kernel * FP16_BYTES {
        bail!(
            "downsample weight has {} bytes, expected {out} x {channels} x {merge} x {merge} FP16",
            weight.len()
        );
    }
    let mut gemm = vec![0u8; weight.len()];
    for o in 0..out {
        for c in 0..channels {
            for sub in 0..kernel {
                let src = ((o * channels + c) * kernel + sub) * FP16_BYTES;
                let dst = (o * kernel * channels + sub * channels + c) * FP16_BYTES;
                gemm[dst..dst + FP16_BYTES].copy_from_slice(&weight[src..src + FP16_BYTES]);
            }
        }
    }
    Ok(gemm)
}

fn prepare_fp16(
    store: &RawSafetensorsStore,
    src_key: &str,
    canon: &str,
    shape: &[i64],
) -> Result<PreparedRepEntry> {
    let mut entry = prepare_rep_fp16_entry(store, src_key, canon.to_string())?;
    ensure_fp16_finite(src_key, &entry.bytes)?;
    entry.shape = shape.to_vec();
    Ok(entry)
}

/// Reads the tensors of `item` from the checkpoint and converts them to their packed form.
pub(crate) fn prepare_vision_item(
    store: &RawSafetensorsStore,
    item: &VisionItem,
) -> Result<Vec<PreparedVisionEntry>> {
    Ok(match item {
        VisionItem::Fp16 {
            src_key,
            canon,
            shape,
        } => vec![PreparedVisionEntry::plain(prepare_fp16(
            store, src_key, canon, shape,
        )?)],
        VisionItem::Downsample {
            src_key,
            canon,
            out,
            channels,
            merge,
        } => {
            let source = prepare_fp16(store, src_key, canon, &[])?;
            let bytes = downsample_to_gemm_order(&source.bytes, *out, *channels, *merge)?;
            vec![PreparedVisionEntry::plain(PreparedRepEntry {
                bytes,
                shape: vec![*out as i64, (merge * merge * channels) as i64],
                ..source
            })]
        }
        VisionItem::Linear {
            src_prefix,
            canon_prefix,
            format,
            ..
        } => match format {
            VisionFormat::Mxfp8 => prepare_fp8_linear(store, src_prefix, canon_prefix)?
                .into_iter()
                .map(PreparedVisionEntry::plain)
                .collect(),
            VisionFormat::Nvfp4 => prepare_nvfp4_linear(store, src_prefix, canon_prefix)?,
        },
    })
}

/// W4A16-NVFP4 linear: packed codes and FP8 block scales verbatim, `weight_scale_2` as the global
/// scale of both tensors' headers (the GEMM reads it from the codes).
fn prepare_nvfp4_linear(
    store: &RawSafetensorsStore,
    src_prefix: &str,
    canon_prefix: &str,
) -> Result<Vec<PreparedVisionEntry>> {
    let Some((codes_key, scale_key, global_scale)) = nvfp4_linear_info(store, src_prefix)? else {
        bail!("'{src_prefix}' is not an NVFP4 linear in the checkpoint");
    };
    let shape_of = |key: &str| -> Result<Vec<i64>> {
        let meta = store
            .meta(key)
            .ok_or_else(|| anyhow::anyhow!("missing '{key}'"))?;
        Ok(meta.shape.iter().map(|&d| d as i64).collect())
    };
    let entry = |key: &str, name: String, dtype: &'static str| -> Result<PreparedVisionEntry> {
        Ok(PreparedVisionEntry {
            entry: PreparedRepEntry {
                name,
                bytes: store.read_tensor(key)?,
                dtype,
                layout: "nvfp4_raw",
                shape: shape_of(key)?,
            },
            global_scale,
        })
    };
    Ok(vec![
        entry(
            &codes_key,
            format!("{canon_prefix}.weight_packed"),
            "nvfp4_e2m1",
        )?,
        entry(
            &scale_key,
            format!("{canon_prefix}.weight_scale"),
            "fp8_e4m3",
        )?,
    ])
}

/// Writes the tower of `stage` into the replicated phase of the writers; returns the number of
/// tensors written.
pub(crate) fn emit_vision_tensors(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    vision: Option<&GlmVisionSpec>,
    stage: usize,
    checksum: bool,
) -> Result<usize> {
    let mut written = 0;
    for item in plan_vision_for_stage(store, vision, stage)? {
        for prepared in prepare_vision_item(store, &item)? {
            let PreparedVisionEntry {
                entry: e,
                global_scale,
            } = prepared;
            emit_rep_bytes_with_global_scale(
                writers,
                &e.name,
                &e.bytes,
                e.dtype,
                e.layout,
                e.shape,
                global_scale,
                checksum,
            )?;
            written += 1;
        }
    }
    Ok(written)
}

#[cfg(test)]
#[path = "pack_glm5_vision_tests.rs"]
pub(crate) mod tests;
