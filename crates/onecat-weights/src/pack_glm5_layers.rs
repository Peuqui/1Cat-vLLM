// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — GLM-5.3-Flash per-layer tensor preparation (everything except the routed
// experts): KDA / sparse-MLA attention, dense MLP, mHC, router and shared expert.
//
// Canonical names equal the HuggingFace names below `model.language_model.` (see
// `Glm5Spec::prefix`), e.g. `layers.3.self_attn.q_a_proj.weight`.

use anyhow::{Context, Result, bail};
use onecat_plan::{FP8_BLOCK, MXFP8_BLOCK_K, TpSplit};

use crate::glm_layer_plan::{LayerPlan, Phase};
use crate::glm_tp_cut::{CutEntry, check_scale_follows_weight, cut_entry, cut_stacked};
use crate::pack_dsv41_layers::{PreparedRepEntry, prepare_rep_fp16_entry, prepare_rep_fp32_entry};
use crate::pack_glm5::{Glm5AttentionKind, Glm5MlpKind, Glm5Spec};
use crate::st_reader::{RawSafetensorsStore, RawStDtype};
use crate::stream_writer::bytes_to_f32_raw;

/// FP8 weight plus its scales. MXFP8 (`[N, K/32]` scales, block 1 x 32) keeps the checkpoint's
/// E8M0 exponent bytes in layout `fp8_mx32`; block-128 (`[N/128, K/128]`) scales become FP32 in
/// layout `fp8_block32`. `LinearWeight::Fp8` derives the block size from the scale shape.
pub(crate) fn prepare_fp8_linear(
    store: &RawSafetensorsStore,
    hf_prefix: &str,
    canon_prefix: &str,
) -> Result<[PreparedRepEntry; 2]> {
    let wk = format!("{hf_prefix}.weight");
    let sk = format!("{hf_prefix}.weight_scale");
    let wm = store
        .meta(&wk)
        .ok_or_else(|| anyhow::anyhow!("missing '{wk}'"))?;
    let sm = store
        .meta(&sk)
        .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
    let (n, k) = match wm.shape[..] {
        [n, k] => (n, k),
        _ => bail!("'{wk}' is not 2-D: {:?}", wm.shape),
    };
    // Block-128 checkpoints store the scales as `[N/128, 1, K/128, 1]`.
    let scale_shape = match sm.shape[..] {
        [rows, cols] => [rows, cols],
        [rows, 1, cols, 1] => [rows, cols],
        _ => bail!("unexpected scale shape of '{sk}': {:?}", sm.shape),
    };
    let (block_n, block_k) = (n / scale_shape[0].max(1), k / scale_shape[1].max(1));
    if !matches!(
        (block_n, block_k),
        (1, MXFP8_BLOCK_K) | (FP8_BLOCK, FP8_BLOCK)
    ) || block_n * scale_shape[0] != n
        || block_k * scale_shape[1] != k
    {
        bail!(
            "'{hf_prefix}': weight [{n}, {k}] with scales {scale_shape:?} is neither MXFP8 (1x32) nor block-128"
        );
    }
    let (scale_bytes, scale_dtype, layout) = if (block_n, block_k) == (1, MXFP8_BLOCK_K) {
        if !matches!(sm.dtype, RawStDtype::Fp8E8m0 | RawStDtype::U8) {
            bail!(
                "'{sk}': MXFP8 scales must be E8M0 exponent bytes, got {:?}",
                sm.dtype
            );
        }
        (store.read_tensor(&sk)?, "uint8", "fp8_mx32")
    } else {
        (
            bytes_to_f32_raw(sm.dtype, &store.read_tensor(&sk)?)?,
            "fp32",
            "fp8_block32",
        )
    };
    Ok([
        PreparedRepEntry {
            name: format!("{canon_prefix}.weight"),
            bytes: store.read_tensor(&wk)?,
            dtype: wm.dtype.onecw_name(),
            layout,
            shape: vec![n as i64, k as i64],
        },
        PreparedRepEntry {
            name: format!("{canon_prefix}.weight_scale_inv"),
            bytes: scale_bytes,
            dtype: scale_dtype,
            layout,
            shape: scale_shape.map(|d| d as i64).to_vec(),
        },
    ])
}

/// Canonical name: the source prefix `<model prefix>.layers.<i>` becomes `layers.<i>`. A prefix
/// without `layers.` is not a layer of the checkpoint and is refused.
fn canon(lp: &str, suffix: &str) -> Result<String> {
    let Some(layers_at) = lp.find("layers.") else {
        bail!(
            "'{lp}' is not a layer prefix (no `layers.<i>`), tensor '{suffix}' has no canonical name"
        );
    };
    Ok(format!("{}.{suffix}", &lp[layers_at..]))
}

/// Reads the tensors of one decoder layer that `phase` writes and cuts them for the ranks of the
/// stage by the split the plan's tensor list states. A tensor of the other phase is not read.
struct LayerPacker<'a> {
    store: &'a RawSafetensorsStore,
    spec: &'a Glm5Spec,
    plan: &'a LayerPlan,
    /// Source prefix of the layer in the checkpoint.
    lp: String,
    width: usize,
    phase: Phase,
}

impl LayerPacker<'_> {
    /// The split of tensor `name` if this pass writes it.
    fn split_for(&self, name: &str) -> Result<Option<TpSplit>> {
        let split = self.plan.split_of(name)?;
        Ok(self.plan.in_phase(split, self.phase).then_some(split))
    }

    /// A projection `suffix` (`self_attn.q_a_proj`) whose weight is `<canonical>.weight`.
    fn fp16(&self, suffix: &str) -> Result<Vec<CutEntry>> {
        let name = canon(&self.lp, suffix)?;
        let Some(split) = self.split_for(&name)? else {
            return Ok(Vec::new());
        };
        let entry = prepare_rep_fp16_entry(self.store, &format!("{}.{suffix}", self.lp), name)?;
        Ok(vec![cut_entry(entry, split, self.width)?])
    }

    fn fp32(&self, suffix: &str) -> Result<Vec<CutEntry>> {
        let name = canon(&self.lp, suffix)?;
        let Some(split) = self.split_for(&name)? else {
            return Ok(Vec::new());
        };
        let entry = prepare_rep_fp32_entry(self.store, &format!("{}.{suffix}", self.lp), name)?;
        Ok(vec![cut_entry(entry, split, self.width)?])
    }

    fn fp8(&self, suffix: &str) -> Result<Vec<CutEntry>> {
        self.merge_fp8_rows(&[suffix], suffix)
    }

    /// FP8 projections stacked row-wise into one weight and one scale tensor (`[parts…]` per
    /// output row), e.g. `gate_proj` + `up_proj` → `gate_up_proj`, the layout `silu_and_mul`
    /// consumes. Each part is cut on its own, and its scale grid must tile the cut.
    fn merge_fp8_rows(&self, parts: &[&str], merged: &str) -> Result<Vec<CutEntry>> {
        let merged = canon(&self.lp, merged)?;
        let Some(split) = self.split_for(&format!("{merged}.weight"))? else {
            return Ok(Vec::new());
        };
        let (mut weights, mut scales) = (Vec::new(), Vec::new());
        for part in parts {
            let [weight, scale] = prepare_fp8_linear(
                self.store,
                &format!("{}.{part}", self.lp),
                &canon(&self.lp, part)?,
            )?;
            if !split.holds_whole(self.width) {
                check_scale_follows_weight(
                    &weight.name,
                    grid(&weight.name, &weight.shape)?,
                    grid(&scale.name, &scale.shape)?,
                    split,
                    self.width,
                )?;
            }
            weights.push(weight);
            scales.push(scale);
        }
        Ok(vec![
            cut_stacked(weights, format!("{merged}.weight"), split, self.width)?,
            cut_stacked(
                scales,
                format!("{merged}.weight_scale_inv"),
                split,
                self.width,
            )?,
        ])
    }

    /// FP16 tensors (`<name>.weight`) stacked row-wise into `<merged>.weight`.
    fn merge_fp16_rows(&self, parts: &[&str], merged: &str) -> Result<Vec<CutEntry>> {
        let name = canon(&self.lp, &format!("{merged}.weight"))?;
        let Some(split) = self.split_for(&name)? else {
            return Ok(Vec::new());
        };
        let entries = parts
            .iter()
            .map(|part| {
                let suffix = format!("{part}.weight");
                prepare_rep_fp16_entry(
                    self.store,
                    &format!("{}.{suffix}", self.lp),
                    canon(&self.lp, &suffix)?,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(vec![cut_stacked(entries, name, split, self.width)?])
    }

    /// KDA: q, k and v projections stacked into `in_proj_qkv` (FP8), b, f_a and g_a into
    /// `in_proj_bfg_a` (FP16), the three short convolutions into `qkv_conv1d` (`[3 * 8192, 4]`).
    fn kda(&self) -> Result<Vec<CutEntry>> {
        let mut out = Vec::with_capacity(16);
        out.extend(self.merge_fp8_rows(
            &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            "self_attn.in_proj_qkv",
        )?);
        out.extend(self.fp8("self_attn.o_proj")?);
        out.extend(self.merge_fp16_rows(
            &[
                "self_attn.b_proj",
                "self_attn.f_a_proj",
                "self_attn.g_a_proj",
            ],
            "self_attn.in_proj_bfg_a",
        )?);
        let mut conv = self.merge_fp16_rows(
            &[
                "self_attn.q_conv1d",
                "self_attn.k_conv1d",
                "self_attn.v_conv1d",
            ],
            "self_attn.qkv_conv1d",
        )?;
        // Each source is `[channels, 1, width]`; the convolution kernel reads `[channels, width]`.
        for entry in &mut conv {
            if let [channels, 1, width] = entry.shape[..] {
                entry.shape = vec![channels, width];
            } else {
                bail!(
                    "'{}': unexpected convolution shape {:?}",
                    entry.name,
                    entry.shape
                );
            }
        }
        out.extend(conv);
        for name in ["f_b_proj", "g_b_proj"] {
            out.extend(self.fp16(&format!("self_attn.{name}.weight"))?);
        }
        out.extend(self.fp16("self_attn.o_norm.weight")?);
        out.extend(self.fp32("self_attn.A_log")?);
        out.extend(self.fp32("self_attn.dt_bias")?);
        Ok(out)
    }

    fn mla(&self) -> Result<Vec<CutEntry>> {
        let mut out = Vec::with_capacity(24);
        for proj in ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj"] {
            out.extend(self.fp8(&format!("self_attn.{proj}"))?);
        }
        for name in [
            "q_a_layernorm.weight",
            "kv_a_layernorm.weight",
            "indexer.index_kpool_compress_ape",
            "indexer.index_kpool_compress_gate",
            "indexer.k_norm.weight",
            "indexer.k_norm.bias",
            "indexer.weights_proj.weight",
            "indexer.wk.weight",
            "indexer.wq_b.weight",
        ] {
            out.extend(self.fp16(&format!("self_attn.{name}"))?);
        }
        out.extend(self.kv_b()?);
        Ok(out)
    }

    /// `kv_b_proj` as the two per-head matrices `uk` and `uv`, each cut by head. Both are cut the
    /// same way, so one pass writes both or neither.
    fn kv_b(&self) -> Result<Vec<CutEntry>> {
        let kv_b_name = canon(&self.lp, "self_attn.kv_b_proj.weight")?;
        let uk_name = kv_b_name.replace("kv_b_proj", "kv_b_proj_uk");
        let uv_name = kv_b_name.replace("kv_b_proj", "kv_b_proj_uv");
        let (uk_split, uv_split) = match (self.split_for(&uk_name)?, self.split_for(&uv_name)?) {
            (None, None) => return Ok(Vec::new()),
            (Some(uk), Some(uv)) => (uk, uv),
            _ => bail!("'{uk_name}' and '{uv_name}' are written in different passes"),
        };
        let kv_b = prepare_rep_fp16_entry(
            self.store,
            &format!("{}.self_attn.kv_b_proj.weight", self.lp),
            kv_b_name,
        )?;
        let [uk, uv] = split_kv_b(kv_b, self.spec)?;
        Ok(vec![
            cut_entry(uk, uk_split, self.width)?,
            cut_entry(uv, uv_split, self.width)?,
        ])
    }

    fn mlp(&self, kind: Glm5MlpKind) -> Result<Vec<CutEntry>> {
        let projections = |mlp: &str| -> Result<Vec<CutEntry>> {
            let mut entries = self.merge_fp8_rows(
                &[&format!("{mlp}.gate_proj"), &format!("{mlp}.up_proj")],
                &format!("{mlp}.gate_up_proj"),
            )?;
            entries.extend(self.fp8(&format!("{mlp}.down_proj"))?);
            Ok(entries)
        };
        Ok(match kind {
            Glm5MlpKind::Dense => projections("mlp")?,
            Glm5MlpKind::Moe => {
                let mut out = projections("mlp.shared_experts")?;
                out.extend(self.fp16("mlp.gate.weight")?);
                out.extend(self.fp32("mlp.gate.e_score_correction_bias")?);
                out
            }
        })
    }
}

/// `[rows, cols]` of a weight or scale tensor.
fn grid(name: &str, shape: &[i64]) -> Result<(usize, usize)> {
    match *shape {
        [rows, cols] => Ok((
            usize::try_from(rows).with_context(|| format!("'{name}': negative rows"))?,
            usize::try_from(cols).with_context(|| format!("'{name}': negative columns"))?,
        )),
        _ => bail!("'{name}': {shape:?} is not a [rows, cols] grid"),
    }
}

/// The non-expert tensors of decoder layer `l` that `phase` writes, in a fixed order, cut for the
/// ranks of the stage the plan describes.
pub(crate) fn prepare_glm5_layer_entries(
    store: &RawSafetensorsStore,
    spec: &Glm5Spec,
    plan: &LayerPlan,
    l: usize,
    phase: Phase,
) -> Result<Vec<CutEntry>> {
    let packer = LayerPacker {
        store,
        spec,
        plan,
        lp: format!("{}.layers.{l}", spec.prefix),
        width: plan.width(),
        phase,
    };
    let mut out = Vec::new();
    for suffix in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
        out.extend(packer.fp16(suffix)?);
    }
    for hc in ["hc_attn", "hc_ffn"] {
        out.extend(packer.fp16(&format!("{hc}_fn"))?);
        out.extend(packer.fp32(&format!("{hc}_base"))?);
        out.extend(packer.fp32(&format!("{hc}_scale"))?);
    }
    let attention = spec.attention_kinds.get(l).with_context(|| {
        format!(
            "layer {l} is beyond the {} layers of the model",
            spec.num_layers
        )
    })?;
    out.extend(match attention {
        Glm5AttentionKind::Kda => packer.kda()?,
        Glm5AttentionKind::SparseMla => packer.mla()?,
    });
    let mlp = spec.mlp_kinds.get(l).with_context(|| {
        format!(
            "layer {l} is beyond the {} layers of the model",
            spec.num_layers
        )
    })?;
    out.extend(packer.mlp(*mlp)?);
    plan.check_prepared(&out, phase)?;
    Ok(out)
}

/// The final norm and the LM head that `phase` writes, cut for the ranks of the last stage by the
/// split the plan's list states (the head divides by vocabulary rows).
pub(crate) fn prepare_glm5_head_entries(
    store: &RawSafetensorsStore,
    spec: &Glm5Spec,
    plan: &LayerPlan,
    phase: Phase,
) -> Result<Vec<CutEntry>> {
    let width = plan.width();
    let split_in_phase = |name: &str| -> Result<Option<TpSplit>> {
        let split = plan.split_of(name)?;
        Ok(plan.in_phase(split, phase).then_some(split))
    };
    let mut out = Vec::new();
    if let Some(split) = split_in_phase("norm.weight")? {
        let norm = prepare_rep_fp16_entry(
            store,
            &format!("{}.norm.weight", spec.prefix),
            "norm.weight".to_string(),
        )?;
        out.push(cut_entry(norm, split, width)?);
    }
    if let Some(split) = split_in_phase("lm_head.weight")? {
        let [weight, scale] = prepare_fp8_linear(store, "lm_head", "lm_head")?;
        if !split.holds_whole(width) {
            check_scale_follows_weight(
                &weight.name,
                grid(&weight.name, &weight.shape)?,
                grid(&scale.name, &scale.shape)?,
                split,
                width,
            )?;
        }
        out.push(cut_stacked(
            vec![weight],
            "lm_head.weight".to_string(),
            split,
            width,
        )?);
        out.push(cut_stacked(
            vec![scale],
            "lm_head.weight_scale_inv".to_string(),
            split,
            width,
        )?);
    }
    plan.check_prepared(&out, phase)?;
    Ok(out)
}

/// Splits `kv_b_proj` (`[heads * (nope + v), latent]`, per head the `nope` rows then the `v` rows)
/// into the two per-head matrices of absorbed latent attention: `kv_b_proj_uk` `[heads, nope,
/// latent]` (the `nope` rows as they are, `q_latent = q_nope @ uk[h]`) and `kv_b_proj_uv`
/// `[heads, latent, v]` (the `v` rows transposed, `out = o_latent @ uv[h]`).
fn split_kv_b(kv_b: PreparedRepEntry, spec: &Glm5Spec) -> Result<[PreparedRepEntry; 2]> {
    const ELEM: usize = 2;
    let (heads, nope, v) = (spec.num_heads, spec.qk_nope_head_dim, spec.v_head_dim);
    let latent = match kv_b.shape[..] {
        [rows, latent] if rows as usize == heads * (nope + v) => latent as usize,
        _ => bail!(
            "'{}': shape {:?} does not match {heads} heads of {nope} + {v} rows",
            kv_b.name,
            kv_b.shape
        ),
    };
    let head_rows = nope + v;
    let (mut uk, mut uv) = (
        Vec::with_capacity(heads * nope * latent * ELEM),
        vec![0u8; heads * latent * v * ELEM],
    );
    for h in 0..heads {
        let block = &kv_b.bytes[h * head_rows * latent * ELEM..][..head_rows * latent * ELEM];
        let (nope_rows, v_rows) = block.split_at(nope * latent * ELEM);
        uk.extend_from_slice(nope_rows);
        let uv_head = &mut uv[h * latent * v * ELEM..][..latent * v * ELEM];
        for row in 0..v {
            for col in 0..latent {
                let src = (row * latent + col) * ELEM;
                let dst = (col * v + row) * ELEM;
                uv_head[dst..dst + ELEM].copy_from_slice(&v_rows[src..src + ELEM]);
            }
        }
    }
    let part = |suffix: &str, bytes: Vec<u8>, shape: [usize; 3]| PreparedRepEntry {
        name: kv_b
            .name
            .replace("kv_b_proj", &format!("kv_b_proj_{suffix}")),
        bytes,
        dtype: kv_b.dtype,
        layout: kv_b.layout,
        shape: shape.map(|d| d as i64).to_vec(),
    };
    Ok([
        part("uk", uk, [heads, nope, latent]),
        part("uv", uv, [heads, latent, v]),
    ])
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn spec(heads: usize, nope: usize, v: usize) -> Glm5Spec {
        Glm5Spec {
            arch: String::new(),
            prefix: String::new(),
            num_layers: 0,
            hidden_size: 0,
            num_experts: 0,
            moe_inter: 0,
            num_heads: heads,
            qk_nope_head_dim: nope,
            v_head_dim: v,
            attention_kinds: Vec::new(),
            mlp_kinds: Vec::new(),
            vision: None,
        }
    }

    /// A one-shard checkpoint in a fresh temporary directory; removed when the guard drops.
    pub(crate) struct Checkpoint(pub(crate) std::path::PathBuf);

    impl Checkpoint {
        pub(crate) fn new(tag: &str, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Self {
            let dir =
                std::env::temp_dir().join(format!("glm5-layers-test-{}-{tag}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let mut header = serde_json::Map::new();
            let mut payload = Vec::new();
            for (name, dtype, shape, bytes) in tensors {
                let start = payload.len();
                payload.extend_from_slice(bytes);
                header.insert(
                    (*name).to_string(),
                    serde_json::json!({"dtype": dtype, "shape": shape,
                        "data_offsets": [start, payload.len()]}),
                );
            }
            let header = serde_json::to_vec(&header).unwrap();
            let mut file = (header.len() as u64).to_le_bytes().to_vec();
            file.extend_from_slice(&header);
            file.extend_from_slice(&payload);
            std::fs::write(dir.join("model.safetensors"), file).unwrap();
            Self(dir)
        }
    }

    impl Drop for Checkpoint {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// The canonical name starts at `layers.<i>`; a prefix without it is an error, not a name
    /// that silently keeps the whole prefix.
    #[test]
    fn canonical_names_start_at_the_layer_and_refuse_other_prefixes() -> Result<()> {
        assert_eq!(
            canon("model.language_model.layers.3", "self_attn.o_proj.weight")?,
            "layers.3.self_attn.o_proj.weight"
        );
        let err = canon("model.visual.blocks.3", "attn.proj.weight").unwrap_err();
        assert!(err.to_string().contains("model.visual.blocks.3"), "{err}");
        Ok(())
    }

    /// MXFP8 scales stay the checkpoint's E8M0 bytes, in every value from 0 to 255; block-128
    /// scales become FP32.
    #[test]
    fn mxfp8_scales_stay_bytes_and_block128_scales_become_fp32() -> Result<()> {
        let e8m0: Vec<u8> = (0..=255u8).collect();
        let block128 = [1.5f32, 2.0, 0.25, 8.0];
        let dir = Checkpoint::new(
            "mx",
            &[
                ("mx.weight", "F8_E4M3", vec![4, 2048], vec![0x38; 4 * 2048]),
                ("mx.weight_scale", "F8_E8M0", vec![4, 64], e8m0.clone()),
                ("b.weight", "F8_E4M3", vec![256, 256], vec![0x38; 256 * 256]),
                (
                    "b.weight_scale",
                    "F32",
                    vec![2, 2],
                    block128.iter().flat_map(|v| v.to_le_bytes()).collect(),
                ),
            ],
        );
        let store = RawSafetensorsStore::open(&dir.0)?;
        let [weight, scale] = prepare_fp8_linear(&store, "mx", "layers.0.mx")?;
        assert_eq!((weight.layout, weight.dtype), ("fp8_mx32", "fp8_e4m3"));
        assert_eq!((scale.layout, scale.dtype), ("fp8_mx32", "uint8"));
        assert_eq!(scale.shape, [4, 64]);
        assert_eq!(scale.bytes, e8m0);

        let [weight, scale] = prepare_fp8_linear(&store, "b", "layers.0.b")?;
        assert_eq!(
            (weight.layout, scale.layout),
            ("fp8_block32", "fp8_block32")
        );
        assert_eq!(scale.dtype, "fp32");
        assert_eq!(scale.bytes.len(), 4 * 4);
        Ok(())
    }

    /// FP32 scales on an MXFP8 weight are refused instead of being read as exponents.
    #[test]
    fn mxfp8_scales_that_are_not_e8m0_are_refused() {
        let dir = Checkpoint::new(
            "mx-f32",
            &[
                ("mx.weight", "F8_E4M3", vec![2, 64], vec![0x38; 2 * 64]),
                ("mx.weight_scale", "F32", vec![2, 2], vec![0; 16]),
            ],
        );
        let store = RawSafetensorsStore::open(&dir.0).unwrap();
        let err = prepare_fp8_linear(&store, "mx", "mx")
            .err()
            .expect("FP32 scales on an MXFP8 weight")
            .to_string();
        assert!(err.contains("E8M0"), "{err}");
    }

    /// Element `(row, col)` of the source is `row * 1000 + col`, so every place is distinct.
    #[test]
    fn kv_b_split_keeps_the_nope_rows_and_transposes_the_value_rows() -> Result<()> {
        let (heads, nope, v, latent) = (3, 2, 4, 5);
        let rows = heads * (nope + v);
        let bytes: Vec<u8> = (0..rows)
            .flat_map(|r| (0..latent).map(move |c| (r * 1000 + c) as u16))
            .flat_map(u16::to_le_bytes)
            .collect();
        let kv_b = PreparedRepEntry {
            name: "layers.3.self_attn.kv_b_proj.weight".to_string(),
            bytes,
            dtype: "fp16",
            layout: "row_major",
            shape: vec![rows as i64, latent as i64],
        };
        let [uk, uv] = split_kv_b(kv_b, &spec(heads, nope, v))?;
        assert_eq!(uk.name, "layers.3.self_attn.kv_b_proj_uk.weight");
        assert_eq!(uv.name, "layers.3.self_attn.kv_b_proj_uv.weight");
        assert_eq!(uk.shape, [heads as i64, nope as i64, latent as i64]);
        assert_eq!(uv.shape, [heads as i64, latent as i64, v as i64]);
        let value = |entry: &PreparedRepEntry, index: usize| {
            u16::from_le_bytes([entry.bytes[index * 2], entry.bytes[index * 2 + 1]]) as usize
        };
        for h in 0..heads {
            for r in 0..nope {
                for c in 0..latent {
                    let source_row = h * (nope + v) + r;
                    assert_eq!(
                        value(&uk, (h * nope + r) * latent + c),
                        source_row * 1000 + c
                    );
                }
            }
            for l in 0..latent {
                for vv in 0..v {
                    let source_row = h * (nope + v) + nope + vv;
                    assert_eq!(value(&uv, (h * latent + l) * v + vv), source_row * 1000 + l);
                }
            }
        }
        Ok(())
    }
}
