// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — GLM-5.3-Flash per-layer tensor preparation (everything except the routed
// experts): KDA / sparse-MLA attention, dense MLP, mHC, router and shared expert.
//
// Canonical names equal the HuggingFace names below `model.language_model.` (see
// `Glm5Spec::prefix`), e.g. `layers.3.self_attn.q_a_proj.weight`.

use anyhow::{Result, bail};

use crate::pack_dsv41_layers::{PreparedRepEntry, prepare_rep_fp16_entry, prepare_rep_fp32_entry};
use crate::pack_glm5::{Glm5AttentionKind, Glm5MlpKind, Glm5Spec};
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::bytes_to_f32_raw;

/// FP8 weight plus FP32 scales, in the `fp8_block32` layout that `LinearWeight::Fp8` reads: the
/// block size is derived from the scale shape (`[N, K/32]` MXFP8, `[N/128, K/128]` block-128).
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
    if !matches!((block_n, block_k), (1, 32) | (128, 128))
        || block_n * scale_shape[0] != n
        || block_k * scale_shape[1] != k
    {
        bail!(
            "'{hf_prefix}': weight [{n}, {k}] with scales {scale_shape:?} is neither MXFP8 (1x32) nor block-128"
        );
    }
    Ok([
        PreparedRepEntry {
            name: format!("{canon_prefix}.weight"),
            bytes: store.read_tensor(&wk)?,
            dtype: wm.dtype.onecw_name(),
            layout: "fp8_block32",
            shape: vec![n as i64, k as i64],
        },
        PreparedRepEntry {
            name: format!("{canon_prefix}.weight_scale_inv"),
            bytes: bytes_to_f32_raw(sm.dtype, &store.read_tensor(&sk)?)?,
            dtype: "fp32",
            layout: "fp8_block32",
            shape: scale_shape.map(|d| d as i64).to_vec(),
        },
    ])
}

fn fp16(store: &RawSafetensorsStore, lp: &str, suffix: &str) -> Result<PreparedRepEntry> {
    let key = format!("{lp}.{suffix}");
    prepare_rep_fp16_entry(store, &key, canon(lp, suffix))
}

fn fp32(store: &RawSafetensorsStore, lp: &str, suffix: &str) -> Result<PreparedRepEntry> {
    let key = format!("{lp}.{suffix}");
    prepare_rep_fp32_entry(store, &key, canon(lp, suffix))
}

/// Canonical name: the source prefix `<model prefix>.layers.<i>` becomes `layers.<i>`.
fn canon(lp: &str, suffix: &str) -> String {
    let layers_at = lp.find("layers.").unwrap_or(0);
    format!("{}.{suffix}", &lp[layers_at..])
}

fn fp8(store: &RawSafetensorsStore, lp: &str, suffix: &str) -> Result<[PreparedRepEntry; 2]> {
    prepare_fp8_linear(store, &format!("{lp}.{suffix}"), &canon(lp, suffix))
}

/// KDA: q, k and v projections stacked into `in_proj_qkv` (FP8), b, f_a and g_a into
/// `in_proj_bfg_a` (FP16), the three short convolutions into `qkv_conv1d` (`[3 * 8192, 4]`).
fn kda_entries(store: &RawSafetensorsStore, lp: &str) -> Result<Vec<PreparedRepEntry>> {
    let mut out = Vec::with_capacity(16);
    out.extend(merge_fp8_rows(
        store,
        lp,
        &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
        "self_attn.in_proj_qkv",
    )?);
    out.extend(fp8(store, lp, "self_attn.o_proj")?);
    out.push(merge_fp16_rows(
        store,
        lp,
        &[
            "self_attn.b_proj",
            "self_attn.f_a_proj",
            "self_attn.g_a_proj",
        ],
        "self_attn.in_proj_bfg_a",
    )?);
    let mut conv = merge_fp16_rows(
        store,
        lp,
        &[
            "self_attn.q_conv1d",
            "self_attn.k_conv1d",
            "self_attn.v_conv1d",
        ],
        "self_attn.qkv_conv1d",
    )?;
    // Each source is `[channels, 1, width]`; the convolution kernel reads `[channels, width]`.
    if let [channels, 1, width] = conv.shape[..] {
        conv.shape = vec![channels, width];
    } else {
        bail!(
            "'{}': unexpected convolution shape {:?}",
            conv.name,
            conv.shape
        );
    }
    out.push(conv);
    for name in ["f_b_proj", "g_b_proj"] {
        out.push(fp16(store, lp, &format!("self_attn.{name}.weight"))?);
    }
    out.push(fp16(store, lp, "self_attn.o_norm.weight")?);
    out.push(fp32(store, lp, "self_attn.A_log")?);
    out.push(fp32(store, lp, "self_attn.dt_bias")?);
    Ok(out)
}

fn mla_entries(
    store: &RawSafetensorsStore,
    spec: &Glm5Spec,
    lp: &str,
) -> Result<Vec<PreparedRepEntry>> {
    let mut out = Vec::with_capacity(24);
    for proj in ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj"] {
        out.extend(fp8(store, lp, &format!("self_attn.{proj}"))?);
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
        out.push(fp16(store, lp, &format!("self_attn.{name}"))?);
    }
    out.extend(split_kv_b(
        fp16(store, lp, "self_attn.kv_b_proj.weight")?,
        spec,
    )?);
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

/// Stacks entries row-wise (`[part0 | part1 | …]` along dim 0) under `name`. All parts must share
/// dtype, layout and every dimension but the first.
fn stack_rows(parts: Vec<PreparedRepEntry>, name: String) -> Result<PreparedRepEntry> {
    let mut parts = parts.into_iter();
    let Some(first) = parts.next() else {
        bail!("'{name}': nothing to stack");
    };
    let mut merged = PreparedRepEntry { name, ..first };
    for part in parts {
        if part.shape[1..] != merged.shape[1..]
            || part.dtype != merged.dtype
            || part.layout != merged.layout
        {
            bail!(
                "'{}': cannot stack '{}' ({:?}) onto {:?}",
                merged.name,
                part.name,
                part.shape,
                merged.shape
            );
        }
        merged.shape[0] += part.shape[0];
        merged.bytes.extend_from_slice(&part.bytes);
    }
    Ok(merged)
}

/// FP8 projections stacked row-wise into one weight and one scale tensor (`[parts…]` per output
/// row), e.g. `gate_proj` + `up_proj` → `gate_up_proj`, the layout `silu_and_mul` consumes.
fn merge_fp8_rows(
    store: &RawSafetensorsStore,
    lp: &str,
    parts: &[&str],
    merged: &str,
) -> Result<[PreparedRepEntry; 2]> {
    let (mut weights, mut scales) = (Vec::new(), Vec::new());
    for part in parts {
        let [weight, scale] = fp8(store, lp, part)?;
        weights.push(weight);
        scales.push(scale);
    }
    let merged = canon(lp, merged);
    Ok([
        stack_rows(weights, format!("{merged}.weight"))?,
        stack_rows(scales, format!("{merged}.weight_scale_inv"))?,
    ])
}

/// FP16 tensors (`<name>.weight`) stacked row-wise into `<merged>.weight`.
fn merge_fp16_rows(
    store: &RawSafetensorsStore,
    lp: &str,
    parts: &[&str],
    merged: &str,
) -> Result<PreparedRepEntry> {
    let entries = parts
        .iter()
        .map(|part| fp16(store, lp, &format!("{part}.weight")))
        .collect::<Result<Vec<_>>>()?;
    stack_rows(entries, canon(lp, &format!("{merged}.weight")))
}

fn mlp_entries(
    store: &RawSafetensorsStore,
    lp: &str,
    kind: Glm5MlpKind,
) -> Result<Vec<PreparedRepEntry>> {
    let projections = |mlp: &str| -> Result<Vec<PreparedRepEntry>> {
        let mut entries = Vec::from(merge_fp8_rows(
            store,
            lp,
            &[&format!("{mlp}.gate_proj"), &format!("{mlp}.up_proj")],
            &format!("{mlp}.gate_up_proj"),
        )?);
        entries.extend(fp8(store, lp, &format!("{mlp}.down_proj"))?);
        Ok(entries)
    };
    Ok(match kind {
        Glm5MlpKind::Dense => projections("mlp")?,
        Glm5MlpKind::Moe => {
            let mut out = projections("mlp.shared_experts")?;
            out.push(fp16(store, lp, "mlp.gate.weight")?);
            out.push(fp32(store, lp, "mlp.gate.e_score_correction_bias")?);
            out
        }
    })
}

/// All non-expert tensors of decoder layer `l`, in a fixed order.
pub(crate) fn prepare_glm5_layer_entries(
    store: &RawSafetensorsStore,
    spec: &Glm5Spec,
    l: usize,
) -> Result<Vec<PreparedRepEntry>> {
    let lp = format!("{}.layers.{l}", spec.prefix);
    let mut out = vec![
        fp16(store, &lp, "input_layernorm.weight")?,
        fp16(store, &lp, "post_attention_layernorm.weight")?,
    ];
    for hc in ["hc_attn", "hc_ffn"] {
        out.push(fp16(store, &lp, &format!("{hc}_fn"))?);
        out.push(fp32(store, &lp, &format!("{hc}_base"))?);
        out.push(fp32(store, &lp, &format!("{hc}_scale"))?);
    }
    out.extend(match spec.attention_kinds[l] {
        Glm5AttentionKind::Kda => kda_entries(store, &lp)?,
        Glm5AttentionKind::SparseMla => mla_entries(store, spec, &lp)?,
    });
    out.extend(mlp_entries(store, &lp, spec.mlp_kinds[l])?);
    Ok(out)
}

#[cfg(test)]
mod tests {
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
        }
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
