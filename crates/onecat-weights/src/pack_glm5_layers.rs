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

fn kda_entries(store: &RawSafetensorsStore, lp: &str) -> Result<Vec<PreparedRepEntry>> {
    let mut out = Vec::with_capacity(24);
    for proj in ["q_proj", "k_proj", "v_proj", "o_proj"] {
        out.extend(fp8(store, lp, &format!("self_attn.{proj}"))?);
    }
    for name in [
        "b_proj", "f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj", "q_conv1d", "k_conv1d",
        "v_conv1d",
    ] {
        out.push(fp16(store, lp, &format!("self_attn.{name}.weight"))?);
    }
    out.push(fp16(store, lp, "self_attn.o_norm.weight")?);
    out.push(fp32(store, lp, "self_attn.A_log")?);
    out.push(fp32(store, lp, "self_attn.dt_bias")?);
    Ok(out)
}

fn mla_entries(store: &RawSafetensorsStore, lp: &str) -> Result<Vec<PreparedRepEntry>> {
    let mut out = Vec::with_capacity(24);
    for proj in ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj"] {
        out.extend(fp8(store, lp, &format!("self_attn.{proj}"))?);
    }
    for name in [
        "q_a_layernorm.weight",
        "kv_a_layernorm.weight",
        "kv_b_proj.weight",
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
    Ok(out)
}

/// `gate_proj` and `up_proj` stacked row-wise into one `gate_up_proj` (`[gate | up]` per output
/// row), the layout `silu_and_mul` consumes. Both halves must share shape, block size and dtype.
fn merge_gate_up(
    store: &RawSafetensorsStore,
    lp: &str,
    mlp: &str,
) -> Result<[PreparedRepEntry; 2]> {
    let [gate_w, gate_s] = fp8(store, lp, &format!("{mlp}.gate_proj"))?;
    let [up_w, up_s] = fp8(store, lp, &format!("{mlp}.up_proj"))?;
    if gate_w.shape != up_w.shape || gate_s.shape != up_s.shape || gate_w.dtype != up_w.dtype {
        bail!("'{lp}.{mlp}': gate_proj and up_proj differ in shape or dtype");
    }
    let stack = |gate: PreparedRepEntry, up: PreparedRepEntry| {
        let mut shape = gate.shape.clone();
        shape[0] *= 2;
        let mut bytes = gate.bytes;
        bytes.extend_from_slice(&up.bytes);
        PreparedRepEntry {
            name: gate.name.replace("gate_proj", "gate_up_proj"),
            bytes,
            shape,
            ..gate
        }
    };
    Ok([stack(gate_w, up_w), stack(gate_s, up_s)])
}

fn mlp_entries(
    store: &RawSafetensorsStore,
    lp: &str,
    kind: Glm5MlpKind,
) -> Result<Vec<PreparedRepEntry>> {
    let projections = |mlp: &str| -> Result<Vec<PreparedRepEntry>> {
        let mut entries = Vec::from(merge_gate_up(store, lp, mlp)?);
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
        Glm5AttentionKind::SparseMla => mla_entries(store, &lp)?,
    });
    out.extend(mlp_entries(store, &lp, spec.mlp_kinds[l])?);
    Ok(out)
}
