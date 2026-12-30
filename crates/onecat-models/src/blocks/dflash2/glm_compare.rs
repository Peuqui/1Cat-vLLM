// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// comparison of the engine's layer outputs with the CPU reference of
// `glm_reference.rs`: error tables and the bounds of `glm_tests.rs`.

use anyhow::Result;
use onecat_ops::{DeviceBuffer, DevicePtr};

use super::DFlash2Meta;
use super::SharedDFlash2Engine;
use super::glm_reference::{CtxKv, Dims, LayerRef, Mat, Numerics, ctx_hidden, rms_norm, vector};
use super::glm_tests::{Case, HIDDEN, KV_BLOCK, Rig, Snapshot, TOTAL_BLOCKS, f16s_of, slot_of};
use crate::glm5::test_support::{download, rel_rms};

/// Residual and normed hidden state after one stage.
type Stage = (Vec<f32>, Vec<f32>);
/// Relative RMS errors of the context K and V of one layer.
pub(super) type KvErrors = (f32, f32);

/// Relative RMS errors of one tensor against the four references.
pub(super) struct Errors {
    chain_exact: f32,
    chain_bf16: f32,
    layer_exact: f32,
    layer_bf16: f32,
}

pub(super) struct LayerReport {
    name: String,
    residual: Errors,
    hidden: Errors,
}

/// The reference runs: a free-running chain and a chain fed with the GPU's previous layer, each
/// with exact and BF16-rounded numerics. Also returns the context K/V errors per layer.
pub(super) fn reference_layers(
    rig: &Rig<'_>,
    engine: &SharedDFlash2Engine,
    dims: &Dims,
    taps: &[Vec<u16>],
    snaps: &[Snapshot],
) -> Result<(Vec<LayerReport>, Vec<KvErrors>)> {
    let gpu = &rig.gpu;
    let nums = [Numerics::Exact, Numerics::Bf16];
    let first = dims.first_ctx_pos();
    let rows_ctx = dims.ctx_len - first;
    let taps_cat: Vec<f32> = (first..dims.ctx_len)
        .flat_map(|r| {
            taps.iter()
                .flat_map(move |t| f16s_of(&t[r * HIDDEN..(r + 1) * HIDDEN]))
                .collect::<Vec<_>>()
        })
        .collect();
    let fc_out = Mat::load(gpu, "dflash2.fc.weight")?.apply(&taps_cat, rows_ctx);
    let hidden_norm = vector(gpu, "dflash2.hidden_norm.weight")?;
    let ctx_hidden = nums.map(|n| ctx_hidden(&fc_out, &hidden_norm, dims, n));
    let embeddings: Vec<f32> = (0..dims.k1)
        .flat_map(|t| f16s_of(&rig.embed_rows[usize::from(t > 0)]))
        .collect();
    let final_norm = vector(gpu, "dflash2.norm.weight")?;
    let layers = rig.meta.num_layers;

    let mut current = LayerRef::load(gpu, 0)?;
    let mut chain: Vec<Stage> = nums
        .iter()
        .map(|&n| {
            let hidden = rms_norm(&embeddings, current.input_ln(), dims.eps, n);
            (embeddings.clone(), hidden)
        })
        .collect();
    let embed_errors = |gpu_vals: &[f32], want: [&[f32]; 2]| Errors {
        chain_exact: rel_rms(gpu_vals, want[0]),
        chain_bf16: rel_rms(gpu_vals, want[1]),
        layer_exact: rel_rms(gpu_vals, want[0]),
        layer_bf16: rel_rms(gpu_vals, want[1]),
    };
    let mut reports = vec![LayerReport {
        name: "embed + norm".into(),
        residual: embed_errors(&snaps[0].residual, [&embeddings, &embeddings]),
        hidden: embed_errors(&snaps[0].hidden, [&chain[0].1, &chain[1].1]),
    }];
    let mut kv_errors = Vec::new();
    for d in 0..layers {
        let (next_norm, next) = if d + 1 < layers {
            let l = LayerRef::load(gpu, d + 1)?;
            (l.input_ln().to_vec(), Some(l))
        } else {
            (final_norm.clone(), None)
        };
        let kvs: Vec<CtxKv> = ctx_hidden.iter().map(|h| current.ctx_kv(h, dims)).collect();
        kv_errors.push(ctx_cache_errors(rig, engine, d, dims, &kvs[0])?);
        let (input, output) = (&snaps[d], &snaps[d + 1]);
        let mut runs = Vec::new();
        for (i, &n) in nums.iter().enumerate() {
            runs.push(current.forward(&chain[i].0, &chain[i].1, &next_norm, &kvs[i], dims, n));
        }
        for (i, &n) in nums.iter().enumerate() {
            runs.push(current.forward(
                &input.residual,
                &input.hidden,
                &next_norm,
                &kvs[i],
                dims,
                n,
            ));
        }
        let errors = |gpu_vals: &[f32], pick: fn(&Stage) -> &Vec<f32>| Errors {
            chain_exact: rel_rms(gpu_vals, pick(&runs[0])),
            chain_bf16: rel_rms(gpu_vals, pick(&runs[1])),
            layer_exact: rel_rms(gpu_vals, pick(&runs[2])),
            layer_bf16: rel_rms(gpu_vals, pick(&runs[3])),
        };
        reports.push(LayerReport {
            name: format!("layer {d}"),
            residual: errors(&output.residual, |p| &p.0),
            hidden: errors(&output.hidden, |p| &p.1),
        });
        chain = vec![runs[0].clone(), runs[1].clone()];
        if let Some(l) = next {
            current = l;
        }
    }
    Ok((reports, kv_errors))
}

/// Relative RMS error of the context K and V in the engine's paged cache of layer `d`.
pub(super) fn ctx_cache_errors(
    rig: &Rig<'_>,
    engine: &SharedDFlash2Engine,
    d: usize,
    dims: &Dims,
    kv: &CtxKv,
) -> Result<(f32, f32)> {
    // Layout of an FP16 cache: `[slot][kv_head][head_dim]`.
    let kv_dim = dims.kv_dim();
    let first = dims.first_ctx_pos();
    let cache = |buf: &DeviceBuffer| -> Result<Vec<f32>> {
        let all = f16s_of(&download::<u16>(
            rig.sess,
            DevicePtr::from_buf(buf),
            TOTAL_BLOCKS * KV_BLOCK * kv_dim,
        )?);
        Ok((first..dims.ctx_len)
            .flat_map(|pos| {
                let slot = slot_of(pos) as usize;
                all[slot * kv_dim..(slot + 1) * kv_dim].to_vec()
            })
            .collect())
    };
    Ok((
        rel_rms(&cache(&engine.shared.k_caches[d])?, &kv.k),
        rel_rms(&cache(&engine.shared.v_caches[d])?, &kv.v),
    ))
}

pub(super) fn dims_of(meta: &DFlash2Meta, case: &Case) -> Dims {
    Dims {
        hidden: meta.hidden_size as usize,
        q_heads: meta.num_attention_heads,
        kv_heads: meta.num_key_value_heads,
        head_dim: meta.head_dim as usize,
        taps: meta.conv_taps as usize,
        group: meta.conv_group_size as usize,
        window: meta.sliding_window as usize,
        eps: 1e-5,
        theta: meta.rope_theta.unwrap_or(10_000.0),
        k1: case.k1,
        ctx_len: case.ctx_len,
    }
}

pub(super) fn print_report(
    case: &Case,
    reports: &[LayerReport],
    kv: &[KvErrors],
    snaps: &[Snapshot],
) {
    eprintln!("== {} ==", case.name);
    eprintln!(
        "relative RMS error of the GPU engine (less is better); chain = free-running reference,"
    );
    eprintln!(
        "layer = reference fed with the GPU's previous layer; exact = FP32, bf16 = BF16 rounding points"
    );
    eprintln!(
        "{:<13} | {:^37} | {:^37}",
        "", "residual (FP32)", "hidden (normed, FP16 transport)"
    );
    eprintln!(
        "{:<13} | {:>8} {:>8} {:>8} {:>8} | {:>8} {:>8} {:>8} {:>8}",
        "stage",
        "ch-exact",
        "ch-bf16",
        "ly-exact",
        "ly-bf16",
        "ch-exact",
        "ch-bf16",
        "ly-exact",
        "ly-bf16"
    );
    for r in reports {
        let (a, b) = (&r.residual, &r.hidden);
        eprintln!(
            "{:<13} | {:8.5} {:8.5} {:8.5} {:8.5} | {:8.5} {:8.5} {:8.5} {:8.5}",
            r.name,
            a.chain_exact,
            a.chain_bf16,
            a.layer_exact,
            a.layer_bf16,
            b.chain_exact,
            b.chain_bf16,
            b.layer_exact,
            b.layer_bf16
        );
    }
    for (d, (k, v)) in kv.iter().enumerate() {
        eprintln!("ctx cache layer {d}: K rel-RMS {k:.5}, V rel-RMS {v:.5}");
    }
    for (d, s) in snaps.iter().skip(1).enumerate() {
        eprintln!(
            "range layer {d}: max|gate_up| {:.1} (x32 = {:.0}, FP16 max 65504), max row scale {}, max|residual| {:.0}, max|q| {:.1}, max|attn| {:.2}, non-finite {:?}",
            s.gate_up_max,
            s.gate_up_max * 32.0,
            s.row_scale_max,
            s.residual_max,
            s.q_max,
            s.attn_max,
            s.nonfinite
        );
    }
}

/// Bounds of one case, set from the measured tables with a margin of about 2x: the engine layer
/// against the reference fed with the engine's own input, the free-running chain (which amplifies the
/// few massive channels of the residual) and the context K/V written by the engine.
pub(super) fn check_report(
    case: &Case,
    reports: &[LayerReport],
    kv: &[KvErrors],
    snaps: &[Snapshot],
) {
    assert!(
        snaps.iter().all(|s| s.nonfinite.is_empty()),
        "{}: non-finite values",
        case.name
    );
    for r in reports {
        let name = &r.name;
        assert!(
            r.residual.layer_bf16 < 0.02,
            "{}: {name} residual {}",
            case.name,
            r.residual.layer_bf16
        );
        assert!(
            r.hidden.layer_bf16 < 0.04,
            "{}: {name} hidden {}",
            case.name,
            r.hidden.layer_bf16
        );
        assert!(
            r.residual.chain_bf16 < 0.15,
            "{}: {name} residual chain {}",
            case.name,
            r.residual.chain_bf16
        );
        assert!(
            r.hidden.chain_bf16 < 0.2,
            "{}: {name} hidden chain {}",
            case.name,
            r.hidden.chain_bf16
        );
    }
    for (d, (k, v)) in kv.iter().enumerate() {
        assert!(
            *k < 0.02 && *v < 0.03,
            "{}: ctx cache layer {d}: K {k} V {v}",
            case.name
        );
    }
}
