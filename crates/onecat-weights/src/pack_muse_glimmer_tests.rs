// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Unit tests for Muse-Glimmer NVFP4 & BF16->FP16 + DFlash-2 `.1cw` packing.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use super::{
    MuseGlimmerPackOptions, muse_glimmer_padded_vocab, pack_muse_glimmer_to_onecw,
    parse_muse_glimmer_meta,
};
use crate::onecw_writer::OnecwFile;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(std::path::PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p =
            std::env::temp_dir().join(format!("1cat_muse_pack_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let mut header: BTreeMap<String, Value> = BTreeMap::new();
    let mut offset = 0usize;
    let mut blob = Vec::new();
    for (name, dtype, shape, data) in tensors {
        let end = offset + data.len();
        header.insert(
            (*name).to_string(),
            json!({ "dtype": dtype, "shape": shape, "data_offsets": [offset, end] }),
        );
        blob.extend_from_slice(data);
        offset = end;
    }
    let mut hdr_bytes = serde_json::to_vec(&header).unwrap();
    while !hdr_bytes.len().is_multiple_of(8) {
        hdr_bytes.push(b' ');
    }
    let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + blob.len());
    file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&hdr_bytes);
    file_bytes.extend_from_slice(&blob);
    fs::write(path, file_bytes).unwrap();
}

fn push_nvfp4(
    out: &mut Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
    prefix: &str,
    n: usize,
    k: usize,
    scale2: f32,
    shape_1d: bool,
    with_input_scale: bool,
) {
    out.push((
        format!("{prefix}.weight"),
        "U8",
        vec![n, k / 2],
        vec![0x21u8; n * (k / 2)],
    ));
    out.push((
        format!("{prefix}.weight_scale"),
        "F8_E4M3",
        vec![n, k / 16],
        vec![0x38u8; n * (k / 16)],
    ));
    out.push((
        format!("{prefix}.weight_scale_2"),
        "F32",
        if shape_1d { vec![1] } else { vec![] },
        scale2.to_le_bytes().to_vec(),
    ));
    if with_input_scale {
        out.push((
            format!("{prefix}.input_scale"),
            "F32",
            vec![],
            1.0f32.to_le_bytes().to_vec(),
        ));
    }
}

fn write_synthetic_model(dir: &Path, nvfp4: bool) {
    let (v, h, inter, hq, hkv, d, nl) = (200usize, 128usize, 256usize, 4usize, 2usize, 32usize, 2);
    let mut cfg = json!({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": v,
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": nl,
            "num_attention_heads": hq,
            "num_key_value_heads": hkv,
            "head_dim": d,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404,
            "final_logit_softcapping": 20.0,
            "sliding_window": 2048,
            "rope_parameters": { "rope_theta": 500000.0 },
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 0],
            "tie_word_embeddings": false
        }
    });
    if nvfp4 {
        cfg["quantization_config"] = json!({
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.language_model.layers.0.mlp.gate_proj": {"quant_algo": "NVFP4", "group_size": 16}
            }
        });
    }
    fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

    let mut ts: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let bf16_one = |cnt: usize| [0x80u8, 0x3Fu8].repeat(cnt);
    if nvfp4 {
        push_nvfp4(
            &mut ts,
            "model.language_model.embed_tokens",
            v,
            h,
            0.25,
            true,
            false,
        );
        push_nvfp4(&mut ts, "lm_head", v, h, 0.5, false, false);
    } else {
        ts.push((
            "model.language_model.embed_tokens.weight".into(),
            "BF16",
            vec![v, h],
            bf16_one(v * h),
        ));
        ts.push(("lm_head.weight".into(), "BF16", vec![v, h], bf16_one(v * h)));
    }
    ts.push((
        "model.language_model.norm.weight".into(),
        "BF16",
        vec![h],
        bf16_one(h),
    ));
    // Dummy vision tensor must be skipped cleanly.
    ts.push((
        "model.vision_tower.patch.weight".into(),
        "BF16",
        vec![4, 4],
        bf16_one(16),
    ));

    for i in 0..nl {
        let lp = format!("model.language_model.layers.{i}");
        for ln in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            ts.push((format!("{lp}.{ln}.weight"), "BF16", vec![h], bf16_one(h)));
        }
        let projs = [
            ("self_attn.q_proj", hq * d, h, false),
            ("self_attn.gate_proj", hq * d, h, false),
            ("self_attn.k_proj", hkv * d, h, false),
            ("self_attn.v_proj", hkv * d, h, false),
            ("self_attn.o_proj", h, hq * d, false),
            ("mlp.gate_proj", inter, h, true),
            ("mlp.up_proj", inter, h, true),
            ("mlp.down_proj", h, inter, true),
        ];
        for (idx, (name, n, k, in_sc)) in projs.into_iter().enumerate() {
            let key = format!("{lp}.{name}");
            if nvfp4 {
                push_nvfp4(
                    &mut ts,
                    &key,
                    n,
                    k,
                    0.125 + (idx as f32) * 0.01,
                    false,
                    in_sc,
                );
            } else {
                ts.push((format!("{key}.weight"), "BF16", vec![n, k], bf16_one(n * k)));
            }
        }
    }
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = ts
        .into_iter()
        .map(|(n, dt, sh, b)| (Box::leak(n.into_boxed_str()) as &str, dt, sh, b))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &refs);
}

fn write_synthetic_dflash2(dir: &Path, nvfp4: bool) {
    let (v, h, inter, hq, hkv, d, rank_dim) = (
        200usize, 128usize, 256usize, 4usize, 4usize, 32usize, 16usize,
    );
    let cfg = json!({
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": hq,
        "num_key_value_heads": hkv,
        "head_dim": d,
        "vocab_size": v,
        "is_causal": false,
        "sliding_window": 2048,
        "rope_parameters": { "rope_theta": 500000.0 },
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 199,
            "target_layer_ids": [0, 1],
            "conv_kernel_size": 2,
            "conv_group_size": 16
        }
    });
    fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let bf16_one = |cnt: usize| [0x80u8, 0x3Fu8].repeat(cnt);
    let mut ts: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    if nvfp4 {
        push_nvfp4(&mut ts, "fc", h, 2 * h, 0.3, false, false);
    } else {
        ts.push((
            "fc.weight".into(),
            "BF16",
            vec![h, 2 * h],
            bf16_one(h * 2 * h),
        ));
    }
    ts.push(("hidden_norm.weight".into(), "BF16", vec![h], bf16_one(h)));
    ts.push(("norm.weight".into(), "BF16", vec![h], bf16_one(h)));
    ts.push((
        "layers.0.input_layernorm.weight".into(),
        "BF16",
        vec![h],
        bf16_one(h),
    ));
    ts.push((
        "layers.0.post_attention_layernorm.weight".into(),
        "BF16",
        vec![h],
        bf16_one(h),
    ));
    ts.push((
        "layers.0.self_attn.q_norm.weight".into(),
        "BF16",
        vec![d],
        bf16_one(d),
    ));
    ts.push((
        "layers.0.self_attn.k_norm.weight".into(),
        "BF16",
        vec![d],
        bf16_one(d),
    ));
    ts.push((
        "layers.0.attention_conv.base_kernel".into(),
        "BF16",
        vec![2, 2, h],
        bf16_one(4 * h),
    ));
    ts.push((
        "layers.0.attention_conv.kernel_projection.weight".into(),
        "BF16",
        vec![32, h],
        bf16_one(32 * h),
    ));
    ts.push((
        "layers.0.mlp_conv.base_kernel".into(),
        "BF16",
        vec![2, 2, h],
        bf16_one(4 * h),
    ));
    ts.push((
        "layers.0.mlp_conv.kernel_projection.weight".into(),
        "BF16",
        vec![32, h],
        bf16_one(32 * h),
    ));
    for (name, n, k) in [
        ("self_attn.q_proj", hq * d, h),
        ("self_attn.k_proj", hkv * d, h),
        ("self_attn.v_proj", hkv * d, h),
        ("self_attn.o_proj", h, hq * d),
        ("mlp.gate_proj", inter, h),
        ("mlp.up_proj", inter, h),
        ("mlp.down_proj", h, inter),
    ] {
        let key = format!("layers.0.{name}");
        if nvfp4 {
            push_nvfp4(&mut ts, &key, n, k, 0.25, false, false);
        } else {
            ts.push((format!("{key}.weight"), "BF16", vec![n, k], bf16_one(n * k)));
        }
    }
    ts.push((
        "candidate_selector.hidden_projection.weight".into(),
        "BF16",
        vec![rank_dim, h],
        bf16_one(rank_dim * h),
    ));
    ts.push((
        "candidate_selector.predecessor_codebook".into(),
        "BF16",
        vec![v, rank_dim],
        bf16_one(v * rank_dim),
    ));
    ts.push((
        "candidate_selector.successor_codebook".into(),
        "BF16",
        vec![v, rank_dim],
        bf16_one(v * rank_dim),
    ));
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = ts
        .into_iter()
        .map(|(n, dt, sh, b)| (Box::leak(n.into_boxed_str()) as &str, dt, sh, b))
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &refs);
}

#[test]
fn packs_nvfp4_and_dflash2_across_tp1_tp2_tp4_with_vocab_padding() {
    assert_eq!(muse_glimmer_padded_vocab(202_048), 202_240);
    let model = TempDir::new("nvfp4_m");
    let df = TempDir::new("nvfp4_df");
    write_synthetic_model(&model.0, true);
    write_synthetic_dflash2(&df.0, true);

    for tp in [1usize, 2, 4] {
        let out = TempDir::new(&format!("nvfp4_out_tp{tp}"));
        let sum = pack_muse_glimmer_to_onecw(
            &model.0,
            &out.0,
            &MuseGlimmerPackOptions {
                tp_size: tp,
                dflash2_dir: Some(df.0.clone()),
                prepack_qpn2: true,
                dedup_replicated: true,
                quant_int8_qpn8: false,
            },
        )
        .unwrap();
        assert!(sum.has_dflash2 && !sum.has_mtp);
        let f0 = OnecwFile::open(&out.0.join("rank0.1cw")).unwrap();
        let meta_bytes = f0
            .read_tensor_bytes("muse_glimmer.meta_json")
            .unwrap()
            .unwrap();
        let meta = parse_muse_glimmer_meta(&meta_bytes).unwrap();
        assert_eq!((meta.unpadded_vocab_size, meta.vocab_size), (200, 256));
        assert_eq!(meta.layer_is_sliding, vec![true, false]);
        assert_eq!(meta.layer_use_rope, vec![true, false]);
        assert_eq!(
            f0.tensor("embed_tokens.weight").unwrap().shape,
            vec![256, 128]
        );
        assert_eq!(
            f0.tensor("lm_head.weight_packed").unwrap().shape,
            vec![(256 / tp) as i64, 64]
        );
        assert_eq!(
            f0.tensor("dflash2.fc.weight_packed").unwrap().layout,
            "nvfp4_qpn2"
        );
        assert!(f0.tensor("dflash2.fc.weight_packed").unwrap().replicated);
        assert_eq!(
            f0.tensor("dflash2.candidate_selector.predecessor_codebook")
                .unwrap()
                .shape,
            vec![(256 / tp) as i64, 16]
        );
        // Fused `[q, gate, k, v]` + KV replication (TP=4 with 2 KV heads -> 1 local KV head = 32).
        let exp_q_rows = (4 / tp) * 32;
        let exp_kv_rows = (2 / tp).max(1) * 32;
        assert_eq!(
            f0.tensor("layers.0.self_attn.qkvg_proj.weight_packed")
                .unwrap()
                .shape,
            vec![(2 * exp_q_rows + 2 * exp_kv_rows) as i64, 64]
        );
        assert_eq!(
            f0.tensor("layers.0.mlp.gate_up_proj.weight_packed")
                .unwrap()
                .shape,
            vec![(2 * 256 / tp) as i64, 64]
        );
        if tp > 1 {
            let f1 = OnecwFile::open(&out.0.join("rank1.1cw")).unwrap();
            assert!(
                f1.read_tensor_bytes("dflash2.fc.weight_packed")
                    .unwrap()
                    .is_none()
            );
        }
    }
}

#[test]
fn packs_bf16_to_fp16_and_bf16_dflash2_tp2() {
    let model = TempDir::new("bf16_m");
    let df = TempDir::new("bf16_df");
    write_synthetic_model(&model.0, false);
    write_synthetic_dflash2(&df.0, false);
    let out = TempDir::new("bf16_out_tp2");
    let sum = pack_muse_glimmer_to_onecw(
        &model.0,
        &out.0,
        &MuseGlimmerPackOptions {
            tp_size: 2,
            dflash2_dir: Some(df.0.clone()),
            prepack_qpn2: false,
            dedup_replicated: true,
            quant_int8_qpn8: false,
        },
    )
    .unwrap();
    assert!(sum.has_dflash2);
    let f0 = OnecwFile::open(&out.0.join("rank0.1cw")).unwrap();
    assert_eq!(f0.tensor("lm_head.weight").unwrap().dtype, "fp16");
    assert_eq!(f0.tensor("lm_head.weight").unwrap().shape, vec![128, 128]);
    assert_eq!(f0.tensor("dflash2.fc.weight").unwrap().dtype, "fp16");
    assert_eq!(
        f0.tensor("dflash2.layers.0.mlp.gate_up_proj.weight")
            .unwrap()
            .shape,
        vec![256, 128]
    );
}

fn f32_to_bf16_le(v: f32) -> [u8; 2] {
    ((v.to_bits() >> 16) as u16).to_le_bytes()
}

#[test]
fn int8_qpn8_quant_pack_roundtrip_sqnr_and_zero_row() {
    use super::int8::{dequant_int8_qpn8_to_f32, quant_pack_int8_qpn8_parts};
    use crate::gguf_dequant::{bf16_to_f32, f16_to_f32, f32_to_f16};
    use crate::source::SourceDtype;

    let (n0, n1, k) = (32usize, 32usize, 256usize);
    let mut part0_bf16 = Vec::with_capacity(n0 * k * 2);
    let mut part1_f16 = Vec::with_capacity(n1 * k * 2);
    let mut expected = Vec::with_capacity((n0 + n1) * k);

    for r in 0..n0 {
        for c in 0..k {
            // Row 0 is all zeros to verify zero-scale handling.
            let v = if r == 0 {
                0.0f32
            } else {
                let s = ((r * 37 + c * 13) as f32 * 0.17).sin();
                s * (0.25 + (r % 5) as f32 * 0.5)
            };
            let b = f32_to_bf16_le(v);
            part0_bf16.extend_from_slice(&b);
            expected.push(bf16_to_f32(u16::from_le_bytes(b)));
        }
    }
    for r in 0..n1 {
        for c in 0..k {
            let v = ((r * 19 + c * 7) as f32 * 0.11).cos() * 1.75;
            let h = f32_to_f16(v);
            part1_f16.extend_from_slice(&h.to_le_bytes());
            expected.push(f16_to_f32(h));
        }
    }

    let (codes, scales, total_n) = quant_pack_int8_qpn8_parts(
        &[
            (&part0_bf16, n0, SourceDtype::Bf16),
            (&part1_f16, n1, SourceDtype::F16),
        ],
        k,
    )
    .unwrap();
    assert_eq!(total_n, n0 + n1);
    assert_eq!(codes.len(), total_n * k);
    assert_eq!(scales.len(), (k / 128) * total_n * 2);

    let deq = dequant_int8_qpn8_to_f32(&codes, &scales, total_n, k).unwrap();
    assert!(deq[..k].iter().all(|&x| x == 0.0));

    let (mut sig, mut err, mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in expected.iter().zip(deq.iter()) {
        let (af, bf) = (f64::from(a), f64::from(b));
        sig += af * af;
        err += (af - bf) * (af - bf);
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    let sqnr_db = 10.0 * (sig / err.max(1e-30)).log10();
    let cos = dot / (na.sqrt() * nb.sqrt());
    assert!(sqnr_db > 45.0, "expected SQNR > 45 dB, got {sqnr_db:.2} dB");
    assert!(cos > 0.99998, "expected cos > 0.99998, got {cos:.8}");
}

#[test]
fn packs_bf16_muse_glimmer_to_int8_qpn8_tp2_and_rejects_nvfp4() {
    use super::int8::dequant_int8_qpn8_to_f32;
    use crate::gguf_dequant::bf16_to_f32;
    use onecat_ops::{OnecatDtype, OnecatQuantLayout};

    let (v, h, inter, hq, hkv, d, nl) = (200usize, 256usize, 512usize, 4usize, 2usize, 128usize, 2);
    let model = TempDir::new("int8_qpn8_m");
    let cfg = json!({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": v,
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": nl,
            "num_attention_heads": hq,
            "num_key_value_heads": hkv,
            "head_dim": d,
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 1.0,
            "output_multiplier": 0.25,
            "final_logit_softcapping": 20.0,
            "sliding_window": 2048,
            "rope_parameters": { "rope_theta": 500000.0 },
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 0],
            "tie_word_embeddings": false
        }
    });
    fs::write(
        model.0.join("config.json"),
        serde_json::to_vec(&cfg).unwrap(),
    )
    .unwrap();

    let make_bf16 = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * cols * 2);
        for i in 0..rows * cols {
            let val = ((i + seed * 17) as f32 * 0.031).sin() * 0.5;
            out.extend_from_slice(&f32_to_bf16_le(val));
        }
        out
    };
    let mut ts: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
        (
            "model.language_model.embed_tokens.weight".into(),
            "BF16",
            vec![v, h],
            make_bf16(v, h, 1),
        ),
        (
            "lm_head.weight".into(),
            "BF16",
            vec![v, h],
            make_bf16(v, h, 2),
        ),
        (
            "model.language_model.norm.weight".into(),
            "BF16",
            vec![h],
            make_bf16(1, h, 3),
        ),
    ];
    let mut ref_qkvg_rank0 = Vec::new();
    for i in 0..nl {
        let lp = format!("model.language_model.layers.{i}");
        for ln in [
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ] {
            ts.push((
                format!("{lp}.{ln}.weight"),
                "BF16",
                vec![h],
                make_bf16(1, h, 4 + i),
            ));
        }
        let q = make_bf16(hq * d, h, 10 + i);
        let g = make_bf16(hq * d, h, 20 + i);
        let k_w = make_bf16(hkv * d, h, 30 + i);
        let v_w = make_bf16(hkv * d, h, 40 + i);
        if i == 0 {
            for (buf, rows) in [
                (&q, hq * d / 2),
                (&g, hq * d / 2),
                (&k_w, hkv * d / 2),
                (&v_w, hkv * d / 2),
            ] {
                for ch in buf[..rows * h * 2].chunks_exact(2) {
                    ref_qkvg_rank0.push(bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
                }
            }
        }
        ts.push((
            format!("{lp}.self_attn.q_proj.weight"),
            "BF16",
            vec![hq * d, h],
            q,
        ));
        ts.push((
            format!("{lp}.self_attn.gate_proj.weight"),
            "BF16",
            vec![hq * d, h],
            g,
        ));
        ts.push((
            format!("{lp}.self_attn.k_proj.weight"),
            "BF16",
            vec![hkv * d, h],
            k_w,
        ));
        ts.push((
            format!("{lp}.self_attn.v_proj.weight"),
            "BF16",
            vec![hkv * d, h],
            v_w,
        ));
        ts.push((
            format!("{lp}.self_attn.o_proj.weight"),
            "BF16",
            vec![h, hq * d],
            make_bf16(h, hq * d, 50 + i),
        ));
        ts.push((
            format!("{lp}.mlp.gate_proj.weight"),
            "BF16",
            vec![inter, h],
            make_bf16(inter, h, 60 + i),
        ));
        ts.push((
            format!("{lp}.mlp.up_proj.weight"),
            "BF16",
            vec![inter, h],
            make_bf16(inter, h, 70 + i),
        ));
        ts.push((
            format!("{lp}.mlp.down_proj.weight"),
            "BF16",
            vec![h, inter],
            make_bf16(h, inter, 80 + i),
        ));
    }
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = ts
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.clone(), b.clone()))
        .collect();
    write_safetensors(&model.0.join("model.safetensors"), &refs);

    let out_fp16 = TempDir::new("int8_cmp_fp16");
    let sum_fp16 = pack_muse_glimmer_to_onecw(
        &model.0,
        &out_fp16.0,
        &MuseGlimmerPackOptions {
            tp_size: 2,
            dflash2_dir: None,
            prepack_qpn2: false,
            dedup_replicated: true,
            quant_int8_qpn8: false,
        },
    )
    .unwrap();
    let out_int8 = TempDir::new("int8_cmp_qpn8");
    let sum_int8 = pack_muse_glimmer_to_onecw(
        &model.0,
        &out_int8.0,
        &MuseGlimmerPackOptions {
            tp_size: 2,
            dflash2_dir: None,
            prepack_qpn2: false,
            dedup_replicated: true,
            quant_int8_qpn8: true,
        },
    )
    .unwrap();
    assert!(
        sum_int8.arena_bytes < sum_fp16.arena_bytes,
        "INT8-QPN8 arena {} should be smaller than FP16 arena {}",
        sum_int8.arena_bytes,
        sum_fp16.arena_bytes
    );

    let pack_meta: Value =
        serde_json::from_slice(&fs::read(out_int8.0.join("pack_meta.json")).unwrap()).unwrap();
    assert_eq!(pack_meta["is_int8_qpn8"], true);

    let f0 = OnecwFile::open(&out_int8.0.join("rank0.1cw")).unwrap();
    assert_eq!(f0.tensor("embed_tokens.weight").unwrap().dtype, "fp16");
    assert_eq!(f0.tensor("lm_head.weight").unwrap().dtype, "fp16");
    for (name, exp_n, exp_k) in [
        ("layers.0.self_attn.qkvg_proj", 768i64, 256i64),
        ("layers.0.self_attn.o_proj", 256, 256),
        ("layers.0.mlp.gate_up_proj", 512, 256),
        ("layers.0.mlp.down_proj", 256, 256),
    ] {
        let wt = f0.tensor(&format!("{name}.weight")).unwrap();
        assert_eq!(wt.dtype, "int8");
        assert_eq!(wt.layout, "int8_qpn8");
        assert_eq!(wt.parse_dtype().unwrap(), OnecatDtype::ONECAT_DTYPE_INT8);
        assert_eq!(
            wt.parse_layout().unwrap(),
            OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8
        );
        assert_eq!(wt.shape, vec![exp_n, exp_k]);
        let sc = f0.tensor(&format!("{name}.weight_scale")).unwrap();
        assert_eq!(sc.dtype, "fp16");
        assert_eq!(sc.layout, "row_major");
        assert_eq!(sc.shape, vec![exp_k / 128, exp_n]);
    }

    let qkvg_codes = f0
        .read_tensor_bytes("layers.0.self_attn.qkvg_proj.weight")
        .unwrap()
        .unwrap();
    let qkvg_scales = f0
        .read_tensor_bytes("layers.0.self_attn.qkvg_proj.weight_scale")
        .unwrap()
        .unwrap();
    let deq = dequant_int8_qpn8_to_f32(&qkvg_codes, &qkvg_scales, 768, 256).unwrap();
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in ref_qkvg_rank0.iter().zip(deq.iter()) {
        let (af, bf) = (f64::from(a), f64::from(b));
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    assert!(cos > 0.99998, "qkvg roundtrip cos={cos:.8}");

    // NVFP4 source must reject `--int8-qpn8`.
    let nvfp4_model = TempDir::new("int8_reject_nvfp4");
    write_synthetic_model(&nvfp4_model.0, true);
    let nvfp4_out = TempDir::new("int8_reject_nvfp4_out");
    let err = pack_muse_glimmer_to_onecw(
        &nvfp4_model.0,
        &nvfp4_out.0,
        &MuseGlimmerPackOptions {
            tp_size: 2,
            dflash2_dir: None,
            prepack_qpn2: true,
            dedup_replicated: true,
            quant_int8_qpn8: true,
        },
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("NVFP4"), "{err:#}");

    // Unaligned dense model (`q_local = 64 % 128 != 0` at TP2) must be rejected before writing.
    let unaligned_model = TempDir::new("int8_reject_unaligned");
    write_synthetic_model(&unaligned_model.0, false);
    let unaligned_out = TempDir::new("int8_reject_unaligned_out");
    let out_sub = unaligned_out.0.join("must_not_exist");
    let err = pack_muse_glimmer_to_onecw(
        &unaligned_model.0,
        &out_sub,
        &MuseGlimmerPackOptions {
            tp_size: 2,
            dflash2_dir: None,
            prepack_qpn2: false,
            dedup_replicated: true,
            quant_int8_qpn8: true,
        },
    )
    .unwrap_err();
    assert!(format!("{err:#}").contains("% 128 == 0"), "{err:#}");
    assert!(!out_sub.exists(), "must fail before creating output dir");
}
