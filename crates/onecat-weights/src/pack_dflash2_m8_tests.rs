// SPDX-License-Identifier: Apache-2.0
// The INT8 copies a DFlash2 pack carries, and which FP16 tensors it keeps next to them.

use std::fs;
use std::path::Path;

use serde_json::json;

use super::tests::{TmpGuard, bf16, decode_i32, write_st};
use super::*;
use crate::dflash2_int8::{
    M8_MAX_ROWS, M8_META_TENSOR, M8Meta, UNBOUNDED_DRAFT_ROWS, m8_names, quantize_m8,
};
use crate::onecw_writer::OnecwFile;

pub(super) const HIDDEN: usize = 128;
const INTER: usize = 128;
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 128;
const TAPS: usize = 3;
const LAYERS: usize = 2;
/// 4 * (hidden / conv group size): rows of the convolution projections.
const CONV_ROWS: usize = 32;

fn values(seed: u32, count: usize) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 2.0
        })
        .collect()
}

/// A drafter whose projections all have INT8 copies at tensor parallelism 1.
pub(super) fn write_drafter(dir: &Path) {
    fs::create_dir_all(dir).unwrap();
    let cfg = json!({
        "architectures": ["DFlash2DraftModel"],
        "num_hidden_layers": LAYERS,
        "hidden_size": HIDDEN,
        "intermediate_size": INTER,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "block_size": 8,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "sliding_window": 2048,
        "is_causal": false,
        "dflash_config": { "target_layer_ids": [5, 19, 33], "mask_token_id": 7 }
    });
    fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let mut seed = 1;
    let mut matrix = |name: String, shape: Vec<usize>| {
        seed += 1;
        let data = bf16(&values(seed, shape.iter().product()));
        (name, "BF16", shape, data)
    };
    let mut items = vec![
        matrix("fc.weight".into(), vec![HIDDEN, TAPS * HIDDEN]),
        matrix("hidden_norm.weight".into(), vec![HIDDEN]),
        matrix("norm.weight".into(), vec![HIDDEN]),
    ];
    for d in 0..LAYERS {
        let p = format!("layers.{d}");
        items.extend([
            matrix(format!("{p}.input_layernorm.weight"), vec![HIDDEN]),
            matrix(format!("{p}.post_attention_layernorm.weight"), vec![HIDDEN]),
            matrix(format!("{p}.self_attn.q_norm.weight"), vec![HEAD_DIM]),
            matrix(format!("{p}.self_attn.k_norm.weight"), vec![HEAD_DIM]),
            matrix(
                format!("{p}.attention_conv.base_kernel"),
                vec![2, 2, HIDDEN],
            ),
            matrix(
                format!("{p}.attention_conv.kernel_projection.weight"),
                vec![CONV_ROWS, HIDDEN],
            ),
            matrix(format!("{p}.mlp_conv.base_kernel"), vec![2, 2, HIDDEN]),
            matrix(
                format!("{p}.mlp_conv.kernel_projection.weight"),
                vec![CONV_ROWS, HIDDEN],
            ),
            matrix(
                format!("{p}.self_attn.q_proj.weight"),
                vec![HEADS * HEAD_DIM, HIDDEN],
            ),
            matrix(
                format!("{p}.self_attn.k_proj.weight"),
                vec![KV_HEADS * HEAD_DIM, HIDDEN],
            ),
            matrix(
                format!("{p}.self_attn.v_proj.weight"),
                vec![KV_HEADS * HEAD_DIM, HIDDEN],
            ),
            matrix(
                format!("{p}.self_attn.o_proj.weight"),
                vec![HIDDEN, HEADS * HEAD_DIM],
            ),
            matrix(format!("{p}.mlp.gate_proj.weight"), vec![INTER, HIDDEN]),
            matrix(format!("{p}.mlp.up_proj.weight"), vec![INTER, HIDDEN]),
            matrix(format!("{p}.mlp.down_proj.weight"), vec![HIDDEN, INTER]),
        ]);
    }
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = items
        .iter()
        .map(|(k, d, s, b)| (k.as_str(), *d, s.clone(), b.clone()))
        .collect();
    write_st(&dir.join("model.safetensors"), &refs);
}

fn pack(dir: &Path, out: &Path, tp: usize, max_rows: usize) -> Vec<OnecwFile> {
    fs::create_dir_all(out).unwrap();
    let mut writers: Vec<OnecwWriter> = (0..tp as u32)
        .map(|r| {
            OnecwWriter::create(
                out.join(format!("r{r}.1cw")),
                r,
                tp as u32,
                tp as u32,
                1,
                "dflash2",
                true,
                false,
            )
            .unwrap()
        })
        .collect();
    pack_dflash2_sidecar(dir, &mut writers, tp, max_rows).unwrap();
    for w in writers {
        w.finish().unwrap();
    }
    (0..tp)
        .map(|r| OnecwFile::open(&out.join(format!("r{r}.1cw"))).unwrap())
        .collect()
}

fn has_int8(file: &OnecwFile, prefix: &str) -> bool {
    let (codes, scales) = m8_names(prefix);
    file.tensor(&codes).is_some() && file.tensor(&scales).is_some()
}

fn layer(d: usize, rel: &str) -> String {
    format!("dflash2.layers.{d}.{rel}")
}

/// Every projection of the synthetic drafter has an INT8 copy at tp 1.
fn assert_all_int8(file: &OnecwFile) {
    assert!(has_int8(file, "dflash2.m8.fc"));
    assert!(has_int8(file, "dflash2.m8.all_ctx_kv"));
    for d in 0..LAYERS {
        for group in [
            "qkv",
            "kv_ctx",
            "o",
            "gate_up",
            "down",
            "attn_conv",
            "mlp_conv",
        ] {
            assert!(
                has_int8(file, &layer(d, &format!("m8.{group}"))),
                "layer {d} {group}"
            );
        }
    }
}

const DROPPABLE: [&str; 6] = [
    "self_attn.q_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_up_proj.weight",
    "mlp.down_proj.weight",
    "attention_conv.kernel_projection.weight",
    "mlp_conv.kernel_projection.weight",
];

#[test]
fn a_pack_for_few_rows_keeps_only_the_fp16_the_context_needs() {
    let tmp = TmpGuard::new("m8_bounded");
    write_drafter(&tmp.0.join("src"));
    let files = pack(&tmp.0.join("src"), &tmp.0.join("out"), 1, 8);
    let file = &files[0];
    assert_all_int8(file);
    for d in 0..LAYERS {
        for rel in DROPPABLE {
            assert!(
                file.tensor(&layer(d, rel)).is_none(),
                "layer {d} keeps {rel}"
            );
        }
        for rel in ["self_attn.k_proj.weight", "self_attn.v_proj.weight"] {
            assert!(
                file.tensor(&layer(d, rel)).is_some(),
                "layer {d} dropped {rel}"
            );
        }
    }
    assert!(file.tensor("dflash2.fc.weight").is_some());
    let meta = decode_i32(&file.read_tensor_bytes(M8_META_TENSOR).unwrap().unwrap());
    assert_eq!(
        M8Meta::decode(&meta).unwrap(),
        M8Meta {
            max_draft_rows: 8,
            o_scaled: true
        }
    );
}

#[test]
fn a_pack_for_more_rows_than_the_int8_kernel_serves_keeps_every_fp16_tensor() {
    for rows in [M8_MAX_ROWS + 1, UNBOUNDED_DRAFT_ROWS] {
        let tmp = TmpGuard::new("m8_unbounded");
        write_drafter(&tmp.0.join("src"));
        let files = pack(&tmp.0.join("src"), &tmp.0.join("out"), 1, rows);
        assert_all_int8(&files[0]);
        for d in 0..LAYERS {
            for rel in DROPPABLE {
                assert!(
                    files[0].tensor(&layer(d, rel)).is_some(),
                    "{rows} rows: no {rel}"
                );
            }
        }
        let meta = decode_i32(&files[0].read_tensor_bytes(M8_META_TENSOR).unwrap().unwrap());
        assert_eq!(M8Meta::decode(&meta).unwrap().max_draft_rows, rows);
    }
}

#[test]
fn the_int8_copies_are_the_quantised_fp16_tensors_of_the_same_pack() {
    let tmp = TmpGuard::new("m8_values");
    write_drafter(&tmp.0.join("src"));
    let files = pack(
        &tmp.0.join("src"),
        &tmp.0.join("out"),
        1,
        UNBOUNDED_DRAFT_ROWS,
    );
    let file = &files[0];
    let fp16 = |name: &str| file.read_tensor_bytes(name).unwrap().unwrap();
    let check = |prefix: &str, source: Vec<u8>, n: usize, k: usize| {
        let want = quantize_m8(&source, n, k).unwrap();
        let (codes, scales) = m8_names(prefix);
        assert!(
            file.read_tensor_bytes(&codes).unwrap().unwrap() == want.codes,
            "{codes}"
        );
        assert!(
            file.read_tensor_bytes(&scales).unwrap().unwrap() == want.scales,
            "{scales}"
        );
        assert_eq!(file.tensor(&codes).unwrap().shape, vec![n as i64, k as i64]);
        assert_eq!(
            file.tensor(&scales).unwrap().shape,
            vec![(k / 128) as i64, n as i64]
        );
    };
    check(
        "dflash2.m8.fc",
        fp16("dflash2.fc.weight"),
        HIDDEN,
        TAPS * HIDDEN,
    );
    let mut ctx = Vec::new();
    for d in 0..LAYERS {
        let q = fp16(&layer(d, "self_attn.q_proj.weight"));
        let k = fp16(&layer(d, "self_attn.k_proj.weight"));
        let v = fp16(&layer(d, "self_attn.v_proj.weight"));
        let kv = [k.clone(), v.clone()].concat();
        check(
            &layer(d, "m8.qkv"),
            [q, k, v].concat(),
            HEADS * HEAD_DIM + 2 * KV_HEADS * HEAD_DIM,
            HIDDEN,
        );
        check(
            &layer(d, "m8.kv_ctx"),
            kv.clone(),
            2 * KV_HEADS * HEAD_DIM,
            HIDDEN,
        );
        ctx.extend(kv);
        check(
            &layer(d, "m8.o"),
            fp16(&layer(d, "self_attn.o_proj.weight")),
            HIDDEN,
            HEADS * HEAD_DIM,
        );
        check(
            &layer(d, "m8.gate_up"),
            fp16(&layer(d, "mlp.gate_up_proj.weight")),
            2 * INTER,
            HIDDEN,
        );
        check(
            &layer(d, "m8.down"),
            fp16(&layer(d, "mlp.down_proj.weight")),
            HIDDEN,
            INTER,
        );
        check(
            &layer(d, "m8.attn_conv"),
            fp16(&layer(d, "attention_conv.kernel_projection.weight")),
            CONV_ROWS,
            HIDDEN,
        );
        check(
            &layer(d, "m8.mlp_conv"),
            fp16(&layer(d, "mlp_conv.kernel_projection.weight")),
            CONV_ROWS,
            HIDDEN,
        );
    }
    check(
        "dflash2.m8.all_ctx_kv",
        ctx,
        LAYERS * 2 * KV_HEADS * HEAD_DIM,
        HIDDEN,
    );
}

#[test]
fn a_projection_without_an_int8_copy_keeps_its_fp16_whatever_the_rows() {
    // At tp 2 the `down_proj` shard has K = 64: no whole scale block, so no INT8 copy.
    let tmp = TmpGuard::new("m8_tp2");
    write_drafter(&tmp.0.join("src"));
    let files = pack(&tmp.0.join("src"), &tmp.0.join("out"), 2, 8);
    for file in &files {
        for d in 0..LAYERS {
            assert!(!has_int8(file, &layer(d, "m8.down")));
            assert!(file.tensor(&layer(d, "mlp.down_proj.weight")).is_some());
            // The other shards have copies, so their FP16 goes: q/k/v are 3 x 128 rows of 128.
            for (group, rel) in [
                ("qkv", "self_attn.q_proj.weight"),
                ("o", "self_attn.o_proj.weight"),
                ("gate_up", "mlp.gate_up_proj.weight"),
            ] {
                assert!(has_int8(file, &layer(d, &format!("m8.{group}"))), "{group}");
                assert!(
                    file.tensor(&layer(d, rel)).is_none(),
                    "layer {d} keeps {rel}"
                );
            }
            assert_eq!(
                file.tensor(&layer(d, "m8.qkv.codes")).unwrap().shape,
                vec![3 * 128, 128]
            );
        }
    }
}

#[test]
fn the_meta_tensor_is_replicated_and_marks_the_pack() {
    let tmp = TmpGuard::new("m8_meta");
    write_drafter(&tmp.0.join("src"));
    let files = pack(&tmp.0.join("src"), &tmp.0.join("out"), 2, 8);
    assert!(files[0].tensor(M8_META_TENSOR).unwrap().replicated);
    assert!(files[1].tensor(M8_META_TENSOR).unwrap().replicated);
}
