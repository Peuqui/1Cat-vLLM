// SPDX-License-Identifier: Apache-2.0
// Which Qwen4 configurations can run the prefill micro-batch split: the one predicate that decides the
// KV reserve and the split, with the reason the boot reports for a switch without effect.

use super::{plan_rank_split, split_blockers, split_reserve};
use crate::prefill_split::resolve_split_min_tokens;
use crate::prefill_split::tests::{prefill_step, with_image};

/// A Qwen4 rank places the images of a step itself, so such a step runs in one pass.
#[test]
fn a_qwen4_rank_keeps_a_step_with_images_whole() {
    assert!(plan_rank_split(&prefill_step(4096, 0), 2048, 2048).is_some());
    let input = with_image(prefill_step(4096, 0));
    assert!(plan_rank_split(&input, 2048, 2048).is_none());
}

/// Half B of a split chunk reads the PLE rows that `prepare_step` looked up for the whole chunk,
/// from row a on (`rows_from`): their n-gram context is the one of the unsplit pass. A second lookup
/// of B's tokens (what the partner did before) starts from the slot's context, which is the chunk's
/// end by then, so rows a and a+1 come out wrong. Needs a GPU:
/// `cargo test -p onecat-models -- --ignored half_b_reads_the_ple_rows`.
#[test]
#[ignore = "needs a GPU"]
fn half_b_reads_the_ple_rows_of_the_whole_chunk_lookup_from_row_a() {
    use std::sync::atomic::AtomicI64;

    use onecat_ops::mem::{self as ops_mem, MmapReadOnly};
    use onecat_ops::{DevicePtr, Session};

    use super::super::types::{PleScratch, PleShared, PleTable};
    use onecat_weights::LinearWeight;

    let (num_rows, row_dim, eos) = (512usize, 128usize, 151_645i64);
    let (hidden, hyper) = (16 * row_dim as i32, 64 * row_dim as i32);
    let path = std::env::temp_dir().join(format!("onecat_ple_split_{}.bin", std::process::id()));
    let bytes: Vec<u8> = (0..num_rows * row_dim).map(|i| (i % 251) as u8).collect();
    std::fs::write(&path, &bytes).unwrap();
    let mmap = std::sync::Arc::new(MmapReadOnly::open_random(&path).unwrap());
    let _ = std::fs::remove_file(&path);
    let sess = Session::new(0).unwrap();
    let stream = sess.compute_stream();
    let no_proj = || LinearWeight::Fp16 {
        weight: DevicePtr::null(),
        n: 1,
        k: 1,
    };
    let ple = PleShared {
        layer_idx: 1,
        key_proj: no_proj(),
        value_proj: no_proj(),
        m8_kv_proj: None,
        m8_kv_ns: [0, 0],
        norm_key: DevicePtr::null(),
        norm_query: DevicePtr::null(),
        norm_conv: DevicePtr::null(),
        conv_weight: DevicePtr::null(),
        conv_state: sess.alloc_zeroed(16, stream).unwrap(),
        conv_slot_bytes: 0,
        table: PleTable {
            mmap,
            num_rows,
            row_dim,
            eos_token_id: eos,
            multipliers: [1_000_003, 1_000_033, 1_000_037],
            head_offsets: std::array::from_fn(|h| (h as i64) * 32),
            head_vocab_sizes: [32i64; 16],
            fp8_lut: std::array::from_fn(|i| (i as u16).wrapping_mul(97) | 1),
        },
        ngram_ctx: vec![[AtomicI64::new(eos), AtomicI64::new(eos)]],
    };
    let (n, a) = (40usize, 20usize);
    let tokens: Vec<i32> = (0..n as i32).map(|t| 1000 + 37 * t).collect();
    let row_elems = 16 * row_dim;
    let lookup = |toks: &[i32]| {
        let mut scratch = PleScratch::alloc(&sess, hidden, hyper, n, stream).unwrap();
        let qsl = [0, toks.len() as i32];
        ple.prepare_batch_embeddings(
            &mut scratch,
            toks,
            &qsl,
            &[0],
            None,
            1,
            toks.len(),
            stream,
            stream,
            false,
        )
        .unwrap();
        scratch
    };
    let read_rows = |src: DevicePtr, rows: usize| {
        let mut out = vec![0u16; rows * row_elems];
        ops_mem::memcpy_d2h_slice_async(&mut out, src, stream).unwrap();
        ops_mem::stream_sync(stream).unwrap();
        out
    };

    // The split: one lookup of the whole chunk, half B reads from row a.
    let chunk = lookup(&tokens);
    let half_b = read_rows(chunk.rows_from(a, hidden, hyper).0, n - a);
    // Reference: B's tokens looked up from the n-gram context of row a in the unsplit pass.
    let end_of_chunk = ple.ctx_at(0);
    ple.set_ctx(0, [i64::from(tokens[a - 2]), i64::from(tokens[a - 1])]);
    let reference = read_rows(DevicePtr::from_buf(&lookup(&tokens[a..]).d_emb), n - a);
    assert!(half_b == reference, "half B must read the unsplit rows");

    // The old way: B looked its tokens up again from the slot, whose context is the chunk's end.
    ple.set_ctx(0, end_of_chunk);
    let second_lookup = read_rows(DevicePtr::from_buf(&lookup(&tokens[a..]).d_emb), n - a);
    let differs: Vec<bool> = (0..n - a)
        .map(|r| {
            let rows = r * row_elems..(r + 1) * row_elems;
            second_lookup[rows.clone()] != reference[rows]
        })
        .collect();
    assert!(differs[0] && differs[1], "rows a and a+1 must differ");
    assert!(
        differs[2..].iter().all(|d| !d),
        "only rows a and a+1 differ"
    );
}

#[test]
fn the_split_reserve_counts_the_copy_path_stage_of_both_communicators() {
    let cfg = onecat_plan::ModelConfig::from_json_value(&serde_json::json!({
        "architectures": ["Qwen4MoeForCausalLM"],
        "model_type": "qwen4_moe",
        "vocab_size": 248320,
        "hidden_size": 2048,
        "intermediate_size": 512,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "num_experts": 256,
        "num_experts_per_tok": 8
    }))
    .expect("qwen4 config");
    // 4096-row chunks on TP2: halves of at most 2112 rows; each of the two communicators stages
    // 2 copies of 2112 x 2048 FP16 values on the card.
    let lane = onecat_plan::lane::estimate_qwen4_lane_reserve_bytes(2, &cfg, 2112, true);
    assert_eq!(
        split_reserve(2048, 2, &cfg, 4096) - lane,
        2 * 2 * 2112 * 2048 * 2
    );
}

#[test]
fn the_split_runs_on_tensor_parallel_hyper_connection_models_without_dflash2() {
    assert!(split_blockers(2, true, false, false, false).is_empty());
    assert_eq!(
        resolve_split_min_tokens(
            2048,
            "Qwen4-MoE",
            &split_blockers(2, true, false, false, false)
        )
        .unwrap(),
        2048
    );
}

#[test]
fn each_blocker_is_named_and_aborts_a_switch_that_is_on() {
    for (blockers, reason) in [
        (
            split_blockers(1, true, false, false, false),
            "tensor parallel size is 1",
        ),
        (
            split_blockers(2, false, false, false, false),
            "no hyper-connection layers",
        ),
        (
            split_blockers(2, true, true, false, false),
            "DFlash2 speculation is active",
        ),
        (
            split_blockers(2, true, false, true, false),
            "active-sparse tiered host KV is on",
        ),
        (
            split_blockers(2, true, false, false, true),
            "the QSA index is sharded",
        ),
    ] {
        assert_eq!(blockers.len(), 1, "{reason}");
        let err = resolve_split_min_tokens(2048, "Qwen4-MoE", &blockers)
            .unwrap_err()
            .to_string();
        assert!(err.contains(reason), "{err}");
        // The switch off never fails, whatever the configuration.
        assert_eq!(
            resolve_split_min_tokens(0, "Qwen4-MoE", &blockers).unwrap(),
            0
        );
    }
}
