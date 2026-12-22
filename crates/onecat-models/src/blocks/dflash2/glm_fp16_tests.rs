// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — The GLM-5.3-Flash drafter with the FP16 of its draft-row projections kept off
// the card (`draft_row.rs`): the engine that holds only their INT8 copies fills the same context KV
// and runs the same rounds, byte for byte, as the one that holds the FP16 too, and a GEMM that
// would need the FP16 fails by name.
//
// Needs the packed drafter, the target checkpoint and a card, as `glm_tests.rs` says; the card
// tests are `#[ignore]`d and fail when the environment is unset.

use std::path::Path;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, Session};
use onecat_plan::{DraftRowProjection, KvCodecKind, ModelFamily};
use onecat_weights::{LoadOptions, WeightArena};

use super::glm_tests::{
    CASES, Case, HIDDEN, Rig, env_paths, fill_context, host_config, load_pack, open_session,
    setup_rig, synthetic_taps, with_round,
};
use super::{DFlash2HostConfig, DFlash2Meta, DraftRowWeight, SharedDFlash2Engine};
use crate::glm5::test_support::download;

/// The FP16 tensors of the six draft-row projections of every layer: what the planner has the
/// loader keep in host RAM for a round of one sequence (`DrafterPlan::host_resident_tensors`, held
/// against the loader in `runner_draft_tests.rs`).
fn draft_row_tensors(meta: &DFlash2Meta) -> Vec<String> {
    (0..meta.num_layers)
        .flat_map(|layer| DraftRowProjection::ALL.map(|projection| projection.fp16_tensor(layer)))
        .collect()
}

/// The pack with the FP16 of its draft-row projections in host RAM.
fn load_lean(sess: &Session, dir: &Path, meta: &DFlash2Meta) -> Result<WeightArena> {
    let load = LoadOptions {
        strict_plan: false,
        host_resident: draft_row_tensors(meta),
        ..LoadOptions::default()
    };
    WeightArena::load_rank(sess, None, dir, 0, 1, &load)
}

pub(super) fn glm_host(k1: usize) -> DFlash2HostConfig {
    host_config(
        k1,
        KvCodecKind::Fp16,
        ModelFamily::Glm5Next.dflash2_mlp_down_row_scale_floor(),
    )
}

pub(super) fn bytes_of(sess: &Session, buffer: &DeviceBuffer, bytes: usize) -> Result<Vec<u8>> {
    download::<u8>(sess, DevicePtr::from_buf(buffer), bytes)
}

/// The rows of a round in every buffer a layer writes: the residual, the hidden rows, Q, the
/// attention's output, the FFN's gate/up and the row scales.
fn round_bytes(rig: &Rig<'_>, engine: &SharedDFlash2Engine, rows: usize) -> Result<Vec<Vec<u8>>> {
    ops_mem::stream_sync(rig.sess.compute_stream())?;
    let shared = &engine.shared;
    let q_dim = (shared.local_q_heads * shared.head_dim) as usize;
    let inter = shared.inter_local as usize;
    [
        (&engine.d_draft_residual, HIDDEN * 4),
        (&engine.d_draft_hidden, HIDDEN * 2),
        (&engine.d_draft_q, q_dim * 2),
        (&engine.d_draft_attn_out, q_dim * 2),
        (&engine.d_draft_gate_up, 2 * inter * 2),
        (&engine.d_draft_row_scales, 4),
    ]
    .into_iter()
    .map(|(buffer, row_bytes)| bytes_of(rig.sess, buffer, rows * row_bytes))
    .collect()
}

/// The round of `case` on `engine`: the buffers after the embedding and after every layer.
pub(super) fn run_round(
    rig: &Rig<'_>,
    engine: &mut SharedDFlash2Engine,
    case: &Case,
) -> Result<Vec<Vec<Vec<u8>>>> {
    with_round(rig, engine, case, |engine, pass| {
        engine.draft_embed(pass, DevicePtr::from_buf(&rig.embed))?;
        let mut steps = vec![round_bytes(rig, engine, case.k1)?];
        for layer in 0..rig.meta.num_layers {
            engine.draft_layer(pass, layer)?;
            steps.push(round_bytes(rig, engine, case.k1)?);
        }
        Ok(steps)
    })
}

/// Every byte of the context KV of every layer.
pub(super) fn context_kv(sess: &Session, engine: &SharedDFlash2Engine) -> Result<Vec<Vec<u8>>> {
    let shared = &engine.shared;
    shared
        .k_caches
        .iter()
        .chain(&shared.v_caches)
        .map(|cache| bytes_of(sess, cache, cache.len()))
        .collect()
}

/// With the FP16 of the draft-row projections in host RAM the engine holds only their INT8 copies
/// and gives the host copies up; the context KV and every buffer of every layer of the rounds of
/// `CASES` are those of the engine that holds the FP16 on the card.
#[test]
#[ignore = "needs GLM_DFLASH2_PACK_DIR and GLM_CHECKPOINT_DIR (packed GLM drafter and target checkpoint); run with --ignored"]
fn the_engine_without_the_fp16_runs_the_same_rounds_byte_for_byte() -> Result<()> {
    let (pack, checkpoint) = env_paths()?;
    let sess = open_session()?;
    let stream = sess.compute_stream();
    let (arena, meta) = load_pack(&sess, &pack)?;
    let rig = setup_rig(&sess, &arena, &meta, &checkpoint)?;
    let tensors = draft_row_tensors(&meta);
    for case in &CASES {
        let taps: Vec<Vec<u16>> = (0..meta.target_layer_ids.len())
            .map(|slot| synthetic_taps(case.ctx_len, slot, case.sigma))
            .collect();
        let mut full = SharedDFlash2Engine::init(&sess, &arena, &meta, glm_host(case.k1), stream)?;
        for layer in &full.shared.layers {
            assert!(matches!(layer.q_proj, DraftRowWeight::Stored(_)));
        }

        let mut lean_arena = load_lean(&sess, &pack, &meta)?;
        assert_eq!(
            arena.arena_bytes() - lean_arena.arena_bytes(),
            // Q and O (4096 x 4096), the two convolution projections (1024 x 4096) and the FFN's
            // gate/up and down (24576 x 4096 and 4096 x 12288) of five layers, FP16.
            5 * 2 * 4096 * (2 * 4096 + 2 * 1024 + 24576 + 12288)
        );
        let mut lean =
            SharedDFlash2Engine::init(&sess, &lean_arena, &meta, glm_host(case.k1), stream)?;
        assert_eq!(
            lean.release_int8_only_sources(&mut lean_arena, stream)?,
            tensors.len()
        );
        assert!(tensors.iter().all(|tensor| !lean_arena.has(tensor)));
        // Nothing is left to give up, and no second engine can be built from this arena.
        assert_eq!(
            lean.release_int8_only_sources(&mut lean_arena, stream)
                .unwrap_err()
                .to_string(),
            format!(
                "tensor '{}' is not host-resident and cannot be given up",
                tensors[0]
            )
        );
        let again = SharedDFlash2Engine::init(&sess, &lean_arena, &meta, glm_host(case.k1), stream);
        assert!(
            format!("{:#}", again.err().expect("the FP16 is gone")).contains("missing tensor"),
            "{}",
            case.name
        );

        fill_context(&rig, &full, &taps, case.ctx_len)?;
        fill_context(&rig, &lean, &taps, case.ctx_len)?;
        assert!(
            context_kv(&sess, &full)? == context_kv(&sess, &lean)?,
            "{}: context KV differs",
            case.name
        );
        let (with_fp16, without) = (
            run_round(&rig, &mut full, case)?,
            run_round(&rig, &mut lean, case)?,
        );
        assert_eq!(with_fp16.len(), meta.num_layers + 1);
        for (step, (a, b)) in with_fp16.iter().zip(&without).enumerate() {
            for (buffer, (a, b)) in a.iter().zip(b).enumerate() {
                assert!(
                    a == b,
                    "{}: buffer {buffer} differs after step {step}",
                    case.name
                );
            }
        }
        // The rounds did something: the layers change the residual.
        assert!(with_fp16[0][0] != with_fp16[meta.num_layers][0]);
    }
    Ok(())
}

/// The FP16 the loader kept in host RAM is the source of the INT8 copy and nothing else. An engine
/// whose rounds have more rows than that copy serves (six sequences: 48 rows, the convolution
/// projections' 1024 outputs serve 40) refuses the pack by the tensor's name.
#[test]
#[ignore = "needs GLM_DFLASH2_PACK_DIR and GLM_CHECKPOINT_DIR (packed GLM drafter and target checkpoint); run with --ignored"]
fn rounds_the_int8_copy_does_not_serve_refuse_a_pack_without_the_fp16() -> Result<()> {
    let (pack, _) = env_paths()?;
    let sess = open_session()?;
    let stream = sess.compute_stream();
    let (arena, meta) = load_pack(&sess, &pack)?;
    let lean_arena = load_lean(&sess, &pack, &meta)?;
    let six_sequences = DFlash2HostConfig {
        df_max_batch: 6,
        ..glm_host(8)
    };
    let refused =
        SharedDFlash2Engine::init(&sess, &lean_arena, &meta, six_sequences.clone(), stream);
    assert_eq!(
        format!("{:#}", refused.err().expect("48 rows need the FP16")),
        "'dflash2.layers.0.attention_conv.kernel_projection.weight' was kept in host RAM, but no \
         INT8 copy of it serves the rounds of up to 48 draft rows; the loader has to put it on the \
         card"
    );
    // The same rounds with the FP16 on the card are the engine's as before.
    let on_card = SharedDFlash2Engine::init(&sess, &arena, &meta, six_sequences, stream)?;
    for layer in &on_card.shared.layers {
        assert!(matches!(layer.attn_conv_proj, DraftRowWeight::Stored(_)));
    }

    // A GEMM of more rows than the copy serves on the engine that holds only the copy.
    let lean = SharedDFlash2Engine::init(&sess, &lean_arena, &meta, glm_host(8), stream)?;
    let layer = &lean.shared.layers[0];
    let gemm = layer.attn_conv_proj.forward(
        DraftRowProjection::AttnConv,
        layer.m8_attn_conv.as_ref(),
        &sess,
        DevicePtr::from_buf(&lean.d_draft_hidden),
        DeviceMutPtr::from_buf(&lean.d_draft_conv_delta),
        41,
        1.0,
        DeviceMutPtr::from_buf(&lean.d_draft_conv_delta),
        0,
        stream,
    );
    assert_eq!(
        gemm.unwrap_err().to_string(),
        "a GEMM of 41 draft rows needs the FP16 of AttnConv, of which the card holds only the \
         INT8 copy"
    );
    Ok(())
}

/// Without a card: what the engine holds of a projection decides whether its FP16 can be read.
#[test]
fn only_the_int8_copy_has_no_stored_weight_to_read() {
    let int8_only = DraftRowWeight::Int8Only;
    assert!(int8_only.is_dense_fp16());
    assert_eq!(
        int8_only
            .stored(DraftRowProjection::Down, 129)
            .unwrap_err()
            .to_string(),
        "a GEMM of 129 draft rows needs the FP16 of Down, of which the card holds only the INT8 \
         copy"
    );
}
