// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU test of the GLM-5.3-Flash KDA block against an independent CPU reference.
//
// Set `GLM_CHECKPOINT_DIR` (the HF checkpoint, for `config.json`) and `GLM5_TEST_KDA_PACK_DIR` (a
// directory that holds, or receives, the `1,1,43` stage-0 pack with KDA layer 0); `GLM5_TEST_GPU`
// picks the device (default 0). The tests against the checkpoint are `#[ignore]`d.
//
// Two sequences run through several steps, so the convolution history and the delta-rule state are
// carried across calls, and the slots are not the first ones. `kda_layer_matches_the_cpu_reference`
// stays below 64 tokens per step (the recurrent kernel);
// `kda_layer_chunked_prefill_matches_the_cpu_reference` mixes steps of both kernels, and pins which
// kernels each step takes (on a library without the chunk kernel: the recurrent one throughout).

use std::path::Path;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatDtype};
use onecat_plan::fixtures::glm_config;
use onecat_plan::{GlmTpDims, ModelConfig, test_env};
use onecat_weights::{LoadOptions, WeightArena};

use super::kda::KdaRecurrence;
use super::kda_reference::{Reference, SequenceState};
use super::spec_state::KdaReplayRows;
use super::test_support::{
    Gpu, activations, checkpoint, download, ensure_pack, f16_to_f32, f16s, f32s, kda_state,
    load_reference_rank, rel_rms, session, tp_pack, upload,
};
use super::{
    Glm5Exec, Glm5HcSpec, Glm5KdaBatch, Glm5KdaLayer, Glm5KdaReplay, Glm5KdaScratch, Glm5KdaSpec,
    Glm5KdaState, Glm5MoeSpec, Glm5Workspace,
};
use crate::blocks::HybridGdnPool;

const LAYER: usize = 0;
const SPLIT: &str = "1,1,43";

/// One step of two sequences: tokens of each, and the kernel the step must take.
type Step = ([usize; 2], KdaRecurrence);

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_KDA_PACK_DIR: the GLM-5.3-Flash checkpoint and its stage 0 pack (1,1,43, made on demand)"]
fn kda_layer_matches_the_cpu_reference() -> Result<()> {
    use KdaRecurrence::Recurrent;
    check_against_reference(&[
        ([20, 3], Recurrent),
        ([1, 1], Recurrent),
        ([3, 2], Recurrent),
    ])
}

/// Prefill of 534 and 70 tokens (eight chunks and 22 tokens behind them; the second sequence has a
/// single chunk and is the recurrent kernel's alone), a decode token each, 100 and 64 tokens (no
/// sequence of two chunks) and 130 and 3 tokens (a mixed step below eight chunks): the recurrent
/// kernel alone. Then 130 and 128 tokens (the chunk kernel resumes from the state the other kernel
/// left), then 128 tokens each (nothing is left for the recurrent kernel).
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_KDA_PACK_DIR: the GLM-5.3-Flash checkpoint and its stage 0 pack (1,1,43, made on demand)"]
fn kda_layer_chunked_prefill_matches_the_cpu_reference() -> Result<()> {
    use KdaRecurrence::{Chunked, ChunkedThenRecurrent, Recurrent};
    check_against_reference(&[
        ([534, 70], ChunkedThenRecurrent),
        ([1, 1], Recurrent),
        ([100, 64], Recurrent),
        ([130, 3], Recurrent),
        ([130, 128], ChunkedThenRecurrent),
        ([128, 128], Chunked),
    ])
}

/// One rank of a stage of two cards runs the KDA block alone (no collective), with half of the
/// heads: its output is the partial sum of the rank, and the CPU reference of the rank's slices must
/// match it, through the recurrent and the chunk kernel.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the GLM-5.3-Flash checkpoint and the width-two stage 0 pack (1,1,43, made on demand)"]
fn kda_rank_of_two_cards_matches_the_cpu_reference() -> Result<()> {
    use KdaRecurrence::{ChunkedThenRecurrent, Recurrent};
    let checkpoint = checkpoint()?;
    let pack_dir = tp_pack(&checkpoint, SPLIT, 0, 2)?;
    for rank in 0..2 {
        check_rank_against_reference(
            &checkpoint,
            &pack_dir,
            2,
            rank,
            &[
                ([20, 3], Recurrent),
                ([534, 70], ChunkedThenRecurrent),
                ([1, 1], Recurrent),
            ],
        )?;
    }
    Ok(())
}

/// The gate projections run while the workspace holds other buffers, so a pack that does not store
/// them as FP16 is refused.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_KDA_PACK_DIR: the GLM-5.3-Flash checkpoint and its stage 0 pack (1,1,43, made on demand)"]
fn a_gate_projection_that_is_not_fp16_is_not_bound() -> Result<()> {
    let checkpoint = checkpoint()?;
    let pack_dir = test_env::require_path("GLM5_TEST_KDA_PACK_DIR")?;
    ensure_pack(&checkpoint, &pack_dir, SPLIT, 0)?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5KdaSpec::from_model_config(&cfg, &GlmTpDims::new(&cfg, 1)?);
    let sess = session()?;
    let load = LoadOptions {
        strict_plan: false,
        ..LoadOptions::default()
    };
    let mut arena = WeightArena::load_rank(&sess, None, &pack_dir, 0, 1, &load)?;
    for name in ["in_proj_bfg_a", "f_b_proj", "g_b_proj"] {
        let name = format!("layers.{LAYER}.self_attn.{name}.weight");
        let tensor = arena
            .tensors
            .get_mut(&name)
            .expect("tensor of the KDA layer");
        // Same shape and width as FP16, so only the dtype tells them apart.
        let stored = std::mem::replace(&mut tensor.dtype, OnecatDtype::ONECAT_DTYPE_BF16);
        let err = Glm5KdaLayer::resolve(&arena, &spec, LAYER)
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(
            err.contains("expected ONECAT_DTYPE_FP16"),
            "'{name}' must be refused: '{err}'"
        );
        arena.tensors.get_mut(&name).expect("still there").dtype = stored;
    }
    Glm5KdaLayer::resolve(&arena, &spec, LAYER)?;
    Ok(())
}

/// The token offsets of sequences of `lens` tokens.
fn offsets_of(lens: &[i32]) -> Vec<i32> {
    let mut offsets = vec![0i32];
    for &len in lens {
        offsets.push(offsets[offsets.len() - 1] + len);
    }
    offsets
}

/// What the chunk kernel takes of a step of sequences of `lens` tokens, as a runner counts it.
fn chunk_count(lens: &[i32]) -> Result<ops_ssm::KdaChunkCount> {
    ops_ssm::kda_chunk_count(&offsets_of(lens), lens.len() as i32)
}

/// Which kernels a step takes. The chunk kernel runs where the count of the step has a chunk for
/// it, that is where a sequence has two full chunks and, next to a shorter sequence, the longest
/// one has eight, and the recurrent kernel follows it where a token lies outside those chunks:
/// neither is launched for nothing. Decode steps and steps of short sequences stay on the recurrent kernel
/// alone, and so does every step with replay rows (a verify or its flush), every step without a
/// count and every step of a library without the chunk kernel, whatever its length.
#[test]
fn kda_recurrence_follows_the_chunk_count_and_the_replay() -> Result<()> {
    use KdaRecurrence::{Chunked, ChunkedThenRecurrent, Recurrent};
    let step = |lens: &[i32],
                chunks: ops_ssm::KdaChunkCount,
                replay: Option<KdaReplayRows>,
                available: bool| {
        KdaRecurrence::for_step(
            &Glm5KdaBatch {
                state_slots: DevicePtr::null(),
                query_start_loc: DevicePtr::null(),
                num_seqs: lens.len() as i32,
                num_tokens: lens.iter().sum(),
                chunks,
                replay,
            },
            available,
        )
    };
    let many = |len: i32| vec![len; 64];
    let mut among_decodes = vec![1i32; 32];
    among_decodes[0] = 1000;
    for (lens, counted, expected) in [
        (vec![1], (0, 0), Recurrent),
        (vec![64], (0, 0), Recurrent),
        (vec![127], (0, 0), Recurrent),
        (vec![128], (1, 2), Chunked),
        (vec![129], (1, 2), ChunkedThenRecurrent),
        (vec![4096], (1, 64), Chunked),
        (vec![4097], (1, 64), ChunkedThenRecurrent),
        // Two sequences: none of two chunks, both of two, one of three and one of one, one of
        // two and a short one, and two of a whole number of chunks that differ.
        (vec![127, 127], (0, 0), Recurrent),
        (vec![128, 128], (2, 4), Chunked),
        (vec![192, 64], (0, 0), Recurrent),
        (vec![128, 92], (0, 0), Recurrent),
        (vec![511, 1], (0, 0), Recurrent),
        (vec![512, 1], (1, 8), ChunkedThenRecurrent),
        (vec![511], (1, 7), ChunkedThenRecurrent),
        (vec![128, 0], (1, 2), Chunked),
        (vec![128, 192], (2, 5), Chunked),
        (vec![1984, 64], (1, 31), ChunkedThenRecurrent),
        // Many sequences: a decode step, single chunks with tokens behind them, two chunks each,
        // a long prefill among decode tokens, and no sequence at all.
        (many(1), (0, 0), Recurrent),
        (many(127), (0, 0), Recurrent),
        (many(128), (64, 128), Chunked),
        (among_decodes, (1, 15), ChunkedThenRecurrent),
        (Vec::new(), (0, 0), Recurrent),
    ] {
        let chunks = chunk_count(&lens)?;
        assert_eq!((chunks.seqs, chunks.chunks), counted, "{lens:?}");
        assert_eq!(step(&lens, chunks, None, true), expected, "{lens:?}");
        assert_eq!(
            step(&lens, chunks, None, false),
            Recurrent,
            "{lens:?} without the chunk kernel"
        );
        assert_eq!(
            step(&lens, ops_ssm::KdaChunkCount::default(), None, true),
            Recurrent,
            "{lens:?} without a count"
        );
    }
    let rows = KdaReplayRows {
        lens: DevicePtr::null(),
        sides: DevicePtr::null(),
        tokens: 64,
    };
    let verify = [128, 128];
    assert_eq!(
        step(&verify, chunk_count(&verify)?, Some(rows), true),
        Recurrent
    );
    assert_eq!(
        step(&[0, 0], chunk_count(&[0, 0])?, Some(rows), true),
        Recurrent
    );
    Ok(())
}

/// The block specs carry the numbers `config.json` names: the floor of the KDA decay gate, the mHC
/// epsilon and iterations, and the scale of the routed experts.
#[test]
fn the_block_specs_take_their_numbers_from_the_config() -> Result<()> {
    let cfg = glm_config()?;
    let tp = GlmTpDims::new(&cfg, 1)?;
    assert_eq!(
        Glm5KdaSpec::from_model_config(&cfg, &tp).gate_lower_bound,
        -5.0
    );
    let hc = Glm5HcSpec::from_model_config(&cfg);
    assert_eq!((hc.hc_eps, hc.sinkhorn_iters), (1e-6, 20));
    assert_eq!(
        Glm5MoeSpec::from_model_config(&cfg, &tp).routed_scaling_factor,
        2.5
    );
    Ok(())
}

/// The count and the workspace size are the library's and agree on the shortest sequence the
/// chunk kernel takes: no workspace and no chunk below it, both from there on. A table that is
/// too short for its sequences is refused before the library reads it.
#[test]
fn the_chunk_count_is_the_librarys() -> Result<()> {
    let shortest = (1..=1024)
        .find(|&tokens| ops_ssm::kda_chunk_workspace_bytes(tokens, 64, 1) > 0)
        .expect("a sequence of 1024 tokens has a workspace");
    assert_eq!(shortest % ops_ssm::KDA_CHUNK_TOKENS, 0);
    assert_eq!(
        chunk_count(&[shortest - 1])?,
        ops_ssm::KdaChunkCount::default()
    );
    let counted = chunk_count(&[shortest])?;
    assert_eq!(
        (counted.seqs, counted.chunks),
        (1, shortest / ops_ssm::KDA_CHUNK_TOKENS)
    );
    assert_eq!(counted.rest_tokens(shortest), 0);
    assert_eq!(
        chunk_count(&[8 * shortest + 5, 7])?.rest_tokens(8 * shortest + 12),
        12
    );
    assert!(ops_ssm::kda_chunk_count(&[0, 200], 2).is_err());
    assert!(ops_ssm::kda_chunk_count(&[0, 200], -1).is_err());
    assert!(ops_ssm::kda_chunk_count(&[0, 200, 100], 2).is_err());
    assert_eq!(
        ops_ssm::kda_chunk_count(&[], 0)?,
        ops_ssm::KdaChunkCount::default()
    );
    Ok(())
}

fn check_against_reference(steps: &[Step]) -> Result<()> {
    let checkpoint = checkpoint()?;
    let pack_dir = test_env::require_path("GLM5_TEST_KDA_PACK_DIR")?;
    ensure_pack(&checkpoint, &pack_dir, SPLIT, 0)?;
    check_rank_against_reference(&checkpoint, &pack_dir, 1, 0, steps)
}

/// The block of rank `rank` of a stage of `width` cards, whose pack is in `pack_dir`, against the
/// reference computed from that rank's slices; `width` 1 is the whole block.
fn check_rank_against_reference(
    checkpoint: &Path,
    pack_dir: &Path,
    width: usize,
    rank: usize,
    steps: &[Step],
) -> Result<()> {
    let cfg = ModelConfig::from_model_dir(checkpoint)?;
    let spec = Glm5KdaSpec::from_model_config(&cfg, &GlmTpDims::new(&cfg, width)?);
    assert_eq!(
        (
            spec.hidden_size,
            spec.num_heads,
            spec.head_dim,
            spec.conv_width
        ),
        (4096, (64 / width) as i32, 128, 4)
    );
    assert_eq!(spec.gate_lower_bound, -5.0);

    let sess = session()?;
    let stream = sess.compute_stream();
    let load = LoadOptions {
        strict_plan: false,
        ..LoadOptions::default()
    };
    let arena = WeightArena::load_rank(&sess, None, pack_dir, rank, width, &load)?;
    let reference_arena = load_reference_rank(&sess, None, pack_dir, rank, width)?;
    let gpu = Gpu {
        sess: &sess,
        arena: &reference_arena,
    };

    let layer = Glm5KdaLayer::resolve(&arena, &spec, LAYER)?;
    let reference = Reference::load(&gpu, &spec, &format!("layers.{LAYER}.self_attn"))?;
    let max_tokens = steps
        .iter()
        .map(|(counts, _)| counts.iter().sum::<usize>())
        .max()
        .unwrap_or(0) as i32;
    let scratch = Glm5KdaScratch::new(&sess, &spec, max_tokens)?;
    let workspace = Glm5Workspace::new(&sess)?;
    let (_pool, state) = kda_state(&sess, &spec, 3, stream)?;
    let hidden = spec.hidden_size as usize;

    // (sequence, state slot, token counts per step); sequence B starts after A's rows.
    const SLOTS: [i32; 2] = [0, 2];
    let total: [usize; 2] = [0, 1].map(|s| steps.iter().map(|(counts, _)| counts[s]).sum());
    let all = activations(total[0] + total[1], hidden);
    let rows = |sequence: usize, from: usize, count: usize| -> Vec<u16> {
        let base = if sequence == 0 { 0 } else { total[0] };
        all[(base + from) * hidden..(base + from + count) * hidden].to_vec()
    };
    let mut states = [SequenceState::new(&spec), SequenceState::new(&spec)];
    let mut consumed = [0usize; 2];
    let slots = upload(&sess, &SLOTS)?;

    // The chunk kernel's workspace starts zeroed: its first value (a gate sum, never 0) shows that
    // a step ran the chunk kernel, and a recurrent step leaves it alone. A scratch for steps below
    // one chunk has no such workspace.
    let probe = scratch.chunk.len().min(512);
    ops_mem::memset_async(scratch.chunk.mut_ptr(), 0, scratch.chunk.len(), stream)?;
    let chunk_available = ops_ssm::kda_chunk_prefill_available();
    let mut chunk_ran = false;
    for (step, (counts, expected_kernel)) in steps.iter().enumerate() {
        let mut host_x = Vec::new();
        let mut offsets = vec![0i32];
        for (sequence, &count) in counts.iter().enumerate() {
            host_x.extend(rows(sequence, consumed[sequence], count));
            offsets.push(offsets[sequence] + count as i32);
        }
        let tokens = host_x.len() / hidden;
        let x_buf = upload(&sess, &host_x)?;
        let offsets_buf = upload(&sess, &offsets)?;
        let out_buf = sess.alloc_buffer(tokens * hidden * 2)?;
        let batch = Glm5KdaBatch {
            state_slots: DevicePtr::from_buf(&slots),
            query_start_loc: DevicePtr::from_buf(&offsets_buf),
            num_seqs: 2,
            num_tokens: tokens as i32,
            chunks: ops_ssm::kda_chunk_count(&offsets, 2)?,
            replay: None,
        };
        let kernel = KdaRecurrence::for_step(&batch, chunk_available);
        if chunk_available {
            assert_eq!(kernel, *expected_kernel, "step {step}");
        } else {
            assert_eq!(kernel, KdaRecurrence::Recurrent, "step {step}");
        }
        layer.forward(
            &Glm5Exec {
                sess: &sess,
                workspace: &workspace,
                stream,
            },
            &scratch,
            &state,
            &batch,
            DevicePtr::from_buf(&x_buf),
            DeviceMutPtr::from_buf(&out_buf),
        )?;
        ops_mem::stream_sync(stream)?;
        chunk_ran |= kernel != KdaRecurrence::Recurrent;
        let first_gate_sums = gpu.copy_out(scratch.chunk.ptr(), probe)?;
        assert_eq!(
            first_gate_sums.iter().any(|&byte| byte != 0),
            chunk_ran,
            "step {step}: the chunk workspace shows the wrong kernel ran"
        );
        let gpu_out = f16s(&gpu.copy_out(DevicePtr::from_buf(&out_buf), tokens * hidden * 2)?);

        let mut expected = Vec::with_capacity(tokens * hidden);
        for (sequence, &count) in counts.iter().enumerate() {
            for row in
                host_x[offsets[sequence] as usize * hidden..][..count * hidden].chunks(hidden)
            {
                let x: Vec<f32> = row.iter().map(|&b| f16_to_f32(b)).collect();
                expected.extend(reference.token(&x, &mut states[sequence]));
            }
            consumed[sequence] += count;
        }

        let rms = (expected.iter().map(|v| v * v).sum::<f32>() / expected.len() as f32).sqrt();
        let rel = rel_rms(&gpu_out, &expected);
        let max_err = gpu_out
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!(
            "width {width} rank {rank}, step {step} ({tokens} tokens): reference rms {rms:.4}, relative error {rel:.5}, max {max_err:.4}"
        );
        assert!(rms > 1e-3, "reference output is degenerate");
        assert!(
            rel < 2e-2,
            "step {step}: relative rms error {rel} too large"
        );
    }
    Ok(())
}

/// A spec whose convolution has no tap sizes an empty history (the pool's formula) instead of
/// underflowing, and binding a layer of it is refused: `Glm5KdaLayer::resolve` starts with the
/// check tested here, as it does for a block without heads or head width.
#[test]
fn a_convolution_without_taps_has_no_history_and_is_not_bound() {
    let spec = Glm5KdaSpec {
        hidden_size: 64,
        num_heads: 2,
        head_dim: 4,
        conv_width: 0,
        gate_lower_bound: 0.0,
        rms_eps: 1e-6,
    };
    assert_eq!(spec.conv_slot_bytes(), 0);
    let err = spec.check(7).unwrap_err().to_string();
    assert!(err.contains("layer 7") && err.contains("0 taps"), "{err}");

    let bound = Glm5KdaSpec {
        conv_width: 4,
        ..spec
    };
    bound.check(7).unwrap();
    for broken in [
        Glm5KdaSpec {
            num_heads: 0,
            ..bound
        },
        Glm5KdaSpec {
            head_dim: 0,
            ..bound
        },
    ] {
        assert!(broken.check(7).is_err(), "{broken:?}");
    }
}

/// Verify steps through the layer itself, with partly and wholly rejected drafts, then a flush and a
/// plain step: the state of every slot is that of a run which saw only the accepted tokens, so no
/// rejected token left a trace in the convolution history or the delta-rule matrices. The two runs
/// project different numbers of rows per step, so they are compared within the noise of the
/// projections, not bit for bit (the bits of the two kernels: `kda_spec_tests`).
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_KDA_PACK_DIR: the GLM-5.3-Flash checkpoint and its stage 0 pack (1,1,43, made on demand)"]
fn kda_layer_rejected_drafts_leave_no_trace_in_the_state() -> Result<()> {
    const SLOTS: [i32; 2] = [0, 2];
    const POOL_SLOTS: usize = 3;
    const CAPACITY: i32 = 7;
    /// Tokens each sequence verifies, and the accept index of each (`-1`: all rejected).
    const ROUNDS: [(i32, [i32; 2]); 3] = [(4, [1, -1]), (7, [-1, 3]), (2, [1, 1])];
    const TOLERANCE: f32 = 5e-3;

    let checkpoint = checkpoint()?;
    let pack_dir = test_env::require_path("GLM5_TEST_KDA_PACK_DIR")?;
    ensure_pack(&checkpoint, &pack_dir, SPLIT, 0)?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5KdaSpec::from_model_config(&cfg, &GlmTpDims::new(&cfg, 1)?);
    let sess = session()?;
    let stream = sess.compute_stream();
    let load = LoadOptions {
        strict_plan: false,
        ..LoadOptions::default()
    };
    let arena = WeightArena::load_rank(&sess, None, &pack_dir, 0, 1, &load)?;
    let layer = Glm5KdaLayer::resolve(&arena, &spec, LAYER)?;
    let hidden = spec.hidden_size as usize;
    let max_tokens = 2 * CAPACITY;
    let scratch = Glm5KdaScratch::new(&sess, &spec, max_tokens)?;
    let workspace = Glm5Workspace::new(&sess)?;
    let exec = Glm5Exec {
        sess: &sess,
        workspace: &workspace,
        stream,
    };

    // `drafted` runs verify steps, `plain` only ever sees the accepted tokens.
    let (drafted_pool, mut drafted) = kda_state(&sess, &spec, POOL_SLOTS, stream)?;
    let (plain_pool, plain) = kda_state(&sess, &spec, POOL_SLOTS, stream)?;
    let mut replay =
        Glm5KdaReplay::new(&sess, &spec, 1, POOL_SLOTS, CAPACITY, SLOTS.len(), stream)?;
    drafted.set_replay(replay.layer(0)?);

    // One step: the rows of the sequences that have some, on their slots; returns the outputs.
    let step = |state: &Glm5KdaState,
                seqs: &[(i32, &[u16])],
                rows: Option<KdaReplayRows>|
     -> Result<Vec<f32>> {
        let slots: Vec<i32> = seqs.iter().map(|&(slot, _)| slot).collect();
        let lens: Vec<i32> = seqs
            .iter()
            .map(|(_, x)| (x.len() / hidden) as i32)
            .collect();
        let offsets = offsets_of(&lens);
        let host_x: Vec<u16> = seqs.iter().flat_map(|(_, x)| x.iter().copied()).collect();
        let tokens = host_x.len() / hidden;
        let (slots, offsets_buf) = (upload(&sess, &slots)?, upload(&sess, &offsets)?);
        let x = upload(&sess, &host_x)?;
        let out = sess.alloc_buffer(tokens * hidden * 2)?;
        let batch = Glm5KdaBatch {
            state_slots: DevicePtr::from_buf(&slots),
            query_start_loc: DevicePtr::from_buf(&offsets_buf),
            num_seqs: seqs.len() as i32,
            num_tokens: tokens as i32,
            chunks: ops_ssm::KdaChunkCount::default(),
            replay: rows,
        };
        layer.forward(
            &exec,
            &scratch,
            state,
            &batch,
            DevicePtr::from_buf(&x),
            DeviceMutPtr::from_buf(&out),
        )?;
        ops_mem::stream_sync(stream)?;
        Ok(f16s(&download::<u8>(
            &sess,
            DevicePtr::from_buf(&out),
            tokens * hidden * 2,
        )?))
    };

    let mut taken = 0usize;
    let mut inputs = |tokens: usize| -> Vec<u16> {
        taken += tokens;
        activations(taken, hidden)[(taken - tokens) * hidden..].to_vec()
    };
    let warm = [inputs(5), inputs(3)];
    for state in [&drafted, &plain] {
        step(state, &[(SLOTS[0], &warm[0]), (SLOTS[1], &warm[1])], None)?;
    }
    for (round, (tokens, accept)) in ROUNDS.into_iter().enumerate() {
        let n = tokens as usize;
        let drafts = [inputs(n), inputs(n)];
        let rows = replay.begin_verify(&SLOTS, tokens, stream)?;
        let got = step(
            &drafted,
            &[(SLOTS[0], &drafts[0]), (SLOTS[1], &drafts[1])],
            Some(rows),
        )?;
        replay.commit(&SLOTS, &accept)?;
        for (s, &slot) in SLOTS.iter().enumerate() {
            let kept = (accept[s] + 1) as usize;
            if kept == 0 {
                continue;
            }
            let want = step(&plain, &[(slot, &drafts[s][..kept * hidden])], None)?;
            let err = rel_rms(&got[s * n * hidden..][..kept * hidden], &want);
            eprintln!("round {round}, seq {s}: {kept} accepted tokens, output rel rms {err:.6}");
            assert!(err < TOLERANCE, "round {round}, seq {s}: output {err}");
        }
    }

    let rows = replay
        .begin_flush(&SLOTS, stream)?
        .expect("the last round left accepted tokens");
    let slots = upload(&sess, &SLOTS)?;
    let offsets = upload(&sess, &[0i32, 0, 0])?;
    layer.flush_replay(
        &sess,
        &scratch,
        &drafted,
        &Glm5KdaBatch {
            state_slots: DevicePtr::from_buf(&slots),
            query_start_loc: DevicePtr::from_buf(&offsets),
            num_seqs: 2,
            num_tokens: 0,
            chunks: ops_ssm::KdaChunkCount::default(),
            replay: Some(rows),
        },
        stream,
    )?;
    ops_mem::stream_sync(stream)?;

    let state_of = |pool: &HybridGdnPool| -> Result<(Vec<f32>, Vec<f32>)> {
        let layer = &pool.layers[0];
        let conv: Vec<u8> = download(
            &sess,
            DevicePtr::from_buf(&layer.conv_state),
            layer.conv_state.len(),
        )?;
        let ssm: Vec<u8> = download(
            &sess,
            DevicePtr::from_buf(&layer.ssm_state),
            layer.ssm_state.len(),
        )?;
        Ok((f16s(&conv), f32s(&ssm)))
    };
    let (got, want) = (state_of(&drafted_pool)?, state_of(&plain_pool)?);
    for (name, got, want) in [("conv", &got.0, &want.0), ("delta rule", &got.1, &want.1)] {
        let per_slot = want.len() / drafted_pool.phys_total_slots;
        for slot in SLOTS.map(|slot| slot as usize) {
            let range = slot * per_slot..(slot + 1) * per_slot;
            let err = rel_rms(&got[range.clone()], &want[range]);
            eprintln!("{name} state of slot {slot}: rel rms {err:.6}");
            assert!(err < TOLERANCE, "{name} state of slot {slot}: {err}");
        }
    }

    // A reset slot replays nothing, whatever its last verify had accepted.
    replay.begin_verify(&SLOTS, 1, stream)?;
    replay.commit(&SLOTS, &[0, 0])?;
    replay.reset(&SLOTS)?;
    assert!(replay.begin_flush(&SLOTS, stream)?.is_none());
    Ok(())
}
