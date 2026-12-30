// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU test of the GLM-5.3-Flash KDA block cut across the cards of a stage: the block of each rank
// of a stage of two cards against the block of one card, with real weights (layer 0 of the
// `1,1,43` stage-0 pack, cut for one card and for two).
//
// One card runs every rank in turn, so the test needs no communicator: a rank's output is the
// partial sum its `o_proj` slice makes, and the all-reduce after the block adds the partials. The
// sum of the two partials must be the output of the block of one card within the rounding of the
// FP16 partials, and the state each rank keeps must be the slice of the state of one card:
//
// * the delta-rule matrices `[slot, head, V, K]`: the heads of the rank, in order;
// * the short-convolution history `[slot, channel, width - 1]`: the rank's channels of q, then k,
//   then v (the channels of the rank are not one run of the one-card state).
//
// `GLM_CHECKPOINT_DIR` and `GLM5_TEST_TP_PACKS_DIR` (the packs for one and for two cards, made on
// demand); `GLM5_TEST_GPU` picks the card. The tests are `#[ignore]`d:
// they need the checkpoint.
//
// Source of the cut (vLLM `glm5next/nvidia/kda.py`, `KimiDeltaAttention`): q, k, v, `f_b`, `g_b`,
// `dt_bias` and `A_log` are divided by head, `o_proj` by its input columns (row-parallel), the
// low-rank `f_a` and `g_a` stay whole, and `o_norm` is `FusedRMSNormGated(head_dim)`: one weight
// of `head_dim` values that normalises every head on its own, so it is replicated and no norm
// crosses a head (the planner's `self_attn.o_norm.weight` is `Replicated`).

use std::path::Path;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{DeviceMutPtr, DevicePtr, Session};
use onecat_plan::{GlmTpDims, ModelConfig};

use super::kda::KdaRecurrence;
use super::test_support::{
    activations, checkpoint, download, f16_to_f32, halves, kda_state, load_rank_pack, rel_rms,
    session, tp_pack, upload,
};
use super::{Glm5Exec, Glm5KdaBatch, Glm5KdaLayer, Glm5KdaScratch, Glm5KdaSpec, Glm5Workspace};

const LAYER: usize = 0;
const SPLIT: &str = "1,1,43";
/// The state slots of the sequences of a step, one per sequence.
const SLOTS: [i32; 2] = [1, 2];
/// Token counts per sequence of every step. One sequence on the recurrent kernel (7, 1, 2 tokens),
/// then a prefill long enough for the chunked kernel and decode steps after it.
const SHORT_STEPS: [&[usize]; 3] = [&[7], &[1], &[2]];
const LONG_STEPS: [&[usize]; 4] = [&[150], &[1], &[1], &[70]];
/// Two sequences in every step: both long enough for the chunked kernel with rest tokens, a decode
/// step, and a short sequence next to a longer one.
const TWO_SEQUENCE_STEPS: [&[usize]; 3] = [&[200, 130], &[1, 1], &[3, 150]];
/// Largest relative RMS difference between the sum of the rank outputs and the output of one
/// card: the partials are rounded to FP16 before they are added.
const OUTPUT_REL_RMS: f32 = 1e-3;
/// Largest relative RMS difference of the state a rank keeps and its slice of the one-card state.
const STATE_REL_RMS: f32 = 5e-4;

/// What a block run leaves behind: the output of every step, the kernels the step took and the
/// state slot of every sequence.
struct BlockRun {
    outputs: Vec<Vec<u16>>,
    kernels: Vec<KdaRecurrence>,
    conv: Vec<Vec<u8>>,
    ssm: Vec<Vec<u8>>,
    spec: Glm5KdaSpec,
}

/// Runs the KDA block of rank `rank` of a stage of `width` cards over `steps` on the rows of
/// `inputs`, the rows of a step in the order of its sequences.
fn run_block(
    sess: &Session,
    cfg: &ModelConfig,
    pack_dir: &Path,
    width: usize,
    rank: usize,
    steps: &[&[usize]],
    inputs: &[u16],
) -> Result<BlockRun> {
    let spec = Glm5KdaSpec::from_model_config(cfg, &GlmTpDims::new(cfg, width)?);
    let stream = sess.compute_stream();
    let arena = load_rank_pack(sess, None, pack_dir, rank, width)?;
    let layer = Glm5KdaLayer::resolve(&arena, &spec, LAYER)?;
    let max_tokens = steps.iter().map(|lens| lens.iter().sum::<usize>()).max();
    let max_tokens = max_tokens.unwrap_or(1) as i32;
    let scratch = Glm5KdaScratch::new(sess, &spec, max_tokens)?;
    let workspace = Glm5Workspace::new(sess)?;
    let exec = Glm5Exec {
        sess,
        workspace: &workspace,
        stream,
    };
    let (pool, state) = kda_state(sess, &spec, 3, stream)?;
    let hidden = spec.hidden_size as usize;
    let sequences = steps[0].len();
    let slots = upload(sess, &SLOTS[..sequences])?;
    let mut outputs = Vec::new();
    let mut kernels = Vec::new();
    let mut consumed = 0;
    for &lens in steps {
        let tokens: usize = lens.iter().sum();
        let x = upload(
            sess,
            &inputs[consumed * hidden..(consumed + tokens) * hidden],
        )?;
        let host_offsets: Vec<i32> = std::iter::once(0)
            .chain(lens.iter().scan(0, |end, &len| {
                *end += len as i32;
                Some(*end)
            }))
            .collect();
        let offsets = upload(sess, &host_offsets)?;
        let out = sess.alloc_buffer(tokens * hidden * 2)?;
        let batch = Glm5KdaBatch {
            state_slots: DevicePtr::from_buf(&slots),
            query_start_loc: DevicePtr::from_buf(&offsets),
            num_seqs: sequences as i32,
            num_tokens: tokens as i32,
            chunks: ops_ssm::kda_chunk_count(&host_offsets, sequences as i32)?,
            replay: None,
        };
        kernels.push(KdaRecurrence::for_step(
            &batch,
            ops_ssm::kda_chunk_prefill_available(),
        ));
        layer.forward(
            &exec,
            &scratch,
            &state,
            &batch,
            DevicePtr::from_buf(&x),
            DeviceMutPtr::from_buf(&out),
        )?;
        outputs.push(download(sess, DevicePtr::from_buf(&out), tokens * hidden)?);
        consumed += tokens;
    }
    ops_mem::stream_sync(stream)?;
    let layer_state = &pool.layers[0];
    let slots_of = |buf: &onecat_ops::DeviceBuffer| -> Result<Vec<Vec<u8>>> {
        let bytes = buf.len() / pool.phys_total_slots;
        SLOTS[..sequences]
            .iter()
            .map(|&slot| {
                let at = DevicePtr::from_buf_offset(buf, slot as usize * bytes);
                download(sess, at, bytes)
            })
            .collect()
    };
    Ok(BlockRun {
        outputs,
        kernels,
        conv: slots_of(&layer_state.conv_state)?,
        ssm: slots_of(&layer_state.ssm_state)?,
        spec,
    })
}

/// FP16 bytes as f32.
fn halves_of_bytes(bytes: &[u8]) -> Vec<f32> {
    halves(&super::test_support::u16s(bytes))
}

/// FP32 bytes as f32.
fn floats_of_bytes(bytes: &[u8]) -> Vec<f32> {
    super::test_support::f32s(bytes)
}

/// The channels of rank `rank` of the one-card convolution history `[channel, width - 1]`: q, k and
/// v each contribute their slice of `inner / width` channels.
fn conv_slice(whole: &[f32], spec: &Glm5KdaSpec, width: usize, rank: usize) -> Vec<f32> {
    let history = spec.conv_width as usize - 1;
    let inner = (spec.num_heads as usize * width) * spec.head_dim as usize;
    let local = inner / width;
    (0..3)
        .flat_map(|part| {
            let first = (part * inner + rank * local) * history;
            whole[first..first + local * history].iter().copied()
        })
        .collect()
}

/// The sum of the rank outputs of `width` cards against the output of one card, and the state of
/// every rank against its slice of the state of one card.
/// Returns the kernels the steps of the one-card run took.
fn check_ranks_make_the_block(steps: &[&[usize]], width: usize) -> Result<Vec<KdaRecurrence>> {
    let checkpoint = checkpoint()?;
    let one_dir = tp_pack(&checkpoint, SPLIT, 0, 1)?;
    let wide_dir = tp_pack(&checkpoint, SPLIT, 0, width)?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let sess = session()?;
    let hidden = cfg.hidden_size;
    let total: usize = steps.iter().flat_map(|lens| lens.iter()).sum();
    let inputs = activations(total, hidden);

    let one = run_block(&sess, &cfg, &one_dir, 1, 0, steps, &inputs)?;
    let ranks: Vec<BlockRun> = (0..width)
        .map(|rank| run_block(&sess, &cfg, &wide_dir, width, rank, steps, &inputs))
        .collect::<Result<_>>()?;

    for (step, want) in one.outputs.iter().enumerate() {
        let sum: Vec<f32> = (0..want.len())
            .map(|i| {
                ranks
                    .iter()
                    .map(|run| f16_to_f32(run.outputs[step][i]))
                    .sum()
            })
            .collect();
        let rel = rel_rms(&sum, &halves(want));
        eprintln!(
            "TP{width}, {:?} tokens: the sum of the rank outputs differs from the one-card output by {rel:e} relative RMS",
            steps[step]
        );
        assert!(
            rel < OUTPUT_REL_RMS,
            "step {step}: the ranks sum to a block output {rel} away from the one-card block"
        );
    }

    let heads = one.spec.num_heads as usize;
    let per_rank = heads / width;
    for sequence in 0..one.ssm.len() {
        let ssm_one = floats_of_bytes(&one.ssm[sequence]);
        let conv_one = halves_of_bytes(&one.conv[sequence]);
        let head_floats = ssm_one.len() / heads;
        for (rank, run) in ranks.iter().enumerate() {
            assert_eq!(run.spec.num_heads as usize, per_rank);
            let want_ssm =
                &ssm_one[rank * per_rank * head_floats..(rank + 1) * per_rank * head_floats];
            let rel_ssm = rel_rms(&floats_of_bytes(&run.ssm[sequence]), want_ssm);
            let rel_conv = rel_rms(
                &halves_of_bytes(&run.conv[sequence]),
                &conv_slice(&conv_one, &run.spec, width, rank),
            );
            eprintln!(
                "TP{width} rank {rank}, sequence {sequence}: delta-rule state differs from its heads of the one-card state by {rel_ssm:e}, convolution history by {rel_conv:e} relative RMS"
            );
            assert!(
                rel_ssm < STATE_REL_RMS,
                "rank {rank}, sequence {sequence}: delta-rule state is not the slice of the one-card state ({rel_ssm})"
            );
            assert!(
                rel_conv < STATE_REL_RMS,
                "rank {rank}, sequence {sequence}: convolution history is not the slice of the one-card state ({rel_conv})"
            );
        }
    }
    for run in &ranks {
        assert_eq!(run.kernels, one.kernels, "the ranks take other kernels");
    }
    Ok(one.kernels)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the GLM-5.3-Flash checkpoint and its stage 0 pack (1,1,43, made on demand for one and two cards)"]
fn the_ranks_of_two_cards_make_the_kda_block_of_one_card_in_the_recurrent_kernel() -> Result<()> {
    let kernels = check_ranks_make_the_block(&SHORT_STEPS, 2)?;
    assert!(
        kernels.iter().all(|&k| k == KdaRecurrence::Recurrent),
        "steps of a few tokens ran the chunk kernel: {kernels:?}"
    );
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the GLM-5.3-Flash checkpoint and its stage 0 pack (1,1,43, made on demand for one and two cards)"]
fn the_ranks_of_two_cards_make_the_kda_block_of_one_card_in_the_chunked_kernel() -> Result<()> {
    let kernels = check_ranks_make_the_block(&LONG_STEPS, 2)?;
    assert_eq!(
        kernels[0],
        KdaRecurrence::ChunkedThenRecurrent,
        "the prefill did not run the chunk kernel (the library must have it)"
    );
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the GLM-5.3-Flash checkpoint and its stage 0 pack (1,1,43, made on demand for one and two cards)"]
fn the_ranks_of_two_cards_make_the_kda_block_of_one_card_for_two_sequences() -> Result<()> {
    let kernels = check_ranks_make_the_block(&TWO_SEQUENCE_STEPS, 2)?;
    assert_eq!(
        kernels[0],
        KdaRecurrence::ChunkedThenRecurrent,
        "the prefill of two sequences did not run the chunk kernel"
    );
    Ok(())
}
