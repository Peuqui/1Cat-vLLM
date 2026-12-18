// SPDX-License-Identifier: Apache-2.0
// GPU tests: a pack with six-bit expert scale planes gives the bytes of a pack with the FP8 raster.
//
// The six-bit planes carry exactly the FP8 scale bytes (the packer refuses a row they cannot hold),
// and the prepack and the kernels read them without a rounding step, so every output of the model
// must equal the output of the FP8 reference pack byte for byte, on a Volta card and a Turing card.
//
// `GLM_CHECKPOINT_DIR` and `GLM5_TEST_PACK_DIR` name the checkpoint and the six-bit packs (made on
// demand next to it), `GLM5_TEST_FP8_PACK_DIR` a directory of the FP8 reference packs with the same
// names (`stage<N>-<split>`, made by the packer of an older revision, never made here); `GLM5_TEST_GPU`
// picks the card. The tests are `#[ignore]`d: they need the checkpoint and the FP8 packs.

use std::path::PathBuf;

use anyhow::{Result, bail, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatDtype, Session};
use onecat_plan::{LmHeadAccelPolicy, LmHeadTop1Policy, ModelConfig};
use onecat_weights::WeightArena;

use super::layer_tests::STREAMS;
use super::stage_tests::{StepBuffers, capacity, load_arena, load_pack, stage_of};
use super::test_support::{
    Gpu, activations, bind_prepacked, checkpoint, f16_to_f32, pack_dir_beside, session, upload,
};
use super::{
    Glm5Exec, Glm5Head, Glm5HeadCapacity, Glm5LayerSpec, Glm5MoeLayer, Glm5MoeScratch, Glm5MoeSpec,
    Glm5Workspace,
};

const FP8_PACKS: &str = "GLM5_TEST_FP8_PACK_DIR";

/// The checkpoint and its config; the FP8 reference location is asked for when the packs load.
fn environment() -> Result<(PathBuf, ModelConfig)> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    Ok((checkpoint, cfg))
}

/// dtype of the scale tensor of the experts of `layer`.
fn expert_scale_dtype(arena: &WeightArena, layer: usize) -> Result<OnecatDtype> {
    Ok(arena
        .get(&format!("layers.{layer}.mlp.experts.w13.weight_scale"))?
        .0
        .dtype)
}

/// Six-bit pack of `split` / `stage` (made on demand) and the FP8 reference pack of the same
/// name; refuses a pair that does not differ in the scale format, so the comparison compares.
fn arena_pair(
    sess: &Session,
    checkpoint: &std::path::Path,
    split: &str,
    stage: usize,
    layer: usize,
) -> Result<(WeightArena, WeightArena)> {
    let six_bit = load_arena(sess, checkpoint, split, stage)?;
    let fp8_dir = pack_dir_beside(FP8_PACKS, split, stage)?;
    ensure!(
        fp8_dir.join("rank0.1cw").is_file(),
        "no FP8 reference pack at {}",
        fp8_dir.display()
    );
    let fp8 = load_pack(sess, &fp8_dir)?;
    match (
        expert_scale_dtype(&six_bit, layer)?,
        expert_scale_dtype(&fp8, layer)?,
    ) {
        (OnecatDtype::ONECAT_DTYPE_UINT8, OnecatDtype::ONECAT_DTYPE_FP8_E4M3) => Ok((six_bit, fp8)),
        other => bail!("the packs do not hold six-bit planes and the FP8 raster: {other:?}"),
    }
}

/// One MoE block over `tokens` tokens: output bytes and picked experts.
fn run_moe(
    sess: &Session,
    layer: &Glm5MoeLayer,
    scratch: &Glm5MoeScratch,
    hidden: usize,
    tokens: usize,
) -> Result<(Vec<u8>, Vec<u8>)> {
    let workspace = Glm5Workspace::new(sess)?;
    let stream = sess.compute_stream();
    let x = upload(sess, &activations(tokens, hidden))?;
    let out = sess.alloc_buffer(tokens * hidden * 2)?;
    layer.forward(
        &Glm5Exec {
            sess,
            workspace: &workspace,
            stream,
        },
        scratch,
        DevicePtr::from_buf(&x),
        DeviceMutPtr::from_buf(&out),
        tokens as i32,
    )?;
    ops_mem::stream_sync(stream)?;
    let host = |ptr: DevicePtr, len: usize| -> Result<Vec<u8>> {
        let mut bytes = vec![0u8; len];
        ops_mem::memcpy_d2h_slice_async(&mut bytes, ptr, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(bytes)
    };
    Ok((
        host(DevicePtr::from_buf(&out), tokens * hidden * 2)?,
        host(scratch.expert_ids.ptr(), tokens * 8 * 4)?,
    ))
}

/// Layer 3 (sparse MLA with MoE) from the six-bit pack and from the FP8 pack: 1 and 6 tokens take the
/// decode kernels, 512 the grouped prefill path; outputs and routing are equal byte for byte.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR, GLM5_TEST_FP8_PACK_DIR: the checkpoint, the six-bit stage packs (made on demand) and the FP8 reference packs of the same names"]
fn moe_layer_of_the_six_bit_pack_is_byte_identical_to_the_fp8_pack() -> Result<()> {
    let (checkpoint, cfg) = environment()?;
    const LAYER: usize = 3;
    let spec = Glm5MoeSpec::from_model_config(&cfg);
    let sess = session()?;
    let (six_bit, fp8) = arena_pair(&sess, &checkpoint, "3,1,41", 1, LAYER)?;
    let resolve = |arena: &WeightArena| {
        bind_prepacked(&sess, &cfg, |prepack, stream| {
            Glm5MoeLayer::resolve(arena, &spec, LAYER, prepack, stream)
        })
    };
    let (six_bit_layer, fp8_layer) = (resolve(&six_bit)?, resolve(&fp8)?);
    let layout = onecat_weights::nvfp4_layout::nvfp4_prepack_layout(&sess)?;
    assert_eq!(six_bit_layer.expert_layout(), Some(layout));
    assert_eq!(fp8_layer.expert_layout(), Some(layout));

    let hidden = spec.hidden_size as usize;
    let max_tokens = 512usize;
    let scratch = Glm5MoeScratch::new(&sess, &spec, i32::try_from(max_tokens)?)?;
    for tokens in [1usize, 6, max_tokens] {
        let (out_six, ids_six) = run_moe(&sess, &six_bit_layer, &scratch, hidden, tokens)?;
        let (out_fp8, ids_fp8) = run_moe(&sess, &fp8_layer, &scratch, hidden, tokens)?;
        let rms = (out_fp8
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_to_f32(u16::from_le_bytes(*c)).powi(2))
            .sum::<f32>()
            / (tokens * hidden) as f32)
            .sqrt();
        eprintln!("tokens {tokens}: output rms {rms:.4}");
        assert!(rms > 1e-3, "the output is degenerate");
        assert_eq!(ids_six, ids_fp8, "{tokens} tokens: routing differs");
        assert!(out_six == out_fp8, "{tokens} tokens: outputs differ");
    }
    Ok(())
}

/// Logits and streams of the last stage (layer 44 and the LM head) over three tokens.
fn run_last_stage(
    sess: &Session,
    arena: &WeightArena,
    cfg: &ModelConfig,
) -> Result<(Vec<u8>, Vec<u8>)> {
    const TOKENS: usize = 3;
    let spec = Glm5LayerSpec::from_model_config(cfg);
    let hidden = spec.hc.hidden_size as usize;
    let stream = sess.compute_stream();
    let last = stage_of(
        sess,
        arena,
        cfg,
        &spec,
        44..45,
        &capacity(TOKENS as i32),
        stream,
    )?;
    let head = Glm5Head::new(
        sess,
        arena,
        cfg,
        &spec.hc,
        &Glm5HeadCapacity {
            max_logit_rows: 2,
            lm_head_policy: LmHeadAccelPolicy::Fp8LmHead,
            top1_policy: LmHeadTop1Policy::DeviceArgmax,
        },
        stream,
    )?;
    let streams: Vec<f32> = activations(TOKENS * STREAMS, hidden)
        .into_iter()
        .map(f16_to_f32)
        .collect();
    ops_mem::memcpy_h2d_slice_async(last.scratch.streams().mut_ptr(), &streams, stream)?;
    let rows = [0i32, 2];
    let buffers = StepBuffers::new(sess, &[0; TOKENS], 0)?;
    last.stage.forward(
        sess,
        &last.scratch,
        &last.state,
        &buffers.batch(TOKENS),
        buffers.token_ids(),
        stream,
    )?;
    head.run(
        sess,
        last.scratch.workspace(),
        last.scratch.streams().ptr(),
        rows.len() as i32,
        TOKENS as i32,
        Some(&rows),
        stream,
    )?;
    ops_mem::stream_sync(stream)?;
    let gpu = Gpu { sess, arena };
    Ok((
        gpu.copy_out(
            DevicePtr::from_buf(&head.lm_head.d_logits),
            rows.len() * cfg.vocab_size * 2,
        )?,
        gpu.copy_out(last.scratch.streams().ptr(), TOKENS * STREAMS * hidden * 4)?,
    ))
}

/// The last pipeline stage (layer 44, final norm, LM head) from the six-bit pack gives the logits
/// and streams of the FP8 pack byte for byte, so the greedy token cannot differ.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR, GLM5_TEST_FP8_PACK_DIR: the checkpoint, the six-bit stage packs (made on demand) and the FP8 reference packs of the same names"]
fn last_stage_logits_of_the_six_bit_pack_are_byte_identical_to_the_fp8_pack() -> Result<()> {
    let (checkpoint, cfg) = environment()?;
    let sess = session()?;
    let (six_bit, fp8) = arena_pair(&sess, &checkpoint, "44,1", 1, 44)?;
    // The stage resolves the arena in place: each run owns its arena.
    let (logits_six, streams_six) = run_last_stage(&sess, &six_bit, &cfg)?;
    let (logits_fp8, streams_fp8) = run_last_stage(&sess, &fp8, &cfg)?;
    let first_row = &logits_fp8[..cfg.vocab_size * 2];
    ensure!(
        first_row.iter().any(|&b| b != 0),
        "the logits of the reference are all zero"
    );
    assert!(streams_six == streams_fp8, "streams differ");
    assert!(logits_six == logits_fp8, "logits differ");
    Ok(())
}
