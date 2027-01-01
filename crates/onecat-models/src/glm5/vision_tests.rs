// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of the vision tower on the first GLM-5.3-Flash stage: the rows of the image tokens in
// the embeddings are the tower's output, every other row is the text embedding; the tower in the
// stage's shared scratch equals the tower in buffers of its own; the runner runs the tower itself.
//
// `GLM_CHECKPOINT_DIR` and `GLM5_TEST_PACK_DIR` as in `stage_tests`; the pack of layers 0..2 is
// made next to it and holds the tower of the checkpoint. The tests are `#[ignore]`d: they need the
// checkpoint.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result};
use onecat_ops::DevicePtr;
use onecat_ops::mem as ops_mem;
use onecat_ops::ssm as ops_ssm;
use onecat_vision::{GlmTowerParams, RgbImage, VisionModelMetadata, VisionWorkspace};

use super::runner::glm_tower_bridge;
use super::runner_tests::{BLOCK_SIZE, MAX_BATCH, MAX_CONTEXT, config, single_sequence_step};
use super::stage_tests::{StepBuffers, capacity, load_arena, pack_config, stage_of, token_ids};
use super::test_support::{
    checkpoint, download, halves, read_streams, rel_rms, session, u16s, upload, whole_stage,
};
use super::{Glm5Batch, Glm5LayerSpec, Glm5Runner, Glm5RunnerConfig, Glm5StageCapacity};
use crate::blocks::VisionBridge;
use crate::blocks::vision_bridge::VisionCacheKey;
use crate::{ModelRunner, PipelineStage, StepInput, VisionStepInput};

pub(super) const SPLIT: &str = "2,43";
const TOKENS: usize = 80;
/// An image of 8 x 7 merged tokens (patch 14, merge 2): in the pixel range of the processor.
const IMAGE_WIDTH: usize = 224;
const IMAGE_HEIGHT: usize = 196;
pub(super) const IMAGE_TOKENS: usize = 56;
const GRID: [i32; 3] = [1, 7, 8];
const CONTENT_HASH: u64 = 0x5eed_1a6e;
/// How far the rows of `image` may move with the number of images in its encode (relative RMS). The
/// kernels a projection runs on depend on the row count, and each rounds to FP16 its own way. Two
/// such runs are each about as far from the exact rows as the reference implementation is in
/// float16: 2.182e-2 for this very image through all blocks (`vision_reference_tests`), so at most
/// twice that from each other. Measured through all blocks: 2.36e-2 on a V100, 1.76e-2 on an
/// RTX 8000.
const BATCH_TOLERANCE: f32 = 4.4e-2;

pub(super) fn image() -> RgbImage {
    image_of(|x, y, channel| (x * 3 + y * 5 + channel * 70) % 251)
}

/// An image of the same size with other pixels.
pub(super) fn other_image() -> RgbImage {
    image_of(|x, y, channel| (x * y + x * 7 + channel * 31) % 253)
}

fn image_of(value: impl Fn(usize, usize, usize) -> usize) -> RgbImage {
    let data = (0..IMAGE_WIDTH * IMAGE_HEIGHT * 3)
        .map(|i| {
            let (pixel, channel) = (i / 3, i % 3);
            value(pixel % IMAGE_WIDTH, pixel / IMAGE_WIDTH, channel) as u8
        })
        .collect();
    RgbImage::new(IMAGE_WIDTH, IMAGE_HEIGHT, data).expect("a valid image")
}

/// The image as a step input whose token `t` lands in row `first_row + t - first_token`, and
/// outside of `first_token..` in no row (the rest of the image is in another chunk).
fn step_input(first_token: usize, first_row: i32) -> VisionStepInput {
    step_input_of(CONTENT_HASH, first_token, first_row)
}

/// `step_input` for the same pixels under another content hash: the embedding cache misses, so the
/// tower runs again.
fn step_input_of(content_hash: u64, first_token: usize, first_row: i32) -> VisionStepInput {
    step_input_cut(content_hash, first_token..IMAGE_TOKENS, first_row)
}

/// The image as a step input of which only the tokens `inside` lie in the step, from row
/// `first_row` on: a chunk boundary cuts the image before and after them.
pub(super) fn step_input_cut(
    content_hash: u64,
    inside: std::ops::Range<usize>,
    first_row: i32,
) -> VisionStepInput {
    VisionStepInput {
        image: Arc::new(image()),
        video_frames: Vec::new(),
        content_hash,
        grid_thw: Some(GRID),
        precomputed_embeds_fp16: None,
        step_token_positions: (0..IMAGE_TOKENS)
            .map(|t| {
                if inside.contains(&t) {
                    first_row + (t - inside.start) as i32
                } else {
                    -1
                }
            })
            .collect(),
    }
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn glm_stage0_scatters_vision_rows() -> Result<()> {
    let checkpoint = checkpoint()?;
    let sess = session()?;
    let stream = sess.compute_stream();
    let arena = load_arena(&sess, &checkpoint, SPLIT, 0)?;
    let cfg = pack_config(&checkpoint, SPLIT, 0)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &whole_stage(&cfg)?);
    let hidden = spec.hc.hidden_size as usize;
    let meta = VisionModelMetadata::from_model_dirs(&checkpoint, Path::new(""), true)?;
    let params = GlmTowerParams::from_model_dirs(&checkpoint, Path::new(""))?;
    let stage = stage_of(
        &sess,
        &arena,
        &cfg,
        &spec,
        0..2,
        &capacity(TOKENS as i32),
        stream,
    )?;

    let views = stage
        .scratch
        .vision_views()
        .context("the stage scratch reserves no vision workspace")?;
    let mut bridge = glm_tower_bridge(
        &arena,
        &meta,
        &params,
        hidden as i32,
        VisionWorkspace::from_views(views),
    )?;

    let ids = token_ids(TOKENS, cfg.vocab_size);
    let buffers = StepBuffers::new(&sess, &ids, 0)?;
    let batch = buffers.batch(TOKENS);
    // The embeddings of one step, read once the bridge has scattered into them.
    let embeddings = |bridge: &VisionBridge| -> Result<Vec<u16>> {
        let mut rows = Vec::new();
        stage.stage.forward_with(
            &sess,
            &stage.scratch,
            &stage.state,
            &batch,
            buffers.token_ids(),
            None,
            stream,
            |embedded| {
                bridge.scatter_if_pending(embedded, TOKENS as i32, stream)?;
                rows = u16s(&download(&sess, embedded.as_const(), TOKENS * hidden * 2)?);
                Ok(())
            },
            |_| Ok(()),
        )?;
        Ok(rows)
    };
    let row = |rows: &[u16], r: usize| rows[r * hidden..(r + 1) * hidden].to_vec();

    // Text only: nothing is pending.
    let text = embeddings(&bridge)?;

    // The whole image in rows 10..66.
    let count = bridge.prepare_prefill(&sess, false, &[step_input(0, 10)], stream)?;
    assert_eq!(count as usize, IMAGE_TOKENS);
    assert_eq!(bridge.cache_hits(), 0, "the first step encodes the image");
    let with_image = embeddings(&bridge)?;
    let key = VisionCacheKey {
        content_hash: CONTENT_HASH,
        grid_thw: GRID,
    };
    let tower_rows = bridge
        .embed_cache()
        .peek(key)
        .context("the encoded image is cached")?
        .to_vec();
    assert_eq!(tower_rows.len(), IMAGE_TOKENS * hidden);
    let tower_row = |t: usize| tower_rows[t * hidden..(t + 1) * hidden].to_vec();
    for r in 0..TOKENS {
        match r.checked_sub(10).filter(|&t| t < IMAGE_TOKENS) {
            Some(t) => {
                assert_eq!(
                    row(&with_image, r),
                    tower_row(t),
                    "row {r} is image token {t}"
                );
                assert_ne!(
                    row(&with_image, r),
                    row(&text, r),
                    "row {r} is not the text row"
                );
            }
            None => assert_eq!(row(&with_image, r), row(&text, r), "row {r} is a text row"),
        }
    }
    assert!(
        tower_rows.iter().any(|&bits| bits & 0x7fff != 0),
        "the tower output is all zeros"
    );

    // The next chunk of the same prompt starts in the middle of the image: tokens 20.. land in
    // rows 0.., the cached embeddings serve them.
    let count = bridge.prepare_prefill(&sess, false, &[step_input(20, 0)], stream)?;
    assert_eq!(
        count as usize,
        IMAGE_TOKENS - 20,
        "only the rows inside the chunk are kept"
    );
    assert_eq!(
        bridge.cache_hits(),
        1,
        "the second chunk is served by the cache"
    );
    let second_chunk = embeddings(&bridge)?;
    for r in 0..TOKENS {
        if r < IMAGE_TOKENS - 20 {
            assert_eq!(
                row(&second_chunk, r),
                tower_row(20 + r),
                "row {r} is image token {}",
                20 + r
            );
        } else {
            assert_eq!(
                row(&second_chunk, r),
                row(&text, r),
                "row {r} is a text row"
            );
        }
    }

    // A chunk that cuts two images: the tail of the cached one in rows 0..36, and the head of one
    // the tower has not seen (the same pixels under another hash) in rows 40..80. The step keeps
    // 76 rows, not the 112 of the two images.
    let cut = [
        step_input(20, 0),
        step_input_cut(CONTENT_HASH + 1, 0..40, 40),
    ];
    let count = bridge.prepare_prefill(&sess, false, &cut, stream)?;
    assert_eq!(count as usize, (IMAGE_TOKENS - 20) + 40);
    assert_eq!((bridge.cache_hits(), bridge.cache_misses()), (2, 2));
    let two_cut = embeddings(&bridge)?;
    for r in 0..TOKENS {
        let expected = match r {
            0..36 => tower_row(20 + r),
            40..80 => tower_row(r - 40),
            _ => row(&text, r),
        };
        assert_eq!(
            row(&two_cut, r),
            expected,
            "row {r} of the chunk that cuts two images"
        );
    }

    // An image the tower encodes in the step that cuts it: the step's rows hold the image, the
    // encode writes it there and the scatter skips the rows outside the step.
    let fresh = [step_input_cut(CONTENT_HASH + 2, 10..50, 30)];
    let count = bridge.prepare_prefill(&sess, false, &fresh, stream)?;
    assert_eq!(count as usize, IMAGE_TOKENS);
    assert_eq!(bridge.cache_misses(), 3);
    let encoded_cut = embeddings(&bridge)?;
    for r in 0..TOKENS {
        let expected = match r {
            30..70 => tower_row(10 + r - 30),
            _ => row(&text, r),
        };
        assert_eq!(
            row(&encoded_cut, r),
            expected,
            "row {r} of the freshly encoded cut image"
        );
    }

    // Two images the tower encodes in the step that cuts both: 112 rows, more than the step's 80
    // hold, so the encode keeps its own buffer and the 70 rows inside the step are copied on the
    // device.
    let two_fresh = [
        step_input_cut(CONTENT_HASH + 3, 10..50, 0),
        step_input_cut(CONTENT_HASH + 4, 0..30, 45),
    ];
    let count = bridge.prepare_prefill(&sess, false, &two_fresh, stream)?;
    assert_eq!(count as usize, 40 + 30);
    assert_eq!(bridge.cache_misses(), 5);
    // The rows of this batch, as the bridge read them out of the encode's buffer for its cache.
    let batch_rows = |content_hash: u64| -> Result<Vec<u16>> {
        let key = VisionCacheKey {
            content_hash,
            grid_thw: GRID,
        };
        let rows = bridge.embed_cache().peek(key);
        Ok(rows.context("the encoded image is cached")?.to_vec())
    };
    let (first, second) = (batch_rows(CONTENT_HASH + 3)?, batch_rows(CONTENT_HASH + 4)?);
    // Both have the pixels of the image encoded alone at the start: the same rows at either place of
    // the encode, and those of the image alone but for the rounding of other kernels.
    assert_eq!(first, second, "the same image at both places of one encode");
    let apart = rel_rms(&halves(&first), &halves(&tower_rows));
    eprintln!("an image of two in one encode against the image alone: {apart:e} relative RMS");
    assert!(
        apart <= BATCH_TOLERANCE,
        "an image of two in one encode is {apart:e} relative RMS from the image alone"
    );
    let encoded_two = embeddings(&bridge)?;
    for r in 0..TOKENS {
        let expected = match r {
            0..40 => row(&first, 10 + r),
            45..75 => row(&second, r - 45),
            _ => row(&text, r),
        };
        assert_eq!(
            row(&encoded_two, r),
            expected,
            "row {r} of the two freshly encoded cut images"
        );
    }

    // The same encode with another image at one of the two places: the rows of the image do not
    // change by a bit, so nothing of its partner reaches them.
    let other = Arc::new(other_image());
    for place in 0..2 {
        let hashes = [0, 1].map(|i| CONTENT_HASH + 5 + 2 * place as u64 + i);
        let mut pair = [
            step_input_cut(hashes[0], 10..50, 0),
            step_input_cut(hashes[1], 0..30, 45),
        ];
        pair[1 - place].image = Arc::clone(&other);
        bridge.prepare_prefill(&sess, false, &pair, stream)?;
        let rows = |i: usize| -> Result<Vec<u16>> {
            let key = VisionCacheKey {
                content_hash: hashes[i],
                grid_thw: GRID,
            };
            let rows = bridge.embed_cache().peek(key);
            Ok(rows.context("the encoded image is cached")?.to_vec())
        };
        assert!(
            rows(place)? == first,
            "the rows of the image at place {place} change with the other image of the encode"
        );
        assert!(
            rows(1 - place)? != first,
            "the other image has the rows of the image"
        );
    }

    // A step after the images leaves the embeddings alone.
    bridge.clear_pending();
    assert_eq!(embeddings(&bridge)?, text);
    Ok(())
}

/// The tower in the stage's shared scratch (its intermediates overlay the memory of the layers'
/// phases) gives the same embeddings as the tower in buffers of its own, in three steps with an
/// image each: between them the layers run over the arena, and the arena is set to a pattern.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn glm_stage0_tower_in_the_shared_scratch_equals_separate_buffers() -> Result<()> {
    let checkpoint = checkpoint()?;
    let sess = session()?;
    let stream = sess.compute_stream();
    let arena = load_arena(&sess, &checkpoint, SPLIT, 0)?;
    let cfg = pack_config(&checkpoint, SPLIT, 0)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &whole_stage(&cfg)?);
    let hidden = spec.hc.hidden_size as usize;
    let meta = VisionModelMetadata::from_model_dirs(&checkpoint, Path::new(""), true)?;
    let params = GlmTowerParams::from_model_dirs(&checkpoint, Path::new(""))?;
    let stage = stage_of(
        &sess,
        &arena,
        &cfg,
        &spec,
        0..2,
        &capacity(TOKENS as i32),
        stream,
    )?;
    let views = stage
        .scratch
        .vision_views()
        .context("the stage scratch reserves no vision workspace")?;
    let bridge = |workspace: VisionWorkspace| {
        glm_tower_bridge(&arena, &meta, &params, hidden as i32, workspace)
    };
    let mut shared = bridge(VisionWorkspace::from_views(views))?;
    let mut separate = bridge(VisionWorkspace::empty(&sess)?)?;

    let ids = token_ids(TOKENS, cfg.vocab_size);
    let buffers = StepBuffers::new(&sess, &ids, 0)?;
    let batch = buffers.batch(TOKENS);
    let embeddings = |bridge: &VisionBridge| -> Result<Vec<u16>> {
        let mut rows = Vec::new();
        stage.stage.forward_with(
            &sess,
            &stage.scratch,
            &stage.state,
            &batch,
            buffers.token_ids(),
            None,
            stream,
            |embedded| {
                bridge.scatter_if_pending(embedded, TOKENS as i32, stream)?;
                rows = u16s(&download(&sess, embedded.as_const(), TOKENS * hidden * 2)?);
                Ok(())
            },
            |_| Ok(()),
        )?;
        Ok(rows)
    };

    let mut first: Option<Vec<u16>> = None;
    for (step, pattern) in [(0u64, None), (1, Some(0x7f)), (2, Some(0xff))] {
        if let Some(pattern) = pattern {
            stage.scratch.poison_except_streams(pattern, stream)?;
        }
        let input = [step_input_of(CONTENT_HASH + step, 0, 10)];
        shared.prepare_prefill(&sess, false, &input, stream)?;
        assert_eq!(shared.cache_hits(), 0, "step {step}: the tower runs");
        let in_shared = embeddings(&shared)?;
        separate.prepare_prefill(&sess, false, &input, stream)?;
        let in_separate = embeddings(&separate)?;
        assert_eq!(in_shared, in_separate, "step {step}");
        match &first {
            None => first = Some(in_shared),
            Some(first) => assert_eq!(&in_shared, first, "step {step} equals step 0"),
        }
    }
    Ok(())
}

/// The runner of the first stage runs the tower of its pack by itself: a step with an image hands
/// over the streams of a stage whose embeddings a tower in buffers of its own has scattered into,
/// and the step without an image after it hands over the streams of the text.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn first_stage_runner_runs_the_tower_of_its_pack() -> Result<()> {
    const STEP: usize = 64;
    const FIRST_IMAGE_ROW: i32 = 4;
    let checkpoint = checkpoint()?;
    let sess = session()?;
    let stream = sess.compute_stream();
    let arena = load_arena(&sess, &checkpoint, SPLIT, 0)?;
    let cfg = pack_config(&checkpoint, SPLIT, 0)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &whole_stage(&cfg)?);
    let hidden = spec.hc.hidden_size as usize;
    let ids = token_ids(STEP, cfg.vocab_size);
    let text_step = single_sequence_step(&ids, 0, true);
    let image_step = StepInput {
        vision_inputs: vec![step_input(0, FIRST_IMAGE_ROW)],
        ..single_sequence_step(&ids, 0, true)
    };

    // Reference: the stage on the metadata of the step, with the tower in buffers of its own. Each
    // run starts from a fresh state, as the runner's steps do (they reset their slot).
    let meta = VisionModelMetadata::from_model_dirs(&checkpoint, Path::new(""), true)?;
    let params = GlmTowerParams::from_model_dirs(&checkpoint, Path::new(""))?;
    let mut bridge = glm_tower_bridge(
        &arena,
        &meta,
        &params,
        hidden as i32,
        VisionWorkspace::empty(&sess)?,
    )?;
    let cap = Glm5StageCapacity {
        max_tokens: STEP as i32,
        max_context: MAX_CONTEXT as i32,
        max_seqs: MAX_BATCH as i32,
        block_size: BLOCK_SIZE as i32,
        num_blocks: text_step.block_table.len() as i32,
        indexer_ring: 16,
        drafter: None,
    };
    let (tokens, table, slots, offsets, sequences, positions) = (
        upload(&sess, &text_step.token_ids)?,
        upload(&sess, &text_step.block_table)?,
        upload(&sess, &text_step.state_slots)?,
        upload(&sess, &text_step.query_start_loc)?,
        upload(&sess, &vec![0i32; STEP])?,
        upload(&sess, &text_step.positions)?,
    );
    let batch = Glm5Batch {
        block_table: DevicePtr::from_buf(&table),
        state_slots: DevicePtr::from_buf(&slots),
        query_start_loc: DevicePtr::from_buf(&offsets),
        token_to_seq: DevicePtr::from_buf(&sequences),
        positions: DevicePtr::from_buf(&positions),
        num_seqs: 1,
        num_tokens: STEP as i32,
        max_blocks_per_seq: text_step.max_blocks_per_seq,
        // The runner counts the chunks of its steps; the reference takes the same kernels.
        kda_chunks: ops_ssm::kda_chunk_count(&text_step.query_start_loc, 1)?,
        kda_replay: None,
    };
    let reference = |bridge: &VisionBridge| -> Result<Vec<u8>> {
        let stage = stage_of(&sess, &arena, &cfg, &spec, 0..2, &cap, stream)?;
        stage.stage.forward_with(
            &sess,
            &stage.scratch,
            &stage.state,
            &batch,
            DevicePtr::from_buf(&tokens),
            None,
            stream,
            |embedded| bridge.scatter_if_pending(embedded, STEP as i32, stream),
            |_| Ok(()),
        )?;
        ops_mem::stream_sync(stream)?;
        read_streams(&sess, stage.scratch.streams().ptr(), STEP, hidden)
    };
    let want_text = reference(&bridge)?;
    let count = bridge.prepare_prefill(&sess, false, &image_step.vision_inputs, stream)?;
    assert_eq!(count as usize, IMAGE_TOKENS);
    let want_image = reference(&bridge)?;
    assert_ne!(want_image, want_text, "the image changes no stream");

    let mut runner = Glm5Runner::new(
        &sess,
        load_arena(&sess, &checkpoint, SPLIT, 0)?,
        &cfg,
        &Glm5RunnerConfig {
            max_step_tokens: STEP,
            ..config(&cfg)
        },
        0,
    )?;
    assert!(runner.is_first_stage() && runner.has_vision_tower());
    let (egress, _) = runner.handover_egress();
    let mut handed_over = |step: &StepInput| -> Result<Vec<u8>> {
        runner.prepare_step(&sess, step, stream)?;
        let logits = runner.forward_prepared(&sess, None, step.forward_dims(), None, stream)?;
        assert!(logits.is_null(), "a first stage has no logits");
        ops_mem::stream_sync(stream)?;
        read_streams(&sess, egress, STEP, hidden)
    };
    // The runner's tower works in the stage scratch, the reference tower in buffers of its own:
    // the same kernels on the same weights and pixels, so the same bits.
    assert!(
        handed_over(&image_step)? == want_image,
        "the runner's streams of the step with the image are not the reference's"
    );
    assert!(
        handed_over(&text_step)? == want_text,
        "the runner's streams of the text step after the image are not the reference's"
    );
    Ok(())
}
