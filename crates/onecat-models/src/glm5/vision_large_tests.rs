// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU test of the vision tower on the first GLM-5.3-Flash stage with images up to the largest the
// processor allows (8000 image tokens), in the workspace the planner reserved in the stage's
// scratch: the encode fits, a step keeps only its own rows of an image larger than the step, and
// the rows are reported as a hash, so two builds can be compared bit for bit.
//
// `GLM_CHECKPOINT_DIR` and `GLM5_TEST_PACK_DIR` as in `stage_tests`. The test is `#[ignore]`d: it
// needs the checkpoint.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use onecat_ops::mem as ops_mem;
use onecat_vision::{GlmTowerParams, RgbImage, VisionModelMetadata, VisionWorkspace};

use super::Glm5LayerSpec;
use super::runner::glm_tower_bridge;
use super::stage_tests::{capacity, load_arena, pack_config, stage_of};
use super::test_support::{checkpoint, session, whole_stage};
use crate::VisionStepInput;
use crate::blocks::vision_bridge::VisionCacheKey;

const SPLIT: &str = "2,43";
/// Tokens of a step of the stage: far fewer than the larger images have.
const STEP_TOKENS: usize = 80;
/// Pixels of one image token along an axis (patch 14, merge 2).
const TOKEN_PIXELS: usize = 28;
/// Images as `(tokens wide, tokens high)`: one chunk of the blocks; more patches than a chunk of
/// the blocks and more merge groups than a chunk of the merger; the largest image.
const IMAGES: [(usize, usize); 3] = [(8, 7), (48, 40), (100, 80)];

fn image(width: usize, height: usize, seed: usize) -> RgbImage {
    let data = (0..width * height * 3)
        .map(|i| {
            let (pixel, channel) = (i / 3, i % 3);
            let (x, y) = (pixel % width, pixel / width);
            ((x * 3 + y * 5 + channel * 70 + (x / 37) * (y / 29) + seed) % 251) as u8
        })
        .collect();
    RgbImage::new(width, height, data).expect("a valid image")
}

fn fnv1a(values: &[u16]) -> u64 {
    values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn glm_stage0_tower_encodes_images_up_to_the_largest_in_its_planned_workspace() -> Result<()> {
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
        &capacity(STEP_TOKENS as i32),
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

    for (index, (wide, high)) in IMAGES.into_iter().enumerate() {
        let tokens = wide * high;
        let inside = tokens.min(STEP_TOKENS);
        // Each image twice, under two hashes: both runs encode, the second without the first
        // launches of the process, and with the same rows: a kernel that depends on the order of its
        // launches or a buffer of the tower that another use overwrites shows as a difference.
        let mut first_run: Option<Vec<u16>> = None;
        for run in 0..2usize {
            let key = VisionCacheKey {
                content_hash: 0x1a26_e000 + (index * 2 + run) as u64,
                grid_thw: [1, high as i32, wide as i32],
            };
            let input = VisionStepInput {
                image: Arc::new(image(wide * TOKEN_PIXELS, high * TOKEN_PIXELS, index)),
                video_frames: Vec::new(),
                content_hash: key.content_hash,
                grid_thw: Some(key.grid_thw),
                precomputed_embeds_fp16: None,
                step_token_positions: (0..tokens)
                    .map(|t| if t < inside { t as i32 } else { -1 })
                    .collect(),
            };
            let started = Instant::now();
            let count = bridge.prepare_prefill(&sess, false, &[input], stream)?;
            ops_mem::stream_sync(stream)?;
            let millis = started.elapsed().as_secs_f64() * 1e3;
            let rows = bridge
                .embed_cache()
                .peek(key)
                .context("the encoded image is cached")?;
            assert_eq!(rows.len(), tokens * hidden);
            assert!(
                rows.iter().any(|&bits| bits & 0x7fff != 0),
                "the tower output is all zeros"
            );
            eprintln!(
                "tower rows {wide}x{high} tokens {tokens} run {run} staged {count} fnv {:#018x} \
                 encode {millis:.1} ms",
                fnv1a(rows)
            );
            assert_eq!(count as usize, inside, "the step keeps its own rows only");
            match &first_run {
                None => first_run = Some(rows.to_vec()),
                Some(first) => assert!(
                    first.as_slice() == rows,
                    "image {wide}x{high}: the two runs encode different rows"
                ),
            }
            bridge.clear_pending();
        }
    }
    Ok(())
}
