// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU test of the GLM-5.3-Flash vision tower against the model's reference implementation: the
// tower of the stage-0 pack, on the checkpoint's weights, gives the embeddings the reference gives
// for the same pixels, as a whole and cut after its first blocks.
//
// `GLM_VISION_GOLDEN_DIR` holds what the reference computed outside this repository: the vision
// model of the checkpoint's reference implementation in float32, on the checkpoint's tower weights
// (the MXFP8 and W4A16-NVFP4 linears dequantized), for images in the pixel range of the processor.
// `cases.txt` lists `<case> <width> <height>` per line and `<case>.rgb` holds the RGB8 pixels.
// `depths.txt` lists `<case> <blocks> <relative L2>` per line: `<case>.<blocks>.f32` holds the
// `[merged tokens, text hidden]` embeddings, as little-endian float32, of the reference cut after
// that many blocks (post norm, downsample and merger as always), and the number says how far the
// same reference, run in float16, is from them.
// This covers what a test against a second implementation of our own cannot: the layout of a merge
// group, the reordered downsample weight, and both quantized formats as the checkpoint holds them.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::OnecatQuantLayout;
use onecat_plan::VISION_TOWER_PREFIX;
use onecat_vision::{GlmTowerParams, RgbImage, VisionModelMetadata, VisionTower, VisionWorkspace};
use onecat_weights::WeightArena;

use super::Glm5LayerSpec;
use super::runner::glm_tower_bridge;
use super::stage_tests::{load_arena, pack_config};
use super::test_support::{checkpoint, f16_to_f32, f32s, session, whole_stage};
use crate::VisionStepInput;
use crate::blocks::vision_bridge::VisionCacheKey;

const SPLIT: &str = "2,43";
const CONTENT_HASH: u64 = 0x601d_e000;

/// The tower computes in FP16 and the reference in float32, on the same quantized weights, so the
/// two differ by the rounding of the blocks. That rounding grows with their number: the reference
/// itself, run in float16, is 8.9e-4 to 1.2e-3 away from its float32 run through the first four
/// blocks of these images (relative L2 over all rows), 1.2e-3 to 4.2e-3 after eight, 9.0e-3 to
/// 7.1e-2 after sixteen and 2.2e-2 to 7.1e-2 through all 24, where its smallest row cosine is
/// 0.76 to 0.99, in rows of 0.47 to 0.78 times the mean norm. No bound on the whole tower can be
/// narrower than that, so the tower is also compared cut after its first blocks. The first block
/// alone is the narrow comparison of the patch embedding, the rotary positions, a block, the
/// merge group layout and both formats: with the merge groups transposed the reference is
/// 2.1e-1 to 4.7e-1 away after it, with a rotary base of 1000 1.1e-2 to 1.6e-2 (these and the
/// wrong runs below on the four smaller images).
const MAX_RELATIVE_L2_ONE_BLOCK: f64 = 5e-3;
/// Past the first block the yardstick is the reference in float16: the tower may be this many
/// times as far from the float32 reference as that run is, at every depth. A fault that stays
/// inside the bounds of the whole tower does not stay inside these: with a rotary base of 8000
/// the reference is 6.0e-2 to 1.3e-1 away through all blocks (smallest row cosine 0.68 to 0.96)
/// and 8.4e-3 to 2.2e-2 after eight, three and more times the bound there.
const FLOAT16_RUNS_APART: f64 = 2.0;
/// What holds at every depth whatever `depths.txt` says. In bfloat16 the reference is 8.7e-2 to
/// 2.2e-1 away through all blocks. A tower that computes something else is far outside: without
/// the SwiGLU clamp the reference moves by 3.6e-1 to 5.0e-1, without the q/k norm by 9.0e-1 to
/// 9.8e-1, with the two FP4 codes of a byte swapped by 6.2.
const MAX_RELATIVE_L2: f64 = 0.15;
const MIN_ROW_COSINE: f64 = 0.6;

/// An image of `cases.txt`.
struct Case {
    width: usize,
    height: usize,
    image: Arc<RgbImage>,
}

/// The images of `cases.txt` by name; `cell` is the side of a merge group in pixels.
fn cases(golden: &Path, cell: usize) -> Result<BTreeMap<String, Case>> {
    let mut cases = BTreeMap::new();
    for line in fs::read_to_string(golden.join("cases.txt"))?.lines() {
        let &[name, width, height] = line.split_whitespace().collect::<Vec<_>>().as_slice() else {
            bail!("cases.txt line '{line}' is not '<case> <width> <height>'");
        };
        let (width, height): (usize, usize) = (width.parse()?, height.parse()?);
        ensure!(
            width.is_multiple_of(cell) && height.is_multiple_of(cell),
            "{name}: {width}x{height} is not a multiple of {cell}, the reference would resize it"
        );
        let pixels = fs::read(golden.join(format!("{name}.rgb")))?;
        let image = Arc::new(RgbImage::new(width, height, pixels)?);
        let case = Case {
            width,
            height,
            image,
        };
        ensure!(
            cases.insert(name.to_owned(), case).is_none(),
            "cases.txt lists {name} twice"
        );
    }
    ensure!(!cases.is_empty(), "cases.txt lists no case");
    Ok(cases)
}

/// The float16 distances of `depths.txt` by number of blocks and case.
fn float16_distances(golden: &Path) -> Result<BTreeMap<usize, BTreeMap<String, f64>>> {
    let mut depths: BTreeMap<usize, BTreeMap<String, f64>> = BTreeMap::new();
    for line in fs::read_to_string(golden.join("depths.txt"))?.lines() {
        let &[name, blocks, distance] = line.split_whitespace().collect::<Vec<_>>().as_slice()
        else {
            bail!("depths.txt line '{line}' is not '<case> <blocks> <relative L2>'");
        };
        let distance: f64 = distance.parse()?;
        ensure!(
            distance.is_finite() && distance > 0.0,
            "depths.txt line '{line}': the distance is not a positive number"
        );
        let of_depth = depths.entry(blocks.parse()?).or_default();
        ensure!(
            of_depth.insert(name.to_owned(), distance).is_none(),
            "depths.txt lists {name} with {blocks} blocks twice"
        );
    }
    Ok(depths)
}

/// Takes the blocks from `blocks` on out of the arena's table. The binder binds the blocks it
/// finds, so the tower over what is left is the first `blocks` blocks with the post norm and the
/// merger of the pack.
fn keep_leading_blocks(arena: &mut WeightArena, blocks: usize) {
    let prefix = format!("{VISION_TOWER_PREFIX}blocks.");
    arena.tensors.retain(|name, _| {
        name.strip_prefix(&prefix)
            .and_then(|rest| rest.split_once('.'))
            .and_then(|(index, _)| index.parse::<usize>().ok())
            .is_none_or(|index| index < blocks)
    });
}

/// The number of blocks of the tower the binder builds from `arena`.
fn bound_blocks(
    arena: &WeightArena,
    meta: &VisionModelMetadata,
    params: &GlmTowerParams,
) -> Result<usize> {
    let tower = VisionTower::from_glm_arena(arena, meta, params)?;
    Ok(tower.config().num_layers)
}

/// How far the tower's rows are from the reference's.
struct Distance {
    /// Over all rows.
    relative_l2: f64,
    /// The cosine of every row pair, smallest first.
    cosines: Vec<f64>,
    /// The row of the smallest cosine and the norm of its reference row over the mean norm.
    worst_row: usize,
    worst_row_norm: f64,
}

impl Distance {
    fn of(got: &[u16], want: &[f32], width: usize) -> Self {
        let (mut diff2, mut want2) = (0f64, 0f64);
        let (mut cosines, mut norms) = (Vec::new(), Vec::new());
        for (got_row, want_row) in got.chunks_exact(width).zip(want.chunks_exact(width)) {
            let (mut dot, mut g2, mut w2) = (0f64, 0f64, 0f64);
            for (&g, &w) in got_row.iter().zip(want_row) {
                let (g, w) = (f64::from(f16_to_f32(g)), f64::from(w));
                dot += g * w;
                g2 += g * g;
                w2 += w * w;
                diff2 += (g - w) * (g - w);
            }
            want2 += w2;
            cosines.push(dot / (g2.sqrt() * w2.sqrt()));
            norms.push(w2.sqrt());
        }
        let worst_row = (0..cosines.len())
            .min_by(|&a, &b| cosines[a].total_cmp(&cosines[b]))
            .unwrap_or_default();
        let mean_norm = norms.iter().sum::<f64>() / norms.len() as f64;
        let worst_row_norm = norms[worst_row] / mean_norm;
        cosines.sort_by(f64::total_cmp);
        Self {
            relative_l2: (diff2 / want2).sqrt(),
            cosines,
            worst_row,
            worst_row_norm,
        }
    }

    /// The cosine one row in `one_in` lies at or below.
    fn cosine_of_one_in(&self, one_in: usize) -> f64 {
        self.cosines[(self.cosines.len() - 1) / one_in]
    }
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR, GLM_VISION_GOLDEN_DIR: the GLM-5.3-Flash checkpoint, a folder next to which the stage packs are made, and embeddings of the reference implementation"]
fn glm_tower_matches_the_reference_implementation_on_the_checkpoint() -> Result<()> {
    let golden = onecat_plan::test_env::require_path("GLM_VISION_GOLDEN_DIR")?;
    let checkpoint = checkpoint()?;
    let sess = session()?;
    let stream = sess.compute_stream();
    let mut arena = load_arena(&sess, &checkpoint, SPLIT, 0)?;
    let cfg = pack_config(&checkpoint, SPLIT, 0)?;
    let hidden = Glm5LayerSpec::from_model_config(&cfg, &whole_stage(&cfg)?)
        .hc
        .hidden_size as usize;
    let meta = VisionModelMetadata::from_model_dirs(&checkpoint, Path::new(""), true)?;
    let params = GlmTowerParams::from_model_dirs(&checkpoint, Path::new(""))?;
    // The load repacks the NVFP4 weights of the tower for the card like those of the text layers:
    // what is compared below is the tower on that layout.
    let layouts: Vec<OnecatQuantLayout> = arena
        .tensors
        .iter()
        .filter(|(name, _)| {
            name.starts_with(VISION_TOWER_PREFIX) && name.ends_with(".weight_packed")
        })
        .map(|(_, tensor)| tensor.layout)
        .collect();
    let repacked = layouts
        .iter()
        .filter(|&&layout| layout == OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2)
        .count();
    println!(
        "NVFP4 weights of the tower: {} in QPN2 of {}",
        repacked,
        layouts.len()
    );
    ensure!(
        !layouts.is_empty() && repacked == layouts.len(),
        "the tower's NVFP4 weights are not all in QPN2"
    );
    let cell = meta.patch_size * meta.merge_size;
    let cases = cases(&golden, cell)?;
    let depths = float16_distances(&golden)?;
    let whole = bound_blocks(&arena, &meta, &params)?;
    ensure!(
        depths.contains_key(&1) && depths.keys().next_back() == Some(&whole),
        "depths.txt lists the depths {:?}, expected one block up to the tower's {whole}",
        depths.keys()
    );

    // Deepest first: every depth takes more blocks out of the arena's table. Every case of every
    // depth is measured and printed before the test fails for those outside their bound.
    let mut outside = Vec::new();
    for (&blocks, float16) in depths.iter().rev() {
        ensure!(
            float16.len() == cases.len(),
            "depths.txt lists {} cases with {blocks} blocks, cases.txt {}",
            float16.len(),
            cases.len()
        );
        // The tower is cut on purpose: the binder is told the depth that is left.
        keep_leading_blocks(&mut arena, blocks);
        let params = GlmTowerParams {
            depth: blocks,
            ..params
        };
        ensure!(bound_blocks(&arena, &meta, &params)? == blocks);
        let mut bridge = glm_tower_bridge(
            &arena,
            &meta,
            &params,
            hidden as i32,
            VisionWorkspace::empty(&sess)?,
        )?;
        for (index, (name, &float16)) in float16.iter().enumerate() {
            let case = cases
                .get(name)
                .with_context(|| format!("depths.txt lists {name}, cases.txt does not"))?;
            let (rows, columns) = (case.height / cell, case.width / cell);
            let (tokens, grid) = (rows * columns, [1, rows as i32, columns as i32]);
            let file = format!("{name}.{blocks}.f32");
            let want = f32s(&fs::read(golden.join(&file))?);
            ensure!(
                want.len() == tokens * hidden,
                "{file} holds {} values, expected {tokens} x {hidden}",
                want.len()
            );
            let key = VisionCacheKey {
                content_hash: CONTENT_HASH + index as u64,
                grid_thw: grid,
            };
            let input = VisionStepInput {
                image: Arc::clone(&case.image),
                video_frames: Vec::new(),
                content_hash: key.content_hash,
                grid_thw: Some(grid),
                precomputed_embeds_fp16: None,
                step_token_positions: (0..tokens as i32).collect(),
            };
            bridge.prepare_prefill(&sess, false, &[input], stream)?;
            let got = bridge
                .embed_cache()
                .peek(key)
                .with_context(|| format!("{name}: the tower cached no embeddings"))?;
            ensure!(got.len() == want.len(), "{name}: {} values", got.len());
            let distance = Distance::of(got, &want, hidden);
            let at_most = if blocks == 1 {
                MAX_RELATIVE_L2_ONE_BLOCK
            } else {
                (FLOAT16_RUNS_APART * float16).min(MAX_RELATIVE_L2)
            };
            let (relative_l2, smallest) = (distance.relative_l2, distance.cosines[0]);
            println!(
                "{name} {}x{}, {blocks} blocks: {tokens} tokens, relative L2 {relative_l2:.3e} \
                 (at most {at_most:.3e}, the reference in float16 {float16:.3e}), row cosine \
                 smallest {smallest:.6} at row {} column {} of {rows} x {columns} (norm {:.2} of \
                 the mean), 1 % quantile {:.6}, median {:.6}",
                case.width,
                case.height,
                distance.worst_row / columns,
                distance.worst_row % columns,
                distance.worst_row_norm,
                distance.cosine_of_one_in(100),
                distance.cosine_of_one_in(2),
            );
            // Asked this way round, a distance that is not a number is outside too.
            let inside = relative_l2 <= at_most && smallest >= MIN_ROW_COSINE;
            if !inside {
                outside.push(format!(
                    "{name}, {blocks} blocks: relative L2 {relative_l2:.3e} (at most \
                     {at_most:.3e}), smallest row cosine {smallest:.6} (at least {MIN_ROW_COSINE})"
                ));
            }
        }
    }
    assert!(outside.is_empty(), "{}", outside.join("\n"));
    Ok(())
}
