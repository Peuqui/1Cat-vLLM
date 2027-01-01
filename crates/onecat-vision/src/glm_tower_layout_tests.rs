// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of the GLM vision tower in a workspace on views: in the planner's layout for a stage's
// scratch, where its intermediates share memory, and in views that are too small. The tower is the
// small one of `glm_tower_tests`.
//
//   cargo test -p onecat-vision --locked -- --ignored --test-threads=1 glm_tower

use std::sync::Arc;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceView, Session};
use onecat_plan::{
    GlmStageScratchBytes, VisionBufferBytes, VisionWorkspaceCapacity, VisionWorkspaceDims,
};

use crate::glm_tower_tests::{Device, MiniTower, Options, TEXT, config, download, images};
use crate::preprocess::prepare_vision_batch;
use crate::tower::VisionTower;
use crate::tower_types::VISION_ROWS_PER_CHUNK;
use crate::workspace::{EncodeTarget, VisionWorkspace};

/// The encode's own buffer: one of the intermediates that share the arena.
const OWN_BUFFER: EncodeTarget = EncodeTarget::EncodeBuffer;

/// The tower in a workspace cut from one allocation in the planner's layout, where its
/// intermediates share memory, gives the output of the tower in buffers of its own, bit for bit;
/// so does a second run after the whole allocation was overwritten (what the layers of a stage
/// do between two steps with an image).
#[test]
#[ignore = "needs a GPU"]
fn glm_tower_in_the_shared_scratch_layout_equals_separate_buffers_gpu() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    let cfg = config(VISION_ROWS_PER_CHUNK);
    let mut dev = Device {
        sess: &sess,
        stream,
        keep: Vec::new(),
    };
    let mini = MiniTower::build(&mut dev, &cfg, &Options::right(VISION_ROWS_PER_CHUNK))?;
    let batch = prepare_vision_batch(&images(), &cfg.preprocess_config())?;
    let weights = mini.weights();
    let tower = VisionTower::new(cfg.clone(), weights.clone())?;
    let count = batch.total_merged_tokens * TEXT;

    let mut separate = VisionWorkspace::empty(&sess)?;
    let want = download(
        tower.encode_prepared(&sess, None, &mut separate, &batch, OWN_BUFFER, stream)?,
        count,
        stream,
    )?;

    // The planner's layout for this tower, with a step of 64 tokens.
    let capacity = VisionWorkspaceCapacity {
        // As the planner reserves it: views are never split among ranks.
        dims: VisionWorkspaceDims {
            split_slack_rows: 0,
            ..cfg.workspace_dims(&weights)
        },
        max_image_tokens: batch.total_merged_tokens,
        min_image_tokens: 1,
        dequant: weights.dequant_bytes(),
    };
    let bytes = GlmStageScratchBytes {
        vision: capacity.buffer_bytes(64),
        ..GlmStageScratchBytes::default()
    };
    let layout = bytes.layout();
    let arena = DeviceView::of(Arc::new(sess.alloc_buffer(layout.layout.total())?));
    let views = layout
        .slots
        .vision
        .try_map(|slot| arena.sub(slot.offset, slot.bytes))?;
    assert!(
        layout.layout.total() < bytes.vision.total(),
        "the intermediates share memory in this layout"
    );
    let mut shared = VisionWorkspace::from_views(views);
    for poison in [0xFF, 0x55] {
        ops_mem::memset_async(arena.mut_ptr(), poison, arena.len(), stream)?;
        let got = download(
            tower.encode_prepared(&sess, None, &mut shared, &batch, OWN_BUFFER, stream)?,
            count,
            stream,
        )?;
        assert_eq!(got, want, "after the arena was set to {poison:#x}");
    }
    Ok(())
}

/// A workspace on views never allocates: a batch larger than the views is refused and the buffer
/// that is too small is named.
#[test]
#[ignore = "needs a GPU"]
fn glm_tower_workspace_on_views_refuses_a_larger_batch_gpu() -> Result<()> {
    let sess = Session::new(0)?;
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    let cfg = config(VISION_ROWS_PER_CHUNK);
    let mut dev = Device {
        sess: &sess,
        stream,
        keep: Vec::new(),
    };
    let mini = MiniTower::build(&mut dev, &cfg, &Options::right(VISION_ROWS_PER_CHUNK))?;
    let batch = prepare_vision_batch(&images(), &cfg.preprocess_config())?;
    let weights = mini.weights();
    let tower = VisionTower::new(cfg.clone(), weights.clone())?;

    let dims = cfg.workspace_dims(&weights);
    let need = dims.buffer_bytes(
        batch.total_patches,
        batch.num_images,
        0,
        weights.dequant_bytes(),
    );
    let one_short = VisionBufferBytes {
        hidden: need.hidden - 2,
        ..need
    };
    let views = one_short.try_map(|bytes| {
        sess.alloc_buffer(*bytes)
            .map(|buffer| DeviceView::of(Arc::new(buffer)))
    })?;
    let mut workspace = VisionWorkspace::from_views(views);
    let err = tower
        .encode_prepared(&sess, None, &mut workspace, &batch, OWN_BUFFER, stream)
        .unwrap_err()
        .to_string();
    assert!(err.contains("hidden") && err.contains("fixed"), "{err}");
    Ok(())
}
