// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! GPU tests of the kernel workspaces the planner reserves per block (`glm_workspace.rs`): same
//! streams as with far larger workspaces, no write past the handed length, and 8192 rows through
//! the grouped experts. `GLM_CHECKPOINT_DIR`, `GLM5_TEST_PACK_DIR`, `GLM5_TEST_GPU` as in
//! `stage_tests`; `#[ignore]`d: they need the checkpoint.

use anyhow::Result;
use onecat_ops::DeviceView;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_plan::{
    GlmStageLayers, GlmStageScratchBytes, IndexerOwned, ModelConfig, SCRATCH_ALIGN, ScratchSlot,
};

use super::layer::Glm5ScratchPlan;
use super::stage_tests::{StepBuffers, load_arena, stage_of, token_ids, whole_stage};
use super::test_support::{
    activations, bind_prepacked_for, checkpoint, copy_out, read_streams_f32, session, upload,
};
use super::{
    Glm5Exec, Glm5LayerScratch, Glm5LayerSpec, Glm5MoeLayer, Glm5StageCapacity, Glm5StageScratch,
    Glm5Workspace,
};
use crate::blocks::scratch_arena::ScratchArena;

const ROWS: [usize; 3] = [512, 576, 1024];
const BLOCK: usize = 16;
const BLOCKS: usize = 1024 / BLOCK;
const LAYERS: std::ops::Range<usize> = 0..4;

fn capacity() -> Glm5StageCapacity {
    Glm5StageCapacity {
        max_tokens: 1024,
        max_context: (BLOCKS * BLOCK) as i32,
        max_seqs: 4,
        block_size: BLOCK as i32,
        num_blocks: BLOCKS as i32,
        indexer_ring: 16,
        prefill_overlap: false,
    }
}

impl Glm5Workspace {
    /// What a block test hands a block it runs on its own: more than any block of the model asks
    /// for, so no kernel cuts its work up.
    pub(crate) const BYTES: usize = 256 * 1024 * 1024;

    /// A workspace with an allocation of its own.
    pub(crate) fn new(sess: &Session) -> Result<Self> {
        Ok(Self(DeviceView::of(std::sync::Arc::new(
            sess.alloc_buffer(Self::BYTES)?,
        ))))
    }
}

impl Glm5LayerScratch {
    /// Without the stage's streams and embedded rows. `max_context` bounds the positions the
    /// indexer of the MLA layers scores.
    pub(crate) fn new(
        sess: &Session,
        spec: &Glm5LayerSpec,
        max_tokens: i32,
        max_context: i32,
        layers: &GlmStageLayers,
        owned: IndexerOwned,
    ) -> Result<Self> {
        Self::resized(sess, spec, max_tokens, max_context, layers, owned, |_| {})
    }

    /// `new` with the planned sizes changed by `resize` before the scratch is laid out.
    pub(crate) fn resized(
        sess: &Session,
        spec: &Glm5LayerSpec,
        max_tokens: i32,
        max_context: i32,
        layers: &GlmStageLayers,
        owned: IndexerOwned,
        resize: impl FnOnce(&mut GlmStageScratchBytes),
    ) -> Result<Self> {
        let mut plan = Glm5ScratchPlan::new(spec, layers, max_tokens, max_context, owned);
        resize(&mut plan.bytes);
        plan.bytes.streams = 0;
        plan.bytes.embedded = 0;
        let layout = plan.bytes.layout();
        let arena = ScratchArena::alloc(sess, &layout.layout)?;
        Self::from_slots(sess, &arena, &plan, &layout.slots)
    }
}

/// Sets every kernel workspace a stage has to `size` of its planned bytes.
pub(super) fn map_workspaces(bytes: &mut GlmStageScratchBytes, size: impl Fn(usize) -> usize) {
    for workspace in [
        &mut bytes.kda.workspace,
        &mut bytes.mla.workspace,
        &mut bytes.dense_workspace,
        &mut bytes.moe.workspace,
        &mut bytes.head_workspace,
    ] {
        if *workspace > 0 {
            *workspace = size(*workspace);
        }
    }
}

/// The streams of one step of `rows` tokens over `LAYERS`, as raw bits.
fn run_step(
    sess: &Session,
    stream: OnecatStream,
    rows: usize,
    make: impl FnOnce(&Glm5LayerSpec, &GlmStageLayers) -> Result<Glm5StageScratch>,
    after: impl FnOnce(&Glm5StageScratch) -> Result<()>,
) -> Result<Vec<u32>> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &whole_stage(&cfg));
    let arena = load_arena(sess, &checkpoint, "4,41", 0)?;
    let mut stage = stage_of(sess, &arena, &cfg, &spec, LAYERS, &capacity(), stream)?;
    let layers = stage.stage.scratch_layers();
    stage.scratch = make(&spec, &layers)?;
    let table: Vec<i32> = (0..BLOCKS as i32).rev().collect();
    let ids = token_ids(rows, cfg.vocab_size);
    let buffers = StepBuffers::with_block_table(sess, &ids, 0, &table)?;
    stage.stage.forward(
        sess,
        &stage.scratch,
        &stage.state,
        &buffers.batch(rows),
        buffers.token_ids(),
        None,
        stream,
    )?;
    ops_mem::stream_sync(stream)?;
    after(&stage.scratch)?;
    let hidden = spec.hc.hidden_size as usize;
    let streams = read_streams_f32(sess, stage.scratch.streams().ptr(), rows, hidden)?;
    assert!(streams.iter().all(|v| v.is_finite()), "non-finite streams");
    Ok(streams.iter().map(|v| v.to_bits()).collect())
}

fn plan_of(spec: &Glm5LayerSpec, layers: &GlmStageLayers) -> Glm5ScratchPlan {
    let cap = capacity();
    Glm5ScratchPlan::new(spec, layers, cap.max_tokens, cap.max_context, cap.owned())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR"]
fn planned_workspaces_give_the_streams_of_large_workspaces() -> Result<()> {
    let sess = session()?;
    let stream = sess.compute_stream();
    for rows in ROWS {
        let run = |large: bool| {
            run_step(
                &sess,
                stream,
                rows,
                |spec, layers| {
                    let mut plan = plan_of(spec, layers);
                    if large {
                        map_workspaces(&mut plan.bytes, |_| Glm5Workspace::BYTES);
                    }
                    let layout = plan.bytes.layout();
                    Glm5StageScratch::from_layout(&sess, &plan, layout, stream)
                },
                |_| Ok(()),
            )
        };
        assert!(run(false)? == run(true)?, "{rows} rows: the streams differ");
    }
    Ok(())
}

/// Every workspace is followed by a guard of its whole planned size. Handed half the planned size
/// the kernels cut their work up, and one that is handed more than its slot writes into the guard;
/// handed the planned size, as in serving, none needs a byte behind it.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR"]
fn no_block_writes_past_the_workspace_it_is_handed() -> Result<()> {
    for divisor in [2, 1] {
        guarded_step(divisor)?;
    }
    Ok(())
}

/// A step of 1024 rows with every workspace handed `1 / divisor` of its planned size.
fn guarded_step(divisor: usize) -> Result<()> {
    const PATTERN: u8 = 0xA5;
    let sess = session()?;
    let stream = sess.compute_stream();
    let guards = std::cell::RefCell::new(Vec::<(&'static str, ScratchSlot)>::new());
    run_step(
        &sess,
        stream,
        1024,
        |spec, layers| {
            let mut plan = plan_of(spec, layers);
            let planned = plan.bytes;
            let handed = |bytes: usize| (bytes / divisor).next_multiple_of(SCRATCH_ALIGN);
            map_workspaces(&mut plan.bytes, |bytes| handed(bytes) + bytes);
            let mut layout = plan.bytes.layout_disjoint();
            let slots = &mut layout.slots;
            for (name, slot, bytes) in [
                ("kda", &mut slots.kda.workspace, planned.kda.workspace),
                ("mla", &mut slots.mla.workspace, planned.mla.workspace),
                ("dense", &mut slots.dense_workspace, planned.dense_workspace),
                ("moe", &mut slots.moe.workspace, planned.moe.workspace),
            ] {
                assert!(bytes > 0, "{name}: the stage has no such workspace");
                slot.bytes = handed(bytes);
                let offset = slot.offset + slot.bytes;
                guards
                    .borrow_mut()
                    .push((name, ScratchSlot { offset, bytes }));
            }
            let scratch = Glm5StageScratch::from_layout(&sess, &plan, layout, stream)?;
            for &(_, guard) in guards.borrow().iter() {
                scratch
                    .arena
                    .view(guard)?
                    .memset(i32::from(PATTERN), stream)?;
            }
            Ok(scratch)
        },
        |scratch| {
            for &(name, guard) in guards.borrow().iter() {
                let view = scratch.arena.view(guard)?;
                let bytes = copy_out(&sess, view.ptr(), guard.bytes)?;
                let first = bytes.iter().position(|&b| b != PATTERN);
                assert_eq!(
                    first, None,
                    "{name} at 1/{divisor}: written behind its workspace"
                );
            }
            Ok(())
        },
    )?;
    Ok(())
}

/// 8192 rows through the experts: their W13 output alone is past 256 MiB at width 2048.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR"]
fn the_experts_run_8192_rows_in_the_planned_workspace() -> Result<()> {
    const LAYER: usize = 3;
    const STEP: usize = 8192;
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &whole_stage(&cfg));
    let sess = session()?;
    let stream = sess.compute_stream();
    let arena = load_arena(&sess, &checkpoint, "3,1,41", 1)?;
    let layer = bind_prepacked_for(
        &sess,
        spec.moe.hidden_size,
        spec.moe.moe_inter,
        |prepack, stream| Glm5MoeLayer::resolve(&arena, &spec.moe, LAYER, prepack, stream),
    )?;
    let scratch = Glm5LayerScratch::new(
        &sess,
        &spec,
        STEP as i32,
        STEP as i32,
        &GlmStageLayers::from_model_config(&cfg, LAYER, 1, false)?,
        IndexerOwned {
            seqs: 1,
            blocks_per_seq: STEP / BLOCK,
        },
    )?;
    let hidden = spec.hc.hidden_size as usize;
    let input = upload(&sess, &activations(STEP, hidden))?;
    let output = sess.alloc_buffer(STEP * hidden * 2)?;
    output.memset(0, stream)?;
    layer.forward(
        &Glm5Exec {
            sess: &sess,
            workspace: &scratch.moe_workspace,
            stream,
        },
        &scratch.moe,
        DevicePtr::from_buf(&input),
        DeviceMutPtr::from_buf(&output),
        STEP as i32,
    )?;
    ops_mem::stream_sync(stream)?;
    let all = copy_out(&sess, DevicePtr::from_buf(&output), STEP * hidden * 2)?;
    let last_row = &all[(STEP - 1) * hidden * 2..];
    assert!(
        last_row.iter().any(|&b| b != 0),
        "the last row is untouched"
    );
    Ok(())
}
