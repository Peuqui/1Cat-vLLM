// SPDX-License-Identifier: Apache-2.0
// GPU tests of the drafter taps of a GLM-5.3-Flash stage with real weights. Environment as in
// `stage_tests.rs`; the tests are `#[ignore]`d: they need the checkpoint.
//
// * the taps a first stage of four layers takes after layers 1 and 3 against the mean of the four
//   streams on the host, read between the layers (layer 1) and after the stage (layer 3), through
//   the stage path and through the runner;
// * the handover lanes the runner declares for them.

use std::ops::Range;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_plan::ModelConfig;
use onecat_weights::gguf_dequant::f32_to_f16;

use super::runner_tests::{config, single_sequence_step};
use super::stage_tests::{StepBuffers, capacity, load_arena, pack_config, token_ids};
use super::test_support::{checkpoint, read_streams_f32, session};
use super::{Glm5LayerSpec, Glm5Runner, Glm5RunnerConfig, Glm5Stage, Glm5StageScratch};
use crate::blocks::{AuxTapPlan, AuxTaps, HybridGdnPool};
use crate::{ModelRunner, PipelineStage};

const STREAMS: usize = 4;
/// Layers of the stage under test (stage 0 of the `4,41` pack) and the taps taken after layers
/// 1 and 3 of it.
const LAYERS: Range<usize> = 0..4;
const TAP_LAYERS: [usize; 2] = [1, 3];
const TOTAL_LAYERS: usize = 45;

/// What the capture kernel computes from `[tokens, 4, hidden]` FP32 streams, on the host.
fn contract(streams: &[f32], hidden: usize) -> Vec<u16> {
    streams
        .chunks(STREAMS * hidden)
        .flat_map(|row| {
            (0..hidden).map(move |i| {
                let sum = ((row[i] + row[hidden + i]) + row[2 * hidden + i]) + row[3 * hidden + i];
                f32_to_f16(sum * 0.25)
            })
        })
        .collect()
}

fn read_slot(
    taps: &AuxTaps,
    slot: usize,
    tokens: usize,
    hidden: usize,
    sess: &onecat_ops::Session,
) -> Result<Vec<u16>> {
    let mut out = vec![0u16; tokens * hidden];
    ops_mem::memcpy_d2h_slice_async(&mut out, taps.slot(slot)?, sess.compute_stream())?;
    ops_mem::stream_sync(sess.compute_stream())?;
    Ok(out)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn stage_taps_equal_the_mean_of_the_streams_after_their_layers() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &super::stage_tests::whole_stage(&cfg));
    let hidden = spec.hc.hidden_size as usize;
    let sess = session()?;
    let stream = sess.compute_stream();
    let arena = load_arena(&sess, &checkpoint, "4,41", 0)?;
    let tokens = 20usize;
    let cap = capacity(tokens as i32);
    let stage = Glm5Stage::resolve(&sess, &arena, &cfg, &spec, LAYERS)?;
    let pool = HybridGdnPool::alloc(
        &sess,
        &stage.kda_pool_config(super::stage_tests::SLOT as usize + 1, 0),
        stream,
    )?;
    let mut scratch = Glm5StageScratch::new(&sess, &stage, &cap, stream)?;
    let state = super::Glm5StageState::new(&sess, &stage, &cap, &pool, stream)?;
    let plan = AuxTapPlan::new(&TAP_LAYERS, LAYERS, TOTAL_LAYERS)?;
    scratch.attach_aux_taps(AuxTaps::alloc(&sess, plan, hidden as i32, tokens, stream)?);

    let ids = token_ids(tokens, cfg.vocab_size);
    let buffers = StepBuffers::new(&sess, &ids, 0)?;
    let batch = buffers.batch(tokens);
    let mut after_layer_1 = Vec::new();
    stage.forward_with(
        &sess,
        &scratch,
        &state,
        &batch,
        buffers.token_ids(),
        None,
        stream,
        |_| Ok(()),
        |index| {
            // Before layer 2: the streams after layer 1.
            if index == 2 {
                after_layer_1 = read_streams_f32(&sess, scratch.streams().ptr(), tokens, hidden)?;
            }
            Ok(())
        },
    )?;
    ops_mem::stream_sync(stream)?;
    let after_layer_3 = read_streams_f32(&sess, scratch.streams().ptr(), tokens, hidden)?;

    let taps = scratch.aux_taps().expect("the stage holds both taps");
    assert_eq!(taps.plan().held(), 2);
    for (slot, streams) in [(0, &after_layer_1), (1, &after_layer_3)] {
        assert!(streams.iter().any(|v| *v != 0.0), "degenerate streams");
        assert_eq!(
            read_slot(taps, slot, tokens, hidden, &sess)?,
            contract(streams, hidden),
            "tap {slot} differs from the host mean"
        );
    }
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn runner_declares_the_taps_as_aux_egress_and_takes_them() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = pack_config(&checkpoint, "4,41", 0)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &super::stage_tests::whole_stage(&cfg));
    let hidden = spec.hc.hidden_size as usize;
    let sess = session()?;
    let stream = sess.compute_stream();
    let mut runner = Glm5Runner::new(
        &sess,
        load_arena(&sess, &checkpoint, "4,41", 0)?,
        &cfg,
        &Glm5RunnerConfig {
            tap_layers: TAP_LAYERS.to_vec(),
            ..config(&cfg)
        },
        0,
    )?;
    assert!(runner.is_first_stage() && !runner.is_last_stage());
    // The first stage receives nothing and hands both taps on, after the streams.
    assert!(runner.handover_aux_ingress().is_empty());
    let lanes = runner.handover_aux_egress();
    assert_eq!(lanes.len(), 2);
    assert!(lanes.iter().all(|lane| lane.bytes_per_token == hidden * 2));

    let tokens = 7usize;
    let ids = token_ids(tokens, cfg.vocab_size);
    let step = single_sequence_step(&ids, 0, true);
    runner.prepare_step(&sess, &step, stream)?;
    runner.forward_prepared(&sess, None, step.forward_dims(), None, stream)?;
    ops_mem::stream_sync(stream)?;
    let (egress, _) = runner.handover_egress();
    let streams = read_streams_f32(&sess, egress, tokens, hidden)?;
    let taps = runner.aux_taps().expect("the runner holds taps");
    // Tap 1 is taken after layer 3, the stage's last: the streams it hands on.
    assert_eq!(
        read_slot(taps, 1, tokens, hidden, &sess)?,
        contract(&streams, hidden)
    );
    assert!(
        read_slot(taps, 0, tokens, hidden, &sess)?
            .iter()
            .any(|bits| *bits != 0),
        "tap 0 was not taken"
    );
    Ok(())
}
