// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Tests of the aux tap plan and of the tap capture. The plan tests need no GPU. The capture test
// is `#[ignore]`d (it needs a GPU) and runs on the device `GLM5_TEST_GPU` names, device 0 when it is unset.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, Session};
use onecat_plan::test_env;
use onecat_weights::gguf_dequant::f32_to_f16;

use super::aux_taps::{AuxTapPlan, AuxTaps};

/// The drafter's tap layers of GLM-5.3-Flash and its 45 layers.
const TAP_LAYERS: [usize; 5] = [5, 14, 24, 33, 42];
const TOTAL_LAYERS: usize = 45;

/// Stage layer ranges of a partition.
fn ranges(partition: &[usize]) -> Vec<std::ops::Range<usize>> {
    partition
        .iter()
        .scan(0, |start, &len| {
            let range = *start..*start + len;
            *start += len;
            Some(range)
        })
        .collect()
}

/// `(received, held)` of each stage, and the stage that takes each tap.
type Assignment = (Vec<(usize, usize)>, Vec<usize>);

/// The assignment the plans of a partition's stages make.
fn assignment(partition: &[usize]) -> Result<Assignment> {
    let plans = ranges(partition)
        .into_iter()
        .map(|layers| AuxTapPlan::new(&TAP_LAYERS, layers, TOTAL_LAYERS))
        .collect::<Result<Vec<_>>>()?;
    let counts = plans.iter().map(|p| (p.received(), p.held())).collect();
    let owners = TAP_LAYERS
        .iter()
        .map(|&layer| {
            plans
                .iter()
                .position(|plan| plan.own_slot_after(layer).is_some())
                .expect("every tap layer belongs to one stage")
        })
        .collect();
    Ok((counts, owners))
}

#[test]
fn taps_land_on_the_stages_that_run_their_layers() -> Result<()> {
    // Production partition: stage 4 runs layers 35..45 and so holds tap 42 only; the other four
    // each hold their own and everything before.
    let (counts, owners) = assignment(&[14, 7, 7, 7, 10])?;
    assert_eq!(owners, [0, 1, 2, 3, 4]);
    assert_eq!(counts, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]);

    // Stage 2 (layers 17..24) runs no tap layer: tap 24 is the first layer of stage 3.
    let (counts, owners) = assignment(&[10, 7, 7, 11, 10])?;
    assert_eq!(owners, [0, 1, 3, 3, 4]);
    assert_eq!(counts, [(0, 1), (1, 2), (2, 2), (2, 4), (4, 5)]);

    let (counts, owners) = assignment(&[9, 9, 9, 9, 9])?;
    assert_eq!(owners, [0, 1, 2, 3, 4]);
    assert_eq!(counts, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]);
    Ok(())
}

#[test]
fn one_stage_holds_all_taps_without_receiving() -> Result<()> {
    let plan = AuxTapPlan::new(&TAP_LAYERS, 0..TOTAL_LAYERS, TOTAL_LAYERS)?;
    assert_eq!((plan.received(), plan.held()), (0, 5));
    Ok(())
}

#[test]
fn a_stage_before_the_first_tap_holds_none() -> Result<()> {
    let plan = AuxTapPlan::new(&TAP_LAYERS, 0..5, TOTAL_LAYERS)?;
    assert_eq!((plan.received(), plan.held()), (0, 0));
    assert_eq!(plan.own_slot_after(4), None);
    Ok(())
}

#[test]
fn invalid_tap_lists_are_refused() {
    assert!(AuxTapPlan::new(&[5, 5], 0..10, TOTAL_LAYERS).is_err());
    assert!(AuxTapPlan::new(&[14, 5], 0..10, TOTAL_LAYERS).is_err());
    assert!(AuxTapPlan::new(&[45], 0..10, TOTAL_LAYERS).is_err());
    assert!(AuxTapPlan::new(&[5], 40..46, TOTAL_LAYERS).is_err());
    assert!(AuxTapPlan::new(&[5], 10..10, TOTAL_LAYERS).is_err());
}

/// What the capture kernel computes, on the host: the four streams summed left to right, times a
/// quarter, rounded to FP16.
fn contract(streams: &[f32], tokens: usize, hidden: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(tokens * hidden);
    for token in 0..tokens {
        let row = &streams[token * 4 * hidden..(token + 1) * 4 * hidden];
        for i in 0..hidden {
            let sum = ((row[i] + row[hidden + i]) + row[2 * hidden + i]) + row[3 * hidden + i];
            out.push(f32_to_f16(sum * 0.25));
        }
    }
    out
}

fn pattern(count: usize, salt: u32) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let x = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(salt) >> 8;
            (x % 40_001) as f32 / 4.0 - 5_000.0
        })
        .collect()
}

#[test]
#[ignore = "needs a GPU (device GLM5_TEST_GPU, 0 when unset)"]
fn capture_writes_the_mean_of_the_streams_into_the_slot_of_the_layer() -> Result<()> {
    let device = test_env::gpu_device()?;
    let (hidden, max_tokens, tokens) = (4096usize, 64usize, 37usize);
    let sess = Session::new(device)?;
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    // Stage 1 of the partition 10,7,7,11,10: layers 10..17, received tap 5, own tap 14.
    let plan = AuxTapPlan::new(&TAP_LAYERS, 10..17, TOTAL_LAYERS)?;
    let taps = AuxTaps::alloc(&sess, plan, hidden as i32, max_tokens, stream)?
        .expect("the stage holds taps");
    assert_eq!(taps.ingress_lanes().len(), 1);
    assert_eq!(taps.egress_lanes().len(), 2);

    let host_streams = pattern(tokens * 4 * hidden, 7);
    let streams = sess.alloc_buffer(host_streams.len() * 4)?;
    ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&streams), &host_streams, stream)?;
    let streams_ptr = DevicePtr::from_buf(&streams);

    // Layers that are no tap of this stage capture nothing.
    for layer in [10, 13, 16, 24] {
        taps.capture_after_layer(layer, streams_ptr, 0..tokens, stream)?;
    }
    let mut slot1 = vec![0u16; max_tokens * hidden];
    ops_mem::memcpy_d2h_slice_async(&mut slot1, taps.slot(1)?, stream)?;
    ops_mem::stream_sync(stream)?;
    assert!(slot1.iter().all(|&bits| bits == 0));

    taps.capture_after_layer(14, streams_ptr, 0..tokens, stream)?;
    ops_mem::memcpy_d2h_slice_async(&mut slot1, taps.slot(1)?, stream)?;
    let mut slot0 = vec![1u16; max_tokens * hidden];
    ops_mem::memcpy_d2h_slice_async(&mut slot0, taps.slot(0)?, stream)?;
    ops_mem::stream_sync(stream)?;
    let expected = contract(&host_streams, tokens, hidden);
    assert_eq!(
        slot1[..tokens * hidden],
        expected[..],
        "tap 14 differs from the host mean"
    );
    assert!(
        slot1[tokens * hidden..].iter().all(|&bits| bits == 0),
        "rows beyond the step must stay untouched"
    );
    assert!(
        slot0.iter().all(|&bits| bits == 0),
        "the received slot is the handover's, capture must not write it"
    );
    assert!(taps.slot(2).is_err());

    // The rows of a half: the same rows of the slot, and no other row changes.
    let other_streams = pattern(tokens * 4 * hidden, 11);
    ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&streams), &other_streams, stream)?;
    let half = 16..29;
    taps.capture_after_layer(14, streams_ptr, half.clone(), stream)?;
    ops_mem::memcpy_d2h_slice_async(&mut slot1, taps.slot(1)?, stream)?;
    ops_mem::stream_sync(stream)?;
    let mut mixed = expected;
    let values = half.start * hidden..half.end * hidden;
    mixed[values.clone()].copy_from_slice(&contract(&other_streams, tokens, hidden)[values]);
    assert_eq!(slot1[..tokens * hidden], mixed[..], "rows {half:?}");
    assert!(
        taps.capture_after_layer(14, streams_ptr, 0..max_tokens + 1, stream)
            .is_err()
    );
    Ok(())
}
