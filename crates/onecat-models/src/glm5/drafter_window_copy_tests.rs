// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU test of the host copies of the drafter's window while their card copy has not run yet.
// `demote` reads the window on the host and `promote` overwrites it there; both have to wait for
// the copy that `save` or `restore` left on the stream. The stream is kept busy with fills in front
// of that copy, and nothing synchronizes it before the host call.
//
// Environment as in `drafter_scratch_tests.rs`; `#[ignore]`d.

use anyhow::{Context, Result};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, PinnedBuf, Session};
use onecat_plan::{DRAFT_WINDOW_HEADER_BYTES, ModelConfig};

use super::drafter_prefix_tests::{Bench, load, on_the_last_stage};
use super::test_support::download;
use crate::blocks::dflash2::prefix_window::RowSpan;

/// The ring slot and the snapshot under test.
const SLOT: usize = 1;
const SNAPSHOT: usize = 0;
/// Fills of `BUSY_BYTES` queued in front of a copy: several hundred milliseconds of card work.
const BUSY_BYTES: usize = 256 << 20;
const BUSY_FILLS: usize = 2000;

fn keep_busy(sess: &Session, scratch: &DeviceBuffer) -> Result<()> {
    for _ in 0..BUSY_FILLS {
        ops_mem::memset_async(
            DeviceMutPtr::from_buf_offset(scratch, 0),
            0,
            scratch.len(),
            sess.compute_stream(),
        )?;
    }
    Ok(())
}

fn run(bench: &Bench<'_>, cfg: &ModelConfig, rank: usize) -> Result<()> {
    let sess = bench.sess;
    let stream = sess.compute_stream();
    let mut runner = load(bench, cfg, rank)?;
    let shared = runner.draft_mut()?.engine.shared();
    let windows = runner.draft_windows().context("no drafter windows")?;
    let scratch = sess.alloc_buffer(BUSY_BYTES)?;
    let caches: Vec<&DeviceBuffer> = shared.k_caches.iter().chain(&shared.v_caches).collect();
    let part = (windows.host_bytes() - DRAFT_WINDOW_HEADER_BYTES) / caches.len();

    let fill_slot = |value: i32| -> Result<()> {
        for &cache in &caches {
            let dst = DeviceMutPtr::from_buf_offset(cache, SLOT * part);
            ops_mem::memset_async(dst, value, part, stream)?;
        }
        Ok(())
    };
    let slot_holds = |value: u8| -> Result<bool> {
        let mut all = true;
        for &cache in &caches {
            let bytes = download::<u8>(sess, cache, cache.len())?;
            all &= bytes[SLOT * part..][..part].iter().all(|&b| b == value);
        }
        Ok(all)
    };
    let mut image = PinnedBuf::<u8>::new(windows.host_bytes())?;
    let mut rows = RowSpan::default();
    rows.commit(0, 40);

    // A window that already holds an older copy.
    fill_slot(0x11)?;
    windows.save(&shared, SLOT, rows, SNAPSHOT, stream)?;
    ops_mem::stream_sync(stream)?;

    // The demotion of a window whose save is still queued.
    fill_slot(0x22)?;
    keep_busy(sess, &scratch)?;
    windows.save(&shared, SLOT, rows, SNAPSHOT, stream)?;
    windows.demote(SNAPSHOT, image.as_host_mut_ptr())?;
    assert!(
        image[DRAFT_WINDOW_HEADER_BYTES..]
            .iter()
            .all(|&b| b == 0x22),
        "rank {rank}: the demotion did not wait for the copy from the card"
    );
    ops_mem::stream_sync(stream)?;

    // A promotion into a window whose restore is still queued.
    image[DRAFT_WINDOW_HEADER_BYTES..].fill(0x33);
    fill_slot(0x44)?;
    keep_busy(sess, &scratch)?;
    let restored = windows.restore(&shared, SNAPSHOT, SLOT, stream)?;
    windows.promote(image.as_host_ptr(), SNAPSHOT)?;
    ops_mem::stream_sync(stream)?;
    assert_eq!(restored, rows);
    assert!(
        slot_holds(0x22)?,
        "rank {rank}: the promotion overwrote the window before its copy to the card had run"
    );
    image.fill(0);
    windows.demote(SNAPSHOT, image.as_host_mut_ptr())?;
    assert!(
        image[DRAFT_WINDOW_HEADER_BYTES..]
            .iter()
            .all(|&b| b == 0x33),
        "rank {rank}: the promoted window is not in place"
    );
    eprintln!("rank {rank}: {part} bytes a part, {} parts", caches.len());
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM_DFLASH2_DRAFTER_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint, the drafter and two cards"]
fn the_host_copies_of_a_drafter_window_wait_for_their_card_copy() -> Result<()> {
    on_the_last_stage(run)
}
