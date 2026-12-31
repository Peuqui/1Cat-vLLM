// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of the host tier of the KDA snapshot with real weights: a snapshot that goes to host
// memory and comes back into another snapshot slot restores the state bit for bit. Environment as
// in `prefix_tests.rs`; the tests are `#[ignore]`d: they need the checkpoint.

use anyhow::Result;
use onecat_ops::mem::stream_sync;
use onecat_ops::{Comm, Event, PinnedBuf, Session, Stream};
use onecat_plan::{ModelConfig, kda_slot_bytes};

use super::Glm5Runner;
use super::Glm5RunnerConfig;
use super::prefix_tests::{execute, own_table, runner_config};
use super::runner_spec_tests::{Place, assert_same, kda_state, prompt_of};
use super::stage_tests::config_of_pack;
use super::test_support::load_rank_pack;
use super::test_support::{checkpoint, on_cards, session, tp_pack};
use crate::ModelRunner;

/// Tokens of the sequence whose state is snapshotted.
const TOKENS: usize = 64;

fn round_trip(
    sess: &Session,
    comm: Option<&Comm>,
    cfg: &ModelConfig,
    pack: &std::path::Path,
    config: &Glm5RunnerConfig,
    rank: usize,
    width: usize,
) -> Result<()> {
    let mut runner = Glm5Runner::new(
        sess,
        load_rank_pack(sess, comm, pack, rank, width)?,
        cfg,
        config,
        rank,
    )?;
    let prompt = prompt_of(&runner, cfg, TOKENS);
    let place = Place {
        slot: 0,
        table: own_table(0),
    };
    execute(&mut runner, sess, comm, &prompt, 0..TOKENS, &place, true)?;
    let want = kda_state(&runner, sess, 0)?;
    assert!(!want.is_empty(), "the stage has no KDA layer to snapshot");
    // Slot 1 holds the state of a shorter sequence, so that a restore that did nothing shows.
    let other = Place {
        slot: 1,
        table: own_table(1),
    };
    execute(&mut runner, sess, comm, &prompt, 0..40, &other, true)?;
    assert!(
        kda_state(&runner, sess, 1)? != want,
        "the two slots already agree"
    );

    let first = runner.gdn_prefix_slot_start();
    let second = first + 1;
    let stream = sess.compute_stream();
    runner.save_gdn_states(&[(0, first)], stream)?;

    // The planner budgets a rank's snapshot as this many bytes.
    let bytes = runner.gdn_host_bytes_per_slot();
    let planned = runner.kda_pool.layers.len() as u64 * kda_slot_bytes(cfg, config.tp.kda_heads);
    assert_eq!(bytes as u64, planned, "host bytes of one snapshot");

    let host = PinnedBuf::<u8>::new(bytes)?;
    let dma = Stream::new(sess, false)?;
    let done = Event::new(sess, false)?;
    stream_sync(sess.compute_stream())?;
    let moved = runner.evict_gdn_slot_to_host_async(
        first as usize,
        host.as_host_mut_ptr(),
        dma.raw(),
        &done,
    )?;
    assert_eq!(moved, bytes);
    dma.sync()?;
    // Nothing of the second snapshot slot may survive from the device copy.
    let moved = runner.prefetch_gdn_slot_from_host_async(
        host.as_host_ptr(),
        second as usize,
        dma.raw(),
        &done,
    )?;
    assert_eq!(moved, bytes);
    dma.sync()?;
    runner.restore_gdn_states(&[(second, 1)], stream)?;
    assert_same(
        "KDA state after host round trip",
        &kda_state(&runner, sess, 1)?,
        &want,
    );
    eprintln!("rank {rank}: {bytes} bytes through host memory, KDA state bit-identical");
    Ok(())
}

fn run_stage(split: &str, stage: usize, width: usize) -> Result<()> {
    let checkpoint = checkpoint()?;
    let pack = tp_pack(&checkpoint, split, stage, width)?;
    let cfg = config_of_pack(&checkpoint, &pack)?;
    let config = runner_config(&cfg, width)?;
    if width == 1 {
        return round_trip(&session()?, None, &cfg, &pack, &config, 0, 1);
    }
    on_cards(width, |rank, sess, comm| {
        round_trip(sess, Some(comm), &cfg, &pack, &config, rank, width)
    })?;
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the GLM-5.3-Flash checkpoint and the folder the stage packs are in"]
fn a_snapshot_returns_from_host_memory_bit_for_bit() -> Result<()> {
    run_stage("43,2", 1, 1)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn the_snapshots_of_two_cards_return_from_host_memory_bit_for_bit() -> Result<()> {
    run_stage("1,44", 0, 2)
}
