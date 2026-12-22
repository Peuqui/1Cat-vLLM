// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — What computing the cos/sin rows of a step costs the GLM-5.3-Flash drafter: the
// draft pass and the context K/V fill of the engine with the table of every position against the
// engine without it (`rope.rs`), in one process and interleaved (table, rows, rows, table).
//
// Same environment and measurement as `glm_bench.rs`: CUDA-graph replays timed with events on the
// compute stream, in microseconds (less is better). `#[ignore]`d (run with `--ignored`); fails
// when the environment is unset.

use anyhow::Result;
use onecat_ops::{DevicePtr, GraphCache, Session};

use super::glm_bench::{RUNS, capture, replay_us};
use super::glm_fp16_tests::glm_host;
use super::glm_tests::{
    CASES, Case, Rig, env_paths, fill_context, load_pack, open_session, setup_rig, slot_of,
    synthetic_taps, with_round,
};
use super::{DFlash2HostConfig, SharedDFlash2Engine};
use crate::glm5::test_support::upload;

/// Times the pair is measured (table, rows, rows, table).
const ROUNDS: usize = 4;

/// Mean replay times of the graphs `table` and `rows`, two of each per round.
type PairedTimes = (Vec<f32>, Vec<f32>);

fn paired_us(sess: &Session, graphs: &GraphCache, table: u64, rows: u64) -> Result<PairedTimes> {
    let (mut with_table, mut with_rows) = (Vec::new(), Vec::new());
    for _ in 0..ROUNDS {
        with_table.push(replay_us(sess, graphs, table)?);
        with_rows.push(replay_us(sess, graphs, rows)?);
        with_rows.push(replay_us(sess, graphs, rows)?);
        with_table.push(replay_us(sess, graphs, table)?);
    }
    Ok((with_table, with_rows))
}

fn report(what: &str, (with_table, with_rows): &PairedTimes) {
    let mean = |times: &[f32]| times.iter().sum::<f32>() / times.len() as f32;
    let (table, rows) = (mean(with_table), mean(with_rows));
    eprintln!(
        "ROPE-BENCH   {what}: table {table:.1}, rows per step {rows:.1} ({:+.2} %); table \
         {with_table:.1?}, rows per step {with_rows:.1?}",
        (rows / table - 1.0) * 100.0
    );
}

/// The whole draft pass (embedding and every layer, no head) of `case` on both engines.
fn draft_pass_pair(
    rig: &Rig<'_>,
    table: &mut SharedDFlash2Engine,
    per_step: &mut SharedDFlash2Engine,
    case: &Case,
) -> Result<PairedTimes> {
    let graphs = GraphCache::new(rig.sess)?;
    let layers = rig.meta.num_layers;
    let embed = DevicePtr::from_buf(&rig.embed);
    with_round(rig, table, case, |table, table_pass| {
        with_round(rig, per_step, case, |per_step, rows_pass| {
            for (key, engine, pass) in [(0, table, table_pass), (1, per_step, rows_pass)] {
                capture(rig.sess, &graphs, key, || {
                    engine.draft_embed(pass, embed)?;
                    (0..layers).try_for_each(|d| engine.draft_layer(pass, d))
                })?;
            }
            paired_us(rig.sess, &graphs, 0, 1)
        })
    })
}

/// The context K/V fill of `rows` new rows, at the last positions the table holds, on both engines.
fn context_fill_pair(
    rig: &Rig<'_>,
    table: &SharedDFlash2Engine,
    per_step: &SharedDFlash2Engine,
    rows: usize,
) -> Result<PairedTimes> {
    let stream = rig.sess.compute_stream();
    let first = table.shared.host.max_pos - rows;
    let positions: Vec<i32> = (first..first + rows).map(|pos| pos as i32).collect();
    let slots: Vec<i32> = (first..first + rows).map(slot_of).collect();
    let d_positions = upload(rig.sess, &positions)?;
    let d_slots = upload(rig.sess, &slots)?;
    let graphs = GraphCache::new(rig.sess)?;
    for (key, engine) in [(0, table), (1, per_step)] {
        capture(rig.sess, &graphs, key, || {
            engine.populate_context_kv(
                rig.sess,
                rows as i32,
                DevicePtr::from_buf(&d_positions),
                DevicePtr::from_buf(&d_slots),
                &rig.workspace,
                stream,
            )
        })?;
    }
    paired_us(rig.sess, &graphs, 0, 1)
}

/// The kernel that computes the rows of `rows` positions, alone.
fn fill_alone_us(rig: &Rig<'_>, per_step: &SharedDFlash2Engine, rows: usize) -> Result<f32> {
    let stream = rig.sess.compute_stream();
    let first = per_step.shared.host.max_pos - rows;
    let positions: Vec<i32> = (first..first + rows).map(|pos| pos as i32).collect();
    let d_positions = upload(rig.sess, &positions)?;
    let graphs = GraphCache::new(rig.sess)?;
    capture(rig.sess, &graphs, 0, || {
        per_step.shared.rope.fill_step(
            DevicePtr::from_buf(&d_positions),
            rows as i32,
            per_step.d_ctx_rope_rows.as_ref(),
            stream,
        )
    })?;
    replay_us(rig.sess, &graphs, 0)
}

#[test]
#[ignore = "benchmark; needs GLM_DFLASH2_PACK_DIR and GLM_CHECKPOINT_DIR; run with --ignored --nocapture"]
fn rope_rows_per_step_paired_benchmark() -> Result<()> {
    let (pack, checkpoint) = env_paths()?;
    let sess = open_session()?;
    let stream = sess.compute_stream();
    let (arena, meta) = load_pack(&sess, &pack)?;
    let rig = setup_rig(&sess, &arena, &meta, &checkpoint)?;
    eprintln!(
        "ROPE-BENCH graph replays, mean of {RUNS}, us, less is better; {ROUNDS} rounds of table, \
         rows, rows, table"
    );
    for case in &CASES[..3] {
        let taps: Vec<Vec<u16>> = (0..meta.target_layer_ids.len())
            .map(|slot| synthetic_taps(case.ctx_len, slot, case.sigma))
            .collect();
        let host = |rope_rows_per_step| DFlash2HostConfig {
            rope_rows_per_step,
            ..glm_host(case.k1)
        };
        let mut table = SharedDFlash2Engine::init(&sess, &arena, &meta, host(false), stream)?;
        let mut per_step = SharedDFlash2Engine::init(&sess, &arena, &meta, host(true), stream)?;
        fill_context(&rig, &table, &taps, case.ctx_len)?;
        fill_context(&rig, &per_step, &taps, case.ctx_len)?;
        eprintln!("ROPE-BENCH {}", case.name);
        report(
            "draft pass (embed + layers, no head)",
            &draft_pass_pair(&rig, &mut table, &mut per_step, case)?,
        );
        for rows in [1usize, 7, 64, 1024] {
            report(
                &format!("context K/V fill, {rows} rows"),
                &context_fill_pair(&rig, &table, &per_step, rows)?,
            );
        }
        for rows in [case.k1, 64, 1024] {
            eprintln!(
                "ROPE-BENCH   the kernel for the rows of {rows} positions alone: {:.1}",
                fill_alone_us(&rig, &per_step, rows)?
            );
        }
    }
    Ok(())
}
