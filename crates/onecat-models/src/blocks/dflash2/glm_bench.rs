// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// micro-benchmark of one GLM-5.3-Flash DFlash2 drafter pass on the shared engine.
//
// Same environment as `glm_tests.rs`. Times are CUDA-graph replays measured with events on the
// compute stream (mean over `RUNS` replays after `WARMUP` replays), in microseconds (less is better).
// `#[ignore]`d (run with `--ignored`); fails when the environment is unset.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DevicePtr, Event, GraphCache, Session};
use onecat_plan::{KvCodecKind, ModelFamily};

use super::SharedDFlash2Engine;
use super::glm_tests::{
    CASES, Case, Rig, env_paths, fill_context, host_config, init_glm_engine, load_pack,
    open_session, setup_rig, slot_of, synthetic_taps, with_round,
};
use crate::glm5::test_support::upload;

const WARMUP: usize = 20;
pub(super) const RUNS: usize = 200;

/// Mean replay time of the graph `key` in microseconds.
pub(super) fn replay_us(sess: &Session, graphs: &GraphCache, key: u64) -> Result<f32> {
    let stream = sess.compute_stream();
    for _ in 0..WARMUP {
        graphs.launch(key, stream)?;
    }
    let (start, end) = (Event::new(sess, true)?, Event::new(sess, true)?);
    ops_mem::stream_sync(stream)?;
    start.record(stream)?;
    for _ in 0..RUNS {
        graphs.launch(key, stream)?;
    }
    end.record(stream)?;
    end.sync()?;
    Ok(Event::elapsed_us(&start, &end)? / RUNS as f32)
}

pub(super) fn capture(
    sess: &Session,
    graphs: &GraphCache,
    key: u64,
    work: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let stream = sess.compute_stream();
    graphs.begin_capture(stream)?;
    work()?;
    graphs.end_capture(key, stream)?;
    Ok(())
}

/// Graph timings of the embedding, every layer and the whole pass for `case`.
fn draft_pass_times(
    rig: &Rig<'_>,
    engine: &mut SharedDFlash2Engine,
    case: &Case,
) -> Result<Vec<f32>> {
    let graphs = GraphCache::new(rig.sess)?;
    let layers = rig.meta.num_layers;
    let embed = DevicePtr::from_buf(&rig.embed);
    with_round(rig, engine, case, |engine, pass| {
        capture(rig.sess, &graphs, 0, || {
            engine.draft_embed(pass, embed, None).map(drop)
        })?;
        // The rows of the round's positions, as the graph of the embedding leaves them.
        let rope = engine.draft_embed(pass, embed, None)?;
        for d in 0..layers {
            capture(rig.sess, &graphs, 1 + d as u64, || {
                engine.draft_layer(pass, rope, d)
            })?;
        }
        capture(rig.sess, &graphs, 100, || {
            let rope = engine.draft_embed(pass, embed, None)?;
            (0..layers).try_for_each(|d| engine.draft_layer(pass, rope, d))
        })?;
        let mut times = (0..=layers as u64)
            .map(|key| replay_us(rig.sess, &graphs, key))
            .collect::<Result<Vec<_>>>()?;
        times.push(replay_us(rig.sess, &graphs, 100)?);
        Ok(times)
    })
}

/// Graph time of the context K/V fill (fc, norm, K/V projections of all layers, RoPE, cache write)
/// for `rows` new context rows.
fn context_fill_us(rig: &Rig<'_>, engine: &SharedDFlash2Engine, rows: usize) -> Result<f32> {
    let stream = rig.sess.compute_stream();
    let positions: Vec<i32> = (0..rows as i32).collect();
    let slots: Vec<i32> = (0..rows).map(slot_of).collect();
    let d_positions = upload(rig.sess, &positions)?;
    let d_slots = upload(rig.sess, &slots)?;
    let graphs = GraphCache::new(rig.sess)?;
    capture(rig.sess, &graphs, 0, || {
        engine.populate_context_kv(
            rig.sess,
            rows as i32,
            DevicePtr::from_buf(&d_positions),
            DevicePtr::from_buf(&d_slots),
            &rig.workspace,
            stream,
        )
    })?;
    replay_us(rig.sess, &graphs, 0)
}

#[test]
#[ignore = "benchmark; needs GLM_DFLASH2_PACK_DIR and GLM_CHECKPOINT_DIR; run with --ignored --nocapture"]
fn glm_drafter_micro_benchmark() -> Result<()> {
    let (pack, checkpoint) = env_paths()?;
    let sess = open_session()?;
    let (arena, meta) = load_pack(&sess, &pack)?;
    let rig = setup_rig(&sess, &arena, &meta, &checkpoint)?;
    for index in [0, 1, 2] {
        let case = &CASES[index];
        let taps: Vec<Vec<u16>> = (0..meta.target_layer_ids.len())
            .map(|slot| synthetic_taps(case.ctx_len, slot, case.sigma))
            .collect();
        let mut engine = init_glm_engine(
            &sess,
            &arena,
            &meta,
            host_config(
                case.k1,
                KvCodecKind::Fp16,
                ModelFamily::Glm5Next.dflash2_mlp_down_row_scale_floor(),
            ),
            sess.compute_stream(),
        )?;
        fill_context(&rig, &engine, &taps, case.ctx_len)?;
        let t = draft_pass_times(&rig, &mut engine, case)?;
        let layers = meta.num_layers;
        eprintln!(
            "BENCH {} (graph replay, mean of {RUNS}, us, less is better)",
            case.name
        );
        eprintln!("BENCH   embed {:.1}", t[0]);
        for d in 0..layers {
            eprintln!("BENCH   layer {d} {:.1}", t[1 + d]);
        }
        eprintln!(
            "BENCH   whole pass (embed + {layers} layers, no head) {:.1}",
            t[layers + 1]
        );
        for rows in [1usize, 4, 7] {
            eprintln!(
                "BENCH   context K/V fill, {rows} rows {:.1}",
                context_fill_us(&rig, &engine, rows)?
            );
        }
    }
    Ok(())
}
