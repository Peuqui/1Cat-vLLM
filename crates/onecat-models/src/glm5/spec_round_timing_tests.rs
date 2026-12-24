// SPDX-License-Identifier: Apache-2.0
// Timing of the speculative round of the last GLM-5.3-Flash stage (layer 44, LM head, drafter) on
// one card and on two, with the verify graph of seven tokens: the calls of the engine's round
// (`spec_tp_tests.rs::drive`), timed on the host and with events on the stream. The inputs are
// synthetic and the same for both widths. Reports the median of each part over the rounds after
// the first few. The timings only count when the 1-minute load is below `MAX_LOAD` at the start; the
// test fails otherwise. The load at the end is printed but not judged: it holds the threads that
// read the packs of this test, which raise it by about five.
//
// Needs `GLM_CHECKPOINT_DIR`, `GLM_DFLASH2_DRAFTER_DIR`, `GLM5_TEST_TP_PACKS_DIR`,
// `GLM5_TEST_TP_GPUS`; `#[ignore]`d.

use std::sync::Barrier;

use anyhow::{Context, Result, ensure};
use onecat_plan::ModelConfig;

use super::spec_tp_tests::{
    DRAFTS, Mode, PROMPT, RoundTiming, Synthetic, TAP_LAYERS, drive, packs,
};
use super::test_support::{checkpoint, on_cards, session};

/// Rounds per run, and the first ones that do not count (first launches, lazy initialisation).
const ROUNDS: usize = 16;
const WARMUP: usize = 4;
/// The 1-minute load average at the start above which a timing is not a measurement.
const MAX_LOAD: f32 = 8.0;

fn load_average() -> Result<f32> {
    std::fs::read_to_string("/proc/loadavg")?
        .split_whitespace()
        .next()
        .context("/proc/loadavg is empty")?
        .parse()
        .context("/proc/loadavg does not start with a number")
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// The timings of every rank of a stage of `width` cards.
fn run(cfg: &ModelConfig, width: usize) -> Result<Vec<Vec<RoundTiming>>> {
    let (pack, drafter) = packs(width)?;
    let order: Vec<usize> = (0..TAP_LAYERS.len()).collect();
    let synthetic = Synthetic::new(
        cfg.hidden_size,
        PROMPT + ROUNDS * (DRAFTS + 1) + 1,
        &order,
        0,
    );
    let barrier = Barrier::new(width);
    let mode = Mode {
        graph: Some(&barrier),
        rounds: ROUNDS,
    };
    let traces = if width == 1 {
        vec![drive(
            &session()?,
            None,
            cfg,
            &pack,
            &drafter,
            &synthetic,
            0,
            1,
            mode,
            None,
        )?]
    } else {
        on_cards(width, |rank, sess, comm| {
            drive(
                sess,
                Some(comm),
                cfg,
                &pack,
                &drafter,
                &synthetic,
                rank,
                width,
                mode,
                None,
            )
        })?
    };
    Ok(traces.into_iter().map(|trace| trace.timings).collect())
}

fn report(label: &str, timings: &[RoundTiming]) {
    let part = |f: fn(&RoundTiming) -> f64| median(timings[WARMUP..].iter().map(f).collect());
    eprintln!(
        "{label}: round {:.2} ms wall | host before launch {:.2} | verify graph + argmax {:.2} (stream) | context commit {:.2} (stream) | draft round {:.2} (stream), call {:.2} (wall) | wait for drafts {:.2} (wall)",
        part(|t| t.round_wall_ms),
        part(|t| t.host_prepare_ms),
        part(|t| t.verify_gpu_ms),
        part(|t| t.commit_gpu_ms),
        part(|t| t.draft_gpu_ms),
        part(|t| t.enqueue_wall_ms),
        part(|t| t.finish_wall_ms),
    );
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM_DFLASH2_DRAFTER_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS and a quiet machine"]
fn the_speculative_round_of_the_last_stage_on_two_cards_against_one() -> Result<()> {
    let cfg = ModelConfig::from_model_dir(&checkpoint()?)?;
    // The packs first (a run without cards only makes them).
    packs(1)?;
    packs(2)?;
    let load_before = load_average()?;
    let one = run(&cfg, 1)?;
    let two = run(&cfg, 2)?;
    let load_after = load_average()?;
    eprintln!(
        "1-minute load at the start {load_before} (valid below {MAX_LOAD}), at the end {load_after} with the pack reads of this test; {ROUNDS} rounds, the first {WARMUP} not counted; seven-token verify graph, {DRAFTS} drafts"
    );
    report("one card   ", &one[0]);
    report("two cards, rank 0", &two[0]);
    report("two cards, rank 1", &two[1]);
    ensure!(
        load_before < MAX_LOAD,
        "the load was {load_before} at the start, the timings are not a measurement"
    );
    Ok(())
}
