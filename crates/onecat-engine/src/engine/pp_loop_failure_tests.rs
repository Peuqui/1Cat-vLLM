// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — How the PP coordinator loop ends when a stage closes between two steps.
//
// Every case runs in a child process, because a failed cluster ends the process. The loop runs
// without any request, so no step is there to find the failure.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Result, bail, ensure};
use onecat_kv::PagedKvPool;

use super::pp_coordinator_loop;
use crate::engine::EngineStats;
use crate::engine::teardown_watchdog::tests::{child_case, run_child};
use crate::engine::types::SharedState;
use crate::pp_worker::{PpCoordinator, coordinator_with_a_middle_stage};
use crate::scheduler::ContinuousScheduler;
use crate::tokenizer::OnecatTokenizer;

const CHILD_TEST: &str = "engine::pp_loop::failure_tests::a_case_in_a_child_process";
/// Time for the loop to be idle before the stage ends.
const STAGE_ENDS_AFTER: Duration = Duration::from_millis(500);

/// The loop of a coordinator that has no request.
fn run_idle_loop(shared: Arc<SharedState>, coord: PpCoordinator) {
    let kv_pool = PagedKvPool::new(64, 16, false);
    let scheduler = ContinuousScheduler::new(kv_pool, 4, 4, 64, 128, false, 0, 0, vec![2]);
    let tokenizer = OnecatTokenizer::from_hf(tokenizers::Tokenizer::new(
        tokenizers::models::bpe::BPE::default(),
    ));
    pp_coordinator_loop(
        scheduler,
        shared,
        Arc::new(tokenizer),
        coord,
        Vec::new(),
        0,
        0,
    );
}

/// Runs only as the child of the tests below.
#[test]
fn a_case_in_a_child_process() -> Result<()> {
    let Some(case) = child_case() else {
        return Ok(());
    };
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let (coord, middle) = coordinator_with_a_middle_stage();
    match case.as_str() {
        "stage_ends_while_idle" => {
            let _stage = thread::spawn(move || {
                thread::sleep(STAGE_ENDS_AFTER);
                drop(middle);
            });
            run_idle_loop(shared, coord);
            bail!("the coordinator loop returned and left the process alive")
        }
        "stage_closes_in_a_shutdown" => {
            drop(middle);
            let started = Instant::now();
            while coord.failure().is_none() {
                ensure!(
                    started.elapsed() < Duration::from_secs(5),
                    "the closed stage was not seen"
                );
                thread::sleep(Duration::from_millis(10));
            }
            shared.shutdown.store(true, Ordering::SeqCst);
            run_idle_loop(shared, coord);
            Ok(())
        }
        other => bail!("unknown case {other:?}"),
    }
}

#[test]
fn a_stage_that_ends_between_two_steps_ends_the_process_with_code_one() -> Result<()> {
    run_child(CHILD_TEST, "stage_ends_while_idle")?.ended_with(1, STAGE_ENDS_AFTER)
}

#[test]
fn a_stage_that_closes_in_a_requested_shutdown_ends_nothing() -> Result<()> {
    run_child(CHILD_TEST, "stage_closes_in_a_shutdown")?.ended_with(0, Duration::ZERO)
}
