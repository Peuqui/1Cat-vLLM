// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// How prompts of a pipeline and running answers share its time.

use super::*;

#[test]
fn a_short_prompt_beside_an_undisturbed_answer_starts_at_once() {
    let now = Instant::now();
    let mut c = StepBudgetController::default();
    c.set_pp_stages(3);
    let running = vec![make_seq(1, 1024, 1024, now), make_seq(2, 300, 0, now)];
    assert!(!c.decode_due(&running, 2048, now));
    // The prefill of the answer itself, with no other answer running, interrupted nobody.
    let mut c = StepBudgetController::default();
    c.set_pp_stages(3);
    c.after_prefill(false, true, 0, now);
    c.clear_prefill_turn();
    assert!(!c.decode_due(&running, 2048, now));
}

/// The step in which each of two prompts of these lengths ends, on three stages with 2048-token chunks.
fn last_steps(lengths: [usize; 2]) -> [usize; 2] {
    let kv = PagedKvPool::new(32768, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 4, 4, 2048, 262_144, false, 0, 0, vec![2]);
    sched.policy.set_pp_stages(3);
    let mut receivers = Vec::new();
    for (i, len) in lengths.into_iter().enumerate() {
        let mut req = make_req(i as u64 + 1, vec![100 + i as i32; len], 16);
        let (tx, rx) = mpsc::unbounded_channel();
        req.tx = tx;
        receivers.push(rx);
        sched.enqueue(req);
    }
    let mut ends = [0; 2];
    for step_no in 1..=100 {
        if ends.iter().all(|&e| e > 0) {
            break;
        }
        let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
            panic!("no step");
        };
        for meta in &step.seqs {
            if meta.produces_output {
                ends[meta.seq_id as usize - 1] = step_no;
            }
            let at = sched.running.iter().position(|s| s.req.id == meta.seq_id);
            if meta.produces_output {
                sched.running.remove(at.unwrap());
            } else {
                sched.running[at.unwrap()].prompt_processed += meta.chunk_tokens;
            }
        }
    }
    ends
}

#[test]
fn a_long_prompt_does_not_wait_for_a_longer_one() {
    assert_eq!(last_steps([10_000, 60_000])[0], 5);
    assert_eq!(last_steps([60_000, 10_000])[1], 5);
    assert_eq!(last_steps([20_000, 20_000])[0], 10);
    // Bodies no longer than a refill of the pipeline still end in one packed step.
    assert_eq!(last_steps([4096, 4096]), [4, 4]);
}
