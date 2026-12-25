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
