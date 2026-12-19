// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Unit tests of the prefill cut (`plan_split`): which steps are split and where.

use super::{
    PartnerHome, PartnerLease, SPLIT_ROW_ALIGN, partner_capacity, plan_split,
    resolve_split_min_tokens, then_always,
};
use crate::StepInput;

/// A single-sequence prefill chunk of `n` rows at KV positions `start..start + n`.
fn prefill_step(n: usize, start: usize) -> StepInput {
    StepInput {
        token_ids: (0..n as i32).collect(),
        positions: (start as i32..(start + n) as i32).collect(),
        slot_mapping: (0..n as i32).map(|i| 1000 + i).collect(),
        block_table: vec![7, 8, 9],
        max_blocks_per_seq: 3,
        seq_lens: vec![(start + n) as i32],
        query_start_loc: vec![0, n as i32],
        state_slots: vec![4],
        reset_state_slots: vec![4],
        logit_token_indices: vec![n as i32 - 1],
        num_seqs: 1,
        num_tokens: n as i32,
        max_q_len: n as i32,
        max_kv_len: (start + n) as i32,
        is_pure_decode: false,
        mtp_shifted_tokens: Vec::new(),
        mtp_seq_slots: Vec::new(),
        mtp_produces_output: Vec::new(),
        engram_prefix_seeds: Vec::new(),
        vision_inputs: Vec::new(),
        mrope_positions: None,
        rope_pos_deltas: Vec::new(),
        lora_adapter_ids: Vec::new(),
    }
}

#[test]
fn a_plain_prefill_is_cut_at_an_aligned_row_and_half_b_continues_the_sequence() {
    let input = prefill_step(8500, 100);
    let plan = plan_split(&input, 2048, 8500).unwrap();

    // The first half is half the rows, rounded down to the alignment; B takes the rest.
    assert_eq!(plan.tokens_a, 4224);
    assert_eq!(plan.tokens_a % SPLIT_ROW_ALIGN, 0);
    assert_eq!(plan.tokens_a + plan.tokens_b, 8500);
    // Half A ends where half B starts: A attends over the KV before B's rows.
    assert_eq!(plan.seq_len_a, 8600 - plan.tokens_b as i32);
    assert_eq!(plan.total_max_kv_len, 8600);

    let b = &plan.step_b;
    assert_eq!(b.num_tokens as usize, plan.tokens_b);
    assert_eq!(b.token_ids, input.token_ids[plan.tokens_a..]);
    assert_eq!(b.positions, input.positions[plan.tokens_a..]);
    assert_eq!(b.slot_mapping, input.slot_mapping[plan.tokens_a..]);
    assert_eq!(b.seq_lens, input.seq_lens);
    assert_eq!(b.query_start_loc, vec![0, plan.tokens_b as i32]);
    assert_eq!(b.logit_token_indices, vec![plan.tokens_b as i32 - 1]);
    // Half B must not zero the recurrent state half A has just written.
    assert!(b.reset_state_slots.is_empty());
    assert_eq!(b.state_slots, input.state_slots);
}

#[test]
fn chunks_below_the_minimum_are_not_split() {
    let input = prefill_step(2047, 0);
    assert!(plan_split(&input, 2048, 4096).is_none());
    assert!(plan_split(&prefill_step(2048, 0), 2048, 4096).is_some());
}

#[test]
fn only_plain_single_sequence_prefill_is_split() {
    let mut decode = prefill_step(4096, 0);
    decode.is_pure_decode = true;
    assert!(plan_split(&decode, 2048, 4096).is_none());

    let mut two_seqs = prefill_step(4096, 0);
    two_seqs.num_seqs = 2;
    assert!(plan_split(&two_seqs, 2048, 4096).is_none());

    let mut mrope = prefill_step(4096, 0);
    mrope.mrope_positions = Some(vec![[0; 3]; 4096]);
    assert!(plan_split(&mrope, 2048, 4096).is_none());

    let mut lora = prefill_step(4096, 0);
    lora.lora_adapter_ids = vec![0];
    assert!(plan_split(&lora, 2048, 4096).is_none());

    let mut deltas = prefill_step(4096, 0);
    deltas.rope_pos_deltas = vec![3];
    assert!(plan_split(&deltas, 2048, 4096).is_none());
}

#[test]
fn half_b_must_fit_the_partner_scratch() {
    let input = prefill_step(4096, 0);
    // Half B holds 2048 rows.
    assert!(plan_split(&input, 2048, 2048).is_some());
    assert!(plan_split(&input, 2048, 2047).is_none());
    // The capacity the partner is built with always admits the largest chunk.
    assert!(plan_split(&input, 2048, partner_capacity(4096)).is_some());
}

#[test]
fn a_lease_returns_the_partner_when_the_runner_is_dropped_so_a_later_build_gets_it_again() {
    let home = PartnerHome::new(String::from("session-and-comm"));
    let lease = home.lease().unwrap();
    assert_eq!(&*lease, "session-and-comm");
    // While a runner holds it, nobody else can take it.
    assert!(home.lease().is_err());
    drop(lease);
    assert_eq!(&*home.lease().unwrap(), "session-and-comm");
}

#[test]
fn a_failed_build_gives_the_partner_back() {
    // The wake path leases the partner, then the runner constructor fails and drops it.
    let home = PartnerHome::new(7_u32);
    let failed_build = |lease: PartnerLease<u32>| -> anyhow::Result<()> {
        let _held_by_the_half_built_runner = lease;
        anyhow::bail!("out of memory while building the runner")
    };
    assert!(failed_build(home.lease().unwrap()).is_err());
    assert_eq!(*home.lease().unwrap(), 7);
}

#[test]
fn a_switch_without_effect_is_an_error_and_an_effective_one_keeps_its_value() {
    assert_eq!(
        resolve_split_min_tokens(0, "Qwen4-MoE", &["tensor parallel size is 1"]).unwrap(),
        0
    );
    assert_eq!(
        resolve_split_min_tokens(2048, "Qwen4-MoE", &[]).unwrap(),
        2048
    );
    let err = resolve_split_min_tokens(
        2048,
        "Qwen4-MoE",
        &["tensor parallel size is 1", "DFlash2 speculation is active"],
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("2048") && err.contains("no effect for Qwen4-MoE"),
        "{err}"
    );
    assert!(
        err.contains("tensor parallel size is 1, DFlash2 speculation is active"),
        "{err}"
    );
}

/// The join of half B and the switch back to the kernels run after a failed step too, and their own
/// failure never hides the error of the step.
#[test]
fn the_cleanup_runs_after_a_failed_step_and_keeps_its_error() {
    let mut cleanups = 0;
    let ok = then_always(
        || Ok(3),
        "joining half B",
        || {
            cleanups += 1;
            Ok(())
        },
    );
    assert_eq!(ok.unwrap(), 3);
    let failed = then_always::<u8>(
        || Err(anyhow::anyhow!("layer 7 failed")),
        "joining half B",
        || {
            cleanups += 1;
            Ok(())
        },
    );
    assert_eq!(failed.unwrap_err().to_string(), "layer 7 failed");
    assert_eq!(cleanups, 2);

    let busy = || Err(anyhow::anyhow!("stream still busy"));
    let only_cleanup = then_always(|| Ok(3), "joining half B", busy).unwrap_err();
    assert_eq!(only_cleanup.to_string(), "stream still busy");
    let both = then_always::<u8>(
        || Err(anyhow::anyhow!("layer 7 failed")),
        "joining half B",
        busy,
    );
    let both = format!("{:#}", both.unwrap_err());
    assert!(
        both.contains("layer 7 failed") && both.contains("joining half B failed too"),
        "{both}"
    );
}

/// Half B of the prefill overlap issues from the compute stream of its session for the life of the
/// session; every other stream would take one of the four copy-path slots of the partner communicator
/// for good, and a rank that sleeps and wakes rebuilds the sync each time. Five rebuilds must keep
/// the same stream. Needs a GPU: `cargo test -p onecat-models -- --ignored half_b_keeps_one_stream`.
#[test]
#[ignore = "needs a GPU"]
fn half_b_keeps_one_stream_over_five_sleep_wake_cycles() {
    use onecat_ops::Session;

    use super::{PartnerHome, PrefillPartner, SplitSync};

    let sess = Session::new(0).unwrap();
    let compute_stream = sess.compute_stream();
    let home = PartnerHome::new(PrefillPartner::new(sess, None).unwrap());
    for cycle in 0..5 {
        let sync = SplitSync::new(home.lease().unwrap(), 4).unwrap();
        assert_eq!(sync.stream_b(), compute_stream, "cycle {cycle}");
        // Dropping the sync is the sleep: the partner is home again for the next wake.
    }
    assert!(home.lease().is_ok());
}

/// A single pass checks for a cancel before the head (`check_before_head`, a lockstep point of all
/// ranks); the split has to do the same, or ranks that cancel at the last layer disagree about the
/// number of checkpoints. Needs a GPU: `cargo test -p onecat-models -- --ignored the_split_checks`.
#[test]
#[ignore = "needs a GPU"]
fn the_split_checks_for_a_cancel_before_the_head_like_a_single_pass() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use onecat_ops::{Event, Session};

    use super::{PartnerHome, PrefillPartner, SplitSync};
    use crate::blocks::{LayerCancelPacer, StepCancelContext, StepCancelGate};

    let home = PartnerHome::new(PrefillPartner::new(Session::new(0).unwrap(), None).unwrap());
    let sync = SplitSync::new(home.lease().unwrap(), 2).unwrap();
    let events = [
        Event::new(sync.sess_b(), false).unwrap(),
        Event::new(sync.sess_b(), false).unwrap(),
    ];
    let stream = sync.stream_b();
    let run = |cancel_at_layer: Option<usize>| {
        let flag = Arc::new(AtomicBool::new(false));
        let gate = StepCancelGate::new(1, vec![Arc::clone(&flag)]).unwrap();
        let mut pacer = LayerCancelPacer::new(
            Some(StepCancelContext::new(&gate, 0, &events)),
            crate::blocks::CANCEL_PACER_MIN_TOKENS,
        );
        sync.run_layers(
            2,
            &mut pacer,
            stream,
            |_, after_attention| after_attention(),
            |i| {
                if cancel_at_layer == Some(i) {
                    flag.store(true, Ordering::Release);
                }
                Ok(())
            },
        )
        .unwrap()
    };
    assert!(run(None), "without a cancel the split completes");
    // Cancelled while the last layer is issued: only the check before the head sees it.
    assert!(
        !run(Some(1)),
        "a cancel during the last layer aborts before the head"
    );
}
