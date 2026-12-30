// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Unit tests: the PP speculation machine runs for any `SpecProfile`, not only
// DSpark's block of 5.

use onecat_models::deepseek_v41::dspark_spec_profile;
use onecat_models::glm5::glm_spec_profile;
use onecat_models::{SpecProfile, VerifyWidths};

use onecat_plan::VerifyLengthConfig;

use super::adaptive_verify::{
    SpecSlotState, draft_block_of, resolve_step_graph_and_xfer, verify_graph_key,
};
use super::pipeline_tests::make_test_step;
use super::stage_step::draft_in_rounds;
use super::verify_policy::{SpecRuntime, cluster_spec_profile, finished_rounds, spec_mtp_steps};
use super::wire::{
    PpWireFrame, REPLY_STATUS_PREFILL_SPEC, REPLY_STATUS_VERIFY_SPEC, STEP_MODE_PREFILL_CTX_ONLY,
    STEP_MODE_PREFILL_SPEC, STEP_MODE_VERIFY_SPEC, StageStepReply, pack_verify_accepts,
};

/// A GLM-sized speculator: draft block 6, verify length 7.
fn wide_profile() -> SpecProfile {
    SpecProfile::new(
        7,
        32,
        vec![1, 2],
        vec![2],
        VerifyWidths::BatchBreakpoints {
            widths: vec![(1, 6), (8, 3)],
            capture_shapes: vec![(1, 4)],
        },
    )
    .unwrap()
}

fn verify_frame(vb: usize, vk: usize) -> PpWireFrame {
    let mut step = make_test_step(
        false,
        vec![0; vb],
        Vec::new(),
        vec![0; vb * vk],
        vec![vk as i32; vb],
        (0..=vb).map(|i| (i * vk) as i32).collect(),
        vec![0; vb],
        1,
        Vec::new(),
    );
    step.input.max_q_len = vk as i32;
    step.graph_bucket = Some(vb);
    PpWireFrame {
        step,
        mode: STEP_MODE_VERIFY_SPEC,
        micro_batch_id: 0,
        commit_slots: Vec::new(),
        commit_accept_idx: Vec::new(),
        kv_copy_src: Vec::new(),
        kv_copy_dst: Vec::new(),
        prefix_deltas: Vec::new(),
    }
}

#[test]
fn acceptance_aware_controller_adapts_track_b_and_exact_non_pow2_pp2_shapes_hit_graph() {
    let profile = dspark_spec_profile().unwrap();
    let slots = |batch: usize| (0..batch as u64).collect::<Vec<u64>>();
    // `accepted` tokens of every sequence of a micro-batch of `batch / pp_size` sequences.
    let rounds =
        |batch: usize, pp: usize, accepted: usize| vec![(0u64, accepted); batch.div_ceil(pp)];
    let mut fixed = SpecRuntime::new(profile.clone(), 2, false, false);
    let mut ctrl = SpecRuntime::new(profile.clone(), 2, false, true);
    let mut ctrl_pp4 = SpecRuntime::new(profile.clone(), 4, false, true);
    assert_eq!(fixed.verify_k_for(&slots(8)), profile.verify_k());
    assert_eq!(ctrl.verify_k_for(&slots(8)), 4);
    assert_eq!(ctrl.verify_k_for(&slots(16)), 3);

    // High acceptance at PP2 C=8 (4*5=20 <= 24) promotes K=3 -> K=4 (vk=5), while PP4 C=8
    // stays at M=8 (2*4=8) instead of crossing the M=8 Volta HMMA/W13 cliff to M=10.
    for _ in 0..10 {
        ctrl.observe_micro_batch(8, 4, &rounds(8, 2, 4));
        ctrl_pp4.observe_micro_batch(8, 4, &rounds(8, 4, 4));
        fixed.observe_micro_batch(8, 4, &rounds(8, 2, 4));
    }
    assert_eq!(ctrl.verify_k_for(&slots(8)), 5);
    assert_eq!(ctrl_pp4.verify_k_for(&slots(8)), 4);
    assert_eq!(fixed.verify_k_for(&slots(8)), profile.verify_k());
    // PP4 C=4 (1*5=5 -> 1*6=6 <= 8) still promotes within the M<=8 HMMA tile.
    for _ in 0..10 {
        ctrl_pp4.observe_micro_batch(4, 5, &rounds(4, 4, 5));
    }
    assert_eq!(ctrl_pp4.verify_k_for(&slots(4)), 6);

    // C=16 stays guarded at M=24 (vk=3, 8*3=24) under high acceptance so it never crosses the
    // M>24 MoE fusion cliff, while low acceptance cleanly demotes to K=1 (vk=2, M=16).
    for _ in 0..10 {
        ctrl.observe_micro_batch(16, 3, &rounds(16, 2, 3));
    }
    assert_eq!(ctrl.verify_k_for(&slots(16)), 3);
    for _ in 0..24 {
        let vk = ctrl.verify_k_for(&slots(16));
        ctrl.observe_micro_batch(16, vk, &rounds(16, 2, 1));
    }
    assert_eq!(ctrl.verify_k_for(&slots(16)), 2);

    // Every PP=2 concurrency C=1..=16 across base/promoted/demoted widths hits an exact or
    // tight CUDA Graph bucket (zero padding at C=6, C=10, C=12!).
    let shapes = profile.capture_shapes(true);
    for c in [6usize, 10, 12, 16] {
        let vb = c / 2;
        let base_d = profile.draft_width(c, true);
        for d in [
            base_d.saturating_sub(1).max(1),
            base_d,
            (base_d + 1).min(profile.draft_block()),
        ] {
            let vk = d + 1;
            assert!(
                shapes.contains(&(vb, vk)),
                "missing exact PP2 graph shape (vb={vb}, vk={vk}) for C={c}"
            );
        }
    }
}

#[test]
fn verify_graph_of_the_full_wide_length_is_resolved_under_the_profile_cap() {
    let profile = wide_profile();
    let shapes = profile.capture_shapes(false);
    let frame = verify_frame(2, 7);
    let (graph, xfer, is_async) = resolve_step_graph_and_xfer(
        &frame,
        profile.verify_k(),
        |_| false,
        |vb, vk| shapes.contains(&(vb, vk)),
    );
    assert_eq!(graph, Some((verify_graph_key(2, 7), 2)));
    assert_eq!(xfer, 14);
    assert!(is_async);
}

#[test]
fn draft_blocks_follow_the_profile_block_width() {
    let drafts: Vec<i32> = (1..=12).collect();
    assert_eq!(draft_block_of(&drafts, 2, 6, 1), Some(&drafts[6..12]));
    assert_eq!(draft_block_of(&drafts, 2, 6, 0), Some(&drafts[0..6]));
    assert_eq!(
        draft_block_of(&drafts, 2, 5, 0),
        None,
        "a reply of another width is not a block"
    );
    assert_eq!(draft_block_of(&[], 2, 6, 0), None);
    let mut state = SpecSlotState {
        pending_drafts: Some((9, 8, drafts[..6].to_vec())),
        ..SpecSlotState::default()
    };
    state.clear();
    assert!(state.pending_drafts.is_none());
}

#[test]
fn wide_draft_replies_roundtrip_on_the_wire() {
    let prefill = StageStepReply::PrefillSpec {
        tokens: vec![10],
        drafts: vec![1, 2, 3, 4, 5, 6],
        logprobs: Vec::new(),
    };
    let verify = StageStepReply::VerifySpec {
        accepted_counts: vec![7],
        accepted_tokens: (0..7).collect(),
        new_drafts: vec![1, 2, 3, 4, 5, 6],
        logprobs: Vec::new(),
    };
    for (id, reply) in [(2, prefill), (3, verify)] {
        let (got_id, got) = StageStepReply::decode_tagged(&reply.encode_tagged(id)).unwrap();
        assert_eq!((got_id, got), (id, reply));
    }
}

#[test]
fn stop_tokens_come_from_the_profile() {
    let profile = wide_profile();
    assert!(profile.is_stop_token(2));
    assert!(
        !profile.is_stop_token(1),
        "DeepSeek's end token is not a stop token here"
    );
    assert!(!profile.is_stop_token(128805));
}

fn glm_profile() -> SpecProfile {
    let params = VerifyLengthConfig {
        verify_cost_ratio: Some(0.119),
        ..VerifyLengthConfig::default()
    }
    .resolve(6)
    .unwrap();
    SpecProfile::new(
        7,
        32,
        vec![1, 2, 4],
        vec![],
        VerifyWidths::PerSequence(params),
    )
    .unwrap()
}

#[test]
fn track_a_verifies_the_full_block_for_every_profile() {
    for profile in [
        dspark_spec_profile().unwrap(),
        glm_profile(),
        wide_profile(),
    ] {
        let full = profile.verify_k();
        let mut runtime = SpecRuntime::new(profile, 4, false, false);
        assert_eq!(runtime.verify_k_for(&[3]), full);
        assert_eq!(runtime.verify_k_for(&[0, 1, 2, 3, 4, 5, 6, 7]), full);
        for _ in 0..30 {
            runtime.observe(3, 1, full);
        }
        assert_eq!(
            runtime.verify_k_for(&[3]),
            full,
            "fixed width never narrows"
        );
    }
}

#[test]
fn batch_table_profile_keeps_the_1690_widths_by_batch_size() {
    let runtime = SpecRuntime::new(dspark_spec_profile().unwrap(), 4, false, true);
    for (batch, draft) in [(1usize, 5usize), (3, 5), (4, 4), (8, 3), (16, 2), (64, 1)] {
        let ids: Vec<u64> = (0..batch as u64).collect();
        assert_eq!(runtime.verify_k_for(&ids), draft + 1, "batch {batch}");
    }
}

#[test]
fn a_round_over_a_sequence_without_state_slot_is_a_wiring_error() {
    let mut runtime = SpecRuntime::new(dspark_spec_profile().unwrap(), 4, false, true);
    runtime.observe(-1, 1, 6);
    runtime.reset_slot(-1);
    assert_eq!(SpecRuntime::slot_ids(&[5, 0]).unwrap(), vec![5, 0]);
    assert!(
        SpecRuntime::slot_ids(&[5, -1]).is_err(),
        "a round over a sequence without state slot is a wiring error, not a smaller batch"
    );
}

#[test]
fn verify_of_a_wider_block_than_dspark_keeps_all_accepted_tokens() {
    let profile = wide_profile();
    let vk = profile.verify_k();
    let step = {
        let mut f = verify_frame(1, vk).step;
        f.input.positions = (100..100 + vk as i32).collect();
        f
    };
    let raw_tokens: Vec<i32> = (500..500 + vk as i32).collect();
    let (counts, tokens, anchor_toks, anchor_pos, _, _, _) =
        pack_verify_accepts(&step, &[vk as i32], &raw_tokens, 1, vk);
    assert_eq!(
        counts,
        vec![7],
        "a fully accepted round of 7 is not cut to DSpark's 6"
    );
    assert_eq!(tokens, raw_tokens);
    assert_eq!(anchor_toks, vec![506]);
    assert_eq!(anchor_pos, vec![107]);
}

#[test]
fn accepted_tokens_are_cut_to_the_verify_length_of_the_profile() {
    let profile = dspark_spec_profile().unwrap();
    let vk = profile.verify_k();
    let step = {
        let mut f = verify_frame(1, vk).step;
        f.input.positions = (100..100 + vk as i32).collect();
        f
    };
    let raw_tokens: Vec<i32> = (500..500 + vk as i32).collect();
    let (counts, _, _, _, _, _, _) = pack_verify_accepts(&step, &[9], &raw_tokens, 1, vk);
    assert_eq!(
        counts,
        vec![6],
        "a count above the verify length is cut to it"
    );
}

#[test]
fn wire_values_of_the_speculation_modes_are_fixed() {
    assert_eq!(
        [
            STEP_MODE_PREFILL_SPEC,
            STEP_MODE_VERIFY_SPEC,
            STEP_MODE_PREFILL_CTX_ONLY,
            REPLY_STATUS_PREFILL_SPEC,
            REPLY_STATUS_VERIFY_SPEC,
        ],
        [1, 2, 3, 2, 3]
    );
}

#[test]
fn the_draft_counters_follow_the_profile_block() {
    let dspark = dspark_spec_profile().unwrap();
    assert_eq!(spec_mtp_steps(Some(&dspark)), 5);
    assert_eq!(spec_mtp_steps(Some(&wide_profile())), 6);
    assert_eq!(spec_mtp_steps(None), 0);
    assert_eq!(dspark.draft_steps_after(6), 5);
    assert_eq!(dspark.draft_steps_after(3), 2);
}

#[test]
fn a_micro_batch_is_folded_with_clamped_commits_per_sequence() {
    // verify_k 4: a count above it is cut to it, zero and negative counts commit one token.
    assert_eq!(
        finished_rounds(&[7, 3, 9, 1], &[2, 9, 0, -4], 4),
        vec![(7, 2), (3, 4), (9, 1), (1, 1)]
    );
    assert_eq!(
        finished_rounds(&[7, 3], &[2], 4),
        vec![(7, 2)],
        "only sequences with a count are folded"
    );
}

#[test]
fn pending_drafts_leave_for_the_pd_wire_only_at_the_wire_width() {
    let mut slot = SpecSlotState::default();
    assert_eq!(slot.pending_wire_drafts::<5>(), None, "no drafts yet");
    slot.start_from_remote_drafts(40, 7, &[1, 2, 3, 4, 5]);
    assert_eq!(slot.pending_drafts, Some((40, 7, vec![1, 2, 3, 4, 5])));
    assert_eq!(slot.pending_wire_drafts::<5>(), Some([1, 2, 3, 4, 5]));
    assert_eq!(
        slot.pending_wire_drafts::<6>(),
        None,
        "a block of another width is not shipped"
    );
    slot.start_from_remote_drafts(41, 8, &[1, 2, 3, 4, 5, 6]);
    assert_eq!(slot.pending_wire_drafts::<5>(), None);
}

#[test]
fn a_drafter_without_a_stage_zero_profile_is_not_silently_dropped() {
    let profile = wide_profile();
    assert_eq!(
        cluster_spec_profile(6, true, Some(&profile)).unwrap(),
        Some(profile.clone())
    );
    assert!(cluster_spec_profile(6, true, None).is_err());
    assert_eq!(cluster_spec_profile(0, true, Some(&profile)).unwrap(), None);
    assert_eq!(cluster_spec_profile(6, false, None).unwrap(), None);
}

/// Several prompts can end in one prefill step; its anchors must reach the drafter in rounds it
/// holds: up to 16 sequences for DSpark, 2 for the wide test speculator.
#[test]
fn the_anchors_of_a_prefill_step_are_drafted_in_rounds_the_speculator_holds() {
    let wide = wide_profile();
    assert_eq!(wide.max_round_seqs(), 2);
    assert_eq!(wide.draft_rounds(1), vec![0..1]);
    assert_eq!(wide.draft_rounds(5), vec![0..2, 2..4, 4..5]);
    let dspark = dspark_spec_profile().unwrap();
    assert_eq!(dspark.max_round_seqs(), 16);
    assert_eq!(dspark.draft_rounds(3), vec![0..3]);
    assert_eq!(dspark.draft_rounds(35), vec![0..16, 16..32, 32..35]);
    assert!(dspark.draft_rounds(0).is_empty());
}

#[test]
fn a_prefill_step_reaches_the_drafter_round_by_round() {
    let events = std::cell::RefCell::new(Vec::new());
    let drafts = draft_in_rounds(
        &wide_profile(),
        5,
        |round| {
            events.borrow_mut().push(format!("draft {round:?}"));
            Ok(round.map(|seq| seq as i32).collect())
        },
        || events.borrow_mut().push("wait".to_string()),
    )
    .unwrap();
    assert_eq!(drafts, [0, 1, 2, 3, 4]);
    assert_eq!(
        events.into_inner(),
        ["draft 0..2", "wait", "draft 2..4", "wait", "draft 4..5"]
    );
}

#[test]
fn per_sequence_profile_narrows_one_sequence_and_resets_with_its_slot() {
    let mut runtime = SpecRuntime::new(glm_profile(), 2, false, true);
    assert_eq!(
        runtime.verify_k_for(&[5]),
        7,
        "unseen sequence verifies the full block"
    );
    for _ in 0..30 {
        let verify_k = runtime.verify_k_for(&[5]);
        runtime.observe(5, 1, verify_k);
    }
    assert!(
        runtime.verify_k_for(&[5]) < 7,
        "persistent rejection shortens the verify"
    );
    assert_eq!(
        runtime.verify_k_for(&[5, 6]),
        7,
        "a batch of several keeps one full length"
    );
    assert_eq!(
        runtime.verify_k_for(&[6]),
        7,
        "another sequence is unaffected"
    );
    runtime.reset_slot(5);
    assert_eq!(runtime.verify_k_for(&[5]), 7, "a reused slot starts over");
    runtime.observe(-1, 1, 7);
    runtime.reset_slot(-1);
    assert_eq!(SpecRuntime::slot_ids(&[5, 0]).unwrap(), vec![5, 0]);
    assert!(
        SpecRuntime::slot_ids(&[5, -1]).is_err(),
        "a round over a sequence without state slot is a wiring error, not a smaller batch"
    );
}

/// The GLM layers capture the drafter's taps on every step, so a sequence that stopped drafting may
/// draft again; its drafter takes one sequence per round.
#[test]
fn the_glm_profile_hands_the_drafter_context_on_every_step() {
    let glm = glm_spec_profile(6).unwrap();
    assert!(glm.context_of_every_step());
    assert_eq!(glm.max_round_seqs(), 1);
}
