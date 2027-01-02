// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Chats that go on for long against the states of other chats in the host tier.

use onecat_kv::{CheckpointTier, HybridCheckpointLevel};

use super::tests::{BLOCK, Chat, Client, EOS, first_turn, run_turn, scheduler, text};
use crate::request::TurnStart;
use crate::scheduler::ContinuousScheduler;

/// A chat whose every prompt is the one before, the answer to it and a new message, as an agent's.
struct Talk {
    seed: usize,
    turn: usize,
    answer: usize,
    message: usize,
    history: Vec<i32>,
}

impl Talk {
    fn new(seed: usize, answer: usize, message: usize) -> Self {
        Self {
            seed,
            turn: 0,
            answer,
            message,
            history: text(seed, 3000 + 16 * seed),
        }
    }

    /// Sends the next prompt. Returns whether all of it was found but for the last answer and the new
    /// message.
    fn send(&mut self, sched: &mut ContinuousScheduler, id: &mut u64, told: bool) -> bool {
        let start = self.history.len();
        self.turn += 1;
        let part = self.seed * 1000 + self.turn * 10;
        if self.turn > 1 {
            self.history.extend(text(part, self.message));
        }
        let turn = TurnStart {
            tokens: start,
            after_answer: true,
        };
        let prompt = self.history.clone();
        let cached = run_turn(sched, id, &prompt, (told && self.turn > 1).then_some(turn));
        self.history.extend(text(part + 5, self.answer));
        self.history.push(EOS);
        cached + self.answer + self.message + 2 * BLOCK > prompt.len()
    }
}

/// States that claim to be needed, on the GPU and in the host tier.
fn needed(sched: &ContinuousScheduler) -> usize {
    let gpu = sched.hybrid_cache.as_ref().unwrap().entries();
    let host = sched.l2_state_cache.as_ref().unwrap();
    let gpu = gpu.filter(|e| e.tier != CheckpointTier::Superseded).count();
    gpu + host
        .entries()
        .filter(|e| !e.outdated && !e.mirrored_in_l1)
        .count()
}

/// Ten chats say something, an eleventh goes on for forty turns, then the ten come back. There is
/// room for 24 states: two a chat, as long as a chat has not shown how it repeats its history.
fn come_back(told: bool, answer: usize, message: usize) -> Vec<bool> {
    let (mut sched, mut id) = (scheduler(4).with_l2_state_cache(20), 0);
    let mut chats: Vec<Talk> = (1..=10).map(|c| Talk::new(c, answer, message)).collect();
    for chat in &mut chats {
        chat.send(&mut sched, &mut id, told);
    }
    let mut long = Talk::new(50, answer, message);
    for turn in 1..=40 {
        assert!(long.send(&mut sched, &mut id, told) || turn == 1);
    }
    let back = chats.iter_mut();
    back.map(|chat| chat.send(&mut sched, &mut id, told))
        .collect()
}

#[test]
fn a_long_chat_does_not_push_the_others_out_of_the_host_tier() {
    for told in [false, true] {
        for (answer, message) in [(6, 130), (6, 30), (40, 500)] {
            let found = come_back(told, answer, message);
            assert!(
                found.iter().all(|&f| f),
                "told {told}, answers of {answer}, messages of {message}: {found:?}"
            );
        }
    }
}

#[test]
fn a_chat_that_repeats_its_history_needs_one_state_however_long_it_is() {
    for (answer, message) in [(6, 130), (6, 30), (40, 500), (300, 600)] {
        let (mut sched, mut id) = (scheduler(4).with_l2_state_cache(64), 0);
        let mut chat = Talk::new(1, answer, message);
        let mut count = Vec::new();
        for _ in 0..30 {
            chat.send(&mut sched, &mut id, true);
            count.push(needed(&sched));
        }
        // The second turn can't know yet and saves the place where it began.
        assert!(
            count[3..].iter().all(|&n| n <= 2) && count[29] == count[3],
            "answers of {answer}, messages of {message}: {count:?}"
        );
    }
}

#[test]
fn a_chat_that_rewrites_its_messages_keeps_the_start_of_its_turn() {
    let (mut sched, mut id) = (scheduler(4).with_l2_state_cache(64), 0);
    let mut chat = Chat::new(1, 20_000);
    let (mut again, mut count) = (Vec::new(), Vec::new());
    for _ in 0..30 {
        again.push(chat.ask(&mut sched, &mut id, Client::Wraps, 40, 700, true));
        count.push(needed(&sched));
    }
    assert!(
        again[3..].iter().all(|&n| n <= 700 + 500 + BLOCK),
        "{again:?}"
    );
    // The start and the end of the open turn, and what the first turns left inside the history.
    assert!(
        count[3..].iter().all(|&n| n == count[3]) && count[3] <= 6,
        "{count:?}"
    );
}

/// Nearly as many chats as the two tiers have places, each three turns, and then each once more, the
/// oldest first: no state of a turn that is over may stay in the way, and a chat has to be known still
/// after hundreds of others.
#[test]
fn every_chat_that_fits_the_tiers_comes_back_to_its_end() {
    let (mut sched, mut id) = (scheduler(8).with_l2_state_cache(1_000), 0);
    let mut chats: Vec<Vec<i32>> = Vec::new();
    for chat in 0..1_000 {
        // With these lengths the message of the return begins where the last state lies.
        let mut history = text(99, 93);
        for turn in 0..3 {
            let turn_start = TurnStart {
                tokens: history.len(),
                after_answer: turn > 0,
            };
            let part = 7000 + chat * 1000 + turn * 10;
            history.extend(text(part, if turn == 0 { 308 } else { 97 }));
            run_turn(&mut sched, &mut id, &history.clone(), Some(turn_start));
            history.extend(text(part + 5, 7));
            history.push(EOS);
        }
        chats.push(history);
    }
    let lost = chats.iter().enumerate().filter(|&(chat, history)| {
        let mut prompt = history.clone();
        prompt.extend(text(7777 + chat * 1000, 60));
        let turn_start = TurnStart {
            tokens: history.len(),
            after_answer: true,
        };
        run_turn(&mut sched, &mut id, &prompt, Some(turn_start)) + 2 * BLOCK < history.len()
    });
    assert_eq!(lost.count(), 0);
}

/// A user has two chats with one system prompt, and while neither goes on, others take more turns than
/// there are places. A third chat still finds that prompt: the two that began there share its state.
#[test]
fn a_system_prompt_that_chats_share_outlives_their_turns() {
    let (mut sched, mut id) = (scheduler(4).with_l2_state_cache(20), 0);
    // A chat of some turns behind a system prompt. Returns what its first prompt found.
    let mut chat = |system: usize, tokens: usize, seed: usize, turns: usize| {
        let mut history = text(system, tokens);
        let mut found = None;
        for turn in 0..turns {
            let turn_start = TurnStart {
                tokens: history.len(),
                after_answer: turn > 0,
            };
            let part = seed * 1000 + turn * 10;
            history.extend(text(part, 300));
            let cached = run_turn(&mut sched, &mut id, &history.clone(), Some(turn_start));
            found.get_or_insert(cached);
            history.extend(text(part + 5, 7));
            history.push(EOS);
        }
        found
    };
    for own in 0..3 {
        let found = chat(99, 2_000, 10 + own, 4);
        assert_eq!(found, Some(if own == 0 { 0 } else { 2_000 }));
        for other in 100 * (own + 1)..100 * (own + 1) + 8 {
            chat(other, 500, other, 4);
        }
    }
}

/// Under `HybridCheckpointLevel::Chunked`, linear turns remain intact on the host tier too.
#[test]
fn chunked_checkpoint_level_never_outdates_host_entries() {
    let mut sched = scheduler(2)
        .with_hybrid_checkpoint_level(HybridCheckpointLevel::Chunked)
        .with_l2_state_cache(32);
    let mut id = 0;
    let mut chat = Talk::new(1, 40, 300);
    for _ in 0..8 {
        chat.send(&mut sched, &mut id, true);
    }
    let host = sched.l2_state_cache.as_ref().unwrap();
    assert!(!host.is_empty());
    assert!(host.entries().all(|e| !e.outdated));
    let gpu = sched.hybrid_cache.as_ref().unwrap();
    assert_eq!(gpu.superseded_count(), 0);
}

/// A shared system prompt promoted to GPU and marked `is_fork` must not be outdated through a stale
/// non-fork L2 mirror, nor cascade-outdate another chat's paired turn end.
#[test]
fn gpu_fork_blocks_stale_l2_mirror_outdate_and_twin_cascade() {
    let mut sched = scheduler(3).with_l2_state_cache(16);
    let mut id = 0;
    let sys_tokens = text(99, 2_000);
    let mut sys_warmup = sys_tokens.clone();
    sys_warmup.push(2);
    run_turn(&mut sched, &mut id, &sys_warmup, None);

    // Chat 1 commits `end1` behind `sys`, pairing `sys.twin = Some(end1)` while `!sys.is_fork`.
    let c1_t1 = [sys_tokens.clone(), text(101, 304)].concat();
    let cached1 = run_turn(&mut sched, &mut id, &c1_t1, Some(first_turn(2_000)));
    assert_eq!(cached1, 2_000);
    let sys = sched.with_admission_keys(&c1_t1, &[], 0, |k| k[2_000 / BLOCK - 1]);
    let end1 = sched.with_admission_keys(&c1_t1, &[], 0, |k| k[2_288 / BLOCK - 1]);
    {
        let hc = sched.hybrid_cache.as_ref().unwrap();
        let entry = hc.get(sys).unwrap();
        assert!(!entry.is_fork);
        assert_eq!(entry.twin, Some(end1));
    }

    // Evict both `sys` and `end1` to L2; `sys` lands on the host with `is_fork = false`.
    for seed in 500..503 {
        run_turn(&mut sched, &mut id, &text(seed, 3_000), None);
    }
    {
        let hc = sched.hybrid_cache.as_ref().unwrap();
        let l2 = sched.l2_state_cache.as_ref().unwrap();
        assert!(!hc.contains(sys) && !hc.contains(end1));
        let l2_sys = l2.get(sys).unwrap();
        assert!(!l2_sys.is_fork && l2_sys.twin == Some(end1) && !l2_sys.outdated);
        assert!(!l2.get(end1).unwrap().outdated);
    }

    // Chat 2 promotes `sys` back to GPU and marks it `is_fork = true` on GPU (L2 stays stale).
    let c2_t1 = [sys_tokens, text(201, 304)].concat();
    let cached2 = run_turn(&mut sched, &mut id, &c2_t1, Some(first_turn(2_000)));
    assert_eq!(cached2, 2_000);
    let end2_1 = sched.with_admission_keys(&c2_t1, &[], 0, |k| k[2_288 / BLOCK - 1]);
    {
        let hc = sched.hybrid_cache.as_ref().unwrap();
        let l2 = sched.l2_state_cache.as_ref().unwrap();
        assert!(hc.get(sys).unwrap().is_fork);
        assert!(!l2.get(sys).unwrap().is_fork);
    }

    // Chat 2 Turn 2 commits `end2_2`: GPU refuses to outdate forked `sys`, so L2 `sys` and
    // Chat 1's `end1` must stay non-outdated.
    let mut c2_t2 = c2_t1;
    c2_t2.extend(text(205, 40));
    c2_t2.push(EOS);
    let turn2_start = c2_t2.len();
    c2_t2.extend(text(211, 300));
    let turn2 = TurnStart {
        tokens: turn2_start,
        after_answer: true,
    };
    run_turn(&mut sched, &mut id, &c2_t2, Some(turn2));

    let hc = sched.hybrid_cache.as_ref().unwrap();
    let l2 = sched.l2_state_cache.as_ref().unwrap();
    assert_eq!(hc.get(end2_1).unwrap().tier, CheckpointTier::Superseded);
    assert_eq!(hc.get(sys).unwrap().tier, CheckpointTier::Endpoint);
    assert!(hc.get(sys).unwrap().is_fork);
    assert!(!l2.get(sys).unwrap().outdated);
    assert!(!l2.get(end1).unwrap().outdated);
}
