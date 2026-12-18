// SPDX-License-Identifier: Apache-2.0
// Scenario: alternating conversations on few snapshot slots (GLM-5.3 default: 3). A long coding
// session A, scheduled jobs B and short-lived subagents C take turns, with distinct and with shared
// system prompts. The measure is the hit rate of the prefix cache (KV blocks in the radix tree plus
// state slots in the `HybridPrefixCache`).

use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::{ContinuousScheduler, ScheduledWork};
use crate::request::{CancellationToken, GenerateRequest, SamplingParams};

const BLOCK: usize = 16;
const CYCLES: usize = 18;
const GLM_SNAPSHOT_SLOTS: usize = 3;
const AMPLE_KV_BLOCKS: usize = 8192;
/// A little more than the conversations alive at once (about 35 000 tokens) plus history.
const TIGHT_KV_BLOCKS: usize = 1400;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Session,
    Job,
    Subagent,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SystemPrompts {
    /// A, B and C each have their own system prompt.
    Distinct,
    /// The subagent inherits the session's system prompt, the job has its own.
    SessionAndSubagentShare,
    /// All three run under the same system prompt.
    AllShare,
}

struct Turn {
    kind: Kind,
    prompt: Vec<i32>,
    /// Length of the system prompt in tokens.
    system_len: usize,
    /// First request of a conversation: only a shared system prompt can hit.
    first: bool,
    /// A system prompt seen before that this request could reuse.
    system_seen_before: bool,
    /// End of the previous prompt of the same conversation (the resume point).
    resume_point: usize,
}

fn tokens(seed: u64, len: usize) -> Vec<i32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 62) as i32 + 1
        })
        .collect()
}

struct Conversation {
    kind: Kind,
    system_seed: u64,
    system_len: usize,
    own_seed: u64,
    base_len: usize,
    growth: usize,
    turns_done: usize,
    prev_len: usize,
}

impl Conversation {
    fn next_turn(&mut self, seen_systems: &mut Vec<u64>) -> Turn {
        let own_len = self.base_len + self.growth * self.turns_done;
        let mut prompt = tokens(self.system_seed, self.system_len);
        prompt.extend(tokens(self.own_seed, own_len));
        let first = self.turns_done == 0;
        let system_seen_before = first && seen_systems.contains(&self.system_seed);
        if !seen_systems.contains(&self.system_seed) {
            seen_systems.push(self.system_seed);
        }
        let resume_point = if first {
            0
        } else {
            ((self.prev_len - 1) / BLOCK) * BLOCK
        };
        self.prev_len = prompt.len();
        self.turns_done += 1;
        Turn {
            kind: self.kind,
            prompt,
            system_len: self.system_len,
            first,
            system_seen_before,
            resume_point,
        }
    }
}

/// Timeline: per cycle one request of the session, then (if active) one step of the running job
/// and one step of the running subagent. A job lasts two cycles and restarts every three cycles, a
/// subagent lives three cycles and restarts every four.
fn timeline(layout: SystemPrompts) -> Vec<Turn> {
    let (job_system, subagent_system) = match layout {
        SystemPrompts::Distinct => (2, 3),
        SystemPrompts::SessionAndSubagentShare => (2, 1),
        SystemPrompts::AllShare => (1, 1),
    };
    let subagent_system_len = if subagent_system == 1 { 5000 } else { 3000 };
    let job_system_len = if job_system == 1 { 5000 } else { 3000 };
    let mut seen = Vec::new();
    let mut session = Conversation {
        kind: Kind::Session,
        system_seed: 1,
        system_len: 5000,
        own_seed: 100,
        base_len: 4000,
        growth: 500,
        turns_done: 0,
        prev_len: 0,
    };
    let mut job: Option<Conversation> = None;
    let mut subagent: Option<Conversation> = None;
    let mut out = Vec::new();
    for cycle in 0..CYCLES {
        out.push(session.next_turn(&mut seen));
        if cycle % 3 < 2 {
            let conv = job.get_or_insert_with(|| Conversation {
                kind: Kind::Job,
                system_seed: job_system,
                system_len: job_system_len,
                own_seed: 1000 + cycle as u64,
                base_len: 2000,
                growth: 600,
                turns_done: 0,
                prev_len: 0,
            });
            out.push(conv.next_turn(&mut seen));
        } else {
            job = None;
        }
        if cycle % 4 != 0 {
            let conv = subagent.get_or_insert_with(|| Conversation {
                kind: Kind::Subagent,
                system_seed: subagent_system,
                system_len: subagent_system_len,
                own_seed: 2000 + cycle as u64,
                base_len: 1500,
                growth: 700,
                turns_done: 0,
                prev_len: 0,
            });
            out.push(conv.next_turn(&mut seen));
        } else {
            subagent = None;
        }
    }
    out
}

fn test_tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

/// Which checkpoints the scheduler keeps besides the resume points at prompt ends.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Retention {
    /// Resume points only.
    Endpoints,
    /// The engine's default: also periodic mid-prompt checkpoints.
    Periodic,
}

fn make_sched(kv_blocks: usize, slots: usize, retention: Retention) -> ContinuousScheduler {
    let kv = PagedKvPool::new(kv_blocks, BLOCK, true);
    // As at engine start: one conversation at a time (`--max-concurrency 1`).
    let sched = ContinuousScheduler::new(kv, 4, 1, 1024, 33_280, true, 0, 0, vec![63]);
    match retention {
        Retention::Periodic => sched.with_default_hybrid_prefix_cache(8, slots),
        Retention::Endpoints => sched
            .with_hybrid_prefix_cache(8, slots)
            .with_sparse_checkpoint_policy(SparseCheckpointPolicy::sparse_default()),
    }
}

/// What one request cost and gained.
struct RunStats {
    cached_tokens: usize,
    steps: usize,
    saved_snapshots: usize,
}

fn run_one(
    sched: &mut ContinuousScheduler,
    id: u64,
    prompt: Vec<i32>,
    tok: &Tokenizer,
) -> RunStats {
    let (tx, mut rx) = mpsc::unbounded_channel();
    sched.enqueue(GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens: prompt,
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            temperature: 0.0,
            max_tokens: 1,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx,
    });
    let (mut steps, mut saved_snapshots) = (0, 0);
    while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
        steps += 1;
        saved_snapshots += step.save_gdn_copies.len();
        let sampled = vec![7i32; step.seqs.len()];
        sched.commit_step(&step, &sampled, tok);
    }
    let mut cached_tokens = 0usize;
    while let Ok(out) = rx.try_recv() {
        cached_tokens = out.cached_tokens;
    }
    RunStats {
        cached_tokens,
        steps,
        saved_snapshots,
    }
}

#[derive(Default, Clone, Copy)]
struct KindStats {
    resumes: usize,
    resumes_full: usize,
}

#[derive(Default, Clone)]
struct Outcome {
    session: KindStats,
    job: KindStats,
    subagent: KindStats,
    starts_with_known_system: usize,
    starts_system_hit: usize,
    prompt_tokens: usize,
    cached_tokens: usize,
}

impl Outcome {
    fn resumes(&self) -> usize {
        self.session.resumes + self.job.resumes + self.subagent.resumes
    }
    fn resumes_full(&self) -> usize {
        self.session.resumes_full + self.job.resumes_full + self.subagent.resumes_full
    }
    fn resume_rate(&self) -> f64 {
        self.resumes_full() as f64 / self.resumes().max(1) as f64
    }
    fn token_rate(&self) -> f64 {
        self.cached_tokens as f64 / self.prompt_tokens.max(1) as f64
    }
}

fn run_scenario(
    layout: SystemPrompts,
    kv_blocks: usize,
    slots: usize,
    retention: Retention,
) -> Outcome {
    let tok = test_tokenizer();
    let mut sched = make_sched(kv_blocks, slots, retention);
    let mut outcome = Outcome::default();
    for (id, turn) in timeline(layout).into_iter().enumerate() {
        let cached = run_one(&mut sched, id as u64 + 1, turn.prompt.clone(), &tok).cached_tokens;
        outcome.prompt_tokens += turn.prompt.len();
        outcome.cached_tokens += cached;
        if turn.first {
            if turn.system_seen_before {
                outcome.starts_with_known_system += 1;
                let aligned_system = (turn.system_len / BLOCK) * BLOCK;
                if cached >= aligned_system {
                    outcome.starts_system_hit += 1;
                }
            }
            continue;
        }
        let stats = match turn.kind {
            Kind::Session => &mut outcome.session,
            Kind::Job => &mut outcome.job,
            Kind::Subagent => &mut outcome.subagent,
        };
        stats.resumes += 1;
        if cached >= turn.resume_point {
            stats.resumes_full += 1;
        }
    }
    outcome
}

fn layout_name(layout: SystemPrompts) -> &'static str {
    match layout {
        SystemPrompts::Distinct => "distinct",
        SystemPrompts::SessionAndSubagentShare => "A+C shared",
        SystemPrompts::AllShare => "all shared",
    }
}

const LAYOUTS: [SystemPrompts; 3] = [
    SystemPrompts::Distinct,
    SystemPrompts::SessionAndSubagentShare,
    SystemPrompts::AllShare,
];

/// Measured with the plain LRU state before the eviction rework (3 slots, ample KV): resume rate
/// 38.7 % / 19.4 % / 19.4 % and token rate 30.6 % / 35.0 % / 51.8 % for distinct / A+C shared / all
/// shared system prompts. The floors lie well above.
fn assert_scenario_floor(layout: SystemPrompts, kv_name: &str, slots: usize, o: &Outcome) {
    let name = layout_name(layout);
    if slots > GLM_SNAPSHOT_SLOTS {
        if kv_name == "ample" {
            assert_eq!(o.resumes_full(), o.resumes(), "{name}: enough slots");
        }
        return;
    }
    assert!(
        o.resume_rate() >= 0.55,
        "{name}/{kv_name}: resume rate {:.1} %",
        o.resume_rate() * 100.0
    );
    if kv_name == "ample" {
        assert!(
            o.token_rate() >= 0.70,
            "{name}: token rate {:.1} %",
            o.token_rate() * 100.0
        );
    }
}

const KV_SIZES: [(&str, usize); 2] = [("ample", AMPLE_KV_BLOCKS), ("tight", TIGHT_KV_BLOCKS)];

#[test]
fn hit_rate_table_for_alternating_conversations() {
    eprintln!(
        "{:<11} {:<6} {:>5} | {:>9} {:>9} {:>9} | {:>8} {:>8} | {:>7} {:>7}",
        "System",
        "KV",
        "Slots",
        "A full",
        "B full",
        "C full",
        "Resumes",
        "Starts",
        "Resume%",
        "Token%"
    );
    for layout in LAYOUTS {
        for (kv_name, kv_blocks) in KV_SIZES {
            for slots in [GLM_SNAPSHOT_SLOTS, 64] {
                let o = run_scenario(layout, kv_blocks, slots, Retention::Periodic);
                eprintln!(
                    "{:<11} {:<6} {:>5} | {:>4}/{:<4} {:>4}/{:<4} {:>4}/{:<4} | {:>3}/{:<4} {:>3}/{:<4} | {:>6.1}% {:>6.1}%",
                    layout_name(layout),
                    kv_name,
                    slots,
                    o.session.resumes_full,
                    o.session.resumes,
                    o.job.resumes_full,
                    o.job.resumes,
                    o.subagent.resumes_full,
                    o.subagent.resumes,
                    o.resumes_full(),
                    o.resumes(),
                    o.starts_system_hit,
                    o.starts_with_known_system,
                    o.resume_rate() * 100.0,
                    o.token_rate() * 100.0,
                );
                assert_scenario_floor(layout, kv_name, slots, &o);
            }
        }
    }
}

/// Periodic checkpoints take free slots or other periodic slots, never a resume point's, so they
/// cost the alternating conversations no resume at any slot count (measured: equal everywhere, and
/// slightly more reused tokens with tight KV from 8 slots on).
#[test]
fn periodic_checkpoints_cost_alternating_conversations_no_resume() {
    for layout in LAYOUTS {
        for (kv_name, kv_blocks) in KV_SIZES {
            for slots in [3, 4, 5, 6, 7, 8, 16] {
                let endpoints = run_scenario(layout, kv_blocks, slots, Retention::Endpoints);
                let periodic = run_scenario(layout, kv_blocks, slots, Retention::Periodic);
                assert!(
                    periodic.resumes_full() >= endpoints.resumes_full(),
                    "{}/{kv_name}/{slots} slots: {} resumes with periodic checkpoints, {} without",
                    layout_name(layout),
                    periodic.resumes_full(),
                    endpoints.resumes_full()
                );
            }
        }
    }
}

/// An edit in the middle of a long document resumes from the periodic checkpoint before it, at
/// every slot count, and costs the first prefill extra snapshot copies but no extra step. With
/// resume points only the whole document is computed again.
#[test]
fn periodic_checkpoints_resume_an_edit_in_the_middle_of_a_long_document() {
    let tok = test_tokenizer();
    let document = tokens(7, 30_000);
    let mut edited = document[..20_000].to_vec();
    edited.extend(tokens(8, 10_000));
    for slots in [3, 4, 7, 8, 16] {
        let mut stats = Vec::new();
        for retention in [Retention::Endpoints, Retention::Periodic] {
            let mut sched = make_sched(AMPLE_KV_BLOCKS, slots, retention);
            let first = run_one(&mut sched, 1, document.clone(), &tok);
            let edit = run_one(&mut sched, 2, edited.clone(), &tok);
            stats.push((first, edit));
        }
        let [(first_plain, edit_plain), (first_periodic, edit_periodic)] = &stats[..] else {
            unreachable!("two retentions");
        };
        assert_eq!(edit_plain.cached_tokens, 0, "{slots} slots");
        assert_eq!(edit_periodic.cached_tokens, 16_384, "{slots} slots");
        assert!(edit_periodic.steps < edit_plain.steps, "{slots} slots");
        assert_eq!(first_periodic.steps, first_plain.steps, "{slots} slots");
        assert!(
            first_periodic.saved_snapshots > first_plain.saved_snapshots,
            "{slots} slots"
        );
    }
}
