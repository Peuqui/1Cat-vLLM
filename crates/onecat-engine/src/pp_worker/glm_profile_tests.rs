// SPDX-License-Identifier: Apache-2.0
// Measurement tests for the GLM-5.3-Flash speculative round on the five-card rig of
// `glm_spec_rig.rs`: no assertion about the engine, only numbers.
//
// * `profile_windows_for_nsys`: runs a verify phase (rounds of seven tokens with the drafter's own
//   drafts, graph verify), a graph decode phase and an eager decode phase, each after a warm-up and
//   separated by `PHASE_GAP`. Everything between the two hand-shakes with the controller script
//   (`PROFILE_SYNC_DIR`, files `<event>.ready` / `<event>.go`) is meant to be inside an nsys
//   collection that the script starts and stops, so the profile holds only these steps.
// * `acceptance_over_mixed_prompts`: the draft acceptance profile of the drafter on `PROMPTS`
//   (German, English, code, mathematics), each as plain text and as a chat turn with thinking,
//   200 tokens greedy, six drafts per round.
//
// `acceptance_over_mixed_prompts` also writes the generated tokens and texts per prompt to
// `ACCEPTANCE_TEXTS` (one record per prompt; see `write_texts`), so two runs of different builds can
// be compared character by character. With `ACCEPTANCE_MARGINS` set the gap between the two best
// logits of every generated token is recorded too; that costs a logit read-back per round, so the
// round times of such a run are not measurements.
//
// * `teacher_forced_logits`: sends the token sequences of a texts file (`ACCEPTANCE_TEXTS` of an
//   earlier run) through the verify rounds as fixed sequences and writes the 32 largest logits of
//   every position to `TEACHER_OUT`, so two builds are compared on the same inputs at every
//   position (see `compare_teacher.py` of the measurement scripts), not only up to their first
//   deviation.
//
// Environment: as `glm_spec_tests.rs`. Run one test per process.

use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use onecat_models::glm5::glm_spec_profile_with;
use onecat_plan::{VerifyLengthConfig, test_env};
use tokenizers::Tokenizer;

use super::glm_spec_rig::{DRAFTS, Rig, RigPaths, RoundTimes, SLOT, Sampling, Top2, rig_paths};
use super::verify_policy::SpecRuntime;

const GENERATED: usize = 200;
/// Logits per position that `teacher_forced_logits` keeps.
const TEACHER_TOP: usize = 32;
/// The step size of the rig bounds the prompt (`MAX_STEP_TOKENS` of the rig is 256).
const MAX_PROMPT_TOKENS: usize = 60;
const WARMUP_ROUNDS: usize = 10;
const PROFILED_ROUNDS: usize = 8;
/// Decode steps of a phase; the first one of the graph phase applies what the last verify accepted
/// and is left out of the analysis.
const PROFILED_STEPS: usize = 7;
/// Idle time between two phases of the profile window; the analysis cuts the timeline at it.
const PHASE_GAP: Duration = Duration::from_secs(2);
/// How long the test waits for the controller.
const CONTROLLER_TIMEOUT: Duration = Duration::from_secs(600);

const PROMPT: &str = "Explain, step by step, how pipeline-parallel inference splits a large language model across several GPUs, and why speculative decoding helps when the batch size is one.";

/// The prompts of the acceptance series: German, English, code and mathematics, each as an
/// instruction a user would give a chat model.
pub(super) const PROMPTS: [(&str, &str); 12] = [
    (
        "de-explain",
        "Erkläre in einfachen Worten, wie ein Kühlschrank funktioniert.",
    ),
    (
        "de-story",
        "Schreibe eine kurze Geschichte über einen Leuchtturmwärter, der einen Brief aus der Zukunft findet.",
    ),
    (
        "de-law",
        "Was sind die wichtigsten Unterschiede zwischen dem deutschen und dem britischen Rechtssystem?",
    ),
    (
        "en-explain",
        "Explain how a transformer language model generates text, one token at a time.",
    ),
    (
        "en-story",
        "Write a short story about a lighthouse keeper who finds a letter from the future.",
    ),
    (
        "en-history",
        "What were the main causes of the French Revolution?",
    ),
    (
        "code-python",
        "Write a Python function that merges two sorted lists into one sorted list and explain its complexity.",
    ),
    (
        "code-rust",
        "Schreibe eine Rust-Funktion, die prüft, ob ein String ein Palindrom ist.",
    ),
    (
        "code-sql",
        "Write a SQL query that returns the three customers with the highest total order value.",
    ),
    (
        "math-proof",
        "Prove that the square root of 2 is irrational.",
    ),
    (
        "math-equation",
        "Löse die Gleichung x^2 - 5x + 6 = 0 Schritt für Schritt.",
    ),
    (
        "math-derivative",
        "What is the derivative of x^3 * sin(x)? Show the steps.",
    ),
];

/// The chat form of a user turn with the generation prompt (thinking on), as the checkpoint's chat template renders it.
pub(super) fn chat_turn(text: &str) -> String {
    format!("[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>{text}<|assistant|><think>")
}

pub(super) fn encode(paths: &RigPaths, text: &str) -> Result<Vec<i32>> {
    let tokenizer = Tokenizer::from_file(paths.checkpoint.join("tokenizer.json"))
        .map_err(|err| anyhow::anyhow!("tokenizer: {err}"))?;
    let ids: Vec<i32> = tokenizer
        .encode(text, false)
        .map_err(|err| anyhow::anyhow!("tokenizer: {err}"))?
        .get_ids()
        .iter()
        .map(|&id| id as i32)
        .collect();
    ensure!(
        ids.len() <= MAX_PROMPT_TOKENS,
        "the prompt has {} tokens, the rig takes {MAX_PROMPT_TOKENS}: {text}",
        ids.len()
    );
    Ok(ids)
}

/// The hand-shake with the script that starts and stops the nsys collection: the test announces
/// `<event>.ready` and waits for `<event>.go`.
struct Controller<'a> {
    dir: &'a Path,
}

impl Controller<'_> {
    fn hand_shake(&self, event: &str) -> Result<()> {
        std::fs::write(self.dir.join(format!("{event}.ready")), b"")?;
        let go = self.dir.join(format!("{event}.go"));
        let started = Instant::now();
        while !go.exists() {
            ensure!(
                started.elapsed() < CONTROLLER_TIMEOUT,
                "the controller did not answer {event}"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
        Ok(())
    }
}

fn mean(values: impl Iterator<Item = f64>) -> (f64, usize) {
    let (sum, count) = values.fold((0.0, 0), |(sum, count), v| (sum + v, count + 1));
    (sum / count as f64, count)
}

fn report_rounds(label: &str, times: &[RoundTimes]) {
    let avg = |part: &dyn Fn(&RoundTimes) -> f64| mean(times.iter().map(part)).0;
    let stages = |part: &dyn Fn(&RoundTimes, usize) -> f64| {
        (0..5)
            .map(|s| format!("{:.2}", avg(&|t| part(t, s))))
            .collect::<Vec<_>>()
            .join(", ")
    };
    eprintln!(
        "{label}: {} rounds, wall per stage [{}] ms (lower is better) of which host preparation [{}] ms, handover {:.2} ms, draft {:.2} ms, commit {:.2} ms",
        times.len(),
        stages(&|t, s| t.verify_ms[s]),
        stages(&|t, s| t.prepare_ms[s]),
        avg(&|t| t.handover_ms),
        avg(&|t| t.draft_ms),
        avg(&|t| t.commit_ms),
    );
}

/// The state of a sequence that speculates: its tokens so far and the next drafts.
struct Sequence {
    prompt_len: usize,
    tokens: Vec<i32>,
    /// The two best logits behind each token (`None` when the rig does not read the margins).
    tops: Vec<Option<Top2>>,
    drafts: Option<Vec<i32>>,
    /// Every block of drafts the drafter gave, in order (what a change of the drafter must not alter).
    draft_log: Vec<Vec<i32>>,
}

impl Sequence {
    fn start(rig: &mut Rig, prompt: &[i32], drafted: bool) -> Result<Self> {
        let (first, drafts) = rig.prefill(prompt, drafted)?;
        Ok(Self {
            prompt_len: prompt.len(),
            tokens: vec![first],
            tops: vec![rig.prefill_top],
            draft_log: drafts.iter().cloned().collect(),
            drafts,
        })
    }

    /// The position of the last token.
    fn anchor(&self) -> usize {
        self.prompt_len + self.tokens.len() - 1
    }

    /// One round that verifies every draft of the block.
    fn round(&mut self, rig: &mut Rig) -> Result<(usize, RoundTimes)> {
        self.round_verifying(rig, DRAFTS)
    }

    /// One round: the anchor and the first `verified` drafts verified, the accepted tokens kept.
    /// Returns the tokens kept and the times.
    fn round_verifying(&mut self, rig: &mut Rig, verified: usize) -> Result<(usize, RoundTimes)> {
        let mut input = vec![self.tokens[self.tokens.len() - 1]];
        let drafts = self.drafts.take().context("the drafter gave no drafts")?;
        input.extend_from_slice(&drafts[..verified]);
        let (result, kept) = rig.verify_round(&input, self.anchor(), true, None)?;
        self.tokens.extend_from_slice(&result.tokens[..kept]);
        self.tops
            .extend((0..kept).map(|row| result.margins.get(row).copied()));
        self.draft_log.extend(result.drafts.iter().cloned());
        self.drafts = result.drafts;
        Ok((kept, result.times))
    }

    /// One plain decode step and its wall time (ms).
    fn step(&mut self, rig: &mut Rig) -> Result<f64> {
        let started = Instant::now();
        let (next, top) = rig.plain_step(self.tokens[self.tokens.len() - 1], self.anchor())?;
        self.tokens.push(next);
        self.tops.push(top);
        Ok(started.elapsed().as_secs_f64() * 1000.0)
    }
}

#[test]
#[ignore = "needs PROFILE_SYNC_DIR, PP_TAPS_TEST_DEVICES, GLM_PACKS_DIR, GLM_CHECKPOINT_DIR, GLM_DFLASH2_EMBED_PACK_DIR: five cards, the packs and a controller that runs nsys"]
fn profile_windows_for_nsys() -> Result<()> {
    let sync = test_env::require_path("PROFILE_SYNC_DIR")?;
    let controller = Controller { dir: &sync };
    let paths = rig_paths()?;
    let prompt = encode(&paths, PROMPT)?;
    let mut rig = Rig::load(&paths, DRAFTS, true)?;
    let verify_memory = rig.capture_verify_graphs()?;
    let decode_memory = rig.capture_decode_graphs()?;
    eprintln!(
        "device memory per stage of the graphs (MiB, lower is better): verify 2..=7 tokens {verify_memory:.0?}, decode 1 token {decode_memory:.0?}"
    );

    let mut sequence = Sequence::start(&mut rig, &prompt, true)?;
    for _ in 0..WARMUP_ROUNDS {
        sequence.round(&mut rig)?;
    }
    controller.hand_shake("start")?;

    let mut verify = Vec::new();
    let mut kept = 0;
    for _ in 0..PROFILED_ROUNDS {
        let (round_kept, times) = sequence.round(&mut rig)?;
        kept += round_kept;
        verify.push(times);
    }
    std::thread::sleep(PHASE_GAP);

    rig.plain_graph = true;
    let graph_steps: Vec<f64> = (0..PROFILED_STEPS)
        .map(|_| sequence.step(&mut rig))
        .collect::<Result<_>>()?;
    std::thread::sleep(PHASE_GAP);

    rig.plain_graph = false;
    let eager_steps: Vec<f64> = (0..PROFILED_STEPS)
        .map(|_| sequence.step(&mut rig))
        .collect::<Result<_>>()?;
    controller.hand_shake("stop")?;

    report_rounds("profiled verify rounds (7 tokens, graph)", &verify);
    eprintln!(
        "profiled verify rounds kept {:.2} tokens per round",
        kept as f64 / PROFILED_ROUNDS as f64
    );
    eprintln!(
        "decode step wall (ms, lower is better): graph {graph_steps:.2?} (the first applies the last verify), eager {eager_steps:.2?}"
    );
    Ok(())
}

/// What one prompt's run accepted.
struct PromptRun {
    label: String,
    /// The token ids the prompt was sent as (so a serve run can be given the very same ids).
    prompt: Vec<i32>,
    accepted: Vec<usize>,
    /// Drafts verified in each round.
    verified: Vec<usize>,
    times: Vec<RoundTimes>,
    ended: bool,
    /// The generated tokens (the first comes from the prefill) and the gap between the two best
    /// logits behind each.
    tokens: Vec<i32>,
    gaps: Vec<Option<f32>>,
    /// The drafts of every round, as the drafter gave them.
    drafts: Vec<Vec<i32>>,
}

impl PromptRun {
    fn rounds(&self) -> f64 {
        self.accepted.len() as f64
    }

    fn tokens_per_round(&self) -> f64 {
        1.0 + self.accepted.iter().sum::<usize>() as f64 / self.rounds()
    }

    /// The share of rounds that accepted at least `position` drafts.
    fn share(&self, position: usize) -> f64 {
        self.accepted.iter().filter(|&&n| n >= position).count() as f64 / self.rounds()
    }

    fn round_ms(&self) -> f64 {
        mean(self.times.iter().map(round_wall_ms)).0
    }

    /// Tokens kept over the wall time of all rounds (tok/s, more is better).
    fn tokens_per_second(&self) -> f64 {
        let tokens = self.accepted.len() + self.accepted.iter().sum::<usize>();
        1000.0 * tokens as f64 / self.times.iter().map(round_wall_ms).sum::<f64>()
    }

    fn line(&self) -> String {
        let shares: Vec<String> = (1..=DRAFTS)
            .map(|p| format!("{:.2}", self.share(p)))
            .collect();
        format!(
            "{:>24}: {:3} rounds, {:.2} tokens per round, share of rounds accepting draft 1..{DRAFTS} [{}], round {:.1} ms, {:.1} tok/s, {:.2} drafts verified{}",
            self.label,
            self.accepted.len(),
            self.tokens_per_round(),
            shares.join(", "),
            self.round_ms(),
            self.tokens_per_second(),
            self.verified.iter().sum::<usize>() as f64 / self.rounds(),
            if self.ended {
                ", the model ended the turn"
            } else {
                ""
            }
        )
    }
}

fn run_prompt(
    rig: &mut Rig,
    policy: &mut SpecRuntime,
    label: &str,
    prompt: &[i32],
    end_ids: &[i32],
) -> Result<PromptRun> {
    policy.reset_slot(SLOT);
    let mut sequence = Sequence::start(rig, prompt, true)?;
    let mut run = PromptRun {
        label: label.to_string(),
        prompt: prompt.to_vec(),
        accepted: Vec::new(),
        verified: Vec::new(),
        times: Vec::new(),
        ended: false,
        tokens: Vec::new(),
        gaps: Vec::new(),
        drafts: Vec::new(),
    };
    while sequence.tokens.len() < GENERATED + 1 {
        let verify_k = policy.verify_k_for(&[SLOT])?;
        let (kept, times) = sequence.round_verifying(rig, verify_k - 1)?;
        policy.observe(SLOT, kept, verify_k);
        run.accepted.push(kept - 1);
        run.verified.push(verify_k - 1);
        run.times.push(times);
    }
    run.ended = sequence.tokens.iter().any(|t| end_ids.contains(t));
    run.gaps = sequence.tops.iter().map(|top| top.map(|t| t.gap)).collect();
    run.tokens = sequence.tokens;
    run.drafts = sequence.draft_log;
    Ok(run)
}

/// Wall time (ms) of one round: verify on every stage, handover, rejection step of a sampled
/// round, draft and commit.
fn round_wall_ms(times: &RoundTimes) -> f64 {
    times.verify_ms.iter().sum::<f64>()
        + times.handover_ms
        + times.reject_ms
        + times.draft_ms
        + times.commit_ms
}

fn std_dev(values: &[f64]) -> f64 {
    let (average, count) = mean(values.iter().copied());
    (values.iter().map(|v| (v - average).powi(2)).sum::<f64>() / (count - 1) as f64).sqrt()
}

/// The runs of one prompt form, per prompt and together: the mean over the prompts with the
/// standard deviation between them, and the figures of all rounds pooled.
fn summarize(form: &str, mode: &str, runs: &[PromptRun]) {
    eprintln!(
        "--- {form}: {} prompts, {GENERATED} tokens each, {mode}, {DRAFTS} drafts per round ---",
        runs.len()
    );
    for run in runs {
        eprintln!("{}", run.line());
    }
    let per_prompt = |part: &dyn Fn(&PromptRun) -> f64| -> (f64, f64) {
        let values: Vec<f64> = runs.iter().map(part).collect();
        (mean(values.iter().copied()).0, std_dev(&values))
    };
    let (tokens, tokens_sd) = per_prompt(&PromptRun::tokens_per_round);
    let (round, round_sd) = per_prompt(&PromptRun::round_ms);
    let shares: Vec<String> = (1..=DRAFTS)
        .map(|p| {
            let (share, sd) = per_prompt(&|r| r.share(p));
            format!("{share:.2}±{sd:.2}")
        })
        .collect();
    eprintln!(
        "{form}, mean over prompts ± standard deviation between prompts: {tokens:.2}±{tokens_sd:.2} tokens per round, round {round:.1}±{round_sd:.1} ms (lower is better), share of rounds accepting draft 1..{DRAFTS} [{}]",
        shares.join(", ")
    );
    let rounds: f64 = runs.iter().map(PromptRun::rounds).sum();
    let pooled: Vec<String> = (1..=DRAFTS)
        .map(|p| {
            let accepting = runs
                .iter()
                .map(|r| r.accepted.iter().filter(|&&n| n >= p).count())
                .sum::<usize>();
            format!("{:.2}", accepting as f64 / rounds)
        })
        .collect();
    let drafts: usize = runs.iter().flat_map(|r| r.accepted.iter()).sum();
    eprintln!(
        "{form}, all {rounds} rounds pooled: {:.2} tokens per round, share of rounds accepting draft 1..{DRAFTS} [{}]",
        1.0 + drafts as f64 / rounds,
        pooled.join(", ")
    );
    let wall: f64 = runs
        .iter()
        .flat_map(|r| r.times.iter())
        .map(round_wall_ms)
        .sum();
    eprintln!(
        "{form}, all {rounds} rounds pooled: {:.1} tok/s (more is better), round {:.1} ms (lower is better), rejection step {:.2} ms per round",
        1000.0 * (rounds + drafts as f64) / wall,
        wall / rounds,
        runs.iter()
            .flat_map(|r| r.times.iter())
            .map(|t| t.reject_ms)
            .sum::<f64>()
            / rounds
    );
    // Per verified width: how often it ran, what a round took and what it kept.
    for width in 1..=DRAFTS {
        let rounds_at: Vec<(usize, f64)> = runs
            .iter()
            .flat_map(|r| {
                r.verified
                    .iter()
                    .zip(&r.accepted)
                    .zip(&r.times)
                    .filter(move |&((&v, _), _)| v == width)
                    .map(|((_, &a), t)| (a, round_wall_ms(t)))
            })
            .collect();
        if rounds_at.is_empty() {
            continue;
        }
        let count = rounds_at.len() as f64;
        eprintln!(
            "{form}, verified {width} drafts: {} rounds, round {:.2} ms (lower is better), {:.2} tokens per round",
            rounds_at.len(),
            rounds_at.iter().map(|r| r.1).sum::<f64>() / count,
            1.0 + rounds_at.iter().map(|r| r.0).sum::<usize>() as f64 / count
        );
    }
}

/// One record per prompt in the texts file: a header line `### <form> | <label>`, the token ids,
/// the gap of the two best logits per token (`-` where unknown) and the decoded text as one Rust
/// debug string.
fn write_texts(
    out: &mut impl std::io::Write,
    tokenizer: &Tokenizer,
    form: &str,
    runs: &[PromptRun],
) -> Result<()> {
    for run in runs {
        let ids: Vec<u32> = run.tokens.iter().map(|&t| t as u32).collect();
        let text = tokenizer
            .decode(&ids, false)
            .map_err(|err| anyhow::anyhow!("tokenizer: {err}"))?;
        let gaps: Vec<String> = run
            .gaps
            .iter()
            .map(|gap| gap.map_or("-".to_string(), |g| format!("{g:.4}")))
            .collect();
        writeln!(out, "### {form} | {}", run.label)?;
        writeln!(out, "prompt: {:?}", run.prompt)?;
        writeln!(out, "tokens: {:?}", run.tokens)?;
        writeln!(out, "drafts: {:?}", run.drafts)?;
        writeln!(out, "gaps: {}", gaps.join(" "))?;
        writeln!(out, "text: {text:?}")?;
    }
    Ok(())
}

/// How a prompt text becomes the text the model is given.
type Render = fn(&str) -> String;

#[test]
#[ignore = "needs PP_TAPS_TEST_DEVICES, GLM_PACKS_DIR, GLM_CHECKPOINT_DIR, GLM_DFLASH2_EMBED_PACK_DIR: five cards, the stage packs and the drafter pack"]
fn acceptance_over_mixed_prompts() -> Result<()> {
    let texts_path = test_env::require_path("ACCEPTANCE_TEXTS")?;
    let paths = rig_paths()?;
    let tokenizer = Tokenizer::from_file(paths.checkpoint.join("tokenizer.json"))
        .map_err(|err| anyhow::anyhow!("tokenizer: {err}"))?;
    let mut rig = Rig::load(&paths, DRAFTS, true)?;
    rig.margins = std::env::var_os("ACCEPTANCE_MARGINS").is_some();
    rig.capture_verify_graphs()?;
    // The checkpoint's end-of-turn tokens (generation_config.json): a run that meets one goes on
    // with text the model would not have written.
    let end_ids = [154820, 154827, 154829];
    let forms: [(&str, Render); 2] = [
        ("plain text", |text| text.to_string()),
        ("chat turn with thinking", chat_turn),
    ];
    // The arms run one after the other on the loaded rig, so an A/B/A/B shares its boot.
    for arm in acceptance_arms()? {
        let mut texts =
            std::io::BufWriter::new(std::fs::File::create(texts_path.with_file_name(format!(
                "{}.{}.txt",
                texts_path
                    .file_name()
                    .context("ACCEPTANCE_TEXTS has no file name")?
                    .to_string_lossy(),
                arm.name
            )))?);
        let mode = match arm.sampling {
            Some(s) => format!("sampled (T {}, min_p {})", s.temperature, s.min_p),
            None => "greedy".to_string(),
        };
        let profile = glm_spec_profile_with(DRAFTS, &arm.verify)?;
        eprintln!(
            "=== arm {}: {mode}, verify length policy {:?}",
            arm.name, arm.verify
        );
        for (form, render) in forms {
            let mut runs = Vec::new();
            for (index, (label, text)) in PROMPTS.iter().enumerate() {
                let prompt = encode(&paths, &render(text))?;
                rig.sampling = arm.sampling.map(|s| Sampling {
                    seed: s.seed + index as u64,
                    ..s
                });
                // A fresh policy per prompt: the state slot's history belongs to one sequence.
                let mut policy = SpecRuntime::new(profile.clone(), true);
                let run = run_prompt(&mut rig, &mut policy, label, &prompt, &end_ids)?;
                eprintln!("{}", run.line());
                runs.push(run);
            }
            summarize(&format!("{} / {form}", arm.name), &mode, &runs);
            write_texts(&mut texts, &tokenizer, form, &runs)?;
        }
    }
    Ok(())
}

/// One arm of an acceptance run.
struct Arm {
    name: String,
    verify: VerifyLengthConfig,
    sampling: Option<Sampling>,
}

/// The arms of an acceptance run, `ACCEPTANCE_ARMS=<name>/<verify>/<sampling>;...`: `<verify>` as
/// in `parse_verify_config`, `<sampling>` is `<temperature>:<min_p>:<seed>` or `-` for greedy.
/// Default: one greedy arm `full` that verifies the whole block in every round (the rig before
/// the policy existed).
fn acceptance_arms() -> Result<Vec<Arm>> {
    let Ok(text) = std::env::var("ACCEPTANCE_ARMS") else {
        return Ok(vec![Arm {
            name: "full".to_string(),
            verify: VerifyLengthConfig {
                forced_tokens: Some(DRAFTS),
                ..VerifyLengthConfig::default()
            },
            sampling: None,
        }]);
    };
    text.split(';')
        .map(|arm| {
            let parts: Vec<&str> = arm.split('/').collect();
            ensure!(
                parts.len() == 3,
                "ACCEPTANCE_ARMS entry {arm} is not <name>/<verify>/<sampling>"
            );
            let sampling = if parts[2] == "-" {
                None
            } else {
                let fields: Vec<&str> = parts[2].split(':').collect();
                ensure!(
                    fields.len() == 3,
                    "sampling {} is not <temperature>:<min_p>:<seed>",
                    parts[2]
                );
                Some(Sampling {
                    temperature: fields[0].parse()?,
                    min_p: fields[1].parse()?,
                    seed: fields[2].parse()?,
                })
            };
            Ok(Arm {
                name: parts[0].to_string(),
                verify: parse_verify_config(parts[1])?,
                sampling,
            })
        })
        .collect()
}

/// `key=value,...` over the fields of `VerifyLengthConfig` (`min_tokens`, `initial_tokens`,
/// `forced_tokens`, `ema_alpha`, `prior_conditional_acceptance`, `prior_weight`,
/// `verify_cost_ratio`, `switch_margin`).
fn parse_verify_config(text: &str) -> Result<VerifyLengthConfig> {
    let mut config = VerifyLengthConfig::default();
    for pair in text.split(',') {
        let (key, value) = pair
            .split_once('=')
            .with_context(|| format!("verify setting {pair} is not key=value"))?;
        match key {
            "min_tokens" => config.min_tokens = Some(value.parse()?),
            "initial_tokens" => config.initial_tokens = Some(value.parse()?),
            "forced_tokens" => config.forced_tokens = Some(value.parse()?),
            "ema_alpha" => config.ema_alpha = Some(value.parse()?),
            "prior_conditional_acceptance" => {
                config.prior_conditional_acceptance = Some(value.parse()?);
            }
            "prior_weight" => config.prior_weight = Some(value.parse()?),
            "verify_cost_ratio" => config.verify_cost_ratio = Some(value.parse()?),
            "switch_margin" => config.switch_margin = Some(value.parse()?),
            other => anyhow::bail!("verify settings have no field {other}"),
        }
    }
    Ok(config)
}

/// The prompts of a texts file written by `write_texts`: (form, label, generated tokens).
pub(super) fn read_texts_tokens(path: &Path) -> Result<Vec<(String, String, Vec<i32>)>> {
    let mut records = Vec::new();
    let mut header: Option<(String, String)> = None;
    for line in std::fs::read_to_string(path)?.lines() {
        if let Some(rest) = line.strip_prefix("### ") {
            let (form, label) = rest.split_once(" | ").context("a header without ' | '")?;
            header = Some((form.to_string(), label.to_string()));
        } else if let Some(list) = line.strip_prefix("tokens: [") {
            let tokens = list
                .trim_end_matches(']')
                .split(", ")
                .map(|token| token.parse::<i32>().context("a token id"))
                .collect::<Result<Vec<_>>>()?;
            let (form, label) = header.take().context("tokens before a header")?;
            records.push((form, label, tokens));
        }
    }
    Ok(records)
}

#[test]
#[ignore = "needs TEACHER_SOURCE, TEACHER_OUT, PP_TAPS_TEST_DEVICES, GLM_PACKS_DIR, GLM_CHECKPOINT_DIR, GLM_DFLASH2_EMBED_PACK_DIR: five cards, the stage packs and the drafter pack"]
fn teacher_forced_logits() -> Result<()> {
    let source = test_env::require_path("TEACHER_SOURCE")?;
    let out_path = test_env::require_path("TEACHER_OUT")?;
    let paths = rig_paths()?;
    let mut out = std::io::BufWriter::new(std::fs::File::create(&out_path)?);
    let mut rig = Rig::load(&paths, DRAFTS, true)?;
    rig.capture_verify_graphs()?;
    let round = DRAFTS + 1;
    for (form, label, tokens) in read_texts_tokens(&source)? {
        let text = PROMPTS
            .iter()
            .find(|(name, _)| *name == label)
            .with_context(|| format!("no prompt named {label}"))?
            .1;
        let rendered = if form == "plain text" {
            text.to_string()
        } else {
            chat_turn(text)
        };
        let prompt = encode(&paths, &rendered)?;
        rig.prefill(&prompt, false)?;
        writeln!(out, "### {form} | {label}")?;
        for start in (0..=tokens.len().saturating_sub(round)).step_by(round) {
            rig.verify_round(
                &tokens[start..start + round],
                prompt.len() + start,
                false,
                Some(round),
            )?;
            for (row, top) in rig.top_logits(round, TEACHER_TOP)?.iter().enumerate() {
                let entries: Vec<String> = top
                    .iter()
                    .map(|(id, value)| format!("{id}:{value:.4}"))
                    .collect();
                writeln!(out, "{} {}", start + row, entries.join(" "))?;
            }
        }
        eprintln!(
            "{form} | {label}: {} positions",
            tokens.len() / round * round
        );
    }
    Ok(())
}
