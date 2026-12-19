// SPDX-License-Identifier: Apache-2.0
// GLM-5.3-Flash speculative decoding over the production five-card pipeline (14,7,7,7,10 layers on
// cards 1,3,4,0,2), real weights, greedy sampling.
//
// A rejected draft must leave no trace in the KDA, MLA or indexer state. The text of the tests is
// the tokens plain decode produces (one row per step); every round feeds the stages the next tokens
// of that text, and keeps as many of them as the test says. A verify of several tokens runs kernels
// of another row count than plain decode and rounds a little differently; a mixture-of-experts model
// turns a tiny rounding difference into a visible one where an expert choice or the two best tokens
// are close. A row may therefore answer another token than plain decode only where plain decode's
// two best tokens were a near tie (`TIE_MARGIN`); such rows are listed and must stay rare
// (`MAX_DIFFERING_SHARE`). A state error would also change the rows where plain decode was sure.
//
// * `no_drafts_keeps_the_plain_decode`: a verify of one token runs plain decode's kernels, so its
//   200 answers must be exactly plain decode's.
// * `correct_drafts_are_all_accepted`: drafts that are the text are accepted six a round, and the
//   graph verify answers exactly as the eager one.
// * `a_wrong_draft_at_every_position_rolls_back`: with the draft at position j wrong, j - 1 drafts
//   are accepted. Two runs that differ only in the tokens rejected behind the wrong draft must
//   answer exactly the same in every round: what is kept does not depend on what was rejected.
// * `the_drafters_own_drafts_keep_the_plain_decode`: the drafter's drafts, free-running; the tokens
//   are plain decode's up to a first tie, and the graph verify keeps the same tokens as the eager one.
//
// Environment: `PP_TAPS_TEST_DEVICES=1,3,4,0,2` with `CUDA_DEVICE_ORDER=PCI_BUS_ID`,
// `GLM_PACKS_DIR` (the stage packs), `GLM_CHECKPOINT_DIR` (config and tokenizer) and
// `GLM_DFLASH2_EMBED_PACK_DIR` (the drafter pack with the target embedding). The tests are
// `#[ignore]`d: they need five cards and take minutes. Run one test per process.

use anyhow::{Context, Result, ensure};
use tokenizers::Tokenizer;

use super::glm_spec_rig::{DRAFTS, Rig, RigPaths, RoundTimes, Top2, accepted_count, rig_paths};

const GENERATED: usize = 200;
/// Plain-decode tokens beyond the 200: the text of the last rounds.
const EXTRA: usize = DRAFTS + 1;
/// The gap in logit units under which two best tokens count as a tie for rounding differences.
const TIE_MARGIN: f32 = 0.25;
/// The share of answered rows that may differ from plain decode.
const MAX_DIFFERING_SHARE: f32 = 0.05;
const PROMPT: &str = "Explain, step by step, how pipeline-parallel inference splits a large language model across several GPUs, and why speculative decoding helps when the batch size is one.";

fn prompt_tokens(paths: &RigPaths) -> Result<Vec<i32>> {
    let tokenizer = Tokenizer::from_file(paths.checkpoint.join("tokenizer.json"))
        .map_err(|err| anyhow::anyhow!("tokenizer: {err}"))?;
    let encoding = tokenizer
        .encode(PROMPT, false)
        .map_err(|err| anyhow::anyhow!("tokenizer: {err}"))?;
    Ok(encoding.get_ids().iter().map(|&id| id as i32).collect())
}

/// Tokens decoded one per step, with the gap between the two best logits of each.
struct Decoded {
    tokens: Vec<i32>,
    /// The two best tokens of every step; the first token comes from the prefill.
    top2: Vec<Option<Top2>>,
}

/// `GENERATED + 1 + extra` tokens decoded one per step: the first from the prompt, then one per step.
fn plain_decode(rig: &mut Rig, prompt: &[i32], extra: usize) -> Result<Decoded> {
    let (first, _) = rig.prefill(prompt, false)?;
    let mut decoded = Decoded {
        tokens: vec![first],
        top2: vec![None],
    };
    while decoded.tokens.len() < GENERATED + 1 + extra {
        let position = prompt.len() + decoded.tokens.len() - 1;
        let (next, top2) = rig.plain_step(decoded.tokens[decoded.tokens.len() - 1], position)?;
        decoded.tokens.push(next);
        decoded.top2.push(top2);
    }
    Ok(decoded)
}

/// A token that is not `answer`, different for every `garbage`.
fn wrong_token(answer: i32, garbage: usize, vocab: usize) -> i32 {
    ((answer as usize + 1 + garbage * 1000) % vocab) as i32
}

/// What a run of forced rounds answered.
struct ForcedRun {
    /// Every round's answers for the rows it kept.
    answers: Vec<Vec<i32>>,
    /// Drafts the engine's rule accepts in each round.
    accepted: Vec<usize>,
    /// Rows that answered another token than plain decode: token index, plain decode's two best
    /// tokens, the row's.
    differing: Vec<(usize, Top2, Top2)>,
    times: Vec<RoundTimes>,
}

/// Feeds the stages the text of `plain` in rounds of `1 + correct` kept tokens: the anchor, `correct`
/// drafts that are the next tokens of the text, and (with `garbage`) rejected tokens behind them up
/// to the seven tokens of a full verify. The kept rows' answers are compared with the text. The commit keeps exactly the
/// `1 + correct` tokens of the text, so every later round starts from plain decode's text however
/// the answers fell.
fn forced_decode(
    rig: &mut Rig,
    prompt: &[i32],
    plain: &Decoded,
    correct: usize,
    garbage: Option<usize>,
) -> Result<ForcedRun> {
    let (first, _) = rig.prefill(prompt, true)?;
    ensure!(
        first == plain.tokens[0],
        "the prefill answers another first token"
    );
    let mut run = ForcedRun {
        answers: Vec::new(),
        accepted: Vec::new(),
        differing: Vec::new(),
        times: Vec::new(),
    };
    let mut anchor = 0;
    while anchor < GENERATED {
        let text = &plain.tokens[anchor..];
        let mut round = text[..=correct].to_vec();
        if let Some(garbage) = garbage {
            for (row, &next) in text.iter().enumerate().take(DRAFTS + 1).skip(correct + 1) {
                round.push(wrong_token(next, garbage + row, rig.vocab));
            }
        }
        let keep = 1 + correct;
        let (result, _) = rig.verify_round(&round, prompt.len() + anchor, true, Some(keep))?;
        for row in 0..keep {
            let index = anchor + 1 + row;
            if result.tokens[row] != plain.tokens[index] {
                run.differing.push((
                    index,
                    plain.top2[index].context("plain decode recorded no top tokens")?,
                    result.margins[row],
                ));
            }
        }
        run.accepted
            .push(accepted_count(&round, &result.tokens) - 1);
        run.answers.push(result.tokens[..keep].to_vec());
        run.times.push(result.times);
        anchor += keep;
    }
    Ok(run)
}

impl ForcedRun {
    /// Every answer that is not plain decode's must be at a token where plain decode was in a near
    /// tie, and few answers may differ.
    fn only_ties_differ(&self, label: &str) -> Result<()> {
        let answered = self.answers.iter().map(Vec::len).sum::<usize>();
        let listed: Vec<String> = self
            .differing
            .iter()
            .map(|(index, plain, row)| {
                format!(
                    "token {index}: plain decode {} (then {}, gap {:.3}), row {} (then {}, gap {:.3})",
                    plain.best, plain.second, plain.gap, row.best, row.second, row.gap
                )
            })
            .collect();
        eprintln!(
            "{label}: {} of {answered} answers differ from plain decode: {listed:#?}",
            self.differing.len()
        );
        for &(index, plain, row) in &self.differing {
            ensure!(
                plain.gap < TIE_MARGIN,
                "{label}: token {index} differs from plain decode although plain decode was sure of it: plain {plain:?}, row {row:?}"
            );
        }
        ensure!(
            (self.differing.len() as f32) <= MAX_DIFFERING_SHARE * answered as f32,
            "{label}: {} of {answered} answers differ from plain decode",
            self.differing.len()
        );
        Ok(())
    }

    /// Rounds whose drafts are accepted as `expected` unless a tied row of the round explains less.
    fn accepts(&self, label: &str, expected: usize) -> Result<()> {
        let tied_rounds: Vec<usize> = (0..self.accepted.len())
            .filter(|&round| self.accepted[round] != expected)
            .collect();
        let explained = tied_rounds.iter().all(|&round| {
            let first = round * (expected + 1);
            self.differing
                .iter()
                .any(|&(index, _, _)| index > first && index <= first + expected + 1)
        });
        eprintln!(
            "{label}: {} of {} rounds accept {expected} drafts, the others {:?}",
            self.accepted.len() - tied_rounds.len(),
            self.accepted.len(),
            tied_rounds
                .iter()
                .map(|&r| self.accepted[r])
                .collect::<Vec<_>>()
        );
        ensure!(
            explained,
            "{label}: a round accepts fewer than {expected} drafts without a tied row"
        );
        Ok(())
    }

    fn report(&self, label: &str) {
        let rounds = self.times.len() as f64;
        let mean = |part: &dyn Fn(&RoundTimes) -> f64| -> f64 {
            self.times.iter().map(part).sum::<f64>() / rounds
        };
        let stages: Vec<String> = (0..5)
            .map(|s| format!("{:.1}", mean(&|t| t.verify_ms[s])))
            .collect();
        let total =
            mean(&|t| t.verify_ms.iter().sum::<f64>() + t.handover_ms + t.draft_ms + t.commit_ms);
        eprintln!(
            "{label}: round {total:.1} ms (lower is better) = verify per stage [{}] ms + handover {:.1} ms (host bounce) + draft {:.1} ms (context commit, host read, drafts on the host) + commit {:.1} ms",
            stages.join(", "),
            mean(&|t| t.handover_ms),
            mean(&|t| t.draft_ms),
            mean(&|t| t.commit_ms),
        );
    }
}

fn same_answers(label: &str, a: &ForcedRun, b: &ForcedRun) -> Result<()> {
    ensure!(
        a.answers == b.answers,
        "{label}: the rounds answer differently"
    );
    Ok(())
}

/// The rig with a drafter, the prompt and the plain-decode tokens.
fn loaded() -> Result<(Rig, Vec<i32>, Decoded)> {
    let paths = rig_paths()?;
    let mut rig = Rig::load(&paths, DRAFTS, true)?;
    ensure!(rig.speculates(), "the stages must hold speculators");
    let prompt = prompt_tokens(&paths)?;
    rig.margins = true;
    let plain = plain_decode(&mut rig, &prompt, EXTRA)?;
    eprintln!("plain decode, first 64 tokens: {:?}", &plain.tokens[..64]);
    Ok((rig, prompt, plain))
}

#[test]
#[ignore = "needs PP_TAPS_TEST_DEVICES, GLM_PACKS_DIR, GLM_CHECKPOINT_DIR, GLM_DFLASH2_EMBED_PACK_DIR: five cards, the stage packs and the drafter pack"]
fn no_drafts_keeps_the_plain_decode() -> Result<()> {
    let (mut rig, prompt, plain) = loaded()?;
    let run = forced_decode(&mut rig, &prompt, &plain, 0, None)?;
    run.report("anchor only (verify of 1 token)");
    ensure!(
        run.differing.is_empty() && run.accepted.iter().all(|&n| n == 0),
        "a verify of one token runs plain decode's kernels: its answers must be exactly plain decode's, differing {:?}",
        run.differing
    );
    Ok(())
}

#[test]
#[ignore = "needs PP_TAPS_TEST_DEVICES, GLM_PACKS_DIR, GLM_CHECKPOINT_DIR, GLM_DFLASH2_EMBED_PACK_DIR: five cards, the stage packs and the drafter pack"]
fn correct_drafts_are_all_accepted() -> Result<()> {
    let (mut rig, prompt, plain) = loaded()?;
    let eager = forced_decode(&mut rig, &prompt, &plain, DRAFTS, Some(0))?;
    eager.report("correct drafts, eager verify");

    let memory = rig.capture_verify_graphs()?;
    eprintln!(
        "verify graphs for 2..=7 tokens, device memory per stage (MiB, lower is better): {memory:.0?}"
    );
    let graph = forced_decode(&mut rig, &prompt, &plain, DRAFTS, Some(0))?;
    graph.report("correct drafts, graph verify");
    same_answers("correct drafts, graph against eager verify", &graph, &eager)?;
    eager.only_ties_differ("correct drafts")?;
    eager.accepts("correct drafts", DRAFTS)
}

#[test]
#[ignore = "needs PP_TAPS_TEST_DEVICES, GLM_PACKS_DIR, GLM_CHECKPOINT_DIR, GLM_DFLASH2_EMBED_PACK_DIR: five cards, the stage packs and the drafter pack"]
fn a_wrong_draft_at_every_position_rolls_back() -> Result<()> {
    let (mut rig, prompt, plain) = loaded()?;
    let mut eager = Vec::new();
    for j in 1..=DRAFTS {
        let first = forced_decode(&mut rig, &prompt, &plain, j - 1, Some(0))?;
        first.report(&format!("draft {j} wrong, eager verify"));
        let second = forced_decode(&mut rig, &prompt, &plain, j - 1, Some(1))?;
        same_answers(
            &format!("draft {j} wrong, other rejected tokens"),
            &first,
            &second,
        )?;
        first.only_ties_differ(&format!("draft {j} wrong"))?;
        first.accepts(&format!("draft {j} wrong"), j - 1)?;
        eager.push(first);
    }
    rig.capture_verify_graphs()?;
    for (j, eager) in (1..=DRAFTS).zip(&eager) {
        let graph = forced_decode(&mut rig, &prompt, &plain, j - 1, Some(0))?;
        same_answers(
            &format!("draft {j} wrong, graph against eager verify"),
            &graph,
            eager,
        )?;
    }
    Ok(())
}

/// A free run with the drafter's own drafts; the tokens kept are the engine's.
type DrafterRun = (Vec<i32>, Vec<Option<Top2>>, Vec<usize>, Vec<RoundTimes>);

fn drafter_decode(rig: &mut Rig, prompt: &[i32]) -> Result<DrafterRun> {
    let (first, mut drafts) = rig.prefill(prompt, true)?;
    let (mut tokens, mut tops) = (vec![first], vec![None]);
    let (mut accepted, mut times) = (Vec::new(), Vec::new());
    while tokens.len() < GENERATED + 1 {
        let mut round = vec![tokens[tokens.len() - 1]];
        round.extend(drafts.take().context("the drafter gave no drafts")?);
        let position = prompt.len() + tokens.len() - 1;
        let (result, kept) = rig.verify_round(&round, position, true, None)?;
        tokens.extend_from_slice(&result.tokens[..kept]);
        tops.extend(result.margins.iter().take(kept).copied().map(Some));
        accepted.push(kept - 1);
        drafts = result.drafts;
        times.push(result.times);
    }
    Ok((tokens, tops, accepted, times))
}

fn report_drafter_run(label: &str, accepted: &[usize], times: &[RoundTimes]) {
    let rounds = accepted.len() as f64;
    let per_position: Vec<String> = (1..=DRAFTS)
        .map(|p| {
            format!(
                "{:.2}",
                accepted.iter().filter(|&&n| n >= p).count() as f64 / rounds
            )
        })
        .collect();
    let mean = |part: &dyn Fn(&RoundTimes) -> f64| times.iter().map(part).sum::<f64>() / rounds;
    let total =
        mean(&|t| t.verify_ms.iter().sum::<f64>() + t.handover_ms + t.draft_ms + t.commit_ms);
    eprintln!(
        "{label}: {} rounds, {:.2} accepted drafts per round (tokens per round {:.2}), share of rounds accepting draft 1..{DRAFTS}: [{}]; round {total:.1} ms (lower is better) = verify per stage [{}] ms + handover {:.1} ms + draft {:.1} ms + commit {:.1} ms",
        accepted.len(),
        accepted.iter().sum::<usize>() as f64 / rounds,
        1.0 + accepted.iter().sum::<usize>() as f64 / rounds,
        per_position.join(", "),
        (0..5)
            .map(|s| format!("{:.1}", mean(&|t| t.verify_ms[s])))
            .collect::<Vec<_>>()
            .join(", "),
        mean(&|t| t.handover_ms),
        mean(&|t| t.draft_ms),
        mean(&|t| t.commit_ms),
    );
}

#[test]
#[ignore = "needs PP_TAPS_TEST_DEVICES, GLM_PACKS_DIR, GLM_CHECKPOINT_DIR, GLM_DFLASH2_EMBED_PACK_DIR: five cards, the stage packs and the drafter pack"]
fn the_drafters_own_drafts_keep_the_plain_decode() -> Result<()> {
    let (mut rig, prompt, plain) = loaded()?;
    let (tokens, tops, accepted, times) = drafter_decode(&mut rig, &prompt)?;
    report_drafter_run("drafter drafts, eager verify", &accepted, &times);
    if let Some(at) = (0..=GENERATED).find(|&i| tokens[i] != plain.tokens[i]) {
        let (plain_top, run_top) = (
            plain.top2[at].context("plain decode recorded no top tokens")?,
            tops[at].context("the run recorded no top tokens")?,
        );
        eprintln!(
            "the run leaves plain decode at token {at} ({} against {}): plain decode's two best {plain_top:?}, the row's {run_top:?}",
            tokens[at], plain.tokens[at]
        );
        ensure!(
            plain_top.gap < TIE_MARGIN,
            "token {at} differs from plain decode although plain decode was sure of it"
        );
    } else {
        eprintln!("the {} tokens are plain decode's", GENERATED + 1);
    }
    rig.capture_verify_graphs()?;
    rig.margins = false;
    let (graph_tokens, _, graph_accepted, graph_times) = drafter_decode(&mut rig, &prompt)?;
    report_drafter_run(
        "drafter drafts, graph verify",
        &graph_accepted,
        &graph_times,
    );
    ensure!(
        graph_tokens[..=GENERATED] == tokens[..=GENERATED] && graph_accepted == accepted,
        "the graph verify keeps other tokens than the eager one"
    );
    Ok(())
}

#[test]
#[ignore = "needs PP_TAPS_TEST_DEVICES, GLM_PACKS_DIR, GLM_CHECKPOINT_DIR, GLM_DFLASH2_EMBED_PACK_DIR: five cards, the stage packs and the drafter pack"]
fn without_speculation_the_stages_behave_as_before() -> Result<()> {
    let paths = rig_paths()?;
    let prompt = prompt_tokens(&paths)?;
    let mut rig = Rig::load(&paths, 0, false)?;
    ensure!(
        !rig.speculates(),
        "no stage may speculate without draft tokens"
    );
    let plain = plain_decode(&mut rig, &prompt, 0)?;
    eprintln!("plain decode, first 64 tokens: {:?}", &plain.tokens[..64]);
    Ok(())
}
