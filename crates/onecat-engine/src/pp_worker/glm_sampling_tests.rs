// SPDX-License-Identifier: Apache-2.0
// Sampled speculation of GLM-5.3-Flash keeps the output distribution of plain sampling.
//
// The engine's rejection step (`run_verify6_sparse_rejection`) must emit, at every row it reaches,
// a token distributed as the filtered target distribution `q` (temperature, then min_p over the
// top candidates), whatever the draft was. This is checked on the real logits of the five-card rig:
// one verify forward, then the engine's own rejection step run once per seed.
//
// * Row `j` is reached with probability `prod_{i<j} q_i(draft_{i+1})`; the tokens emitted at a
//   reached row `j` follow `q_j`. Both are tested (binomial z for the reach, chi-square for the
//   tokens), for the first `CHECKED_ROWS` rows.
// * The first token must also follow the engine's standard sampler on the same position without
//   speculation (two-sample chi-square) and the analytic `q_0`.
// * Negative controls: the analysis must reject a rejection step that always accepts a draft in
//   the support, and the engine's step run with another temperature than the analysis assumes.
//   The first runs on the CPU in every test run.
//
// The GPU tests need the environment of `glm_spec_tests.rs`; run one per process.

use anyhow::Result;
use onecat_plan::test_env;

use super::glm_profile_tests::{PROMPTS, chat_turn, encode};
use super::glm_spec_rig::{DRAFTS, Rig, rig_paths};

/// Candidates the sparse sampler keeps per row.
const SPARSE_K: usize = 64;
/// AIfred's sampling: temperature and min_p.
const TEMPERATURE: f32 = 1.0;
const MIN_P: f32 = 0.1;
const SAMPLES: usize = 20_000;
const CHECKED_ROWS: usize = 4;
/// Rejection threshold of a test statistic, in standard deviations (about 3e-5 one-sided).
const Z_LIMIT: f64 = 4.0;
/// Bins with fewer expected samples are pooled.
const MIN_EXPECTED: f64 = 5.0;

/// The target distribution of a row: the candidates that survive `min_p` among the top
/// `SPARSE_K`, with their renormalised probabilities (sorted by probability).
fn filtered_distribution(logits: &[f32], temperature: f32, min_p: f32) -> Vec<(i32, f64)> {
    let mut top: Vec<(i32, f64)> = logits
        .iter()
        .enumerate()
        .map(|(id, &l)| (id as i32, f64::from(l) / f64::from(temperature)))
        .collect();
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    top.truncate(SPARSE_K);
    let best = top[0].1;
    let keep = f64::from(min_p).ln();
    let mut survivors: Vec<(i32, f64)> = top
        .into_iter()
        .filter(|&(_, l)| l - best >= keep)
        .map(|(id, l)| (id, (l - best).exp()))
        .collect();
    let total: f64 = survivors.iter().map(|s| s.1).sum();
    for s in &mut survivors {
        s.1 /= total;
    }
    survivors
}

fn probability(dist: &[(i32, f64)], token: i32) -> f64 {
    dist.iter().find(|s| s.0 == token).map_or(0.0, |s| s.1)
}

/// Standard deviations by which a chi-square statistic with `df` degrees of freedom exceeds its
/// mean (Wilson-Hilferty).
fn chi_square_z(chi2: f64, df: usize) -> f64 {
    let df = df as f64;
    ((chi2 / df).cbrt() - (1.0 - 2.0 / (9.0 * df))) / (2.0 / (9.0 * df)).sqrt()
}

/// One check result: what was tested and its z (larger is worse).
#[derive(Debug)]
struct Finding {
    what: String,
    z: f64,
}

/// Chi-square of the tokens `observed` against the distribution `dist` (small bins pooled); a
/// token outside the support is a failure of its own. A deterministic row has nothing to test.
fn frequency_finding(label: &str, observed: &[i32], dist: &[(i32, f64)]) -> Option<Finding> {
    if observed.iter().any(|&t| probability(dist, t) == 0.0) {
        return Some(Finding {
            what: format!("{label}: a token outside the target support"),
            z: f64::INFINITY,
        });
    }
    let n = observed.len() as f64;
    let mut chi2 = 0.0;
    let mut bins = 0;
    let (mut pooled_expected, mut pooled_observed) = (0.0, 0.0);
    for &(token, q) in dist {
        let expected = n * q;
        let seen = observed.iter().filter(|&&t| t == token).count() as f64;
        if expected < MIN_EXPECTED {
            pooled_expected += expected;
            pooled_observed += seen;
        } else {
            chi2 += (seen - expected).powi(2) / expected;
            bins += 1;
        }
    }
    if pooled_expected >= MIN_EXPECTED {
        chi2 += (pooled_observed - pooled_expected).powi(2) / pooled_expected;
        bins += 1;
    }
    (bins >= 2).then(|| Finding {
        what: format!("{label}: token frequencies (chi2 {chi2:.1}, {bins} bins, {n} samples)"),
        z: chi_square_z(chi2, bins - 1),
    })
}

/// Tests `outcomes` (the tokens kept per round) against the distributions `dists` of the rows of
/// a verify input whose drafts are `drafts` (`drafts[i]` is the draft verified at row `i`).
fn analyse(outcomes: &[Vec<i32>], drafts: &[i32], dists: &[Vec<(i32, f64)>]) -> Vec<Finding> {
    let total = outcomes.len() as f64;
    let mut findings = Vec::new();
    let mut reach = 1.0;
    for row in 0..CHECKED_ROWS {
        let reached: Vec<i32> = outcomes
            .iter()
            .filter(|kept| kept.len() > row)
            .map(|kept| kept[row])
            .collect();
        let expected_reached = total * reach;
        let spread = (total * reach * (1.0 - reach)).sqrt().max(1.0);
        findings.push(Finding {
            what: format!(
                "row {row}: rounds reaching it ({} of {expected_reached:.0})",
                reached.len()
            ),
            z: (reached.len() as f64 - expected_reached).abs() / spread,
        });
        let dist = &dists[row];
        findings.extend(frequency_finding(&format!("row {row}"), &reached, dist));
        reach *= probability(dist, drafts[row]);
    }
    findings
}

/// Splitmix64 uniform in `[0, 1)`.
struct Uniform(u64);

impl Uniform {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn draw(&mut self, dist: &[(i32, f64)], excluded: Option<i32>) -> i32 {
        let mass: f64 = dist
            .iter()
            .filter(|s| Some(s.0) != excluded)
            .map(|s| s.1)
            .sum();
        let mut point = self.next() * mass;
        for &(token, q) in dist.iter().filter(|s| Some(s.0) != excluded) {
            if point < q {
                return token;
            }
            point -= q;
        }
        dist.last().expect("a distribution").0
    }
}

/// One round of one-hot rejection sampling on the host: `faulty` accepts every draft inside the
/// support (a wrong acceptance rule), otherwise a draft is accepted with probability `q(draft)`
/// and a rejected row emits a token of `q` without the draft.
fn simulate_round(
    rng: &mut Uniform,
    drafts: &[i32],
    dists: &[Vec<(i32, f64)>],
    faulty: bool,
) -> Vec<i32> {
    let mut kept = Vec::new();
    for (row, &draft) in drafts.iter().enumerate() {
        let q = probability(&dists[row], draft);
        let accept = if faulty { q > 0.0 } else { rng.next() < q };
        if accept {
            kept.push(draft);
        } else {
            kept.push(rng.draw(&dists[row], Some(draft)));
            return kept;
        }
    }
    kept.push(rng.draw(&dists[drafts.len()], None));
    kept
}

fn worst(findings: &[Finding]) -> f64 {
    findings
        .iter()
        .map(|f| f.z)
        .fold(f64::NEG_INFINITY, f64::max)
}

fn synthetic_distributions() -> (Vec<i32>, Vec<Vec<(i32, f64)>>) {
    let row = |weights: &[f64]| -> Vec<(i32, f64)> {
        let total: f64 = weights.iter().sum();
        weights
            .iter()
            .enumerate()
            .map(|(i, w)| (i as i32, w / total))
            .collect()
    };
    let dists = vec![
        row(&[0.5, 0.3, 0.15, 0.05]),
        row(&[0.2, 0.5, 0.2, 0.1]),
        row(&[0.1, 0.1, 0.7, 0.1]),
        row(&[0.4, 0.4, 0.1, 0.1]),
        row(&[0.25, 0.25, 0.25, 0.25]),
    ];
    // Drafts of mixed plausibility: likely, unlikely, likely, unlikely.
    (vec![0, 2, 2, 3], dists)
}

#[test]
fn analysis_accepts_the_correct_rejection_rule_and_rejects_a_wrong_one() {
    let (drafts, dists) = synthetic_distributions();
    let mut rng = Uniform(7);
    let correct: Vec<Vec<i32>> = (0..SAMPLES)
        .map(|_| simulate_round(&mut rng, &drafts, &dists, false))
        .collect();
    let findings = analyse(&correct, &drafts, &dists);
    assert!(
        worst(&findings) < Z_LIMIT,
        "correct rule flagged: {findings:?}"
    );
    let faulty: Vec<Vec<i32>> = (0..SAMPLES)
        .map(|_| simulate_round(&mut rng, &drafts, &dists, true))
        .collect();
    let findings = analyse(&faulty, &drafts, &dists);
    assert!(
        worst(&findings) > 10.0,
        "wrong rule not detected: {findings:?}"
    );
}

/// Two-sample chi-square z of two token samples over the support `dist` (pooled small bins).
fn two_sample_z(a: &[i32], b: &[i32], dist: &[(i32, f64)]) -> f64 {
    let (na, nb) = (a.len() as f64, b.len() as f64);
    let (mut chi2, mut bins) = (0.0, 0);
    let (mut pooled_a, mut pooled_b) = (0.0, 0.0);
    let mut cells: Vec<(f64, f64)> = dist
        .iter()
        .map(|&(t, _)| {
            (
                a.iter().filter(|&&x| x == t).count() as f64,
                b.iter().filter(|&&x| x == t).count() as f64,
            )
        })
        .collect();
    let outside = (
        a.iter().filter(|&&x| probability(dist, x) == 0.0).count() as f64,
        b.iter().filter(|&&x| probability(dist, x) == 0.0).count() as f64,
    );
    cells.push(outside);
    for (ca, cb) in cells {
        if ca + cb < 2.0 * MIN_EXPECTED {
            pooled_a += ca;
            pooled_b += cb;
            continue;
        }
        chi2 += (ca * (nb / na).sqrt() - cb * (na / nb).sqrt()).powi(2) / (ca + cb);
        bins += 1;
    }
    if pooled_a + pooled_b >= 2.0 * MIN_EXPECTED {
        chi2 += (pooled_a * (nb / na).sqrt() - pooled_b * (na / nb).sqrt()).powi(2)
            / (pooled_a + pooled_b);
        bins += 1;
    }
    if outside.0 + outside.1 > 0.0 {
        return f64::INFINITY;
    }
    if bins < 2 {
        return 0.0;
    }
    chi_square_z(chi2, bins - 1)
}

/// The contexts of the GPU tests: (label, chat form).
const CONTEXTS: [(&str, bool); 5] = [
    ("de-explain", true),
    ("en-explain", false),
    ("code-python", true),
    ("de-story", true),
    ("en-story", false),
];

/// The samplings of the GPU tests: (temperature, min_p). AIfred's comes first; the others widen
/// the support, so rows with several candidates (and a draft that can be rejected) are tested too.
const SAMPLINGS: [(f32, f32); 3] = [(TEMPERATURE, MIN_P), (1.0, 0.02), (1.3, 0.02)];

#[test]
#[ignore = "needs PP_TAPS_TEST_DEVICES, GLM_PACKS_DIR, GLM_CHECKPOINT_DIR, GLM_DFLASH2_EMBED_PACK_DIR: five cards, the stage packs and the drafter pack"]
fn sampled_rejection_keeps_the_target_distribution() -> Result<()> {
    let _ = test_env::require_path("GLM_PACKS_DIR")?;
    let paths = rig_paths()?;
    let mut rig = Rig::load(&paths, DRAFTS, true)?;
    rig.capture_verify_graphs()?;
    let seeds: Vec<u64> = (1..=SAMPLES as u64).collect();
    let mut failures = Vec::new();
    for (label, chat) in CONTEXTS {
        let text = PROMPTS.iter().find(|p| p.0 == label).expect("a prompt").1;
        let prompt = encode(
            &paths,
            &if chat {
                chat_turn(text)
            } else {
                text.to_string()
            },
        )?;
        let (anchor, drafts) = rig.prefill(&prompt, true)?;
        let mut input = vec![anchor];
        input.extend(drafts.expect("the drafter gave drafts"));
        let position = prompt.len();
        // The verify forward whose logits the rejection step reads; nothing of it is kept.
        rig.verify_round(&input, position, false, Some(1))?;
        let logits = rig.full_logits(DRAFTS + 1)?;
        // The plain step of the same position, from a fresh prefill: the verify round above moved
        // the recurrent state past the anchor.
        let mut plain_logits = None;
        for (temperature, min_p) in SAMPLINGS {
            let tag = format!("{label} T {temperature} min_p {min_p}");
            let dists: Vec<Vec<(i32, f64)>> = logits
                .iter()
                .map(|row| filtered_distribution(row, temperature, min_p))
                .collect();
            let outcomes = rig.rejection_samples(&input, position, temperature, min_p, &seeds)?;
            eprintln!(
                "{tag}: drafts {:?}, target support per row {:?}, draft probabilities {:.3?}, mean kept {:.3}",
                &input[1..],
                dists.iter().map(Vec::len).collect::<Vec<_>>(),
                (0..CHECKED_ROWS)
                    .map(|r| probability(&dists[r], input[r + 1]))
                    .collect::<Vec<_>>(),
                outcomes.iter().map(Vec::len).sum::<usize>() as f64 / SAMPLES as f64
            );
            let findings = analyse(&outcomes, &input[1..], &dists);
            for f in &findings {
                eprintln!("{tag}: {} z {:.2}", f.what, f.z);
            }
            failures.extend(
                findings
                    .iter()
                    .filter(|f| f.z >= Z_LIMIT)
                    .map(|f| format!("{tag}: {} z {:.2}", f.what, f.z)),
            );

            // Negative control on the engine: another temperature than the analysis assumes.
            // Only a row with more than one candidate can show it.
            if dists.iter().take(CHECKED_ROWS).any(|d| d.len() > 1) {
                let shifted =
                    rig.rejection_samples(&input, position, temperature * 0.8, min_p, &seeds)?;
                let shifted_z = worst(&analyse(&shifted, &input[1..], &dists));
                eprintln!("{tag}: negative control (engine at 0.8 x T): worst z {shifted_z:.1}");
                if shifted_z <= 10.0 {
                    failures.push(format!(
                        "{tag}: a wrong temperature was not detected (z {shifted_z})"
                    ));
                }
            }

            // Plain sampling of the first position, without speculation.
            if plain_logits.is_none() {
                rig.prefill(&prompt, false)?;
                rig.plain_step(anchor, position)?;
                plain_logits = Some(rig.full_logits(1)?.remove(0));
            }
            let plain = rig.standard_samples(anchor, position, temperature, min_p, &seeds)?;
            let spec_first: Vec<i32> = outcomes.iter().map(|kept| kept[0]).collect();
            let z_two = two_sample_z(&spec_first, &plain, &dists[0]);
            let plain_dist = filtered_distribution(
                plain_logits.as_ref().expect("the plain logits"),
                temperature,
                min_p,
            );
            let z_plain = frequency_finding(&tag, &plain, &plain_dist).map_or(0.0, |f| f.z);
            eprintln!(
                "{tag}: first token, speculative against plain sampler: two-sample z {z_two:.2}; plain sampler against its analytic distribution: z {z_plain:.2}"
            );
            if z_two >= Z_LIMIT {
                failures.push(format!(
                    "{tag}: first token differs from the plain sampler (z {z_two:.2})"
                ));
            }
            if z_plain >= Z_LIMIT {
                failures.push(format!(
                    "{tag}: the plain sampler differs from its distribution (z {z_plain:.2})"
                ));
            }
        }
    }
    anyhow::ensure!(
        failures.is_empty(),
        "distribution checks failed:\n{}",
        failures.join("\n")
    );
    Ok(())
}
