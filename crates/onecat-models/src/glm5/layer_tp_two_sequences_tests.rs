// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Two sequences in one step of a whole GLM-5.3-Flash layer on the two cards of a stage.

use super::*;
use onecat_ops::device_query;
use onecat_plan::ArchBackend;

/// The bound for a step of one row of an MLA layer on Turing. The FP8 projections of a single row
/// are summed in FP16 there, and of several rows in another kernel, so the same row differs by that
/// rounding between the run alone and the run beside another sequence: the scale or codes of its
/// cached INT8 latent row move within the quantisation error. In the one-row steps each run stays
/// within 8e-4 of an FP32 reference that reads the latent rows the run itself cached; between each
/// other the runs differ by up to 1.5e-3 at the layer output.
const ONE_ROW_FP16_TOLERANCE: f32 = 3e-3;
/// The steps of a second sequence beside `STEPS`: a shorter prefill, and decode steps in which the
/// two sequences run different token counts.
const SECOND_STEPS: [usize; 4] = [37, 1, 3, 1];

/// Two sequences in every step: the two ranks of a stage against one card as for one sequence, and
/// on one card the rows of each sequence against the same sequence run alone, so that neither takes
/// the state, the cache blocks or the offsets of the other. `turing_one_row` bounds the latter for a
/// step in which the sequence runs one row on a Turing card.
fn check_two_sequences(case: &Case, turing_one_row: f32) -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let hidden = cfg.hidden_size;
    let plan = RunPlan {
        second: Some(&SECOND_STEPS),
        ..PLAN
    };
    let total: usize = STEPS.iter().chain(&SECOND_STEPS).sum();
    let embeddings = activations(total, hidden);
    let (together, ranks) =
        run_one_and_two_cards(case, Part::WholeLayer, &plan, |_| embeddings.clone())?;
    compare_cards(case, &together, &ranks)?;

    let pack = tp_pack(&checkpoint, case.split, case.stage, 1)?;
    let device = tp_devices(WIDTH)?[0];
    let sess = Session::new(device)?;
    sess.bind_thread()?;
    let info = device_query(device)?;
    let turing = ArchBackend::from_compute_capability(info.sm_major, info.sm_minor)
        == Some(ArchBackend::Sm75);
    for (seq, steps) in [&STEPS, &SECOND_STEPS].into_iter().enumerate() {
        // Where the rows of the sequence lie in the rows of the steps run together.
        let mut at = 0;
        let mut ranges = Vec::new();
        for (&first, &second) in STEPS.iter().zip(&SECOND_STEPS) {
            ranges.push(if seq == 0 {
                (at, 0, first)
            } else {
                (at, first, second)
            });
            at += first + second;
        }
        let own: Vec<u16> = ranges
            .iter()
            .flat_map(|&(at, skip, len)| {
                embeddings[(at + skip) * hidden..(at + skip + len) * hidden].to_vec()
            })
            .collect();
        let alone_plan = RunPlan { steps, ..PLAN };
        let alone = run_rank(
            &cfg,
            case,
            &pack,
            Part::WholeLayer,
            &sess,
            None,
            0,
            1,
            &own,
            &alone_plan,
        )?;
        for (step, &(_, skip, len)) in ranges.iter().enumerate() {
            let row = STREAMS * hidden;
            let span = skip * row..(skip + len) * row;
            let change = |out: &[f32], input: &[f32]| -> Vec<f32> {
                out.iter().zip(input).map(|(o, i)| o - i).collect()
            };
            let want = change(&alone.outputs[step], &alone.inputs[step]);
            let got = change(
                &together.outputs[step][span.clone()],
                &together.inputs[step][span],
            );
            let rel = rel_rms(&got, &want);
            eprintln!(
                "sequence {seq}, step {step} ({len} rows): {rel:e} away from the sequence run alone"
            );
            let bound = if turing && len == 1 {
                turing_one_row
            } else {
                TOLERANCE
            };
            assert!(
                rel < bound,
                "sequence {seq}, step {step}: {rel} away from the sequence run alone"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn a_kda_layer_runs_two_sequences_on_two_cards_as_on_one() -> Result<()> {
    check_two_sequences(&KDA_DENSE, TOLERANCE)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn an_mla_layer_runs_two_sequences_on_two_cards_as_on_one() -> Result<()> {
    check_two_sequences(&MLA_MOE, ONE_ROW_FP16_TOLERANCE)
}
