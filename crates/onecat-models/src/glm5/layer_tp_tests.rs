// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of a whole GLM-5.3-Flash layer on the two cards of a stage: the attention half
// (collapse, KDA or sparse MLA, `sum_over_stage`, expand) and the whole layer, one thread per card
// with the real all-reduce of the layer, against the same layer on one card. The packs are made on
// demand in `GLM5_TEST_TP_PACKS_DIR`; the cards are `GLM5_TEST_TP_GPUS`, and the one-card run takes
// the first of them. The tests are `#[ignore]`d: they need the checkpoint and two cards.
//
// The two kinds of layer of a stage: layer 0 (KDA with the dense MLP, pack `1,1,43` stage 0) and
// layer 3 (sparse MLA with the MoE, pack `3,1,41` stage 1). The streams `[T, 4, hidden]` FP32 the
// layer hands on must agree between the ranks bit for bit (both hold the same sum) and with those
// of one card within the rounding of the FP16 partial sums.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Session};
use onecat_plan::{GlmStageLayers, GlmTpDims, ModelConfig, glm_indexer_owned};

use super::layer_tests::STREAMS;
use super::test_support::{
    Layout, activations, bind_prepacked_for, checkpoint, download, halves, kda_state,
    load_rank_pack, map_workspaces, on_cards, rel_rms, tp_devices, tp_pack, upload,
};
use super::{
    Glm5Batch, Glm5HcScratch, Glm5Layer, Glm5LayerScratch, Glm5LayerSpec, Glm5LayerState,
    Glm5MlaCache, Glm5Workspace,
};

const BLOCK_SIZE: i32 = 16;
const RING: i32 = 16;
const SLOT: i32 = 1;
/// The context of the comparison with one card.
const SHORT_CONTEXT: i32 = 128;
const LONG_CONTEXT: i32 = 8192;
/// A prefill long enough for the chunked KDA kernel, then decode steps and a short chunk.
const STEPS: [usize; 4] = [100, 1, 1, 3];
/// One-card and two-card runs differ by the order of two FP16 sums per block: the partial products
/// of the two halves are rounded to FP16 before they are added. Measured on the layers: 3.3e-4 to
/// 5.7e-4 of what the layer adds to the streams. A missing or doubled partial moves it by about half.
const TOLERANCE: f32 = 1e-3;
/// The most rows a call of the head-batched GEMM may have for the tensor-core kernel to take it.
/// From two rows up to here a smaller head count can leave the kernel's range (Volta: 64 heads of
/// the value projection are in it, the 32 of a rank are not) and run on cuBLAS, which sums in
/// another order. Those steps agree within `HEADS_TOLERANCE`, all others bit for bit.
const FEW_ROWS: usize = 16;
/// Relative RMS of two FP16 roundings of the same FP32 sum taken in two orders: at most one FP16
/// step (2^-10) in the few outputs near a rounding boundary.
const HEADS_TOLERANCE: f32 = 1e-4;
/// The least the layer moves the streams, as a share of their RMS: a layer that did nothing would
/// pass the comparison with any rank count.
const MIN_EFFECT: f32 = 1e-4;
/// Cards of the stage.
const WIDTH: usize = 2;

struct Case {
    layer: usize,
    split: &'static str,
    stage: usize,
}

const KDA_DENSE: Case = Case {
    layer: 0,
    split: "1,1,43",
    stage: 0,
};
const MLA_MOE: Case = Case {
    layer: 3,
    split: "3,1,41",
    stage: 1,
};

/// Which part of the layer runs.
#[derive(Clone, Copy, PartialEq)]
enum Part {
    Attention,
    WholeLayer,
}

/// The streams the layer hands on after each step, and the streams it was given.
struct RankRun {
    inputs: Vec<Vec<f32>>,
    outputs: Vec<Vec<f32>>,
    /// Of a run that looks inside (`RunPlan::look_inside`), per step: the positions its indexer
    /// selected `[tokens, row_width]` and the heads' attention output `[tokens, rank heads *
    /// v_head_dim]` FP16, before the output projection sums the heads. Empty for the other runs.
    selected: Vec<Vec<i32>>,
    head_outputs: Vec<Vec<u16>>,
}

/// What a run does: the token counts of its steps and how its scratch is sized.
struct RunPlan<'a> {
    max_context: i32,
    steps: &'a [usize],
    /// The token counts of a second sequence, which runs behind the first one in every step.
    second: Option<&'a [usize]>,
    /// Every kernel workspace at the size of the block tests instead of the planned one.
    large_workspaces: bool,
    /// Keeps what an MLA layer's attention half leaves in its scratch (`RankRun::selected`). The
    /// buffers of such a run share no memory: in the planner's layout a buffer is overwritten once
    /// its last reader has run, the selected positions as early as the output projection.
    look_inside: bool,
}

/// The steps of the comparison with one card.
const PLAN: RunPlan = RunPlan {
    max_context: SHORT_CONTEXT,
    steps: &STEPS,
    second: None,
    large_workspaces: false,
    look_inside: false,
};

/// Rank `rank` of a stage of `width` cards: runs `part` of the layer on every step of `plan` over
/// the rows of `embeddings`.
#[allow(clippy::too_many_arguments)]
fn run_rank(
    cfg: &ModelConfig,
    case: &Case,
    pack: &std::path::Path,
    part: Part,
    sess: &Session,
    comm: Option<&Comm>,
    rank: usize,
    width: usize,
    embeddings: &[u16],
    plan: &RunPlan,
) -> Result<RankRun> {
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    let spec = Glm5LayerSpec::from_model_config(cfg, &GlmTpDims::new(cfg, width)?);
    let hidden = spec.hc.hidden_size as usize;
    let arena = load_rank_pack(sess, comm, pack, rank, width)?;
    let layer = bind_prepacked_for(
        sess,
        spec.hc.hidden_size,
        spec.moe.moe_inter,
        |prepack, stream| Glm5Layer::resolve(&arena, cfg, &spec, case.layer, prepack, stream),
    )?;
    let sequences = 1 + usize::from(plan.second.is_some());
    let lens: Vec<Vec<usize>> = plan
        .steps
        .iter()
        .enumerate()
        .map(|(step, &first)| {
            std::iter::once(first)
                .chain(plan.second.map(|second| second[step]))
                .collect()
        })
        .collect();
    let totals = lens.iter().map(|lens| lens.iter().sum::<usize>());
    let max_tokens = totals.max().unwrap_or(1) as i32;
    let scratch = Glm5LayerScratch::resized(
        sess,
        &spec,
        max_tokens,
        plan.max_context,
        &GlmStageLayers::from_model_config(cfg, case.layer, 1, false)?,
        glm_indexer_owned(sequences, plan.max_context as usize, BLOCK_SIZE as usize),
        if plan.look_inside {
            Layout::Disjoint
        } else {
            Layout::Shared
        },
        |bytes| {
            if plan.large_workspaces {
                map_workspaces(bytes, |_| Glm5Workspace::BYTES);
            }
        },
    )?;
    let blocks = plan.max_context / BLOCK_SIZE;
    // The pool of the KDA state lives as long as its state.
    let mut _kda_pool = None;
    let state = if cfg.layer_types[case.layer] == onecat_plan::LayerKind::KdaAttention {
        let (pool, state) = kda_state(sess, &spec.kda, 3, stream)?;
        _kda_pool = Some(pool);
        Glm5LayerState::Kda(state)
    } else {
        Glm5LayerState::Mla(Glm5MlaCache::new(
            sess,
            &spec.mla,
            BLOCK_SIZE,
            blocks * sequences as i32,
            SLOT + sequences as i32,
            RING,
            stream,
        )?)
    };
    let table: Vec<i32> = (0..blocks * sequences as i32).rev().collect();
    let block_table = upload(sess, &table)?;
    let slot_ids: Vec<i32> = (SLOT..SLOT + sequences as i32).collect();
    let slots = upload(sess, &slot_ids)?;
    let hc_scratch = Glm5HcScratch::new(sess, max_tokens)?;
    let mut run = RankRun {
        inputs: Vec::new(),
        outputs: Vec::new(),
        selected: Vec::new(),
        head_outputs: Vec::new(),
    };
    let mut consumed = 0;
    let mut positions_done = vec![0; sequences];
    for lens in &lens {
        let tokens: usize = lens.iter().sum();
        let rows = &embeddings[consumed * hidden..(consumed + tokens) * hidden];
        let embedding = upload(sess, rows)?;
        let streams = sess.alloc_buffer(tokens * STREAMS * hidden * 4)?;
        hc_scratch.init_streams(
            &spec.hc,
            DevicePtr::from_buf(&embedding),
            DeviceMutPtr::from_buf(&streams),
            tokens as i32,
            stream,
        )?;
        let floats = tokens * STREAMS * hidden;
        run.inputs.push(download::<f32>(
            sess,
            DevicePtr::from_buf(&streams),
            floats,
        )?);
        let (batch, _buffers) =
            batch_of(sess, &block_table, &slots, &positions_done, lens, blocks)?;
        for (done, len) in positions_done.iter_mut().zip(lens) {
            *done += len;
        }
        let hidden_streams = DeviceMutPtr::from_buf(&streams);
        match part {
            Part::Attention => layer.forward_attention(
                sess,
                &scratch,
                &state,
                &batch,
                hidden_streams,
                comm,
                stream,
            )?,
            Part::WholeLayer => {
                layer.forward(sess, &scratch, &state, &batch, hidden_streams, comm, stream)?
            }
        }
        ops_mem::stream_sync(stream)?;
        if plan.look_inside {
            let mla = scratch.mla();
            run.selected.push(download(
                sess,
                mla.indexer.topk_indices(),
                tokens * spec.mla.indexer.row_width() as usize,
            )?);
            run.head_outputs.push(download(
                sess,
                mla.o_heads(),
                tokens * (spec.mla.num_heads * spec.mla.v_head_dim) as usize,
            )?);
        }
        run.outputs.push(download::<f32>(
            sess,
            DevicePtr::from_buf(&streams),
            floats,
        )?);
        consumed += tokens;
    }
    Ok(run)
}

/// The batch of a step in which sequence `i` runs `lens[i]` rows from position `firsts[i]`, and the
/// device buffers it points into (they live as long as the batch is used).
fn batch_of(
    sess: &Session,
    block_table: &DeviceBuffer,
    slots: &DeviceBuffer,
    firsts: &[usize],
    lens: &[usize],
    blocks: i32,
) -> Result<(Glm5Batch, [DeviceBuffer; 3])> {
    let mut offsets = vec![0i32];
    let mut sequences = Vec::new();
    let mut positions = Vec::new();
    for (seq, (&first, &len)) in firsts.iter().zip(lens).enumerate() {
        offsets.push(offsets[seq] + len as i32);
        sequences.extend(std::iter::repeat_n(seq as i32, len));
        positions.extend((first..first + len).map(|p| p as i32));
    }
    let tokens = positions.len() as i32;
    let kda_chunks = ops_ssm::kda_chunk_count(&offsets, lens.len() as i32)?;
    let offsets = upload(sess, &offsets)?;
    let sequences = upload(sess, &sequences)?;
    let positions = upload(sess, &positions)?;
    let batch = Glm5Batch {
        block_table: DevicePtr::from_buf(block_table),
        state_slots: DevicePtr::from_buf(slots),
        query_start_loc: DevicePtr::from_buf(&offsets),
        token_to_seq: DevicePtr::from_buf(&sequences),
        positions: DevicePtr::from_buf(&positions),
        num_seqs: lens.len() as i32,
        num_tokens: tokens,
        max_blocks_per_seq: blocks,
        kda_chunks,
        kda_replay: None,
    };
    Ok((batch, [offsets, sequences, positions]))
}

/// The same steps on one card and on the two cards of the stage (`GLM5_TEST_TP_GPUS`); the one card
/// is the first of them, so the reference is of the kind of the stage's cards.
fn run_one_and_two_cards(
    case: &Case,
    part: Part,
    plan: &RunPlan,
    embeddings_of: impl Fn(usize) -> Vec<u16>,
) -> Result<(RankRun, Vec<RankRun>)> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let one_pack = tp_pack(&checkpoint, case.split, case.stage, 1)?;
    let two_pack = tp_pack(&checkpoint, case.split, case.stage, WIDTH)?;
    let total: usize = plan.steps.iter().chain(plan.second.unwrap_or(&[])).sum();
    let embeddings = embeddings_of(total);

    // A V100 reference against an RTX pair (or the reverse) would compare two architectures.
    let sess = Session::new(tp_devices(WIDTH)?[0])?;
    sess.bind_thread()?;
    let one = run_rank(
        &cfg,
        case,
        &one_pack,
        part,
        &sess,
        None,
        0,
        1,
        &embeddings,
        plan,
    )?;
    let ranks = on_cards(WIDTH, |rank, sess, comm| {
        run_rank(
            &cfg,
            case,
            &two_pack,
            part,
            sess,
            Some(comm),
            rank,
            WIDTH,
            &embeddings,
            plan,
        )
    })?;
    Ok((one, ranks))
}

/// The layer on one card, and on the two cards of a stage: the ranks agree with each other bit for
/// bit and with the one card within `TOLERANCE`, and the layer changes the streams by far more
/// than that.
fn check_layer(case: &Case, part: Part) -> Result<()> {
    let cfg = ModelConfig::from_model_dir(&checkpoint()?)?;
    let embeddings = |rows| activations(rows, cfg.hidden_size);
    let (one, ranks) = run_one_and_two_cards(case, part, &PLAN, embeddings)?;
    compare_cards(case, &one, &ranks)
}

/// The ranks against each other and against one card, step by step.
fn compare_cards(case: &Case, one: &RankRun, ranks: &[RankRun]) -> Result<()> {
    for step in 0..one.outputs.len() {
        assert!(
            ranks[0].outputs[step] == ranks[1].outputs[step],
            "step {step}: the two ranks hold different streams"
        );
        // What the layer adds to the streams: the part of them the two runs can differ in.
        let change = |out: &[f32]| -> Vec<f32> {
            out.iter()
                .zip(&one.inputs[step])
                .map(|(o, i)| o - i)
                .collect()
        };
        let (want, got) = (change(&one.outputs[step]), change(&ranks[0].outputs[step]));
        let rel = rel_rms(&got, &want);
        let share = rel_rms(&one.outputs[step], &one.inputs[step]);
        eprintln!(
            "layer {} (step {step}): what the layer adds differs between two cards and one card by {rel:e} relative RMS (it moves the streams by {share:e})",
            case.layer
        );
        assert!(
            rel < TOLERANCE,
            "step {step}: two cards add a layer output {rel} away from one card"
        );
        assert!(
            share > MIN_EFFECT,
            "step {step}: the layer changes the streams by {share} only, the comparison proves nothing"
        );
    }
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn the_attention_half_of_a_kda_layer_on_two_cards_matches_one_card() -> Result<()> {
    check_layer(&KDA_DENSE, Part::Attention)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn the_attention_half_of_an_mla_layer_on_two_cards_matches_one_card() -> Result<()> {
    check_layer(&MLA_MOE, Part::Attention)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn a_kda_layer_with_a_dense_mlp_on_two_cards_matches_one_card() -> Result<()> {
    check_layer(&KDA_DENSE, Part::WholeLayer)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn an_mla_layer_with_experts_on_two_cards_matches_one_card() -> Result<()> {
    check_layer(&MLA_MOE, Part::WholeLayer)
}

/// The positions the indexer of a token selected, sorted: its row without the -1 entries, which
/// stand for the pools of a short context that are not there yet.
fn selected_positions(row: &[i32]) -> Vec<i32> {
    let mut selected: Vec<i32> = row.iter().copied().filter(|&p| p != -1).collect();
    selected.sort_unstable();
    selected
}

/// What of the two-card MLA attention is exactly the one-card one: the indexer selects the same
/// positions, and each rank's heads give bit for bit what the same heads give on one card (steps
/// of a few rows: within the rounding of another order of the sum, see `FEW_ROWS`). So what the
/// two-card layer adds differently (`TOLERANCE`) comes from the sum of the two FP16 partial output
/// projections, in those steps also from that rounding.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn the_heads_of_an_mla_layer_on_two_cards_are_those_of_one_card() -> Result<()> {
    let cfg = ModelConfig::from_model_dir(&checkpoint()?)?;
    let embeddings = |rows| activations(rows, cfg.hidden_size);
    let plan = RunPlan {
        look_inside: true,
        ..PLAN
    };
    let (one, ranks) = run_one_and_two_cards(&MLA_MOE, Part::Attention, &plan, embeddings)?;
    let heads_per_rank = cfg.num_attention_heads / ranks.len();
    let width = heads_per_rank * cfg.mla_v_head_dim as usize;
    for (step, &tokens) in STEPS.iter().enumerate() {
        let row_width = one.selected[step].len() / tokens;
        for (rank, run) in ranks.iter().enumerate() {
            for token in 0..tokens {
                let row = |selected: &[i32]| {
                    selected_positions(&selected[token * row_width..(token + 1) * row_width])
                };
                assert!(
                    row(&run.selected[step]) == row(&one.selected[step]),
                    "step {step} token {token}: rank {rank} selects other positions than one card"
                );
                let got = &run.head_outputs[step][token * width..(token + 1) * width];
                let at = token * width * ranks.len() + rank * width;
                let want = &one.head_outputs[step][at..at + width];
                let rel = rel_rms(&halves(got), &halves(want));
                assert!(
                    got == want || ((2..=FEW_ROWS).contains(&tokens) && rel <= HEADS_TOLERANCE),
                    "step {step} token {token}: the heads of rank {rank} differ from the same heads on one card by {rel:e} relative RMS"
                );
                let differing = got.iter().zip(want).filter(|(a, b)| a != b).count();
                eprintln!(
                    "step {step} token {token} rank {rank}: same positions, {differing} of {width} head outputs differ from one card ({rel:e} relative RMS)"
                );
            }
        }
    }
    Ok(())
}

/// Steps long enough to fill the workspaces planned for them.
const WORKSPACE_STEPS: [usize; 2] = [1024, 576];

/// The planned workspaces give two cards the streams that far larger ones give them.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn planned_workspaces_give_two_cards_the_streams_of_large_workspaces() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let embeddings = activations(WORKSPACE_STEPS.iter().sum(), cfg.hidden_size);
    for case in [&KDA_DENSE, &MLA_MOE] {
        let two_pack = tp_pack(&checkpoint, case.split, case.stage, 2)?;
        for max_context in [SHORT_CONTEXT.max(2048), LONG_CONTEXT] {
            let mut streams = Vec::new();
            for large_workspaces in [false, true] {
                let plan = RunPlan {
                    max_context,
                    steps: &WORKSPACE_STEPS,
                    second: None,
                    large_workspaces,
                    look_inside: false,
                };
                let ranks = on_cards(2, |rank, sess, comm| {
                    run_rank(
                        &cfg,
                        case,
                        &two_pack,
                        Part::WholeLayer,
                        sess,
                        Some(comm),
                        rank,
                        2,
                        &embeddings,
                        &plan,
                    )
                })?;
                let bits: Vec<u32> = ranks
                    .iter()
                    .flat_map(|run| run.outputs.iter().flatten().map(|v| v.to_bits()))
                    .collect();
                streams.push(bits);
            }
            assert!(
                streams[0] == streams[1],
                "layer {} at context {max_context}: the streams differ",
                case.layer
            );
        }
    }
    Ok(())
}

#[path = "layer_tp_two_sequences_tests.rs"]
mod two_sequences;
