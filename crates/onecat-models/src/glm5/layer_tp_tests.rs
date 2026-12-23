// SPDX-License-Identifier: Apache-2.0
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

use std::time::Instant;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Session};
use onecat_plan::{GlmStageLayers, GlmTpDims, ModelConfig, glm_indexer_owned};

use super::layer_tests::STREAMS;
use super::overlap::row_ranges;
use super::stage_tests::load_rank_pack;
use super::test_support::{
    activations, bind_prepacked_for, checkpoint, download, halves, kda_state, on_cards, rel_rms,
    tp_devices, tp_pack, upload,
};
use super::workspace_tests::map_workspaces;
use super::{
    Glm5Batch, Glm5HcScratch, Glm5Layer, Glm5LayerScratch, Glm5LayerSpec, Glm5LayerState,
    Glm5MlaCache, Glm5Workspace,
};

const BLOCK_SIZE: i32 = 16;
const RING: i32 = 16;
const SLOT: i32 = 1;
/// The context of the comparison with one card, and of the runs in row chunks (the positions of
/// all `CHUNKED_STEPS` and the rows of the bench fit in it, so the block table covers every row).
const SHORT_CONTEXT: i32 = 128;
const LONG_CONTEXT: i32 = 8192;
/// A prefill long enough for the chunked KDA kernel, then decode steps and a short chunk.
const STEPS: [usize; 4] = [100, 1, 1, 3];
/// One-card and two-card runs differ by the order of two FP16 sums per block: the partial products
/// of the two halves are rounded to FP16 before they are added. Measured on the layers: about 4e-4
/// of what the layer adds to the streams. A missing or doubled partial moves it by about half.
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
    /// Of an MLA layer's attention half, per step: the positions its indexer selected `[tokens,
    /// row_width]` and the heads' attention output `[tokens, rank heads * v_head_dim]` FP16, before
    /// the output projection sums the heads. Empty for the other runs.
    selected: Vec<Vec<i32>>,
    head_outputs: Vec<Vec<u16>>,
    /// Median seconds of the attention half for each `bench` token count and each of the
    /// `bench_chunks`, in that order (the settings take turns within every round).
    timings: Vec<(usize, f64)>,
}

/// What a run does: the token counts of its steps, the row chunks of the attention half in them
/// (`None`: as the runner does), and the token counts and chunk settings it times.
struct RunPlan<'a> {
    max_context: i32,
    steps: &'a [usize],
    chunks: Option<i32>,
    bench: &'a [usize],
    bench_chunks: &'a [i32],
    /// Every kernel workspace at the size of the block tests instead of the planned one.
    large_workspaces: bool,
}

/// The steps of the comparison with one card.
const PLAN: RunPlan = RunPlan {
    max_context: SHORT_CONTEXT,
    steps: &STEPS,
    chunks: None,
    bench: &[],
    bench_chunks: &[],
    large_workspaces: false,
};

/// The attention half of `layer` on the rows of one step.
#[allow(clippy::too_many_arguments)]
fn attention_half(
    layer: &Glm5Layer,
    sess: &Session,
    scratch: &Glm5LayerScratch,
    state: &Glm5LayerState,
    batch: &Glm5Batch,
    hidden: DeviceMutPtr,
    comm: Option<&Comm>,
    chunks: Option<i32>,
) -> Result<()> {
    let stream = sess.compute_stream();
    match chunks {
        None => layer.forward_attention(sess, scratch, state, batch, hidden, comm, stream),
        Some(chunks) => layer
            .forward_attention_in_chunks(sess, scratch, state, batch, hidden, comm, stream, chunks),
    }
}

/// Rank `rank` of a stage of `width` cards: runs `part` of the layer on every step of `plan` over
/// the rows of `embeddings`, and times the attention half as `plan` says.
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
    let max_tokens = *plan.steps.iter().chain(plan.bench).max().unwrap_or(&1) as i32;
    let scratch = Glm5LayerScratch::resized(
        sess,
        &spec,
        max_tokens,
        plan.max_context,
        &GlmStageLayers::from_model_config(cfg, case.layer, 1, false)?,
        glm_indexer_owned(1, plan.max_context as usize, BLOCK_SIZE as usize),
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
            blocks,
            SLOT + 1,
            RING,
            stream,
        )?)
    };
    let table: Vec<i32> = (0..blocks).rev().collect();
    let block_table = upload(sess, &table)?;
    let slots = upload(sess, &[SLOT])?;
    let hc_scratch = Glm5HcScratch::new(sess, max_tokens)?;
    let mut run = RankRun {
        inputs: Vec::new(),
        outputs: Vec::new(),
        selected: Vec::new(),
        head_outputs: Vec::new(),
        timings: Vec::new(),
    };
    let look_inside = part == Part::Attention && matches!(state, Glm5LayerState::Mla(_));
    let mut consumed = 0;
    for &tokens in plan.steps {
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
            one_sequence_batch(sess, &block_table, &slots, consumed, tokens, blocks)?;
        let hidden_streams = DeviceMutPtr::from_buf(&streams);
        match part {
            Part::Attention => attention_half(
                &layer,
                sess,
                &scratch,
                &state,
                &batch,
                hidden_streams,
                comm,
                plan.chunks,
            )?,
            Part::WholeLayer => {
                layer.forward(sess, &scratch, &state, &batch, hidden_streams, comm, stream)?
            }
        }
        ops_mem::stream_sync(stream)?;
        if look_inside {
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
    for &tokens in plan.bench {
        let embedding = upload(sess, &embeddings[..tokens * hidden])?;
        let streams = sess.alloc_buffer(tokens * STREAMS * hidden * 4)?;
        hc_scratch.init_streams(
            &spec.hc,
            DevicePtr::from_buf(&embedding),
            DeviceMutPtr::from_buf(&streams),
            tokens as i32,
            stream,
        )?;
        let (batch, _buffers) = one_sequence_batch(sess, &block_table, &slots, 0, tokens, blocks)?;
        let mut seconds = vec![Vec::new(); plan.bench_chunks.len()];
        for iteration in 0..18 {
            for (setting, &chunks) in plan.bench_chunks.iter().enumerate() {
                let started = Instant::now();
                attention_half(
                    &layer,
                    sess,
                    &scratch,
                    &state,
                    &batch,
                    DeviceMutPtr::from_buf(&streams),
                    comm,
                    Some(chunks),
                )?;
                ops_mem::stream_sync(stream)?;
                if iteration >= 3 {
                    seconds[setting].push(started.elapsed().as_secs_f64());
                }
            }
        }
        for mut setting in seconds {
            setting.sort_by(f64::total_cmp);
            run.timings.push((tokens, setting[setting.len() / 2]));
        }
    }
    Ok(run)
}

/// The batch of `tokens` rows of the one sequence of a test, from position `first`, and the
/// device buffers it points into (they live as long as the batch is used).
fn one_sequence_batch(
    sess: &Session,
    block_table: &DeviceBuffer,
    slots: &DeviceBuffer,
    first: usize,
    tokens: usize,
    blocks: i32,
) -> Result<(Glm5Batch, [DeviceBuffer; 3])> {
    let offsets = upload(sess, &[0, tokens as i32])?;
    let sequences = upload(sess, &vec![0i32; tokens])?;
    let positions: Vec<i32> = (first..first + tokens).map(|p| p as i32).collect();
    let positions = upload(sess, &positions)?;
    let batch = Glm5Batch {
        block_table: DevicePtr::from_buf(block_table),
        state_slots: DevicePtr::from_buf(slots),
        query_start_loc: DevicePtr::from_buf(&offsets),
        token_to_seq: DevicePtr::from_buf(&sequences),
        positions: DevicePtr::from_buf(&positions),
        num_seqs: 1,
        num_tokens: tokens as i32,
        max_blocks_per_seq: blocks,
        kda_chunks: ops_ssm::kda_chunk_count(&[0, tokens as i32], 1)?,
        kda_replay: None,
    };
    Ok((batch, [offsets, sequences, positions]))
}

/// The same steps on one card and on the two cards of the stage (`GLM5_TEST_TP_GPUS`); the one card
/// is the first of them, so the reference is of the kind of the stage's cards.
fn run_one_and_two_cards(case: &Case, part: Part) -> Result<(RankRun, Vec<RankRun>)> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let one_pack = tp_pack(&checkpoint, case.split, case.stage, 1)?;
    let two_pack = tp_pack(&checkpoint, case.split, case.stage, WIDTH)?;
    let total: usize = STEPS.iter().sum();
    let embeddings = activations(total, cfg.hidden_size);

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
        &PLAN,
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
            &PLAN,
        )
    })?;
    Ok((one, ranks))
}

/// The layer on one card, and on the two cards of a stage: the ranks agree with each other bit for
/// bit and with the one card within `TOLERANCE`, and the layer changes the streams by far more
/// than that.
fn check_layer(case: &Case, part: Part) -> Result<()> {
    let (one, ranks) = run_one_and_two_cards(case, part)?;
    for (step, tokens) in STEPS.iter().enumerate() {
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
        let effect = rel_rms(&want, &vec![0f32; want.len()]);
        let share = rel_rms(&one.outputs[step], &one.inputs[step]);
        eprintln!(
            "layer {} ({tokens} tokens): what the layer adds differs between two cards and one card by {rel:e} relative RMS (it moves the streams by {share:e})",
            case.layer
        );
        assert!(
            rel < TOLERANCE,
            "step {step}: two cards add a layer output {rel} away from one card"
        );
        assert!(
            effect > 0.5 && share > MIN_EFFECT,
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

/// The positions the indexer of a token selected that the token may attend to (up to its own
/// position), sorted. A row of the indexer's output also holds entries the attention ignores: the
/// padding, and the pools of a short context that are not there yet, whose content is whatever the
/// score buffer held.
fn visible_positions(row: &[i32], position: usize) -> Vec<i32> {
    let mut visible: Vec<i32> = row
        .iter()
        .copied()
        .filter(|&p| (0..=position as i32).contains(&p))
        .collect();
    visible.sort_unstable();
    visible
}

/// What of the two-card MLA attention is exactly the one-card one: the indexer selects the same
/// positions, and each rank's heads give bit for bit what the same heads give on one card (steps
/// of a few rows: within the rounding of another order of the sum, see `FEW_ROWS`). So what the
/// two-card layer adds differently (`TOLERANCE`) comes from the sum of the two FP16 partial output
/// projections, in those steps also from that rounding.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn the_heads_of_an_mla_layer_on_two_cards_are_those_of_one_card() -> Result<()> {
    let (one, ranks) = run_one_and_two_cards(&MLA_MOE, Part::Attention)?;
    let cfg = ModelConfig::from_model_dir(&checkpoint()?)?;
    let heads_per_rank = cfg.num_attention_heads / ranks.len();
    let width = heads_per_rank * cfg.mla_v_head_dim as usize;
    let mut first_position = 0;
    for (step, &tokens) in STEPS.iter().enumerate() {
        let row_width = one.selected[step].len() / tokens;
        for (rank, run) in ranks.iter().enumerate() {
            for token in 0..tokens {
                let row = |selected: &[i32]| {
                    visible_positions(
                        &selected[token * row_width..(token + 1) * row_width],
                        first_position + token,
                    )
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
        first_position += tokens;
    }
    Ok(())
}

/// The row chunk counts the attention half is compared and timed with.
const ATTENTION_CHUNKS: [i32; 4] = [1, 2, 3, 4];
/// The settings of the bit comparison: the first is the reference, the second repeats it (a
/// run-to-run difference of one chunk would otherwise pass for one of the row split).
const COMPARED_CHUNKS: [i32; 5] = [1, 1, 2, 3, 4];
/// Prefills of the sizes a block of the engine has, each going on from the one before, and a
/// short step (one chunk of its own): 7683 positions.
const CHUNKED_STEPS: [usize; 5] = [1024, 1536, 2048, 3072, 3];
/// The token counts the attention half is timed with.
const ATTENTION_BENCH: [usize; 5] = [1024, 1536, 2048, 3072, 4096];

/// The attention half of the KDA layer `case` on the two cards, once per entry of
/// `COMPARED_CHUNKS`: the streams it hands on must be the same bit for bit whatever the chunk
/// count, since a row's attention does not depend on the other rows of the step (the KDA state
/// carries the rows before it).
fn check_attention_chunks(case: &Case) -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let two_pack = tp_pack(&checkpoint, case.split, case.stage, 2)?;
    let embeddings = activations(CHUNKED_STEPS.iter().sum(), cfg.hidden_size);
    let mut runs = Vec::new();
    for &chunks in &COMPARED_CHUNKS {
        let plan = RunPlan {
            max_context: LONG_CONTEXT,
            steps: &CHUNKED_STEPS,
            chunks: Some(chunks),
            bench: &[],
            bench_chunks: &[],
            large_workspaces: false,
        };
        runs.push(on_cards(2, |rank, sess, comm| {
            run_rank(
                &cfg,
                case,
                &two_pack,
                Part::Attention,
                sess,
                Some(comm),
                rank,
                2,
                &embeddings,
                &plan,
            )
        })?);
    }
    let mut differences = Vec::new();
    for (setting, ranks) in runs.iter().enumerate().skip(1) {
        for (rank, run) in ranks.iter().enumerate() {
            for (step, out) in run.outputs.iter().enumerate() {
                let want = &runs[0][rank].outputs[step];
                let wrong = out
                    .iter()
                    .zip(want)
                    .filter(|(got, want)| got.to_bits() != want.to_bits())
                    .count();
                let share = rel_rms(out, &run.inputs[step]);
                // What the layer adds to the streams, against what one chunk adds.
                let change = |streams: &[f32]| -> Vec<f32> {
                    streams
                        .iter()
                        .zip(&run.inputs[step])
                        .map(|(o, i)| o - i)
                        .collect()
                };
                let off_by = rel_rms(&change(out), &change(want));
                // Rows of the first chunk see no row of a chunk before them.
                let first_rows =
                    row_ranges(CHUNKED_STEPS[step] as i32, COMPARED_CHUNKS[setting])[0].1 as usize;
                let first_floats =
                    first_rows * STREAMS * (out.len() / CHUNKED_STEPS[step] / STREAMS);
                let wrong_first = out[..first_floats]
                    .iter()
                    .zip(&want[..first_floats])
                    .filter(|(got, want)| got.to_bits() != want.to_bits())
                    .count();
                eprintln!(
                    "layer {}: {} chunks, rank {rank}, step {step} ({} tokens): {wrong} of {} floats differ from one chunk ({wrong_first} of them in the {first_rows} rows of the first chunk), by {off_by:e} of what the layer adds (the layer moves the streams by {share:e})",
                    case.layer,
                    COMPARED_CHUNKS[setting],
                    CHUNKED_STEPS[step],
                    out.len()
                );
                // A repeat of the one-chunk run must be bit-equal in any case: it is the proof
                // that the runs are deterministic.
                if wrong > 0 {
                    differences.push((COMPARED_CHUNKS[setting], rank, step));
                }
                assert!(share > MIN_EFFECT, "the layer changed nothing: no proof");
            }
        }
    }
    assert!(
        differences.is_empty(),
        "(chunks, rank, step) that differ from one chunk: {differences:?}"
    );
    Ok(())
}

/// Wall time of the attention half (collapse, attention, all-reduce, expand) of `case` in
/// `ATTENTION_CHUNKS` row chunks, the settings taking turns in every round, on both ranks.
fn time_attention_chunks(case: &Case) -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let two_pack = tp_pack(&checkpoint, case.split, case.stage, 2)?;
    let embeddings = activations(*ATTENTION_BENCH.iter().max().unwrap_or(&1), cfg.hidden_size);
    let plan = RunPlan {
        max_context: LONG_CONTEXT,
        steps: &[],
        chunks: None,
        bench: &ATTENTION_BENCH,
        bench_chunks: &ATTENTION_CHUNKS,
        large_workspaces: false,
    };
    let load = || {
        std::fs::read_to_string("/proc/loadavg")
            .map(|text| text.split_whitespace().next().unwrap_or("?").to_string())
            .unwrap_or_default()
    };
    let load_before = load();
    let ranks = on_cards(2, |rank, sess, comm| {
        run_rank(
            &cfg,
            case,
            &two_pack,
            Part::Attention,
            sess,
            Some(comm),
            rank,
            2,
            &embeddings,
            &plan,
        )
    })?;
    eprintln!(
        "host load, 1 min: {load_before} before, {} after; layer {}; median of 15 rounds, ms, \
         lower is better",
        load(),
        case.layer
    );
    for (call, &tokens) in ATTENTION_BENCH.iter().enumerate() {
        let times: Vec<String> = ATTENTION_CHUNKS
            .iter()
            .enumerate()
            .map(|(setting, chunks)| {
                let index = call * ATTENTION_CHUNKS.len() + setting;
                format!(
                    "{chunks} chunks {:.3}/{:.3}",
                    ranks[0].timings[index].1 * 1e3,
                    ranks[1].timings[index].1 * 1e3
                )
            })
            .collect();
        eprintln!(
            "attention half, {tokens} tokens, rank 0/rank 1: {}",
            times.join(", ")
        );
    }
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn the_attention_of_a_kda_layer_in_row_chunks_is_bit_equal() -> Result<()> {
    check_attention_chunks(&KDA_DENSE)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint and two cards"]
fn attention_half_time_of_a_kda_layer_in_row_chunks() -> Result<()> {
    time_attention_chunks(&KDA_DENSE)
}

/// Steps long enough to fill the workspaces planned for them.
const WORKSPACE_STEPS: [usize; 2] = [1024, 576];

/// The planned workspaces give two cards the streams that far larger ones give them.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR and two cards"]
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
                    chunks: None,
                    bench: &[],
                    bench_chunks: &[],
                    large_workspaces,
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
