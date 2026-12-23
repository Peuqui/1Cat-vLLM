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

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, Session};
use onecat_plan::{GlmStageLayers, GlmTpDims, ModelConfig, glm_indexer_owned};

use super::layer_tests::STREAMS;
use super::stage_tests::load_rank_pack;
use super::test_support::{
    activations, bind_prepacked_for, checkpoint, download, kda_state, on_cards, rel_rms,
    tp_devices, tp_pack, upload,
};
use super::{
    Glm5Batch, Glm5HcScratch, Glm5Layer, Glm5LayerScratch, Glm5LayerSpec, Glm5LayerState,
    Glm5MlaCache,
};

const BLOCK_SIZE: i32 = 16;
const RING: i32 = 16;
const SLOT: i32 = 1;
const MAX_CONTEXT: i32 = 128;
/// A prefill long enough for the chunked KDA kernel, then decode steps and a short chunk.
const STEPS: [usize; 4] = [100, 1, 1, 3];
/// One-card and two-card runs differ by the order of two FP16 sums per block: the partial products
/// of the two halves are rounded to FP16 before they are added. Measured on the layers: about 4e-4
/// of what the layer adds to the streams. A missing or doubled partial moves it by about half.
const TOLERANCE: f32 = 1e-3;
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
}

/// Rank `rank` of a stage of `width` cards: runs `part` of the layer on every step of `STEPS` over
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
    let max_tokens = *STEPS.iter().max().unwrap_or(&1) as i32;
    let scratch = Glm5LayerScratch::new(
        sess,
        &spec,
        max_tokens,
        MAX_CONTEXT,
        &GlmStageLayers::from_model_config(cfg, case.layer, 1, false)?,
        glm_indexer_owned(1, MAX_CONTEXT as usize, BLOCK_SIZE as usize),
    )?;
    let blocks = MAX_CONTEXT / BLOCK_SIZE;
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
    };
    let look_inside = part == Part::Attention && matches!(state, Glm5LayerState::Mla(_));
    let mut consumed = 0;
    for &tokens in &STEPS {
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
        let offsets = upload(sess, &[0, tokens as i32])?;
        let sequences = upload(sess, &vec![0i32; tokens])?;
        let positions: Vec<i32> = (consumed..consumed + tokens).map(|p| p as i32).collect();
        let positions = upload(sess, &positions)?;
        let batch = Glm5Batch {
            block_table: DevicePtr::from_buf(&block_table),
            state_slots: DevicePtr::from_buf(&slots),
            query_start_loc: DevicePtr::from_buf(&offsets),
            token_to_seq: DevicePtr::from_buf(&sequences),
            positions: DevicePtr::from_buf(&positions),
            num_seqs: 1,
            num_tokens: tokens as i32,
            max_blocks_per_seq: blocks,
            kda_chunks: ops_ssm::kda_chunk_count(&[0, tokens as i32], 1)?,
            kda_replay: None,
        };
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
    Ok(run)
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
    let one = run_rank(&cfg, case, &one_pack, part, &sess, None, 0, 1, &embeddings)?;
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
/// positions, and each rank's heads give bit for bit what the same heads give on one card. So
/// what the two-card layer adds differently (`TOLERANCE`) comes from the sum of the two FP16
/// partial output projections alone.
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
                assert!(
                    got == &one.head_outputs[step][at..at + width],
                    "step {step} token {token}: the heads of rank {rank} differ from the same heads on one card"
                );
            }
            eprintln!(
                "step {step} ({tokens} tokens) rank {rank}: the selected positions and all {} head outputs equal those of one card",
                tokens * width
            );
        }
        first_position += tokens;
    }
    Ok(())
}
