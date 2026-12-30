// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of the feed-forward half of a GLM-5.3-Flash layer cut across the cards of a stage: the
// dense MLP of layer 0 and the MoE of layer 3 run once on one card (width 1) and once on two cards
// (width 2, the intermediate width halved, one all-reduce on the block output), and the streams
// they hand on must agree. The packs are made on demand in `GLM5_TEST_TP_PACKS_DIR`; the cards of
// the two-card runs are `GLM5_TEST_TP_GPUS` (`1,3` for two V100, `0,2` for the two RTX 8000), and
// the one-card run takes the first of them. Run with `CUDA_DEVICE_ORDER=PCI_BUS_ID` and
// `NCCL_P2P_DISABLE=1`. The tests are `#[ignore]`d: they need the checkpoint and the cards.

use std::path::Path;
use std::time::Instant;

use anyhow::{Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Session};
use onecat_plan::{GlmStageLayers, GlmTpDims, ModelConfig, glm_indexer_owned};
use onecat_weights::{LoadOptions, WeightArena};

use super::moe::route_trace;
use super::test_support::{
    Gpu, activations, bind_prepacked_for, checkpoint, ensure_pack, f16_to_f32, f32s,
    load_reference_rank, rel_rms, session, stage_comms, tp_devices, tp_pack, upload,
};
use super::{
    Glm5Exec, Glm5LayerScratch, Glm5LayerSpec, Glm5MoeLayer, Glm5MoeScratch, Glm5MoeSpec,
    Glm5Workspace, feed_forward::Glm5FeedForward,
};
use crate::glm5::layer_tests::STREAMS;

/// The feed-forward half of one layer and the pack of the stage that holds it.
struct Half {
    layer: usize,
    split: &'static str,
    stage: usize,
}

const DENSE: Half = Half {
    layer: 0,
    split: "1,1,43",
    stage: 0,
};
const MOE: Half = Half {
    layer: 3,
    split: "3,1,41",
    stage: 1,
};

/// One-card and two-card runs of the same tokens differ by the order of two FP16 sums: the down
/// projection adds two half-width partial products and the all-reduce adds the two FP16-rounded
/// partials, against one FP32 sum rounded once. Bounded relative to what the block adds to the
/// streams, which is small beside the streams themselves for the dense MLP. Measured: 1.6e-4 to
/// 1.8e-4 for the dense MLP, 3.8e-4 to 5.3e-4 for the MoE; without the all-reduce the dense MLP is
/// 0.29 to 0.35 off.
const TOLERANCE: f32 = 1e-3;
/// The least the block moves the streams, as a share of their RMS.
const MIN_EFFECT: f32 = 1e-4;

/// What one rank hands back: the streams after each call and the experts the router picked.
struct RankRun {
    streams: Vec<Vec<f32>>,
    picks: Vec<Vec<i32>>,
    /// Median seconds of one forward, for each `bench` token count.
    timings: Vec<(usize, f64)>,
}

fn input_streams(tokens: usize, hidden: usize) -> Vec<f32> {
    activations(tokens, STREAMS * hidden)
        .into_iter()
        .map(f16_to_f32)
        .collect()
}

/// One forward of the block over `tokens` rows of `buf`.
fn forward(
    block: &Glm5FeedForward,
    sess: &Session,
    scratch: &Glm5LayerScratch,
    tokens: usize,
    buf: &DeviceBuffer,
    comm: Option<&Comm>,
) -> Result<()> {
    let hidden = DeviceMutPtr::from_buf(buf);
    let stream = sess.compute_stream();
    block.forward(sess, scratch, tokens as i32, hidden, comm, stream)
}

/// Rank `rank` of a stage of `width` cards: binds `half` from its pack, runs it on every entry of
/// `calls` (token counts) and times it for the token counts in `bench`.
#[allow(clippy::too_many_arguments)]
fn run_rank(
    cfg: &ModelConfig,
    half: &Half,
    pack_dir: &Path,
    sess: &Session,
    comm: Option<&Comm>,
    rank: usize,
    width: usize,
    calls: &[usize],
    bench: &[usize],
) -> Result<RankRun> {
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    let tp = GlmTpDims::new(cfg, width)?;
    let spec = Glm5LayerSpec::from_model_config(cfg, &tp);
    let hidden = spec.hc.hidden_size as usize;
    let load = LoadOptions {
        strict_plan: false,
        ..LoadOptions::default()
    };
    let arena = WeightArena::load_rank(sess, comm, pack_dir, rank, width, &load)?;
    let block = bind_prepacked_for(
        sess,
        spec.hc.hidden_size,
        spec.moe.moe_inter,
        |prepack, stream| Glm5FeedForward::resolve(&arena, cfg, &spec, half.layer, prepack, stream),
    )?;
    let max_tokens = *calls.iter().chain(bench).max().unwrap_or(&1);
    let layers = GlmStageLayers {
        is_first: false,
        has_kda: false,
        has_mla: false,
        has_dense: block.is_dense(),
        has_moe: !block.is_dense(),
        is_last: false,
    };
    let scratch = Glm5LayerScratch::new(
        sess,
        &spec,
        max_tokens as i32,
        64,
        &layers,
        glm_indexer_owned(1, 64, 16),
    )?;
    let reference_arena = load_reference_rank(sess, None, pack_dir, rank, width)?;
    let gpu = Gpu {
        sess,
        arena: &reference_arena,
    };
    let mut run = RankRun {
        streams: Vec::new(),
        picks: Vec::new(),
        timings: Vec::new(),
    };
    for &tokens in calls {
        let host = input_streams(tokens, hidden);
        let buf = upload(sess, &host)?;
        route_trace::start();
        forward(&block, sess, &scratch, tokens, &buf, comm)?;
        ops_mem::stream_sync(stream)?;
        run.picks.push(route_trace::take().concat());
        run.streams.push(f32s(
            &gpu.copy_out(DevicePtr::from_buf(&buf), tokens * STREAMS * hidden * 4)?,
        ));
    }
    for &tokens in bench {
        let buf = upload(sess, &input_streams(tokens, hidden))?;
        let mut seconds = Vec::new();
        for iteration in 0..18 {
            let started = Instant::now();
            forward(&block, sess, &scratch, tokens, &buf, comm)?;
            ops_mem::stream_sync(stream)?;
            if iteration >= 3 {
                seconds.push(started.elapsed().as_secs_f64());
            }
        }
        seconds.sort_by(f64::total_cmp);
        run.timings.push((tokens, seconds[seconds.len() / 2]));
    }
    Ok(run)
}

/// The runs of every rank of a stage of `width` cards on `devices`, one thread per rank.
fn run_stage(
    cfg: &ModelConfig,
    half: &Half,
    pack_dir: &Path,
    devices: &[i32],
    calls: &[usize],
    bench: &[usize],
) -> Result<Vec<RankRun>> {
    let width = devices.len();
    let sessions = devices
        .iter()
        .map(|&device| Ok(Session::new(device)?))
        .collect::<Result<Vec<_>>>()?;
    let comms: Vec<Option<Comm>> = if width > 1 {
        stage_comms(&sessions)?.into_iter().map(Some).collect()
    } else {
        vec![None]
    };
    std::thread::scope(|scope| {
        let handles: Vec<_> = sessions
            .into_iter()
            .zip(comms)
            .enumerate()
            .map(|(rank, (sess, comm))| {
                scope.spawn(move || {
                    run_rank(
                        cfg,
                        half,
                        pack_dir,
                        &sess,
                        comm.as_ref(),
                        rank,
                        width,
                        calls,
                        bench,
                    )
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("a rank panicked")))
            })
            .collect()
    })
}

/// Sorted expert ids of each token of each call.
fn picks_per_token(ids: &[Vec<i32>], top_k: usize) -> Vec<Vec<i32>> {
    ids.iter()
        .flat_map(|call| {
            call.chunks(top_k).map(|token| {
                let mut token = token.to_vec();
                token.sort_unstable();
                token
            })
        })
        .collect()
}

fn feed_forward_of_two_cards_matches_one_card(half: &Half, label: &str) -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let devices = tp_devices(2)?;
    let calls = [1usize, 6, 24, 300];
    let one_pack = tp_pack(&checkpoint, half.split, half.stage, 1)?;
    let two_pack = tp_pack(&checkpoint, half.split, half.stage, 2)?;
    let one = run_stage(&cfg, half, &one_pack, &devices[..1], &calls, &[])?;
    let two = run_stage(&cfg, half, &two_pack, &devices, &calls, &[])?;
    let hidden = cfg.hidden_size;
    for (index, &tokens) in calls.iter().enumerate() {
        let want = &one[0].streams[index];
        ensure!(
            two[0].streams[index] == two[1].streams[index],
            "{label}, {tokens} tokens: the two ranks hold different streams after the all-reduce"
        );
        // What the block adds to the streams: the part of them the two runs can differ in.
        let input = input_streams(tokens, hidden);
        let change =
            |out: &[f32]| -> Vec<f32> { out.iter().zip(&input).map(|(o, i)| o - i).collect() };
        let err = rel_rms(&change(&two[0].streams[index]), &change(want));
        let share = rel_rms(want, &input);
        eprintln!(
            "{label}: {tokens} tokens, what the block adds differs between two cards and one card \
             by {err:e} relative RMS (it moves the streams by {share:e}, {} values of hidden \
             {hidden})",
            want.len()
        );
        ensure!(
            share > MIN_EFFECT,
            "{label}: the block changes the streams by {share} only, the comparison proves nothing"
        );
        ensure!(
            err < TOLERANCE,
            "{label}, {tokens} tokens: error {err} above {TOLERANCE}"
        );
    }
    if half.layer == MOE.layer {
        let top_k = cfg.num_experts_per_tok;
        let want = picks_per_token(&one[0].picks, top_k);
        ensure!(!want.is_empty(), "the router trace of one card is empty");
        for (rank, run) in two.iter().enumerate() {
            ensure!(
                picks_per_token(&run.picks, top_k) == want,
                "rank {rank} routed to other experts than one card"
            );
        }
        eprintln!(
            "{label}: the router picked the same {} expert sets on both ranks and on one card",
            want.len()
        );
    }
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint, the packs made on demand and two cards"]
fn moe_layer_on_two_cards_matches_one_card() -> Result<()> {
    feed_forward_of_two_cards_matches_one_card(&MOE, "MoE layer 3")
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint, the packs made on demand and two cards"]
fn dense_layer_on_two_cards_matches_one_card() -> Result<()> {
    feed_forward_of_two_cards_matches_one_card(&DENSE, "dense layer 0")
}

/// Wall time of the whole block (collapse, MLP or MoE, all-reduce, expand) for decode and prefill
/// token counts, one card against two.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint, the packs made on demand and two cards"]
fn feed_forward_time_of_two_cards_against_one() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let devices = tp_devices(2)?;
    let bench = [1usize, 7, 64, 1024];
    for (half, label) in [(&MOE, "MoE layer 3"), (&DENSE, "dense layer 0")] {
        let one_pack = tp_pack(&checkpoint, half.split, half.stage, 1)?;
        let two_pack = tp_pack(&checkpoint, half.split, half.stage, 2)?;
        let one = run_stage(&cfg, half, &one_pack, &devices[..1], &[], &bench)?;
        let two = run_stage(&cfg, half, &two_pack, &devices, &[], &bench)?;
        for (index, &(tokens, seconds)) in one[0].timings.iter().enumerate() {
            eprintln!(
                "{label}, cards {devices:?}, {tokens} tokens: one card {:.3} ms, two cards rank 0 \
                 {:.3} ms, rank 1 {:.3} ms (median of 15, lower is better)",
                seconds * 1e3,
                two[0].timings[index].1 * 1e3,
                two[1].timings[index].1 * 1e3,
            );
        }
    }
    Ok(())
}

/// Kernel time of the MoE block of one rank alone (router, shared expert, routed experts, no
/// collective) for a stage of one card against a rank of two, on the card `GLM5_TEST_GPU`.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the checkpoint and the packs made on demand"]
fn moe_block_time_of_a_rank_of_two_against_one_card() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let sess = session()?;
    let stream = sess.compute_stream();
    let bench = [1usize, 4, 7, 64, 1024];
    let load = LoadOptions {
        strict_plan: false,
        ..LoadOptions::default()
    };
    let workspace = Glm5Workspace::new(&sess)?;
    let mut medians = Vec::new();
    for width in [1usize, 2] {
        let pack_dir = tp_pack(&checkpoint, MOE.split, MOE.stage, width)?;
        let spec = Glm5MoeSpec::from_model_config(&cfg, &GlmTpDims::new(&cfg, width)?);
        let arena = WeightArena::load_rank(&sess, None, &pack_dir, 0, width, &load)?;
        let layer = bind_prepacked_for(
            &sess,
            spec.hidden_size,
            spec.moe_inter,
            |prepack, stream| Glm5MoeLayer::resolve(&arena, &spec, MOE.layer, prepack, stream),
        )?;
        let scratch = Glm5MoeScratch::new(&sess, &spec, 1024)?;
        let mut row = Vec::new();
        for &tokens in &bench {
            let x = upload(&sess, &activations(tokens, spec.hidden_size as usize))?;
            let out = sess.alloc_buffer(tokens * spec.hidden_size as usize * 2)?;
            let mut seconds = Vec::new();
            for iteration in 0..28 {
                let started = Instant::now();
                layer.forward(
                    &Glm5Exec {
                        sess: &sess,
                        workspace: &workspace,
                        stream,
                    },
                    &scratch,
                    DevicePtr::from_buf(&x),
                    DeviceMutPtr::from_buf(&out),
                    tokens as i32,
                )?;
                ops_mem::stream_sync(stream)?;
                if iteration >= 8 {
                    seconds.push(started.elapsed().as_secs_f64());
                }
            }
            seconds.sort_by(f64::total_cmp);
            row.push(seconds[seconds.len() / 2]);
        }
        medians.push(row);
    }
    for (index, &tokens) in bench.iter().enumerate() {
        eprintln!(
            "MoE block, {tokens} tokens: one card {:.3} ms, rank of two {:.3} ms (ratio {:.2}, median of 20, lower is better)",
            medians[0][index] * 1e3,
            medians[1][index] * 1e3,
            medians[1][index] / medians[0][index],
        );
    }
    Ok(())
}

/// The experts of a pack that do not have the width the stage's spec says are refused when the
/// layer is bound: the scratch of the block is sized from the spec, a wider expert would write
/// beyond it.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the checkpoint and its stage 1 pack (3,1,41, made on demand)"]
fn moe_layer_refuses_experts_of_another_width() -> Result<()> {
    let checkpoint = checkpoint()?;
    let pack_dir = onecat_plan::test_env::require_path("GLM5_TEST_PACK_DIR")?;
    ensure_pack(&checkpoint, &pack_dir, MOE.split, MOE.stage)?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let mut spec = Glm5MoeSpec::from_model_config(&cfg, &GlmTpDims::new(&cfg, 1)?);
    spec.moe_inter /= 2;
    let sess = session()?;
    let arena = WeightArena::load_rank(&sess, None, &pack_dir, 0, 1, &LoadOptions::default())?;
    let Err(error) = bind_prepacked_for(
        &sess,
        spec.hidden_size,
        spec.moe_inter,
        |prepack, stream| Glm5MoeLayer::resolve(&arena, &spec, MOE.layer, prepack, stream),
    ) else {
        anyhow::bail!("experts of 2048 were bound for a rank that holds 1024");
    };
    let text = format!("{error:#}");
    ensure!(
        text.contains("routed experts") && text.contains("inter_size: 2048"),
        "{text}"
    );
    Ok(())
}

/// The packs the two-card tests of this module and of the KDA, MLA and layer tests cut on demand: `(layer split, stage, widths)`.
const TEST_PACKS: [(&str, usize, &[usize]); 2] = [("1,1,43", 0, &[1, 2]), ("3,1,41", 1, &[1, 2])];

/// Makes the packs of the two-card tests (no card needed), so the tests that hold cards do not
/// spend their time cutting the checkpoint.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the checkpoint; writes the packs of the two-card tests (a few layers each)"]
fn make_the_packs_of_the_two_card_tests() -> Result<()> {
    let checkpoint = checkpoint()?;
    for (split, stage, widths) in TEST_PACKS {
        for &width in widths {
            let started = Instant::now();
            let dir = tp_pack(&checkpoint, split, stage, width)?;
            eprintln!(
                "pack {} ready in {:.1} s",
                dir.display(),
                started.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}
