// SPDX-License-Identifier: Apache-2.0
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
use onecat_plan::{ArchBackend, GlmStageLayers, GlmTpDims, ModelConfig, glm_indexer_owned};
use onecat_weights::{LoadOptions, WeightArena};

use super::moe::route_trace;
use super::test_support::{
    Gpu, activations, bind_prepacked_for, checkpoint, copy_path_requested, ensure_pack, f16_to_f32,
    f32s, rel_rms, session, stage_comms, tp_devices, tp_pack, upload,
};
use super::{
    Glm5Exec, Glm5LayerScratch, Glm5LayerSpec, Glm5MoeLayer, Glm5MoeScratch, Glm5MoeSpec,
    Glm5Workspace, feed_forward::Glm5FeedForward, require_uniform_architecture,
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
/// partials, against one FP32 sum rounded once. Measured on two V100: 4e-5 to 6e-5 of the streams'
/// RMS. 5e-4 leaves a margin of eight and still sits far below a missing or doubled partial,
/// which moves the block output by about half and the streams by tens of per mille.
const TOLERANCE: f32 = 5e-4;

/// What one rank hands back: the streams after each call and the experts the router picked.
struct RankRun {
    streams: Vec<Vec<f32>>,
    picks: Vec<Vec<i32>>,
    /// Median seconds of one forward, for each `bench` token count and each of the chunk
    /// settings, in that order (the settings take turns within every round).
    timings: Vec<(usize, f64)>,
}

fn input_streams(tokens: usize, hidden: usize) -> Vec<f32> {
    activations(tokens, STREAMS * hidden)
        .into_iter()
        .map(f16_to_f32)
        .collect()
}

/// One forward of the block over `tokens` rows of `buf`, in `chunks` row chunks (`None`: as the
/// runner does).
fn forward(
    block: &Glm5FeedForward,
    sess: &Session,
    scratch: &Glm5LayerScratch,
    tokens: usize,
    buf: &DeviceBuffer,
    comm: Option<&Comm>,
    chunks: Option<i32>,
) -> Result<()> {
    let hidden = DeviceMutPtr::from_buf(buf);
    let stream = sess.compute_stream();
    match chunks {
        None => block.forward(sess, scratch, tokens as i32, hidden, comm, stream),
        Some(chunks) => {
            block.forward_in_chunks(sess, scratch, tokens as i32, hidden, comm, stream, chunks)
        }
    }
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
    chunk_settings: &[Option<i32>],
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
    let gpu = Gpu {
        sess,
        arena: &arena,
    };
    let mut run = RankRun {
        streams: Vec::new(),
        picks: Vec::new(),
        timings: Vec::new(),
    };
    for &tokens in calls {
        let host = input_streams(tokens, hidden);
        let buf = upload(sess, &host)?;
        for &chunks in chunk_settings {
            // The streams are advanced in place: every setting starts from the same input.
            ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&buf), &host, stream)?;
            route_trace::start();
            forward(&block, sess, &scratch, tokens, &buf, comm, chunks)?;
            ops_mem::stream_sync(stream)?;
            // One list per forward: a chunked forward routes once per chunk.
            run.picks.push(route_trace::take().concat());
            run.streams.push(f32s(
                &gpu.copy_out(DevicePtr::from_buf(&buf), tokens * STREAMS * hidden * 4)?,
            ));
        }
    }
    for &tokens in bench {
        let buf = upload(sess, &input_streams(tokens, hidden))?;
        let mut seconds = vec![Vec::new(); chunk_settings.len()];
        for iteration in 0..18 {
            for (setting, &chunks) in chunk_settings.iter().enumerate() {
                let started = Instant::now();
                forward(&block, sess, &scratch, tokens, &buf, comm, chunks)?;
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

/// The runs of every rank of a stage of `width` cards on `devices`, one thread per rank.
fn run_stage(
    cfg: &ModelConfig,
    half: &Half,
    pack_dir: &Path,
    devices: &[i32],
    calls: &[usize],
    bench: &[usize],
    chunk_settings: &[Option<i32>],
) -> Result<Vec<RankRun>> {
    let width = devices.len();
    require_uniform_architecture(devices)?;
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
                        chunk_settings,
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
    let one = run_stage(&cfg, half, &one_pack, &devices[..1], &calls, &[], &[None])?;
    let two = run_stage(&cfg, half, &two_pack, &devices, &calls, &[], &[None])?;
    let hidden = cfg.hidden_size;
    for (index, &tokens) in calls.iter().enumerate() {
        let want = &one[0].streams[index];
        ensure!(
            two[0].streams[index] == two[1].streams[index],
            "{label}, {tokens} tokens: the two ranks hold different streams after the all-reduce"
        );
        let err = rel_rms(&two[0].streams[index], want);
        let rms = (want.iter().map(|v| v * v).sum::<f32>() / want.len() as f32).sqrt();
        eprintln!(
            "{label}: {tokens} tokens, rel rms error of two cards against one {err:.5} \
             (streams rms {rms:.3}, {} values of hidden {hidden})",
            want.len()
        );
        ensure!(rms > 1e-3, "{label}: the reference streams are degenerate");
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
        let one = run_stage(&cfg, half, &one_pack, &devices[..1], &[], &bench, &[None])?;
        let two = run_stage(&cfg, half, &two_pack, &devices, &[], &bench, &[None])?;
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

/// The packs the two-card tests of this module and of the KDA, MLA, layer, rollback and
/// prefix-cache tests cut on demand: `(layer split, stage, widths)`.
const TEST_PACKS: [(&str, usize, &[usize]); 5] = [
    ("1,1,43", 0, &[1, 2]),
    ("3,1,41", 1, &[1, 2]),
    ("4,41", 0, &[1]),
    ("43,2", 1, &[1]),
    ("1,44", 0, &[1, 2]),
];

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

/// Settings 0/1 and 2/3 repeat a chunk count to show the runs repeat; the last one is what the
/// runner does for the token count. The runner cuts into two chunks at the most (`OVERLAP_CHUNKS`);
/// three and four chunks are only timed (`TIMING_SETTINGS`): on Turing the router of 1024-row
/// chunks of a 3072-row block already picks other experts for a near tie, which no run does.
const CHUNK_SETTINGS: [Option<i32>; 5] = [Some(1), Some(1), Some(2), Some(2), None];

/// A MoE block cut into row chunks, whose all-reduces run under the experts of the next chunk, is
/// not the bytes of the one-block run: the kernels group their FP16 sums by the row count of a
/// call (measured 3.5e-5 to 5.5e-5 of the streams' RMS, the level at which two cards differ from
/// one). What must hold: every chunk count is bit-equal to itself (no race, no order that
/// changes between runs), the two ranks hold the same bytes, the router picks the same experts
/// for every token, and the streams stay within `TOLERANCE` of the one-block run, which is far
/// below a missing or doubled partial.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint, the packs made on demand and two cards"]
fn moe_in_row_chunks_stays_within_rounding_of_one_block() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let devices = tp_devices(2)?;
    let calls = [3072usize, 2048, 1024, 1001, 513, 300, 7];
    let one_pack = tp_pack(&checkpoint, MOE.split, MOE.stage, 1)?;
    let two_pack = tp_pack(&checkpoint, MOE.split, MOE.stage, 2)?;
    let one = run_stage(
        &cfg,
        &MOE,
        &one_pack,
        &devices[..1],
        &calls,
        &[],
        &CHUNK_SETTINGS,
    )?;
    let two = run_stage(
        &cfg,
        &MOE,
        &two_pack,
        &devices,
        &calls,
        &[],
        &CHUNK_SETTINGS,
    )?;
    let top_k = cfg.num_experts_per_tok;
    let architecture = require_uniform_architecture(&devices)?;
    let settings = CHUNK_SETTINGS.len();
    for (label, two_cards, runs) in [("one card", false, &one), ("two cards", true, &two)] {
        for (call, &tokens) in calls.iter().enumerate() {
            let at = |setting: usize| call * settings + setting;
            let block = &runs[0].streams[at(0)];
            let block_picks = picks_per_token(&runs[0].picks[at(0)..][..1], top_k);
            for (setting, chunks) in CHUNK_SETTINGS.iter().enumerate() {
                let index = at(setting);
                for (rank, run) in runs.iter().enumerate() {
                    ensure!(
                        run.streams[index] == runs[0].streams[index],
                        "{label}, {tokens} tokens, {chunks:?} chunks: rank {rank} differs from rank 0"
                    );
                    ensure!(
                        picks_per_token(&run.picks[index..][..1], top_k) == block_picks,
                        "{label}, {tokens} tokens, {chunks:?} chunks, rank {rank}: other experts picked"
                    );
                }
                let err = rel_rms(&runs[0].streams[index], block);
                eprintln!(
                    "{label}, {tokens} tokens, {chunks:?} chunks: rel rms {err:.2e} against one block"
                );
                ensure!(
                    err < TOLERANCE,
                    "{label}, {tokens} tokens, {chunks:?} chunks: {err} above {TOLERANCE}"
                );
            }
            // The runner's own choice is the chunk count the constants name for this size.
            // The measured sizes, spelled out here and not read from the table: V100 cuts from
            // 3072 rows, RTX from 2048, a single card and the default all-reduce path never.
            let overlaps = two_cards && copy_path_requested();
            let expected = match (architecture, overlaps, tokens) {
                (ArchBackend::Sm70, true, 3072..) | (ArchBackend::Sm75, true, 2048..) => 2,
                _ => 1,
            };
            let expected_index = CHUNK_SETTINGS
                .iter()
                .position(|setting| *setting == Some(expected as i32))
                .unwrap_or_default();
            ensure!(
                runs[0].streams[at(CHUNK_SETTINGS.len() - 1)]
                    == runs[0].streams[at(expected_index)],
                "{label}, {tokens} tokens: the runner did not use {expected} chunks"
            );
            // The same chunk count twice (settings 0/1 and 2/3) gives the same bytes.
            for (first, second) in [(0, 1), (2, 3)] {
                ensure!(
                    runs[0].streams[at(first)] == runs[0].streams[at(second)],
                    "{label}, {tokens} tokens: {:?} chunks differ between two runs",
                    CHUNK_SETTINGS[first]
                );
            }
        }
    }
    Ok(())
}

/// The chunk counts the timing test compares; the last entry is the rule of the runner.
const TIMING_SETTINGS: [Option<i32>; 5] = [Some(1), Some(2), Some(3), Some(4), None];

/// Wall time of the whole MoE half (collapse, experts, all-reduce, expand) in 1 to 4 row chunks
/// against one card, the chunk settings taking turns in every round. The experts of a call read
/// all the weights of the layer whatever the row count (`overlap.rs`), so every extra chunk costs
/// a weight pass that the hidden all-reduce has to pay back.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint, the packs made on demand and two cards"]
fn moe_half_time_in_row_chunks() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let devices = tp_devices(2)?;
    let bench = [512usize, 1024, 1536, 2048, 3072, 4096];
    let load = || {
        std::fs::read_to_string("/proc/loadavg")
            .map(|text| text.split_whitespace().next().unwrap_or("?").to_string())
            .unwrap_or_default()
    };
    let load_before = load();
    let one_pack = tp_pack(&checkpoint, MOE.split, MOE.stage, 1)?;
    let two_pack = tp_pack(&checkpoint, MOE.split, MOE.stage, 2)?;
    let one = run_stage(
        &cfg,
        &MOE,
        &one_pack,
        &devices[..1],
        &[],
        &bench,
        &[Some(1)],
    )?;
    let two = run_stage(
        &cfg,
        &MOE,
        &two_pack,
        &devices,
        &[],
        &bench,
        &TIMING_SETTINGS,
    )?;
    eprintln!(
        "host load, 1 min: {load_before} before, {} after; cards {devices:?}; median of 15 \
         rounds, ms, lower is better",
        load()
    );
    for (call, &tokens) in bench.iter().enumerate() {
        let times: Vec<String> = (0..TIMING_SETTINGS.len())
            .map(|setting| {
                let index = call * TIMING_SETTINGS.len() + setting;
                let label = TIMING_SETTINGS[setting]
                    .map_or_else(|| "rule".to_string(), |chunks| format!("{chunks} chunks"));
                format!(
                    "{label} {:.3}/{:.3}",
                    two[0].timings[index].1 * 1e3,
                    two[1].timings[index].1 * 1e3
                )
            })
            .collect();
        eprintln!(
            "MoE half, {tokens} tokens: one card {:.3} ms; two cards rank 0/rank 1: {}",
            one[0].timings[call].1 * 1e3,
            times.join(", ")
        );
    }
    Ok(())
}
