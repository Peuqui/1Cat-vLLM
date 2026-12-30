// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of the LM head of a last stage of two cards: each rank holds half of the vocabulary
// rows, and the greedy argmax, the Top-K shortlist (`local_topk_fp16` per rank, all-gather of the
// packed rows, `tp_merge_topk_and_sample`) and the seeded sampling must give what one card holding
// the whole head gives.
//
// `shortlist_of_two_slices_equals_the_whole_vocabulary` feeds both with the same FP16 logits that
// are full of ties across the border of the two slices (no checkpoint, `#[ignore]`d because it needs
// two cards: `GLM5_TEST_TP_GPUS`, the two card ids). `head_of_two_cards_projects_what_one_card_projects`
// runs the real head of the checkpoint (`GLM_CHECKPOINT_DIR`, packs made on demand in
// `GLM5_TEST_TP_PACKS_DIR`) through `Glm5Head`. Run with `CUDA_DEVICE_ORDER=PCI_BUS_ID`.

use std::path::Path;

use anyhow::{Result, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::lm_head as ops_lm_head;
use onecat_ops::mem as ops_mem;
use onecat_ops::spec::{
    OnecatLocalTopkDesc, OnecatTpMergeSampleDesc, SPARSE_TOPK_MAX_K, local_topk_fp16,
    sparse_topk_packed_u32_stride, tp_merge_topk_and_sample,
};
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatDtype, Session};
use onecat_plan::fixtures::glm_config;
use onecat_plan::{GlmTpDims, LmHeadAccelPolicy, LmHeadTop1Policy, ModelConfig};
use onecat_weights::{LoadOptions, WeightArena, f32_to_f16};

use super::head::lm_head_config;
use super::test_support::{
    activations, checkpoint, download, f16_to_f32, f32s, tp_devices, tp_pack, upload,
};
use super::{Glm5Head, Glm5HeadCapacity, Glm5LayerSpec, Glm5Workspace};
use crate::blocks::{LmHeadWeight, UnifiedLmHead};

const ROWS: usize = 6;
const STREAMS: usize = super::hc::STREAMS;
const STRIDE: usize = sparse_topk_packed_u32_stride(SPARSE_TOPK_MAX_K);
/// Sampling of each row: temperature, `top_k` (at most `SPARSE_TOPK_MAX_K`), seed.
const SAMPLING: [(f32, i32, u64); ROWS] = [
    (1.0, 40, 11),
    (0.7, 64, 12),
    (1.0, 64, 13),
    (1.0, 40, 14),
    (1.0, 40, 15),
    (1.0, 64, 16),
];
const NAN: u16 = 0x7e00;
const NEG_INF: u16 = 0xfc00;

fn half(value: f32) -> u16 {
    f32_to_f16(value)
}

/// FP16 logits `[ROWS, vocab]` whose Top-K is decided by ties, most of them across the border
/// `vocab / 2` between the two slices:
/// 0 distinct values, the maximum in the second slice;
/// 1 two equal maxima, the last id of the first slice and the first of the second;
/// 2 three equal maxima around the border, and a second equal run below them;
/// 3 a run of 100 equal values (ids 20 below to 80 above the border) over the 40th and 64th place;
/// 4 every logit equal;
/// 5 NaN and -inf almost everywhere, the whole second slice -inf, fewer finite values than `K`.
fn tied_logits(vocab: usize) -> Vec<u16> {
    let border = vocab / 2;
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut noise = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut logits = vec![0u16; ROWS * vocab];
    for row in logits.chunks_exact_mut(vocab) {
        for value in row.iter_mut() {
            *value = half(noise() * 6.0 - 3.0);
        }
    }
    let row = |r: usize| r * vocab;
    let at = row(0);
    logits[at + 3 * vocab / 4] = half(20.0);
    let at = row(1);
    logits[at + border - 1] = half(15.0);
    logits[at + border] = half(15.0);
    let at = row(2);
    for id in [border - 2, border - 1, border] {
        logits[at + id] = half(12.0);
    }
    for id in [3, border + 5, vocab - 1] {
        logits[at + id] = half(11.0);
    }
    let at = row(3);
    // 39 distinct values above the run, so that the cut at 40 falls among equal values too.
    for id in 0..39 {
        logits[at + id * 1000 + 7] = half(30.0 + id as f32);
    }
    for id in border - 20..border + 80 {
        logits[at + id] = half(9.0);
    }
    let at = row(4);
    logits[at..at + vocab].fill(half(0.5));
    let at = row(5);
    for (id, value) in logits[at..at + vocab].iter_mut().enumerate() {
        *value = match id % 7 {
            0 => NAN,
            _ => NEG_INF,
        };
    }
    logits[at + border..at + vocab].fill(NEG_INF);
    for (n, id) in [4usize, 1000, border - 3, border - 1]
        .into_iter()
        .enumerate()
    {
        logits[at + id] = half(2.0 - n as f32);
    }
    logits
}

/// What one rank hands back after greedy argmax, shortlist merge and sampling.
#[derive(Debug, PartialEq)]
struct Picks {
    greedy: Vec<i32>,
    sampled: Vec<i32>,
    logprobs: Vec<f32>,
    merged_ids: Vec<i32>,
    merged_vals: Vec<f32>,
}

/// Rank `rank` of a stage of `width` cards: the head built from `lm_head_config`, its logits the
/// slice of `full` it holds (`vocab_offset_override` plants a wrong offset), then the sampler
/// path of the engine.
fn run_rank(
    sess: &Session,
    comm: Option<&Comm>,
    rank: usize,
    width: usize,
    full: &[u16],
    vocab_offset_override: Option<i32>,
) -> Result<Picks> {
    sess.bind_thread()?;
    let stream = sess.compute_stream();
    let cfg = glm_config()?;
    let vocab = cfg.vocab_size;
    let tp = GlmTpDims::new(&cfg, width)?;
    let weight = sess.alloc_buffer(16)?;
    let mut head_cfg = lm_head_config(
        vocab as i32,
        cfg.hidden_size as i32,
        &Glm5HeadCapacity {
            max_logit_rows: ROWS,
            lm_head_policy: LmHeadAccelPolicy::Fp8LmHead,
            top1_policy: LmHeadTop1Policy::DeviceArgmax,
        },
        &tp,
        rank,
        LmHeadWeight::RawFp16(DevicePtr::from_buf(&weight)),
    );
    if let Some(offset) = vocab_offset_override {
        head_cfg.vocab_offset = offset;
    }
    let vocab_offset = head_cfg.vocab_offset;
    let head = UnifiedLmHead::new(sess, head_cfg, stream)?;
    let (local_vocab, offset) = (tp.vocab_local, rank * tp.vocab_local);
    let mut slice = Vec::with_capacity(ROWS * local_vocab);
    for row in full.chunks_exact(vocab) {
        slice.extend_from_slice(&row[offset..offset + local_vocab]);
    }
    ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&head.d_logits), &slice, stream)?;

    // The local maximum with the global id, as `project_and_local_argmax` leaves it.
    ops_lm_head::local_argmax_fp16(
        DevicePtr::from_buf(&head.d_logits),
        DeviceMutPtr::from_buf(&head.d_local_max_vals),
        DeviceMutPtr::from_buf(&head.d_local_max_ids),
        ROWS as i32,
        local_vocab as i32,
        vocab_offset,
        stream,
    )?;
    picks_of(sess, comm, &head, width, local_vocab)
}

/// The greedy tokens, the shortlist and the seeded samples of the `ROWS` rows in `head.d_logits`
/// (the slice of the vocabulary this rank holds), with the local maxima already in the head: the
/// sampler path of the engine (`finish_greedy_argmax`, `try_gather_shortlist`, the merge).
fn picks_of(
    sess: &Session,
    comm: Option<&Comm>,
    head: &UnifiedLmHead,
    width: usize,
    local_vocab: usize,
) -> Result<Picks> {
    let stream = sess.compute_stream();
    let d_greedy = sess.alloc_buffer(ROWS * 4)?;
    if width == 1 {
        // One card: what `finish_greedy_argmax` hands on after `project_and_local_argmax`.
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(&d_greedy),
            DevicePtr::from_buf(&head.d_local_max_ids),
            ROWS * 4,
            stream,
        )?;
    } else {
        head.finish_greedy_argmax(
            comm,
            ROWS as i32,
            DeviceMutPtr::from_buf(&d_greedy),
            false,
            false,
            false,
            stream,
        )?;
    }

    // Shortlist and sampling, as `try_gather_shortlist` and the merge of the sampler do.
    let temperatures: Vec<f32> = SAMPLING.iter().map(|s| s.0).collect();
    let top_ks: Vec<i32> = SAMPLING.iter().map(|s| s.1).collect();
    let seeds: Vec<u64> = SAMPLING.iter().map(|s| s.2).collect();
    let d_temperatures = upload(sess, &temperatures)?;
    let d_top_ks = upload(sess, &top_ks)?;
    let d_seeds = upload(sess, &seeds)?;
    let d_top_ps = upload(sess, &[1.0f32; ROWS])?;
    let d_min_ps = upload(sess, &[0.0f32; ROWS])?;
    let d_local = sess.alloc_buffer(ROWS * STRIDE * 4)?;
    local_topk_fp16(
        &OnecatLocalTopkDesc {
            logits: head.d_logits.as_ptr(),
            temperatures: d_temperatures.as_ptr().cast(),
            out_packed: d_local.as_mut_ptr().cast(),
            num_rows: ROWS as i32,
            local_vocab_size: local_vocab as i32,
            vocab_offset: head.vocab_offset,
            k: SPARSE_TOPK_MAX_K as i32,
            rows_per_seq: 1,
            logits_fp32: false,
            ..OnecatLocalTopkDesc::default()
        },
        stream,
    )?;
    let d_gathered = sess.alloc_buffer(width * ROWS * STRIDE * 4)?;
    let gathered = if width > 1 {
        let comm = comm.ok_or_else(|| anyhow::anyhow!("a stage of {width} cards needs a Comm"))?;
        ops_comm::all_gather(
            comm,
            DevicePtr::from_buf(&d_local),
            DeviceMutPtr::from_buf(&d_gathered),
            ROWS * STRIDE,
            OnecatDtype::ONECAT_DTYPE_INT32,
            stream,
        )?;
        &d_gathered
    } else {
        &d_local
    };
    let d_tokens = sess.alloc_buffer(ROWS * 4)?;
    let d_logprobs = sess.alloc_buffer(ROWS * 4)?;
    let merged = SPARSE_TOPK_MAX_K;
    let d_merged_vals = sess.alloc_buffer(ROWS * merged * 4)?;
    let d_merged_ids = sess.alloc_buffer(ROWS * merged * 4)?;
    tp_merge_topk_and_sample(
        &OnecatTpMergeSampleDesc {
            gathered_packed: gathered.as_ptr().cast(),
            temperatures: d_temperatures.as_ptr().cast(),
            top_ps: d_top_ps.as_ptr().cast(),
            top_ks: d_top_ks.as_ptr().cast(),
            min_ps: d_min_ps.as_ptr().cast(),
            out_token_ids: d_tokens.as_mut_ptr().cast(),
            out_token_logprobs: d_logprobs.as_mut_ptr().cast(),
            out_merged_vals: d_merged_vals.as_mut_ptr().cast(),
            out_merged_ids: d_merged_ids.as_mut_ptr().cast(),
            tp_size: width as i32,
            num_rows: ROWS as i32,
            k: SPARSE_TOPK_MAX_K as i32,
            seeds: d_seeds.as_ptr().cast(),
            ..OnecatTpMergeSampleDesc::default()
        },
        stream,
    )?;
    ops_mem::stream_sync(stream)?;
    let ids = |buf: &onecat_ops::DeviceBuffer, count: usize| -> Result<Vec<i32>> {
        Ok(download::<u8>(sess, DevicePtr::from_buf(buf), count * 4)?
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    };
    Ok(Picks {
        greedy: ids(&d_greedy, ROWS)?,
        sampled: ids(&d_tokens, ROWS)?,
        logprobs: f32s(&download::<u8>(
            sess,
            DevicePtr::from_buf(&d_logprobs),
            ROWS * 4,
        )?),
        merged_ids: ids(&d_merged_ids, ROWS * merged)?,
        merged_vals: f32s(&download::<u8>(
            sess,
            DevicePtr::from_buf(&d_merged_vals),
            ROWS * merged * 4,
        )?),
    })
}

/// The runs of every rank of a stage of `width` cards on `devices`, one thread per rank.
fn run_stage(
    devices: &[i32],
    full: &[u16],
    wrong_offset_on_rank: Option<usize>,
) -> Result<Vec<Picks>> {
    let width = devices.len();
    let sessions = devices
        .iter()
        .map(|&device| Ok(Session::new(device)?))
        .collect::<Result<Vec<_>>>()?;
    let comms: Vec<Option<Comm>> = if width > 1 {
        Comm::create_local_p2p(&sessions)?
            .into_iter()
            .map(Some)
            .collect()
    } else {
        vec![None]
    };
    std::thread::scope(|scope| {
        let handles: Vec<_> = sessions
            .into_iter()
            .zip(comms)
            .enumerate()
            .map(|(rank, (sess, comm))| {
                let wrong = (wrong_offset_on_rank == Some(rank)).then_some(0);
                scope.spawn(move || run_rank(&sess, comm.as_ref(), rank, width, full, wrong))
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

fn same_logprobs(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.to_bits() == y.to_bits() || (x - y).abs() <= 1e-5 * (1.0 + x.abs().max(y.abs()))
        })
}

#[test]
#[ignore = "needs GLM5_TEST_TP_GPUS: two cards"]
fn shortlist_of_two_slices_equals_the_whole_vocabulary() -> Result<()> {
    let devices = tp_devices(2)?;
    let vocab = glm_config()?.vocab_size;
    let full = tied_logits(vocab);
    let whole = run_stage(&devices[..1], &full, None)?;
    let halves = run_stage(&devices, &full, None)?;
    let reference = &whole[0];
    for (rank, picks) in halves.iter().enumerate() {
        assert_eq!(picks.greedy, reference.greedy, "greedy of rank {rank}");
        assert_eq!(
            picks.sampled, reference.sampled,
            "seeded sample of rank {rank}"
        );
        assert!(
            same_logprobs(&picks.logprobs, &reference.logprobs),
            "logprobs of rank {rank}: {:?} against {:?}",
            picks.logprobs,
            reference.logprobs
        );
        assert_eq!(
            picks.merged_ids, reference.merged_ids,
            "Top-K ids of rank {rank}"
        );
        assert_eq!(
            picks.merged_vals, reference.merged_vals,
            "Top-K values of rank {rank}"
        );
    }
    // Ties go to the smaller id, also across the border of the slices.
    let border = (vocab / 2) as i32;
    assert_eq!(reference.greedy[1], border - 1);
    assert_eq!(reference.greedy[2], border - 2);
    assert_eq!(reference.greedy[4], 0);
    assert_eq!(reference.greedy[0], (3 * vocab / 4) as i32);
    Ok(())
}

/// A rank 1 that places its slice at offset 0 reports ids of the first half: the test above would
/// see it, so the check is not blind to the offset.
#[test]
#[ignore = "needs GLM5_TEST_TP_GPUS: two cards"]
fn a_wrong_vocab_offset_is_seen() -> Result<()> {
    let devices = tp_devices(2)?;
    let full = tied_logits(glm_config()?.vocab_size);
    let whole = run_stage(&devices[..1], &full, None)?;
    let wrong = run_stage(&devices, &full, Some(1))?;
    ensure!(
        wrong[0].greedy != whole[0].greedy,
        "the planted offset left the greedy tokens unchanged: {:?}",
        wrong[0].greedy
    );
    ensure!(
        wrong[0].merged_ids != whole[0].merged_ids,
        "the planted offset left the shortlist unchanged"
    );
    Ok(())
}

// ---- the real head of the checkpoint ----

/// What one rank of the real head hands back: the picks and its copy of the gathered logits.
struct RealRun {
    picks: Picks,
    /// FP16 `[ROWS, vocab]`.
    logits: Vec<u16>,
}

/// Rank `rank` of a stage of `width` cards: `Glm5Head` from its slice of the pack, the final
/// norm and the projection of `ROWS` token rows of streams, then the picks of the sampler path.
fn run_real_rank(
    cfg: &ModelConfig,
    pack_dir: &Path,
    sess: &Session,
    comm: Option<&Comm>,
    rank: usize,
    width: usize,
) -> Result<RealRun> {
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
    let capacity = Glm5HeadCapacity {
        max_logit_rows: ROWS,
        lm_head_policy: LmHeadAccelPolicy::Fp8LmHead,
        top1_policy: LmHeadTop1Policy::DeviceArgmax,
    };
    let head = Glm5Head::new(sess, &arena, cfg, &spec.hc, &capacity, &tp, rank, stream)?;
    let streams: Vec<f32> = activations(ROWS * STREAMS, hidden)
        .into_iter()
        .map(f16_to_f32)
        .collect();
    let d_streams = upload(sess, &streams)?;
    let workspace = Glm5Workspace::new(sess)?;
    head.run(
        sess,
        &workspace,
        DevicePtr::from_buf(&d_streams),
        ROWS as i32,
        ROWS as i32,
        None,
        stream,
    )?;
    let picks = picks_of(sess, comm, &head.lm_head, width, tp.vocab_local)?;
    let full = head.lm_head.gather_full_logits(comm, ROWS as i32, stream)?;
    ops_mem::stream_sync(stream)?;
    let logits = download::<u8>(sess, DevicePtr::from_raw(full), ROWS * cfg.vocab_size * 2)?
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    if width > 1 {
        // The head of the whole vocabulary refuses the slice of a rank.
        let whole = GlmTpDims::new(cfg, 1)?;
        let refused = Glm5Head::new(sess, &arena, cfg, &spec.hc, &capacity, &whole, 0, stream);
        ensure!(
            refused.is_err_and(|err| err.to_string().contains("expected")),
            "a head of one card was built over the slice of rank {rank} of {width}"
        );
    }
    Ok(RealRun { picks, logits })
}

fn run_real_stage(cfg: &ModelConfig, pack_dir: &Path, devices: &[i32]) -> Result<Vec<RealRun>> {
    let width = devices.len();
    let sessions = devices
        .iter()
        .map(|&device| Ok(Session::new(device)?))
        .collect::<Result<Vec<_>>>()?;
    let comms: Vec<Option<Comm>> = if width > 1 {
        Comm::create_local_p2p(&sessions)?
            .into_iter()
            .map(Some)
            .collect()
    } else {
        vec![None]
    };
    std::thread::scope(|scope| {
        let handles: Vec<_> = sessions
            .into_iter()
            .zip(comms)
            .enumerate()
            .map(|(rank, (sess, comm))| {
                scope.spawn(move || run_real_rank(cfg, pack_dir, &sess, comm.as_ref(), rank, width))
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

/// The last stage of the checkpoint (layer 44 and the head) on one card and cut over two: both
/// give the same logits, the same greedy tokens, the same shortlists and the same seeded samples.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR, GLM5_TEST_TP_GPUS: the checkpoint, a folder for the packs (made on demand) and two cards"]
fn head_of_two_cards_projects_what_one_card_projects() -> Result<()> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let pack_one = tp_pack(&checkpoint, "44,1", 1, 1)?;
    let pack_two = tp_pack(&checkpoint, "44,1", 1, 2)?;
    let devices = tp_devices(2)?;
    let whole = run_real_stage(&cfg, &pack_one, &devices[..1])?;
    let halves = run_real_stage(&cfg, &pack_two, &devices)?;
    let reference = &whole[0];
    let vocab = cfg.vocab_size;
    ensure!(
        reference.logits.iter().any(|&bits| bits != 0),
        "the logits of the reference are all zero"
    );
    // A slice placed at a wrong offset shows only in ids of the second half.
    ensure!(
        reference
            .picks
            .merged_ids
            .iter()
            .any(|&id| id as usize >= vocab / 2),
        "no shortlist of the reference reaches the second half of the vocabulary"
    );
    for (rank, run) in halves.iter().enumerate() {
        let differing: Vec<usize> = (0..ROWS * vocab)
            .filter(|&at| run.logits[at] != reference.logits[at])
            .collect();
        let largest = differing
            .iter()
            .map(|&at| (f16_to_f32(run.logits[at]) - f16_to_f32(reference.logits[at])).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "rank {rank}: {} of {} logits differ from one card, largest {largest}",
            differing.len(),
            ROWS * vocab
        );
        assert_eq!(
            run.picks.greedy, reference.picks.greedy,
            "greedy of rank {rank}"
        );
        assert_eq!(
            run.picks.sampled, reference.picks.sampled,
            "sample of rank {rank}"
        );
        assert_eq!(
            run.picks.merged_ids, reference.picks.merged_ids,
            "Top-K ids of rank {rank}"
        );
        assert_eq!(
            run.picks.merged_vals, reference.picks.merged_vals,
            "Top-K values of rank {rank}"
        );
        assert!(
            same_logprobs(&run.picks.logprobs, &reference.picks.logprobs),
            "logprobs of rank {rank}"
        );
        assert!(
            differing.is_empty(),
            "{} logits of rank {rank} differ from one card, the largest by {largest}",
            differing.len()
        );
    }
    Ok(())
}

/// Makes the packs of the last stage for one and two cards (no card needed), so the tests that
/// hold cards do not spend their time cutting the checkpoint: layer 44 and the head, and layers
/// 43 and 44 with the head.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the checkpoint; writes four packs of 4 to 9 GiB each"]
fn make_the_packs_of_the_last_stage() -> Result<()> {
    let checkpoint = checkpoint()?;
    for split in ["44,1", "43,2"] {
        for width in [1, 2] {
            let started = std::time::Instant::now();
            let dir = tp_pack(&checkpoint, split, 1, width)?;
            eprintln!(
                "pack {} ready in {:.1} s",
                dir.display(),
                started.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}
