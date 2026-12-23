// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU test of the CUDA graph of a GLM-5.3-Flash runner with real weights. Environment as in
// `stage_tests.rs`; the tests are `#[ignore]`d: they need the checkpoint.
//
// The first stage (layers 0..4: embedding, dense MLP, KDA, MoE, MLA; output: the streams it hands
// over) and the last stage (layers 43..45: MLA, KDA, LM head; output: the logits) each prefill three
// sequences eagerly, then decode three steps with three sequences in a bucket of four (one padding
// row), the way the engine does:
//
// * eager:        `prepare_step` and `forward_prepared` on the three real rows;
// * eager padded: `prepare_graph_replay` and `forward_prepared` on the bucket of four;
// * graph:        the same bucket, captured once and replayed.
//
// Graph against eager padded runs the same kernels on the same shapes, so it must agree bit for
// bit. Eager against eager padded only differs by the GEMM shape (3 or 4 rows), reported and held
// to a tolerance.

use super::runner_tests::{MAX_BATCH, STREAMS, config, device_ints, empty_step};
use super::stage_tests::{load_arena, pack_config, token_ids};
use super::test_support::{activations, checkpoint, f16_to_f32, session};
use super::{Glm5LayerSpec, Glm5Runner};
use crate::{ModelRunner, PipelineStage, StepInput};
use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DevicePtr, GraphCache, Session};

const BUCKET: usize = 4;
const PROMPTS: [usize; 3] = [5, 3, 4];
const DECODE_STEPS: usize = 3;
/// Two blocks of 16 tokens per sequence.
const BLOCKS_PER_SEQ: usize = 2;
const GRAPH_KEY: u64 = BUCKET as u64;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Eager,
    EagerPadded,
    Graph,
}

#[derive(Clone, Copy)]
enum Stage {
    First,
    Last,
}

impl Stage {
    /// The weight pack of the stage: split and stage index.
    fn pack(self) -> (&'static str, usize) {
        match self {
            Self::First => ("4,41", 0),
            Self::Last => ("43,2", 1),
        }
    }

    /// The numbers of a step's output: FP32 streams (first) or FP16 logits (last).
    fn values(self, bytes: &[u8]) -> Vec<f32> {
        match self {
            Self::First => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            Self::Last => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                .collect(),
        }
    }
}

/// What one decode step produced for the real rows.
struct Decoded {
    /// The streams handed to the next stage, or the logits.
    output: Vec<u8>,
    /// Greedy tokens (last stage only).
    tokens: Vec<i32>,
}

fn sequences_step(lengths: &[usize], starts: &[usize], prefill: bool) -> StepInput {
    let num_seqs = lengths.len();
    let mut query_start_loc = vec![0];
    let mut positions = Vec::new();
    let mut logit_rows = Vec::new();
    for (&length, &start) in lengths.iter().zip(starts) {
        positions.extend((start..start + length).map(|p| p as i32));
        query_start_loc.push(positions.len() as i32);
        logit_rows.push(positions.len() as i32 - 1);
    }
    StepInput {
        token_ids: vec![0; positions.len()],
        block_table: (0..(num_seqs * BLOCKS_PER_SEQ) as i32).collect(),
        max_blocks_per_seq: BLOCKS_PER_SEQ as i32,
        seq_lens: lengths
            .iter()
            .zip(starts)
            .map(|(l, s)| (l + s) as i32)
            .collect(),
        state_slots: (0..num_seqs as i32).collect(),
        reset_state_slots: if prefill {
            (0..num_seqs as i32).collect()
        } else {
            Vec::new()
        },
        logit_token_indices: if prefill { logit_rows } else { Vec::new() },
        num_seqs: num_seqs as i32,
        num_tokens: positions.len() as i32,
        max_q_len: *lengths.iter().max().unwrap_or(&0) as i32,
        max_kv_len: lengths
            .iter()
            .zip(starts)
            .map(|(l, s)| l + s)
            .max()
            .unwrap_or(0) as i32,
        is_pure_decode: !prefill,
        positions,
        query_start_loc,
        ..empty_step()
    }
}

/// Prefills the three prompts, then decodes `DECODE_STEPS` steps in `mode`.
fn run(stage_kind: Stage, mode: Mode, checkpoint: &std::path::Path) -> Result<Vec<Decoded>> {
    let cfg = pack_config(checkpoint, stage_kind.pack().0, stage_kind.pack().1)?;
    let spec = Glm5LayerSpec::from_model_config(&cfg, &super::stage_tests::whole_stage(&cfg));
    let hidden = spec.hc.hidden_size as usize;
    let vocab = cfg.vocab_size;
    let sess: Session = session()?;
    let stream = sess.compute_stream();
    let blocks = PROMPTS.len() * BLOCKS_PER_SEQ;
    let mut runner = Glm5Runner::new(
        &sess,
        load_arena(&sess, checkpoint, stage_kind.pack().0, stage_kind.pack().1)?,
        &cfg,
        &super::Glm5RunnerConfig {
            kv_blocks: blocks + 1,
            ..config(&cfg)
        },
        0,
    )?;
    let (ingress, ingress_bytes) = runner.handover_ingress();
    let (egress, _) = runner.handover_egress();
    let row_floats = STREAMS * hidden;
    // The streams the previous stage would hand over, a different set for every token of the run.
    let total_tokens = PROMPTS.iter().sum::<usize>() + DECODE_STEPS * PROMPTS.len();
    let all_streams: Vec<f32> = activations(total_tokens * STREAMS, hidden)
        .into_iter()
        .map(f16_to_f32)
        .collect();
    let mut next_row = 0;
    let tokens = token_ids(total_tokens, vocab);
    let mut next_token = 0;
    // The first stage embeds tokens and has no ingress.
    let mut hand_over = |rows: usize, padded_rows: usize| -> Result<()> {
        if ingress_bytes == 0 {
            return Ok(());
        }
        let mut streams =
            all_streams[next_row * row_floats..(next_row + rows) * row_floats].to_vec();
        streams.resize(padded_rows * row_floats, 0.0);
        next_row += rows;
        ops_mem::memcpy_h2d_slice_async(ingress, &streams, stream)?;
        ops_mem::stream_sync(stream)
    };

    let mut next_tokens = |count: usize| -> Vec<i32> {
        next_token += count;
        tokens[next_token - count..next_token].to_vec()
    };
    let prefill = StepInput {
        token_ids: next_tokens(PROMPTS.iter().sum()),
        ..sequences_step(&PROMPTS, &[0; 3], true)
    };
    hand_over(prefill.num_tokens as usize, prefill.num_tokens as usize)?;
    runner.prepare_step(&sess, &prefill, stream)?;
    runner.forward_prepared(
        &sess,
        None,
        prefill.forward_dims(),
        Some(&prefill.logit_token_indices),
        stream,
    )?;
    ops_mem::stream_sync(stream)?;

    let graphs = GraphCache::new(&sess)?;
    let dims = runner.prepare_graph_capture(&sess, BUCKET, stream)?;
    if mode != Mode::Eager {
        // As the engine does: one eager run on the dummy metadata, then the capture.
        runner.forward_prepared(&sess, None, dims, None, stream)?;
        ops_mem::stream_sync(stream)?;
    }
    if mode == Mode::Graph {
        graphs.begin_capture(stream)?;
        runner.forward_prepared(&sess, None, dims, None, stream)?;
        graphs.end_capture(GRAPH_KEY, stream)?;
    }

    let argmax = sess.alloc_zeroed(MAX_BATCH * 4, stream)?;
    let mut decoded = Vec::new();
    for n in 0..DECODE_STEPS {
        let starts: Vec<usize> = PROMPTS.iter().map(|p| p + n).collect();
        let step = StepInput {
            token_ids: next_tokens(3),
            ..sequences_step(&[1; 3], &starts, false)
        };
        match mode {
            Mode::Eager => {
                hand_over(3, 3)?;
                runner.prepare_step(&sess, &step, stream)?;
                runner.forward_prepared(&sess, None, step.forward_dims(), None, stream)?;
            }
            Mode::EagerPadded | Mode::Graph => {
                hand_over(3, BUCKET)?;
                runner.prepare_graph_replay(&sess, &step, BUCKET, stream)?;
                if mode == Mode::Graph {
                    graphs.launch(GRAPH_KEY, stream)?;
                } else {
                    runner.forward_prepared(&sess, None, dims, None, stream)?;
                }
            }
        }
        let (output_ptr, output_bytes, tokens) = match stage_kind {
            Stage::First => (egress, 3 * row_floats * 4, Vec::new()),
            Stage::Last => {
                runner.greedy_argmax_prepared(None, 3, argmax.as_mut_ptr().cast(), stream)?;
                ops_mem::stream_sync(stream)?;
                (
                    DevicePtr::from_raw(runner.logits_ptr()),
                    3 * vocab * 2,
                    device_ints(&sess, &argmax, 3)?,
                )
            }
        };
        let mut output = vec![0u8; output_bytes];
        ops_mem::memcpy_d2h_slice_async(&mut output, output_ptr, stream)?;
        ops_mem::stream_sync(stream)?;
        decoded.push(Decoded { output, tokens });
    }
    Ok(decoded)
}

fn check(stage: Stage, checkpoint: &std::path::Path) -> Result<()> {
    let eager = run(stage, Mode::Eager, checkpoint)?;
    let padded = run(stage, Mode::EagerPadded, checkpoint)?;
    let graph = run(stage, Mode::Graph, checkpoint)?;
    for (n, ((e, p), g)) in eager.iter().zip(&padded).zip(&graph).enumerate() {
        let (e_f, p_f, g_f) = (
            stage.values(&e.output),
            stage.values(&p.output),
            stage.values(&g.output),
        );
        let largest = p_f.iter().copied().map(f32::abs).fold(0f32, f32::max);
        let max_diff = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max)
        };
        eprintln!(
            "decode step {n}: largest |value| {largest:.3}; graph vs eager padded: difference {:e}, bit-identical {}, tokens {:?} / {:?}; eager vs eager padded: difference {:e}, tokens {:?}",
            max_diff(&g_f, &p_f),
            g.output == p.output,
            g.tokens,
            p.tokens,
            max_diff(&e_f, &p_f),
            e.tokens,
        );
        assert!(largest > 0.1, "the output is degenerate");
        assert_eq!(
            g.output, p.output,
            "step {n}: graph replay differs from eager"
        );
        assert_eq!(g.tokens, p.tokens, "step {n}");
        assert!(max_diff(&e_f, &p_f) < 1e-2 * largest, "step {n}");
    }
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn first_stage_decode_graph_matches_eager_with_padding() -> Result<()> {
    check(Stage::First, &checkpoint()?)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn last_stage_decode_graph_matches_eager_with_padding() -> Result<()> {
    check(Stage::Last, &checkpoint()?)
}
