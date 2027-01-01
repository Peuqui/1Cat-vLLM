// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU test of a GLM-5.3-Flash runner serving several different requests at once, with real
// weights. Environment as in `stage_tests.rs`; the tests are `#[ignore]`d: they need the
// checkpoint.
//
// Three requests with prompts of different length and content go through the runner in one batch,
// and a fourth takes over the slot and the blocks of the first one after its end:
//
// | step | A (slot 0)   | B (slot 1)  | C (slot 2)  | D (slot 0)  |
// | 0    | prefill 140  | prefill 5   |             |             |
// | 1    | decode       | decode      | prefill 23  |             |
// | 2    | decode       | decode      | decode      |             |
// | 3    | (ended)      | decode      | decode      | prefill 9   |
// | 4    |              | decode      | decode      | decode      |
//
// Each request also runs alone, on a runner of its own, and every step of the batch must give each
// request what it gets alone: the streams its tokens hand over (first stage, layers 0..4) or the
// logits of its last token (last stage, layers 43..45).
//
// The row count of a step selects kernels and GEMM shapes, so batch and single runs agree closely
// and not bit for bit; `BOUND` is about four times the largest measured difference (2.4e-3).

use std::path::Path;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DevicePtr, Session};
use onecat_plan::ModelConfig;

use super::runner_graph_tests::Stage;
use super::runner_tests::{Row, STREAMS, config, sequences_step};
use super::stage_tests::{load_arena, pack_config, token_ids};
use super::test_support::{activations, checkpoint, f16_to_f32, rel_rms, session, whole_stage};
use super::{Glm5LayerSpec, Glm5Runner, Glm5RunnerConfig};
use crate::{ModelRunner, PipelineStage};

const SLOTS: usize = 3;
const BLOCKS_PER_SEQ: usize = 10;
const CONTEXT: usize = 160;
const STEP_TOKENS: usize = 160;
const STEPS: usize = 5;
/// Largest relative RMS difference between a request in the batch and alone (`rel_rms`).
const BOUND: f32 = 1e-2;

struct Request {
    name: &'static str,
    slot: i32,
    prompt: usize,
    /// The step of the schedule that prefills it and the last step it takes part in.
    first: usize,
    last: usize,
}

const REQUESTS: [Request; 4] = [
    Request {
        name: "A",
        slot: 0,
        prompt: 140,
        first: 0,
        last: 2,
    },
    Request {
        name: "B",
        slot: 1,
        prompt: 5,
        first: 0,
        last: STEPS - 1,
    },
    Request {
        name: "C",
        slot: 2,
        prompt: 23,
        first: 1,
        last: STEPS - 1,
    },
    Request {
        name: "D",
        slot: 0,
        prompt: 9,
        first: 3,
        last: STEPS - 1,
    },
];

impl Request {
    /// Tokens of the request up to the end of the schedule.
    fn len(&self) -> usize {
        self.prompt + self.last - self.first
    }

    /// Start position and count of the tokens it brings to `step`; `None` when it takes no part.
    fn tokens_of(&self, step: usize) -> Option<(usize, usize)> {
        if step < self.first || step > self.last {
            None
        } else if step == self.first {
            Some((0, self.prompt))
        } else {
            Some((self.prompt + step - self.first - 1, 1))
        }
    }
}

/// The weights-independent input of the run: every token of every request, and on a stage that
/// receives streams the streams of every token. No two requests share content.
struct Input {
    tokens: Vec<Vec<i32>>,
    streams: Vec<Vec<f32>>,
}

impl Input {
    fn new(cfg: &ModelConfig, hidden: usize) -> Self {
        let total: usize = REQUESTS.iter().map(Request::len).sum();
        let ids = token_ids(total, cfg.vocab_size);
        let streams: Vec<f32> = activations(total * STREAMS, hidden)
            .into_iter()
            .map(f16_to_f32)
            .collect();
        let mut taken = 0;
        let (tokens, streams) = REQUESTS
            .iter()
            .map(|r| {
                let range = taken..taken + r.len();
                taken = range.end;
                (
                    ids[range.clone()].to_vec(),
                    streams[range.start * STREAMS * hidden..range.end * STREAMS * hidden].to_vec(),
                )
            })
            .unzip();
        Self { tokens, streams }
    }
}

/// What every request got at every step it took part in, from a fresh runner that runs the steps
/// of the schedule with the requests `members` only.
fn run(kind: Stage, members: &[usize], checkpoint: &Path) -> Result<Vec<Vec<Vec<f32>>>> {
    let (split, stage) = kind.pack();
    let cfg = pack_config(checkpoint, split, stage)?;
    let hidden = Glm5LayerSpec::from_model_config(&cfg, &whole_stage(&cfg)?)
        .hc
        .hidden_size as usize;
    let vocab = cfg.vocab_size;
    let sess: Session = session()?;
    let stream = sess.compute_stream();
    let mut runner = Glm5Runner::new(
        &sess,
        load_arena(&sess, checkpoint, split, stage)?,
        &cfg,
        &Glm5RunnerConfig {
            max_step_tokens: STEP_TOKENS,
            max_context: CONTEXT,
            prefix_slots: 0,
            kv_blocks: SLOTS * BLOCKS_PER_SEQ + 1,
            spec_tokens: 0,
            tap_layers: Vec::new(),
            drafter_host_tensors: Vec::new(),
            drafter_scratch: None,
            ..config(&cfg)
        },
        0,
    )?;
    let input = Input::new(&cfg, hidden);
    let (ingress, ingress_bytes) = runner.handover_ingress();
    let (egress, _) = runner.handover_egress();
    let blocks: Vec<i32> = (0..(SLOTS * BLOCKS_PER_SEQ) as i32).collect();

    let mut got = vec![Vec::new(); REQUESTS.len()];
    for step_no in 0..STEPS {
        let present: Vec<(usize, usize, usize)> = members
            .iter()
            .filter_map(|&m| {
                REQUESTS[m]
                    .tokens_of(step_no)
                    .map(|(start, count)| (m, start, count))
            })
            .collect();
        if present.is_empty() {
            continue;
        }
        let rows: Vec<Row> = present
            .iter()
            .map(|&(m, start, count)| {
                let slot = REQUESTS[m].slot;
                Row {
                    slot,
                    blocks: &blocks[slot as usize * BLOCKS_PER_SEQ..][..BLOCKS_PER_SEQ],
                    start,
                    tokens: &input.tokens[m][start..start + count],
                    reset: start == 0,
                }
            })
            .collect();
        let mut step = sequences_step(&rows);
        step.logit_token_indices = step.query_start_loc[1..]
            .iter()
            .map(|end| end - 1)
            .collect();
        if ingress_bytes != 0 {
            let row = STREAMS * hidden;
            let handed: Vec<f32> = present
                .iter()
                .flat_map(|&(m, start, count)| {
                    input.streams[m][start * row..(start + count) * row]
                        .iter()
                        .copied()
                })
                .collect();
            ops_mem::memcpy_h2d_slice_async(ingress, &handed, stream)?;
            ops_mem::stream_sync(stream)?;
        }
        runner.prepare_step(&sess, &step, stream)?;
        runner.forward_prepared(
            &sess,
            None,
            step.forward_dims(),
            Some(&step.logit_token_indices),
            stream,
        )?;
        ops_mem::stream_sync(stream)?;

        let (source, bytes) = match kind {
            Stage::First => (egress, step.num_tokens as usize * STREAMS * hidden * 4),
            Stage::Last => (
                DevicePtr::from_raw(runner.logits_ptr()),
                present.len() * vocab * 2,
            ),
        };
        let mut host = vec![0u8; bytes];
        ops_mem::memcpy_d2h_slice_async(&mut host, source, stream)?;
        ops_mem::stream_sync(stream)?;
        let values = kind.values(&host);
        for (row, &(m, _, count)) in present.iter().enumerate() {
            let range = match kind {
                Stage::First => {
                    let start = step.query_start_loc[row] as usize * STREAMS * hidden;
                    start..start + count * STREAMS * hidden
                }
                Stage::Last => row * vocab..(row + 1) * vocab,
            };
            got[m].push(values[range].to_vec());
        }
    }
    Ok(got)
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}

fn check(kind: Stage, checkpoint: &Path) -> Result<()> {
    let batch = run(kind, &[0, 1, 2, 3], checkpoint)?;
    let mut worst = 0f32;
    let mut failed = Vec::new();
    for (m, request) in REQUESTS.iter().enumerate() {
        let alone = run(kind, &[m], checkpoint)?;
        let steps = request.last - request.first + 1;
        assert_eq!((alone[m].len(), batch[m].len()), (steps, steps));
        for (n, (a, b)) in alone[m].iter().zip(&batch[m]).enumerate() {
            let difference = rel_rms(b, a);
            let same_top1 = argmax(a) == argmax(b);
            eprintln!(
                "request {} step {}: rel rms batch against alone {difference:e}, bit-identical {}, same top value index {same_top1}",
                request.name,
                request.first + n,
                a == b,
            );
            worst = worst.max(difference);
            let top1_matters = matches!(kind, Stage::Last);
            if difference.is_nan() || difference > BOUND || (top1_matters && !same_top1) {
                failed.push((request.name, request.first + n, difference));
            }
        }
    }
    eprintln!("largest rel rms {worst:e}, bound {BOUND:e}");
    assert!(failed.is_empty(), "batch differs from alone: {failed:?}");
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn first_stage_batch_of_requests_matches_each_alone() -> Result<()> {
    check(Stage::First, &checkpoint()?)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_PACK_DIR: the GLM-5.3-Flash checkpoint and a folder next to which the stage packs are made"]
fn last_stage_batch_of_requests_matches_each_alone() -> Result<()> {
    check(Stage::Last, &checkpoint()?)
}
