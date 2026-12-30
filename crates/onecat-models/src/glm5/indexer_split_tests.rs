// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of the row split of the GLM-5.3-Flash indexer over the ranks of a stage: each rank
// scores its share of the rows of a step and the ranks swap their selected pools. The selection
// must be the one the unsplit path gives, byte for byte, on every rank; the benchmark measures what
// the split saves and what the swap costs, from which `INDEXER_SPLIT_MIN_ROWS` and
// `INDEXER_SPLIT_MIN_CONTEXT_TOKENS` are set. The fixture has the shape of the production entries:
// one sequence in up to 959 504 tokens of context, 32 indexer heads of 128, random cache and
// queries (the rows are independent, so no model is needed).
//
// The cards of the stage are `GLM5_TEST_TP_GPUS` (two ids of one kind); the split tests are
// `#[ignore]`d. The top-k test runs on the card `GLM5_TEST_GPU` names: the same fixture scores a
// step in passes small enough for the decode top-k and in one pass of the prefill top-k.

use std::sync::Barrier;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, Session};
use onecat_plan::{
    GLM_INDEXER_SCORE_BYTES, INDEXER_SCORES_BUDGET_BYTES, glm_indexer_owned, glm_kv_scale_bytes,
    glm_kv_value_bytes, indexer_score_rows,
};

use super::indexer::pick_topk;
use super::test_support::{Lcg, download, on_cards, random_f16, session, tp_devices, upload};
use super::{
    Glm5Exec, Glm5IndexerCache, Glm5IndexerScratch, Glm5IndexerSpec, Glm5MlaBatch, Glm5Workspace,
};

/// The KV block of the production entries.
const BLOCK_SIZE: i32 = 16;
/// The context the production entries are sized for.
const CONTEXT: i32 = 959_504;
/// Blocks of that context (it is a whole number of blocks).
const BLOCKS: i32 = CONTEXT / BLOCK_SIZE;
const _: () = assert!(BLOCKS * BLOCK_SIZE == CONTEXT);
/// The prefill chunk.
const CHUNK: usize = 2048;
const SPEC: Glm5IndexerSpec = Glm5IndexerSpec {
    hidden_size: 4096,
    q_lora_rank: 1536,
    num_heads: 32,
    head_dim: 128,
    topk: 2048,
    pool: 4,
};
/// The cards of a stage of two.
const WIDTH: usize = 2;
/// Written over the selected pools before the split run: a row no rank ranks stays recognisable.
const POOL_SENTINEL: i32 = 0x7b;

/// One sequence with the rows of one step at its end: a random pooled-key cache of the production
/// context (the scratch is sized for it whatever `context` is) and random queries, the same for
/// every scratch cut from it.
struct Fixture<'a> {
    sess: &'a Session,
    cache: Glm5IndexerCache,
    block_table: DeviceBuffer,
    state_slots: DeviceBuffer,
    token_to_seq: DeviceBuffer,
    positions: DeviceBuffer,
    workspace: Glm5Workspace,
    q_rotated: Vec<u16>,
    weights: Vec<f32>,
    tokens: usize,
    /// Blocks the sequence holds: the width of its block table.
    blocks: i32,
}

impl<'a> Fixture<'a> {
    /// `tokens` rows of a sequence of `context` positions: its last ones but one.
    fn new(sess: &'a Session, tokens: usize, context: i32) -> Result<Self> {
        let stream = sess.compute_stream();
        let dim = SPEC.head_dim as usize;
        let cache = Glm5IndexerCache::new(sess, &SPEC, BLOCK_SIZE, BLOCKS, 1, 16, stream)?;
        let mut rng = Lcg(0x1d3a_5eed_0000_0042);
        let pools = BLOCKS as usize * SPEC.pools_per_block(BLOCK_SIZE);
        let codes: Vec<u8> = (0..glm_kv_value_bytes(pools, dim))
            .map(|_| rng.next() as u8)
            .collect();
        ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&cache.pools), &codes, stream)?;
        let scales: Vec<f32> = (0..glm_kv_scale_bytes(pools, dim) / 4)
            .map(|_| (rng.unit() + 0.6) / 127.0)
            .collect();
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&cache.pool_scales),
            &scales,
            stream,
        )?;
        let heads = SPEC.num_heads as usize;
        let first_position = context - 1 - tokens as i32;
        let table: Vec<i32> = (0..BLOCKS).collect();
        let positions: Vec<i32> = (first_position..first_position + tokens as i32).collect();
        Ok(Self {
            sess,
            cache,
            block_table: upload(sess, &table)?,
            state_slots: upload(sess, &[0i32])?,
            token_to_seq: upload(sess, &vec![0i32; tokens])?,
            positions: upload(sess, &positions)?,
            workspace: Glm5Workspace::new(sess)?,
            q_rotated: random_f16(&mut rng, tokens * heads * dim),
            weights: (0..tokens * heads).map(|_| rng.unit() + 0.6).collect(),
            tokens,
            blocks: (context as usize).div_ceil(BLOCK_SIZE as usize) as i32,
        })
    }

    /// A scratch that scores `rows` rows per pass, holding the fixture's queries.
    fn scratch_of_rows(&self, rows: usize) -> Result<Glm5IndexerScratch> {
        let max_pools = SPEC.pools_for(CONTEXT) as usize;
        let scratch = Glm5IndexerScratch::with_scores_budget(
            self.sess,
            &SPEC,
            self.tokens as i32,
            CONTEXT,
            (rows * max_pools * GLM_INDEXER_SCORE_BYTES) as u64,
            glm_indexer_owned(1, CONTEXT as usize, BLOCK_SIZE as usize),
        )?;
        let stream = self.sess.compute_stream();
        ops_mem::memcpy_h2d_slice_async(scratch.q_rotated.mut_ptr(), &self.q_rotated, stream)?;
        ops_mem::memcpy_h2d_slice_async(scratch.weights.mut_ptr(), &self.weights, stream)?;
        Ok(scratch)
    }

    /// The pass size the planner's budget gives at the production context.
    fn production_scratch(&self) -> Result<Glm5IndexerScratch> {
        let max_pools = SPEC.pools_for(CONTEXT) as usize;
        self.scratch_of_rows(indexer_score_rows(
            self.tokens,
            max_pools,
            INDEXER_SCORES_BUDGET_BYTES,
        ))
    }

    /// Ranks the whole batch (`split`: the stage's communicator when the ranks share the rows).
    fn pick(&self, scratch: &Glm5IndexerScratch, split: Option<&Comm>) -> Result<()> {
        let exec = Glm5Exec {
            sess: self.sess,
            workspace: &self.workspace,
            stream: self.sess.compute_stream(),
        };
        let batch = Glm5MlaBatch {
            block_table: DevicePtr::from_buf(&self.block_table),
            state_slots: DevicePtr::from_buf(&self.state_slots),
            token_to_seq: DevicePtr::from_buf(&self.token_to_seq),
            positions: DevicePtr::from_buf(&self.positions),
            num_seqs: 1,
            num_tokens: self.tokens as i32,
            max_blocks_per_seq: self.blocks,
        };
        pick_topk(&exec, &SPEC, scratch, &self.cache, &batch, split)
    }

    /// The selection of the whole batch: the pools each row picked and the token positions they
    /// expand to.
    fn selection(
        &self,
        scratch: &Glm5IndexerScratch,
        split: Option<&Comm>,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        self.pick(scratch, split)?;
        let pools = download::<i32>(
            self.sess,
            &scratch.pool_topk,
            self.tokens * SPEC.topk_pools() as usize,
        )?;
        let tokens = download::<i32>(
            self.sess,
            &scratch.topk,
            self.tokens * SPEC.row_width() as usize,
        )?;
        Ok((pools, tokens))
    }
}

/// Contexts of the top-k comparison: a score row too short for the split over CTAs, and longer ones
/// up to the production context.
const TOPK_CONTEXTS: [i32; 4] = [4_096, 55_000, 497_000, CONTEXT];
/// Rows of the top-k comparison: two decode-sized passes of 64 and one of a single row.
const TOPK_ROWS: usize = 129;

#[test]
#[ignore = "needs a GPU: run with --ignored"]
fn the_decode_top_k_selects_what_the_prefill_top_k_selects() -> Result<()> {
    let sess = session()?;
    for context in TOPK_CONTEXTS {
        let fixture = Fixture::new(&sess, TOPK_ROWS, context)?;
        let decode = fixture.selection(&fixture.scratch_of_rows(64)?, None)?;
        let prefill = fixture.selection(&fixture.scratch_of_rows(TOPK_ROWS)?, None)?;
        assert!(prefill.0.iter().any(|&p| p >= 0), "nothing was selected");
        assert!(
            decode == prefill,
            "{context} tokens of context: the two top-k paths select different pools"
        );
    }
    Ok(())
}

/// Steps of different shapes: a whole chunk, a chunk of an odd row count (every rank takes 500 rows
/// and the last one is ranked by both), a short step, and a pass size of one tile (many passes per
/// rank), at contexts that fill the score buffer or leave it nearly empty.
const CASES: [(usize, i32, Option<usize>); 6] = [
    (CHUNK, CONTEXT, None),
    (1001, CONTEXT, None),
    (CHUNK, 497_000, None),
    (300, 55_000, None),
    (CHUNK, 238_000, Some(64)),
    (130, 4_096, None),
];

#[test]
#[ignore = "needs GLM5_TEST_TP_GPUS: two cards"]
fn split_rows_select_what_the_whole_batch_selects() -> Result<()> {
    on_cards(WIDTH, |rank, sess, comm| {
        for (tokens, context, pass_rows) in CASES {
            let fixture = Fixture::new(sess, tokens, context)?;
            let scratch = || match pass_rows {
                Some(rows) => fixture.scratch_of_rows(rows),
                None => fixture.production_scratch(),
            };
            let (whole_pools, whole_tokens) = fixture.selection(&scratch()?, None)?;
            assert!(whole_pools.iter().any(|&p| p >= 0), "nothing was selected");

            let split = scratch()?;
            ops_mem::memset_async(
                split.pool_topk.mut_ptr(),
                POOL_SENTINEL,
                split.pool_topk.len(),
                sess.compute_stream(),
            )?;
            let (pools, selected) = fixture.selection(&split, Some(comm))?;
            assert!(
                pools == whole_pools,
                "rank {rank}: {tokens} rows at {context}: the selected pools differ"
            );
            assert!(
                selected == whole_tokens,
                "rank {rank}: {tokens} rows at {context}: the selected tokens differ"
            );
            println!(
                "rank {rank}: {tokens} rows at {context} tokens of context ({} per rank, passes of {}): \
                 the pools and the {} token positions of every row equal the unsplit ones byte for byte",
                tokens / WIDTH,
                pass_rows.map_or_else(|| "the planner's rows".to_string(), |r| r.to_string()),
                selected.len(),
            );
        }
        Ok(())
    })?;
    Ok(())
}

/// Rows of the steps the benchmark times; the split pays above the one where its saving passes the
/// exchange.
const BENCH_ROWS: [usize; 7] = [16, 32, 64, 128, 256, 512, CHUNK];
/// Contexts the rows end at.
const BENCH_CONTEXTS: [i32; 7] = [2_048, 8_192, 16_384, 32_768, 65_536, 131_072, 497_000];
const WARMUP: usize = 3;
const REPETITIONS: usize = 20;

/// Microseconds the stream takes for `work`, from events around it.
fn timed(sess: &Session, work: impl FnOnce() -> Result<()>) -> Result<f64> {
    let stream = sess.compute_stream();
    let (start, end) = (Event::new(sess, true)?, Event::new(sess, true)?);
    start.record(stream)?;
    work()?;
    end.record(stream)?;
    ops_mem::stream_sync(stream)?;
    Ok(f64::from(Event::elapsed_us(&start, &end)?))
}

fn median(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

/// Time per step, unsplit against split, per rank (the slower rank counts): the two alternate in
/// every repetition, in alternating order, the ranks start each run together.
#[test]
#[ignore = "benchmark: needs a quiet card pair"]
fn split_time_against_whole_time() -> Result<()> {
    let start = Barrier::new(WIDTH);
    let times = on_cards(WIDTH, |rank, sess, comm| {
        let mut table = Vec::new();
        for context in BENCH_CONTEXTS {
            for rows in BENCH_ROWS {
                let fixture = Fixture::new(sess, rows, context)?;
                let scratch = fixture.production_scratch()?;
                let (mut whole, mut split) = (Vec::new(), Vec::new());
                for repetition in 0..WARMUP + REPETITIONS {
                    let run = |share: Option<&Comm>| {
                        start.wait();
                        timed(sess, || fixture.pick(&scratch, share))
                    };
                    let (time_whole, time_split) = if repetition % 2 == 0 {
                        let whole = run(None)?;
                        (whole, run(Some(comm))?)
                    } else {
                        let split = run(Some(comm))?;
                        (run(None)?, split)
                    };
                    if repetition >= WARMUP {
                        whole.push(time_whole);
                        split.push(time_split);
                    }
                }
                table.push((context, rows, median(&mut whole), median(&mut split)));
            }
        }
        println!("rank {rank} done");
        Ok(table)
    })?;
    let cards = tp_devices(WIDTH)?;
    println!(
        "cards {cards:?}; step time in us (less is better), medians of {REPETITIONS}, slower rank; load {}",
        std::fs::read_to_string("/proc/loadavg")
            .unwrap_or_default()
            .trim()
    );
    for (row, (context, rows, _, _)) in times[0].iter().enumerate() {
        let slower = |pick: fn(&(i32, usize, f64, f64)) -> f64| {
            times
                .iter()
                .map(|rank| pick(&rank[row]))
                .fold(0.0, f64::max)
        };
        let (whole, split) = (slower(|t| t.2), slower(|t| t.3));
        println!(
            "context {context:>7} rows {rows:>5}: whole {whole:>9.1} us, split {split:>9.1} us, split/whole {:.3}",
            split / whole
        );
    }
    Ok(())
}
