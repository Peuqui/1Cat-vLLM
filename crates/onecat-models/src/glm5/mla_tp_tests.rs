// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of the GLM-5.3-Flash sparse-MLA block cut across the cards of a stage: the block of
// each rank of a stage of two cards against the block of one card, with real weights (layer 3 of
// the `3,1,41` stage-1 pack, cut for one card and for two), and the planner's bytes per rank.
//
// One card runs every rank in turn, so the test needs no communicator: a rank's output is the
// partial sum its `o_proj` columns make, and the all-reduce after the block adds the partials.
//
// What each rank holds, from the cut of the planner (`glm_weights.rs`, `mla`) and of the source
// (vLLM `glm5next/nvidia/mla.py`, a sparse MLA with one latent head):
//
// * divided by head: `q_b_proj` (rows), `kv_b_proj_uk` and `kv_b_proj_uv` (per head), `o_proj`
//   (columns, row-parallel); the rank attends with `num_heads / width` query heads;
// * whole on every rank: `q_a_proj`, `kv_a_proj_with_mqa`, both norms, and the indexer with its
//   weights and caches. The latent cache has one head, so each rank keeps all of it, and the
//   indexer scores a head sum, which a split of its heads would need an all-reduce of the score
//   matrix to rebuild.
//
// So the INT8 latent rows, their scales, the pooled keys and the ring of every rank are the same
// bytes as those of one card, and the indexer picks the same positions on every rank; only the
// block output is a partial sum. `GLM_CHECKPOINT_DIR` and `GLM5_TEST_TP_PACKS_DIR` (the
// packs for one and for two cards, made on demand). `GLM5_TEST_GPU` picks
// the card. The tests on the checkpoint are `#[ignore]`d.

use std::path::Path;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, Session};
use onecat_plan::{GlmTpDims, ModelConfig, glm_indexer_owned, glm_layer_tensors};
use onecat_weights::WeightArena;

use super::test_support::{
    activations, checkpoint, download, f16_to_f32, halves, load_rank_pack, rel_rms, session,
    tp_pack, upload,
};
use super::{
    Glm5Exec, Glm5MlaBatch, Glm5MlaCache, Glm5MlaLayer, Glm5MlaScratch, Glm5MlaSpec, Glm5Workspace,
};

const LAYER: usize = 3;
const SPLIT: &str = "3,1,41";
const BLOCK_SIZE: i32 = 16;
/// Indexer ring of the cache (a multiple of the pool, room for the pending pool).
const RING: i32 = 16;
/// The slots of the cache: the sequence, and a second one for the prefix hit.
const SLOTS: i32 = 2;
/// Largest relative RMS difference between the sum of the rank outputs and the output of one
/// card: the partials are rounded to FP16 before they are added.
const OUTPUT_REL_RMS: f32 = 1e-3;
/// A single rank alone is far from the block of one card: the sum test can tell a missing rank.
const ONE_RANK_MIN_REL_RMS: f32 = 0.1;
/// A context inside the indexer's `index_topk`: it selects every position.
const SHORT_STEPS: [usize; 4] = [20, 3, 1, 1];
/// A context beyond `index_topk` (2048), so the indexer drops positions: chunks of 256 tokens, then
/// decode steps.
const LONG_STEPS: [usize; 12] = [256, 256, 256, 256, 256, 256, 256, 256, 256, 1, 1, 1];

/// The pack of a stage of `width` cards and the rank whose share is loaded.
#[derive(Clone, Copy)]
struct RankPack<'a> {
    dir: &'a Path,
    width: usize,
    rank: usize,
}

/// The block of one rank on one card, with room for `num_blocks` blocks of one cache.
struct Rig<'a> {
    sess: &'a Session,
    layer: Glm5MlaLayer,
    scratch: Glm5MlaScratch,
    cache: Glm5MlaCache,
    workspace: Glm5Workspace,
    spec: Glm5MlaSpec,
    // The weights the layer points into.
    _arena: WeightArena,
}

/// What one step returns: the block output `[tokens, hidden]` FP16 and the positions the indexer
/// picked, `[tokens, row_width]`.
struct StepOut {
    out: Vec<u16>,
    topk: Vec<i32>,
}

impl<'a> Rig<'a> {
    fn new(
        sess: &'a Session,
        cfg: &ModelConfig,
        pack: RankPack,
        max_tokens: usize,
        max_context: usize,
        num_blocks: usize,
        sequences: usize,
    ) -> Result<Self> {
        let spec = Glm5MlaSpec::from_model_config(cfg, &GlmTpDims::new(cfg, pack.width)?);
        let arena = load_rank_pack(sess, None, pack.dir, pack.rank, pack.width)?;
        let layer = Glm5MlaLayer::resolve(&arena, &spec, LAYER)?;
        let scratch = Glm5MlaScratch::new(
            sess,
            &spec,
            max_tokens as i32,
            max_context as i32,
            glm_indexer_owned(sequences, max_context, BLOCK_SIZE as usize),
        )?;
        let cache = Glm5MlaCache::new(
            sess,
            &spec,
            BLOCK_SIZE,
            num_blocks as i32,
            SLOTS,
            RING,
            sess.compute_stream(),
        )?;
        Ok(Self {
            sess,
            layer,
            scratch,
            cache,
            workspace: Glm5Workspace::new(sess)?,
            spec,
            _arena: arena,
        })
    }

    /// One step of the sequence in `slot` on the blocks of `table`: the rows `rows` at the
    /// positions from `first` on.
    fn step(&self, table: &[i32], slot: i32, rows: &[u16], first: usize) -> Result<StepOut> {
        let hidden = self.spec.hidden_size as usize;
        self.step_of(table, &[slot], &[rows.len() / hidden], rows, &[first])
    }

    /// One step of several sequences: sequence `i` in `slots[i]` runs `lens[i]` of the rows from
    /// position `firsts[i]` on; `table` holds the block table of every sequence, one after the other.
    fn step_of(
        &self,
        table: &[i32],
        slots: &[i32],
        lens: &[usize],
        rows: &[u16],
        firsts: &[usize],
    ) -> Result<StepOut> {
        let sess = self.sess;
        let hidden = self.spec.hidden_size as usize;
        let tokens = rows.len() / hidden;
        let x = upload(sess, rows)?;
        let block_table = upload(sess, table)?;
        let d_slots = upload(sess, slots)?;
        let of_tokens: Vec<i32> = (0..slots.len())
            .flat_map(|seq| std::iter::repeat_n(seq as i32, lens[seq]))
            .collect();
        let sequences = upload(sess, &of_tokens)?;
        let positions: Vec<i32> = (0..slots.len())
            .flat_map(|seq| (firsts[seq]..firsts[seq] + lens[seq]).map(|p| p as i32))
            .collect();
        let positions = upload(sess, &positions)?;
        let out = sess.alloc_buffer(tokens * hidden * 2)?;
        let exec = Glm5Exec {
            sess,
            workspace: &self.workspace,
            stream: sess.compute_stream(),
        };
        self.layer.forward(
            &exec,
            &self.scratch,
            &self.cache,
            &Glm5MlaBatch {
                block_table: DevicePtr::from_buf(&block_table),
                state_slots: DevicePtr::from_buf(&d_slots),
                token_to_seq: DevicePtr::from_buf(&sequences),
                positions: DevicePtr::from_buf(&positions),
                num_seqs: slots.len() as i32,
                num_tokens: tokens as i32,
                max_blocks_per_seq: (table.len() / slots.len()) as i32,
            },
            DevicePtr::from_buf(&x),
            DeviceMutPtr::from_buf(&out),
            None,
        )?;
        let row_width = self.spec.indexer.row_width() as usize;
        Ok(StepOut {
            out: download(sess, DevicePtr::from_buf(&out), tokens * hidden)?,
            topk: download(
                sess,
                self.scratch.indexer.topk_indices(),
                tokens * row_width,
            )?,
        })
    }

    /// Every buffer the block keeps between steps: latent rows and scales, pooled keys and
    /// scales, the indexer ring.
    fn caches(&self) -> Result<Vec<Vec<u8>>> {
        let cache = &self.cache;
        ops_mem::stream_sync(self.sess.compute_stream())?;
        [
            &cache.latent,
            &cache.latent_scales,
            &cache.indexer.pools,
            &cache.indexer.pool_scales,
            &cache.indexer.ring_k,
            &cache.indexer.ring_gate,
        ]
        .into_iter()
        .map(|buf| download(self.sess, DevicePtr::from_buf(buf), buf.len()))
        .collect()
    }
}

/// What a run of one sequence leaves behind.
struct BlockRun {
    outputs: Vec<Vec<u16>>,
    topk: Vec<Vec<i32>>,
    caches: Vec<Vec<u8>>,
    heads: usize,
}

/// Runs the MLA block of rank `rank` of a stage of `width` cards over `steps` of one sequence on
/// the rows of `inputs`, on blocks in reverse order.
fn run_block(
    sess: &Session,
    cfg: &ModelConfig,
    pack: RankPack,
    steps: &[usize],
    inputs: &[u16],
) -> Result<BlockRun> {
    let total: usize = steps.iter().sum();
    let blocks = total.div_ceil(BLOCK_SIZE as usize) + 1;
    let table: Vec<i32> = (0..blocks as i32).rev().collect();
    let max_tokens = *steps.iter().max().unwrap_or(&1);
    let rig = Rig::new(sess, cfg, pack, max_tokens, total + 1, blocks, 1)?;
    let hidden = rig.spec.hidden_size as usize;
    let (mut outputs, mut topk) = (Vec::new(), Vec::new());
    let mut consumed = 0;
    for &tokens in steps {
        let rows = &inputs[consumed * hidden..(consumed + tokens) * hidden];
        let step = rig.step(&table, 1, rows, consumed)?;
        outputs.push(step.out);
        topk.push(step.topk);
        consumed += tokens;
    }
    Ok(BlockRun {
        outputs,
        topk,
        caches: rig.caches()?,
        heads: rig.spec.num_heads as usize,
    })
}

/// `inputs` for `total` tokens: the usual activations, or a pattern of 8 rows repeated, which makes
/// the pooled keys of every second pool equal and so the scores of the pools tie.
fn inputs_of(total: usize, hidden: usize, tied: bool) -> Vec<u16> {
    if !tied {
        return activations(total, hidden);
    }
    let pattern = activations(8, hidden);
    (0..total)
        .flat_map(|t| pattern[(t % 8) * hidden..][..hidden].to_vec())
        .collect()
}

/// With the pattern of 8 rows repeated, the pooled keys of the pools 0 and 2 of the first block are
/// the same bytes and differ from those of pool 1: every query scores them alike, which is the tie
/// the selection must break the same way on every rank. The cache is read at the physical block
/// of the first logical block (`run_block` hands out blocks in reverse order).
fn assert_tied_pools(pools: &[u8], total: usize) {
    let blocks = total.div_ceil(BLOCK_SIZE as usize) + 1;
    let per_block = pools.len() / blocks;
    let row = per_block / (BLOCK_SIZE as usize / 4);
    let first = (blocks - 1) * per_block;
    let pool = |i: usize| &pools[first + i * row..][..row];
    assert!(pool(0) == pool(2), "the pools 0 and 2 are not tied");
    assert!(pool(0) != pool(1), "the pools 0 and 1 are the same");
}

/// The sum of the rank outputs of `width` cards against the output of one card, and the picks and
/// caches of every rank against those of one card (the same bytes).
fn check_ranks_make_the_block(steps: &[usize], width: usize, tied: bool) -> Result<()> {
    let checkpoint = checkpoint()?;
    let one_dir = tp_pack(&checkpoint, SPLIT, 1, 1)?;
    let wide_dir = tp_pack(&checkpoint, SPLIT, 1, width)?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let sess = session()?;
    let total: usize = steps.iter().sum();
    let inputs = inputs_of(total, cfg.hidden_size, tied);

    let one = run_block(
        &sess,
        &cfg,
        RankPack {
            dir: &one_dir,
            width: 1,
            rank: 0,
        },
        steps,
        &inputs,
    )?;
    let ranks: Vec<BlockRun> = (0..width)
        .map(|rank| {
            let pack = RankPack {
                dir: &wide_dir,
                width,
                rank,
            };
            run_block(&sess, &cfg, pack, steps, &inputs)
        })
        .collect::<Result<_>>()?;

    for (step, want) in one.outputs.iter().enumerate() {
        let sum: Vec<f32> = (0..want.len())
            .map(|i| {
                ranks
                    .iter()
                    .map(|run| f16_to_f32(run.outputs[step][i]))
                    .sum()
            })
            .collect();
        let rel = rel_rms(&sum, &halves(want));
        eprintln!(
            "TP{width}, {} tokens: the sum of the rank outputs differs from the one-card output by {rel:e} relative RMS",
            steps[step]
        );
        assert!(
            rel < OUTPUT_REL_RMS,
            "step {step}: the ranks sum to a block output {rel} away from the one-card block"
        );
    }

    let alone = rel_rms(&halves(&ranks[0].outputs[0]), &halves(&one.outputs[0]));
    assert!(
        alone > ONE_RANK_MIN_REL_RMS,
        "one rank alone is only {alone} away from the block of one card, so the sum proves nothing"
    );
    if tied {
        assert_tied_pools(&one.caches[2], total);
    }

    let last = steps.len() - 1;
    let row_width = one.topk[last].len() / steps[last];
    let distinct: std::collections::BTreeSet<i32> = one.topk[last][(steps[last] - 1) * row_width..]
        .iter()
        .copied()
        .filter(|&p| p >= 0)
        .collect();
    eprintln!(
        "the last token attends to {} of {total} positions",
        distinct.len()
    );
    if total > 2048 + 64 {
        assert!(
            distinct.len() < total,
            "the context is beyond the top-k, yet the indexer kept every position"
        );
    }
    for (rank, run) in ranks.iter().enumerate() {
        assert_eq!(run.heads, one.heads / width);
        assert_eq!(
            run.topk, one.topk,
            "rank {rank}: the indexer picked other positions than on one card"
        );
        for (index, (got, want)) in run.caches.iter().zip(&one.caches).enumerate() {
            assert!(
                got == want,
                "rank {rank}: cache buffer {index} is not the cache of one card"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the GLM-5.3-Flash checkpoint and its stage 1 packs for one and two cards (3,1,41, made on demand)"]
fn the_ranks_of_two_cards_make_the_mla_block_of_one_card() -> Result<()> {
    check_ranks_make_the_block(&SHORT_STEPS, 2, false)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the GLM-5.3-Flash checkpoint and its stage 1 packs for one and two cards (3,1,41, made on demand)"]
fn the_ranks_of_two_cards_pick_the_positions_of_one_card_beyond_the_top_k() -> Result<()> {
    check_ranks_make_the_block(&LONG_STEPS, 2, false)
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the GLM-5.3-Flash checkpoint and its stage 1 packs for one and two cards (3,1,41, made on demand)"]
fn the_ranks_of_two_cards_pick_the_positions_of_one_card_when_scores_tie() -> Result<()> {
    check_ranks_make_the_block(&LONG_STEPS, 2, true)
}

/// Two sequences in every step, long and short next to each other, on one card and on every rank
/// of two: the ranks sum to the one-card output, pick its positions and hold its cache.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the GLM-5.3-Flash checkpoint and its stage 1 packs for one and two cards (3,1,41, made on demand)"]
fn the_ranks_of_two_cards_make_the_mla_block_of_one_card_for_two_sequences() -> Result<()> {
    const STEPS: [[usize; 2]; 3] = [[256, 100], [1, 1], [3, 200]];
    const SEQUENCE_SLOTS: [i32; 2] = [0, 1];
    let checkpoint = checkpoint()?;
    let one_dir = tp_pack(&checkpoint, SPLIT, 1, 1)?;
    let wide_dir = tp_pack(&checkpoint, SPLIT, 1, 2)?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let sess = session()?;
    let hidden = cfg.hidden_size;
    let total: usize = STEPS.iter().flatten().sum();
    let inputs = activations(total, hidden);
    let longest = STEPS.iter().map(|lens| lens[0]).sum::<usize>();
    let longest = longest.max(STEPS.iter().map(|lens| lens[1]).sum());
    let blocks = longest.div_ceil(BLOCK_SIZE as usize) + 1;
    let table: Vec<i32> = (0..2 * blocks as i32).rev().collect();
    let max_tokens = STEPS
        .iter()
        .map(|lens| lens[0] + lens[1])
        .max()
        .unwrap_or(1);

    let run = |dir: &Path, width: usize, rank: usize| -> Result<(Vec<StepOut>, Vec<Vec<u8>>)> {
        let pack = RankPack { dir, width, rank };
        let rig = Rig::new(&sess, &cfg, pack, max_tokens, longest + 1, 2 * blocks, 2)?;
        let (mut outs, mut firsts, mut consumed) = (Vec::new(), [0, 0], 0);
        for lens in STEPS {
            let tokens = lens[0] + lens[1];
            let rows = &inputs[consumed * hidden..(consumed + tokens) * hidden];
            outs.push(rig.step_of(&table, &SEQUENCE_SLOTS, &lens, rows, &firsts)?);
            consumed += tokens;
            firsts = [firsts[0] + lens[0], firsts[1] + lens[1]];
        }
        Ok((outs, rig.caches()?))
    };
    let (one, one_caches) = run(&one_dir, 1, 0)?;
    let ranks = [run(&wide_dir, 2, 0)?, run(&wide_dir, 2, 1)?];
    for (step, want) in one.iter().enumerate() {
        let sum: Vec<f32> = (0..want.out.len())
            .map(|i| {
                ranks
                    .iter()
                    .map(|(outs, _)| f16_to_f32(outs[step].out[i]))
                    .sum()
            })
            .collect();
        let rel = rel_rms(&sum, &halves(&want.out));
        assert!(
            rel < OUTPUT_REL_RMS,
            "step {step}: the ranks sum to a block output {rel} away from the one-card block"
        );
        for (rank, (outs, _)) in ranks.iter().enumerate() {
            assert_eq!(
                outs[step].topk, want.topk,
                "step {step}, rank {rank}: other positions than on one card"
            );
        }
    }
    for (rank, (_, caches)) in ranks.iter().enumerate() {
        assert!(
            caches == &one_caches,
            "rank {rank}: the caches are not those of one card"
        );
    }
    Ok(())
}

/// A prefix hit on every rank: a sequence that reads the cache blocks of an earlier one for the
/// first `A` tokens and runs only the tokens after them gives the same bits as the sequence that
/// ran all of it. The cached part ends on a block and a pool edge, so the ring is empty there.
fn check_prefix_hit_of_rank(width: usize, rank: usize) -> Result<()> {
    // The cached part alone is longer than the indexer's `index_topk` (2048).
    const A: usize = 9 * CHUNK;
    const B: usize = 40;
    const CHUNK: usize = 256;
    let checkpoint = checkpoint()?;
    let dir = tp_pack(&checkpoint, SPLIT, 1, width)?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let sess = session()?;
    let hidden = cfg.hidden_size;
    let inputs = activations(A + B, hidden);
    let blocks_of = |tokens: usize| tokens.div_ceil(BLOCK_SIZE as usize);
    let p_table: Vec<i32> = (0..blocks_of(A + B) as i32).collect();
    // Q shares the blocks of A and has blocks of its own for B.
    let shared = A / BLOCK_SIZE as usize;
    let mut q_table = p_table.clone();
    for (i, block) in q_table.iter_mut().enumerate().skip(shared) {
        *block = (p_table.len() + i) as i32;
    }
    let pack = RankPack {
        dir: &dir,
        width,
        rank,
    };
    let rig = Rig::new(&sess, &cfg, pack, CHUNK, A + B + 1, 2 * p_table.len(), 1)?;
    let (a_rows, b_rows) = inputs.split_at(A * hidden);
    for (chunk, rows) in a_rows.chunks(CHUNK * hidden).enumerate() {
        rig.step(&p_table, 0, rows, chunk * CHUNK)?;
    }
    let p = rig.step(&p_table, 0, b_rows, A)?;
    let q = rig.step(&q_table, 1, b_rows, A)?;
    assert!(
        p.out == q.out,
        "rank {rank}: the output after the prefix hit differs from the uninterrupted sequence"
    );
    assert!(
        p.topk == q.topk,
        "rank {rank}: the indexer picked other positions after the prefix hit"
    );
    let row_width = rig.spec.indexer.row_width() as usize;
    let picked: std::collections::BTreeSet<i32> = p.topk[(B - 1) * row_width..]
        .iter()
        .copied()
        .filter(|&position| position >= 0)
        .collect();
    assert!(
        picked.len() < A,
        "rank {rank}: the indexer kept every position, the context is not beyond its top-k"
    );
    // The next token reads what B wrote.
    let next = activations(1, hidden);
    let (p_next, q_next) = (
        rig.step(&p_table, 0, &next, A + B)?,
        rig.step(&q_table, 1, &next, A + B)?,
    );
    assert!(
        p_next.out == q_next.out && p_next.topk == q_next.topk,
        "rank {rank}: the decode step after the prefix hit differs"
    );
    Ok(())
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the GLM-5.3-Flash checkpoint and its stage 1 packs for one and two cards (3,1,41, made on demand)"]
fn a_prefix_hit_on_every_rank_of_two_cards_gives_the_uninterrupted_sequence() -> Result<()> {
    for rank in 0..2 {
        check_prefix_hit_of_rank(2, rank)?;
    }
    Ok(())
}

/// The planner's bytes of one MLA layer on one rank of a stage of one and of two cards: what the
/// cut divides halves, and what every rank keeps whole stays, so the KV bytes of a block do not
/// shrink with the width.
#[test]
fn the_planner_halves_the_cut_tensors_of_an_mla_layer_and_keeps_the_rest() -> Result<()> {
    use onecat_plan::fixtures::glm_config;
    use onecat_plan::{TpSplit, mla_kv_bytes_per_block, mla_slot_bytes};

    let cfg = glm_config()?;
    let bytes_of = |width: usize| -> Result<Vec<(String, u64, TpSplit)>> {
        let tp = GlmTpDims::new(&cfg, width)?;
        Ok(glm_layer_tensors(&cfg, &tp, LAYER)?
            .into_iter()
            .filter(|t| t.name.contains(".self_attn."))
            .map(|t| (t.name, t.nbytes, t.split))
            .collect())
    };
    let (whole, half) = (bytes_of(1)?, bytes_of(2)?);
    assert_eq!(whole.len(), half.len());
    let (mut divided, mut replicated) = (0u64, 0u64);
    for ((name, one, split), (_, two, _)) in whole.iter().zip(&half) {
        match split {
            TpSplit::Replicated => {
                assert_eq!(one, two, "{name} is whole on every rank");
                replicated += two;
            }
            TpSplit::Rows | TpSplit::Cols => {
                assert_eq!(one, &(2 * two), "{name} halves");
                divided += two;
            }
            other => panic!("{name}: unexpected split {other:?}"),
        }
    }
    // The tensors named in the cut of the layer: heads divide the four attention projections and
    // the two up-projections.
    for name in ["q_b_proj", "o_proj", "kv_b_proj_uk", "kv_b_proj_uv"] {
        assert!(
            whole
                .iter()
                .any(|(n, _, s)| n.contains(name) && *s != TpSplit::Replicated),
            "{name} is divided by head"
        );
    }
    for name in ["q_a_proj", "kv_a_proj_with_mqa", "indexer.wq_b"] {
        assert!(
            whole
                .iter()
                .any(|(n, _, s)| n.contains(name) && *s == TpSplit::Replicated),
            "{name} is whole on every rank"
        );
    }
    eprintln!(
        "one MLA layer per rank at width 2: divided by head {divided} B, whole {replicated} B; at either width: KV {} B per block of {BLOCK_SIZE} tokens, indexer ring {} B per slot with 5 speculative tokens",
        mla_kv_bytes_per_block(&cfg, BLOCK_SIZE as usize),
        mla_slot_bytes(&cfg, 5)
    );
    Ok(())
}
