// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GPU tests of speculative verify with real GLM-5.3-Flash weights: rejected draft tokens leave no
// trace in the KDA block (replay, `spec_state.rs`) nor in the MLA block (caches addressed by
// position, no rollback at all).
//
// Two sequences run side by side with the same context and the same accepted tokens; only their
// rejected drafts differ. Every round verifies 7 tokens, crossing a latent-cache page (16 tokens)
// and several pooled-key boundaries (pool 4, ring 12 = `indexer_ring_tokens` with 6 drafts). The
// rows of the kept tokens, the state after the last round and a final probe round must be the
// same bits in both sequences. The GEMMs compute every row on its own, so equal inputs give equal
// rows within one call.
//
// Environment: `GLM_CHECKPOINT_DIR` and `GLM5_TEST_TP_PACKS_DIR` (the stage packs for one and for
// two cards, made on demand); the tests are `#[ignore]`d: they need the checkpoint.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::ssm::KdaChunkCount;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr};
use onecat_plan::{GlmTpDims, ModelConfig, glm_indexer_owned, indexer_ring_tokens};

use super::test_support::{
    Lcg, activations, checkpoint, download, kda_state, load_rank_pack, random_f16, session,
    tp_pack, upload,
};
use super::{
    Glm5Exec, Glm5KdaBatch, Glm5KdaLayer, Glm5KdaReplay, Glm5KdaScratch, Glm5KdaSpec, Glm5MlaBatch,
    Glm5MlaCache, Glm5MlaLayer, Glm5MlaScratch, Glm5MlaSpec, Glm5Workspace, KdaReplayRows,
};

const CONTEXT: usize = 13;
const VERIFY: usize = 7;
/// Accept index per round (`accept + 1` tokens stay); the last round keeps all and probes.
const ACCEPT: [usize; 5] = [2, 4, 0, 5, 6];
/// The two sequences' state slots; slot 1 stays unused.
const SLOTS: [i32; 2] = [0, 2];
const MAX_TOKENS: usize = 2 * CONTEXT;

/// Hidden rows of both sequences: the same context and kept tokens, different rejected drafts.
struct Inputs {
    hidden: usize,
    shared: Vec<u16>,
    rejected: [Vec<u16>; 2],
}

impl Inputs {
    fn new(hidden: usize) -> Self {
        let total = CONTEXT + ACCEPT.len() * VERIFY;
        let mut rng = Lcg(0x7e57_0f5e_9000_0001);
        let rejected = [0, 1].map(|_| {
            random_f16(&mut rng, total * hidden)
                .into_iter()
                .map(|bits| bits.wrapping_add(0x0800))
                .collect()
        });
        Self {
            hidden,
            shared: activations(total, hidden),
            rejected,
        }
    }

    /// Input row `index` of sequence `seq`: the shared one if the token is kept, else its own draft.
    fn row(&self, seq: usize, index: usize, kept: bool) -> &[u16] {
        let source = if kept {
            &self.shared
        } else {
            &self.rejected[seq]
        };
        &source[index * self.hidden..][..self.hidden]
    }

    /// The step's rows from input row `first` on: the context (`accept` None) or a verify round
    /// that keeps tokens `0..=accept`, sequence 0 first.
    fn step(&self, first: usize, count: usize, accept: Option<usize>) -> Vec<u16> {
        let mut rows = Vec::with_capacity(2 * count * self.hidden);
        for seq in 0..2 {
            for i in 0..count {
                let kept = accept.is_none_or(|a| i <= a);
                rows.extend_from_slice(self.row(seq, first + i, kept));
            }
        }
        rows
    }
}

/// Rows `[2 * count, hidden]` FP16 of one step: sequence 0 first.
fn split_rows(out: &[u16], hidden: usize, count: usize) -> [&[u16]; 2] {
    [
        &out[..count * hidden],
        &out[count * hidden..2 * count * hidden],
    ]
}

/// Asserts the kept rows of both sequences are equal and, unless all are kept, that a rejected row
/// differs (so the drafts really differ).
fn check_round(out: &[u16], hidden: usize, accept: usize, what: &str) {
    let [a, b] = split_rows(out, hidden, VERIFY);
    for i in 0..VERIFY {
        let (ra, rb) = (&a[i * hidden..][..hidden], &b[i * hidden..][..hidden]);
        if i <= accept {
            assert_eq!(
                ra, rb,
                "{what}: kept token {i} differs between the sequences"
            );
        }
    }
    if accept + 1 < VERIFY {
        let tail = (accept + 1) * hidden;
        assert_ne!(
            a[tail..],
            b[tail..],
            "{what}: the rejected drafts do not differ"
        );
    }
}

/// Outputs per round and the final state of both slots.
type KdaRun = (Vec<Vec<u16>>, [Vec<u8>; 2]);

/// Runs the context and the verify rounds through the KDA block of layer 0 of rank `rank` of a
/// stage of `width` cards; `replay` false runs the verify steps as plain steps, which keep the
/// rejected drafts in the state. Returns the outputs per round and the final state of both slots.
fn run_kda(replay: bool, width: usize, rank: usize) -> Result<KdaRun> {
    let checkpoint = checkpoint()?;
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let spec = Glm5KdaSpec::from_model_config(&cfg, &GlmTpDims::new(&cfg, width)?);
    let sess = session()?;
    let stream = sess.compute_stream();
    let pack_dir = tp_pack(&checkpoint, "1,1,43", 0, width)?;
    let arena = load_rank_pack(&sess, None, &pack_dir, rank, width)?;
    let layer = Glm5KdaLayer::resolve(&arena, &spec, 0)?;
    let scratch = Glm5KdaScratch::new(&sess, &spec, MAX_TOKENS as i32)?;
    let workspace = Glm5Workspace::new(&sess)?;
    let exec = Glm5Exec {
        sess: &sess,
        workspace: &workspace,
        stream,
    };
    let (pool, mut state) = kda_state(&sess, &spec, 3, stream)?;
    let mut recordings = Glm5KdaReplay::new(
        &sess,
        &spec,
        1,
        pool.phys_total_slots,
        VERIFY as i32,
        SLOTS.len(),
        stream,
    )?;
    state.set_replay(recordings.layer(0)?);
    let inputs = Inputs::new(spec.hidden_size as usize);
    let hidden = inputs.hidden;
    let slots = upload(&sess, &SLOTS)?;

    let step =
        |rows: &[u16], count: usize, replay_rows: Option<KdaReplayRows>| -> Result<Vec<u16>> {
            let x = upload(&sess, rows)?;
            let offsets = upload(&sess, &[0, count as i32, 2 * count as i32])?;
            let out = sess.alloc_buffer(2 * count * hidden * 2)?;
            let batch = Glm5KdaBatch {
                state_slots: DevicePtr::from_buf(&slots),
                query_start_loc: DevicePtr::from_buf(&offsets),
                num_seqs: 2,
                num_tokens: 2 * count as i32,
                // Steps of at most `CONTEXT` tokens a sequence: below one chunk.
                chunks: KdaChunkCount::default(),
                replay: replay_rows,
            };
            layer.forward(
                &exec,
                &scratch,
                &state,
                &batch,
                DevicePtr::from_buf(&x),
                DeviceMutPtr::from_buf(&out),
            )?;
            download(&sess, DevicePtr::from_buf(&out), 2 * count * hidden)
        };

    step(&inputs.step(0, CONTEXT, None), CONTEXT, None)?;
    let mut outputs = Vec::new();
    for (round, &accept) in ACCEPT.iter().enumerate() {
        let rows = replay
            .then(|| recordings.begin_verify(&SLOTS, VERIFY as i32, stream))
            .transpose()?;
        let first = CONTEXT + round * VERIFY;
        outputs.push(step(
            &inputs.step(first, VERIFY, Some(accept)),
            VERIFY,
            rows,
        )?);
        if replay {
            recordings.commit(&SLOTS, &[accept as i32; 2])?;
        }
    }
    if let Some(rows) = recordings.begin_flush(&SLOTS, stream)? {
        let offsets = upload(&sess, &[0i32; 3])?;
        layer.flush_replay(
            &sess,
            &scratch,
            &state,
            &Glm5KdaBatch {
                state_slots: DevicePtr::from_buf(&slots),
                query_start_loc: DevicePtr::from_buf(&offsets),
                num_seqs: 2,
                num_tokens: 0,
                chunks: KdaChunkCount::default(),
                replay: Some(rows),
            },
            stream,
        )?;
    }
    ops_mem::stream_sync(stream)?;
    let read_slot = |buf: &DeviceBuffer, slot: i32| -> Result<Vec<u8>> {
        let bytes = buf.len() / pool.phys_total_slots;
        download(
            &sess,
            DevicePtr::from_buf_offset(buf, slot as usize * bytes),
            bytes,
        )
    };
    let layer_state = &pool.layers[0];
    let states = SLOTS.map(|slot| -> Result<Vec<u8>> {
        let mut bytes = read_slot(&layer_state.conv_state, slot)?;
        bytes.extend(read_slot(&layer_state.ssm_state, slot)?);
        Ok(bytes)
    });
    let [a, b] = states;
    Ok((outputs, [a?, b?]))
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the GLM-5.3-Flash checkpoint and its stage 0 pack (1,1,43, made on demand)"]
fn kda_block_verify_leaves_no_trace_of_rejected_drafts() -> Result<()> {
    check_replay_of_rank(1, 0)
}

/// The same check on each rank of a stage of two cards: a rank replays its own heads and channels,
/// so rejected drafts must leave no trace in the state of either slice.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the GLM-5.3-Flash checkpoint and its stage 0 pack (1,1,43, made on demand for one and two cards)"]
fn kda_block_of_every_rank_of_two_cards_verify_leaves_no_trace_of_rejected_drafts() -> Result<()> {
    for rank in 0..2 {
        check_replay_of_rank(2, rank)?;
    }
    Ok(())
}

fn check_replay_of_rank(width: usize, rank: usize) -> Result<()> {
    let (outputs, [state_a, state_b]) = run_kda(true, width, rank)?;
    let hidden = outputs[0].len() / (2 * VERIFY);
    for (round, (out, &accept)) in outputs.iter().zip(&ACCEPT).enumerate() {
        check_round(
            out,
            hidden,
            accept,
            &format!("KDA rank {rank} of {width}, round {round}"),
        );
    }
    assert!(
        state_a == state_b,
        "KDA state of rank {rank} of {width} after the flush differs between the sequences"
    );
    Ok(())
}

/// The check fails without the replay: plain verify steps keep the rejected drafts in the state.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the GLM-5.3-Flash checkpoint and its stage 0 pack (1,1,43, made on demand)"]
fn kda_block_without_replay_keeps_rejected_drafts() -> Result<()> {
    let (outputs, [state_a, state_b]) = run_kda(false, 1, 0)?;
    let hidden = outputs[0].len() / (2 * VERIFY);
    let [a, b] = split_rows(&outputs[1], hidden, VERIFY);
    assert_ne!(
        a[..hidden],
        b[..hidden],
        "round 1 must see round 0's rejected drafts"
    );
    assert!(state_a != state_b);
    Ok(())
}

/// The MLA block needs no rollback: the next step overwrites the latent rows, pooled keys and ring
/// entries of rejected drafts before any query reads them. The indexer keeps 4 pools (16 tokens)
/// so that the selection depends on the pooled keys.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the GLM-5.3-Flash checkpoint and its stage 1 pack (3,1,41, made on demand)"]
fn mla_block_verify_leaves_no_trace_of_rejected_drafts() -> Result<()> {
    check_mla_rollback_of_rank(1, 0)
}

/// Every rank of a stage of two cards keeps the whole caches and the indexer, so each rank leaves
/// no trace of its rejected drafts either.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_TP_PACKS_DIR: the GLM-5.3-Flash checkpoint and its stage 1 packs for one and two cards (3,1,41, made on demand)"]
fn mla_block_of_every_rank_of_two_cards_verify_leaves_no_trace_of_rejected_drafts() -> Result<()> {
    for rank in 0..2 {
        check_mla_rollback_of_rank(2, rank)?;
    }
    Ok(())
}

fn check_mla_rollback_of_rank(width: usize, rank: usize) -> Result<()> {
    let checkpoint = checkpoint()?;
    const BLOCK_SIZE: i32 = 16;
    const BLOCKS_PER_SEQ: i32 = 4;
    /// Sequence 0 on blocks 5, 2, 7, 0; sequence 1 on 3, 6, 1, 4.
    const BLOCK_TABLE: [i32; 8] = [5, 2, 7, 0, 3, 6, 1, 4];
    let cfg = ModelConfig::from_model_dir(&checkpoint)?;
    let mut spec = Glm5MlaSpec::from_model_config(&cfg, &GlmTpDims::new(&cfg, width)?);
    spec.indexer.topk = 4 * spec.indexer.pool;
    let sess = session()?;
    let stream = sess.compute_stream();
    let pack_dir = tp_pack(&checkpoint, "3,1,41", 1, width)?;
    let arena = load_rank_pack(&sess, None, &pack_dir, rank, width)?;
    let layer = Glm5MlaLayer::resolve(&arena, &spec, 3)?;
    let max_context = (CONTEXT + ACCEPT.len() * VERIFY) as i32;
    let scratch = Glm5MlaScratch::new(
        &sess,
        &spec,
        MAX_TOKENS as i32,
        max_context,
        glm_indexer_owned(2, max_context as usize, BLOCK_SIZE as usize),
    )?;
    let workspace = Glm5Workspace::new(&sess)?;
    let ring = indexer_ring_tokens(&cfg, VERIFY - 1) as i32;
    assert_eq!(ring, 12);
    let cache = Glm5MlaCache::new(
        &sess,
        &spec,
        BLOCK_SIZE,
        BLOCK_TABLE.len() as i32,
        SLOTS[1] + 1,
        ring,
        stream,
    )?;
    let exec = Glm5Exec {
        sess: &sess,
        workspace: &workspace,
        stream,
    };
    let inputs = Inputs::new(spec.hidden_size as usize);
    let hidden = inputs.hidden;
    let (block_table, slots) = (upload(&sess, &BLOCK_TABLE)?, upload(&sess, &SLOTS)?);
    let step = |rows: &[u16], first: usize, count: usize| -> Result<Vec<u16>> {
        let x = upload(&sess, rows)?;
        let sequences: Vec<i32> = (0..2 * count).map(|t| (t / count) as i32).collect();
        let positions: Vec<i32> = (0..2 * count).map(|t| (first + t % count) as i32).collect();
        let (d_sequences, d_positions) = (upload(&sess, &sequences)?, upload(&sess, &positions)?);
        let out = sess.alloc_buffer(2 * count * hidden * 2)?;
        layer.forward(
            &exec,
            &scratch,
            &cache,
            &Glm5MlaBatch {
                block_table: DevicePtr::from_buf(&block_table),
                state_slots: DevicePtr::from_buf(&slots),
                token_to_seq: DevicePtr::from_buf(&d_sequences),
                positions: DevicePtr::from_buf(&d_positions),
                num_seqs: 2,
                num_tokens: 2 * count as i32,
                max_blocks_per_seq: BLOCKS_PER_SEQ,
            },
            DevicePtr::from_buf(&x),
            DeviceMutPtr::from_buf(&out),
            None,
        )?;
        download(&sess, DevicePtr::from_buf(&out), 2 * count * hidden)
    };

    step(&inputs.step(0, CONTEXT, None), 0, CONTEXT)?;
    // A verify starts after the kept tokens of the last one: the positions of its rejected drafts
    // are written again.
    let mut first = CONTEXT;
    for (round, &accept) in ACCEPT.iter().enumerate() {
        let rows = inputs.step(CONTEXT + round * VERIFY, VERIFY, Some(accept));
        let out = step(&rows, first, VERIFY)?;
        check_round(&out, hidden, accept, &format!("MLA round {round}"));
        first += accept + 1;
    }
    assert!(
        first > 2 * BLOCK_SIZE as usize,
        "the rounds cross two cache pages"
    );
    Ok(())
}
