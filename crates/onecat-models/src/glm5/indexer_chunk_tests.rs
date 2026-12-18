// SPDX-License-Identifier: Apache-2.0
// GPU test of the chunked pool selection of the GLM-5.3-Flash indexer: scoring the rows in
// several passes through a small score buffer selects exactly what one pass over all rows does.
//
// Runs only when `GLM5_TEST_GPU` names a device. The second test checks the capacity of the owned-block
// lists against the batch.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, Session};

use super::indexer::pick_topk;
use super::test_support::{Lcg, download, random_f16, upload};
use super::{
    Glm5Exec, Glm5IndexerBatch, Glm5IndexerCache, Glm5IndexerScratch, Glm5IndexerSpec,
    Glm5Workspace,
};
use onecat_plan::{
    GLM_INDEXER_SCORE_BYTES, glm_indexer_owned, glm_kv_scale_bytes, glm_kv_value_bytes,
};

const BLOCK_SIZE: i32 = 64;
const MAX_BLOCKS: i32 = 16;
const MAX_CONTEXT: i32 = BLOCK_SIZE * MAX_BLOCKS;
const SPEC: Glm5IndexerSpec = Glm5IndexerSpec {
    hidden_size: 4096,
    q_lora_rank: 1536,
    num_heads: 32,
    head_dim: 128,
    topk: 64,
    pool: 4,
};

/// Rows `pick_topk` selects for the batch below with a score buffer of `budget_bytes`.
fn select_rows(sess: &Session, budget_bytes: u64) -> Result<(i32, Vec<i32>)> {
    let stream = sess.compute_stream();
    let heads = SPEC.num_heads as usize;
    let dim = SPEC.head_dim as usize;
    // Two sequences deep into their contexts, rows of both interleaved at the seam.
    let (mut sequences, mut positions) = (Vec::new(), Vec::new());
    for pos in 300..320 {
        sequences.push(0i32);
        positions.push(pos);
    }
    for pos in 700..717 {
        sequences.push(1i32);
        positions.push(pos);
    }
    let tokens = sequences.len();

    let scratch = Glm5IndexerScratch::with_scores_budget(
        sess,
        &SPEC,
        tokens as i32,
        MAX_CONTEXT,
        budget_bytes,
        glm_indexer_owned(2, MAX_CONTEXT as usize, BLOCK_SIZE as usize),
    )?;
    let blocks = 2 * MAX_BLOCKS;
    let cache = Glm5IndexerCache::new(sess, &SPEC, BLOCK_SIZE, blocks, 2, 16, stream)?;
    let mut rng = Lcg(0x5eed_1234_abcd_0001);
    let fill = |dst: DeviceMutPtr, host: &[u16]| ops_mem::memcpy_h2d_slice_async(dst, host, stream);
    let pools = blocks as usize * SPEC.pools_per_block(BLOCK_SIZE);
    let codes: Vec<u8> = (0..glm_kv_value_bytes(pools, dim))
        .map(|_| rng.next() as u8)
        .collect();
    ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&cache.pools), &codes, stream)?;
    let scales: Vec<f32> = (0..glm_kv_scale_bytes(pools, dim) / 4)
        .map(|_| (rng.unit() + 0.6) / 127.0)
        .collect();
    ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&cache.pool_scales), &scales, stream)?;
    fill(
        scratch.q_rotated.mut_ptr(),
        &random_f16(&mut rng, tokens * heads * dim),
    )?;
    let head_weights: Vec<f32> = (0..tokens * heads).map(|_| rng.unit() + 0.6).collect();
    ops_mem::memcpy_h2d_slice_async(scratch.weights.mut_ptr(), &head_weights, stream)?;

    // Physical blocks of the second sequence in reverse order.
    let table: Vec<i32> = (0..MAX_BLOCKS).chain((MAX_BLOCKS..blocks).rev()).collect();
    let block_table = upload(sess, &table)?;
    let state_slots = upload(sess, &[0i32, 1])?;
    // The uploads must outlive the asynchronous kernels (a temporary would free them under them).
    let d_token_to_seq = upload(sess, &sequences)?;
    let d_positions = upload(sess, &positions)?;
    let batch = Glm5IndexerBatch {
        block_table: DevicePtr::from_buf(&block_table),
        state_slots: DevicePtr::from_buf(&state_slots),
        token_to_seq: DevicePtr::from_buf(&d_token_to_seq),
        positions: DevicePtr::from_buf(&d_positions),
        num_seqs: 2,
        num_tokens: tokens as i32,
        max_blocks_per_seq: MAX_BLOCKS,
    };
    let workspace = Glm5Workspace::new(sess)?;
    let exec = Glm5Exec {
        sess,
        workspace: &workspace,
        stream,
    };
    pick_topk(&exec, &SPEC, &scratch, &cache, &batch)?;
    let rows = download::<i32>(sess, &scratch.topk, tokens * SPEC.row_width() as usize)?;
    Ok((scratch.score_rows, rows))
}

#[test]
fn chunked_selection_equals_one_pass() -> Result<()> {
    let Some(device) = std::env::var("GLM5_TEST_GPU")
        .ok()
        .map(|v| v.parse::<i32>().expect("GLM5_TEST_GPU"))
    else {
        return Ok(());
    };
    let sess = Session::new(device)?;
    sess.bind_thread()?;
    let max_pools = (MAX_CONTEXT / SPEC.pool) as u64;
    let (whole_rows, whole) = select_rows(&sess, u64::MAX / 2)?;
    // Five rows per pass: 37 tokens take eight passes, the last one with two rows.
    let (chunk_rows, chunked) = select_rows(&sess, 5 * max_pools * GLM_INDEXER_SCORE_BYTES as u64)?;
    assert_eq!((whole_rows, chunk_rows), (37, 5));
    assert!(
        whole.iter().any(|&p| p >= 0),
        "the single pass selected nothing"
    );
    assert_eq!(chunked, whole, "chunked selection differs from one pass");
    println!("chunked selection: 8 passes of {chunk_rows} rows equal one pass over {whole_rows}");
    Ok(())
}

/// The owned-block lists have the capacity the scratch was sized for (`glm_indexer_owned`): a batch
/// with more sequences or a wider block table than that would make the scorer write past them,
/// so `select` refuses it before any kernel runs. The pointers are never read.
#[test]
fn scratch_refuses_a_batch_beyond_its_owned_block_lists() -> Result<()> {
    let Some(device) = std::env::var("GLM5_TEST_GPU")
        .ok()
        .map(|v| v.parse::<i32>().expect("GLM5_TEST_GPU"))
    else {
        return Ok(());
    };
    let sess = Session::new(device)?;
    sess.bind_thread()?;
    let (max_tokens, max_seqs) = (8, 2);
    let owned = glm_indexer_owned(max_seqs, MAX_CONTEXT as usize, BLOCK_SIZE as usize);
    let scratch = Glm5IndexerScratch::new(&sess, &SPEC, max_tokens, MAX_CONTEXT, owned)?;
    let batch = |num_tokens: i32, num_seqs: i32, max_blocks_per_seq: i32| Glm5IndexerBatch {
        block_table: DevicePtr::null(),
        state_slots: DevicePtr::null(),
        token_to_seq: DevicePtr::null(),
        positions: DevicePtr::null(),
        num_seqs,
        num_tokens,
        max_blocks_per_seq,
    };
    let blocks = owned.blocks_per_seq as i32;
    scratch.check_batch(&batch(max_tokens, max_seqs as i32, blocks))?;
    let too_many_tokens = scratch
        .check_batch(&batch(max_tokens + 1, 1, 1))
        .unwrap_err();
    assert!(
        too_many_tokens.to_string().contains("tokens"),
        "{too_many_tokens}"
    );
    let too_many_seqs = scratch
        .check_batch(&batch(1, max_seqs as i32 + 1, 1))
        .unwrap_err();
    assert!(
        too_many_seqs.to_string().contains("sequences"),
        "{too_many_seqs}"
    );
    let too_wide = scratch.check_batch(&batch(1, 1, blocks + 1)).unwrap_err();
    assert!(too_wide.to_string().contains("block tables"), "{too_wide}");
    Ok(())
}
