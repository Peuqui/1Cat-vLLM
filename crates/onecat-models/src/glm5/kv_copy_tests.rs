// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Tests of the block copies of the GLM KV caches: the pair list (host) and the four byte ranges
// of an MLA layer on a card (`GLM5_TEST_GPU`, default 0; the GPU test is `#[ignore]`d).

use anyhow::Result;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, mem as ops_mem};
use onecat_plan::fixtures::glm_config;
use onecat_plan::{indexer_ring_tokens, mla_kv_bytes_per_block};

use super::kv_copy::{BlockPairs, KvCopyBuffers};
use super::test_support::{Lcg, download, session, whole_stage};
use super::{Glm5MlaCache, Glm5MlaSpec};

const BLOCK_SIZE: i32 = 16;
/// More pairs than one upload carries, so the chunking runs.
const NUM_BLOCKS: i32 = 640;
const PAIRS: i32 = 300;

#[test]
fn pairs_that_copy_a_block_onto_itself_are_dropped() {
    let pairs = BlockPairs::checked(&[3, 5, 7], &[3, 6, 7], 10).unwrap();
    assert_eq!(pairs.src, [5]);
    assert_eq!(pairs.dst, [6]);
    assert!(BlockPairs::checked(&[4], &[4], 10).unwrap().is_empty());
}

#[test]
fn a_block_outside_the_cache_is_an_error() {
    for (src, dst) in [(10, 1), (1, 10), (-1, 1), (1, -1)] {
        let err = BlockPairs::checked(&[src], &[dst], 10).unwrap_err();
        assert!(err.to_string().contains("outside the 10 blocks"), "{err}");
    }
}

#[test]
fn source_and_destination_lists_must_have_the_same_length() {
    let err = BlockPairs::checked(&[1, 2], &[3], 10).unwrap_err();
    assert!(err.to_string().contains("2 source blocks for 1"), "{err}");
}

/// The four byte ranges of one block add up to the bytes the planner budgets per block, so a
/// per-block buffer added to the cache without a copy turns this red.
#[test]
#[ignore = "needs a card: GLM5_TEST_GPU (default 0)"]
fn the_copied_ranges_cover_the_planned_block_bytes() -> Result<()> {
    let cfg = glm_config()?;
    let spec = Glm5MlaSpec::from_model_config(&cfg, &whole_stage(&cfg)?);
    let sess = session()?;
    let cache = Glm5MlaCache::new(
        &sess,
        &spec,
        BLOCK_SIZE,
        4,
        2,
        indexer_ring_tokens(&cfg, 0) as i32,
        sess.compute_stream(),
    )?;
    let copied = cache.latent_block_bytes
        + cache.latent_scale_block_bytes
        + cache.indexer.pool_block_bytes
        + cache.indexer.pool_scale_block_bytes;
    assert_eq!(
        copied as u64,
        mla_kv_bytes_per_block(&cfg, BLOCK_SIZE as usize)
    );
    Ok(())
}

fn fill(sess: &onecat_ops::Session, buffer: &DeviceBuffer, rng: &mut Lcg) -> Result<Vec<u8>> {
    let bytes: Vec<u8> = (0..buffer.len()).map(|_| rng.next() as u8).collect();
    ops_mem::memcpy_h2d_slice_async(
        DeviceMutPtr::from_buf(buffer),
        &bytes,
        sess.compute_stream(),
    )?;
    Ok(bytes)
}

/// Every byte range of a block follows the copy: the destination holds the source's bytes, every
/// other block keeps its own, with more pairs than one upload carries.
#[test]
#[ignore = "needs a card: GLM5_TEST_GPU (default 0)"]
fn copied_blocks_hold_the_source_bytes_in_every_range() -> Result<()> {
    let cfg = glm_config()?;
    let spec = Glm5MlaSpec::from_model_config(&cfg, &whole_stage(&cfg)?);
    let sess = session()?;
    let stream = sess.compute_stream();
    let cache = Glm5MlaCache::new(
        &sess,
        &spec,
        BLOCK_SIZE,
        NUM_BLOCKS,
        2,
        indexer_ring_tokens(&cfg, 0) as i32,
        stream,
    )?;
    let mut rng = Lcg(7);
    let ranges: [(&DeviceBuffer, usize); 4] = [
        (&cache.latent, cache.latent_block_bytes),
        (&cache.latent_scales, cache.latent_scale_block_bytes),
        (&cache.indexer.pools, cache.indexer.pool_block_bytes),
        (
            &cache.indexer.pool_scales,
            cache.indexer.pool_scale_block_bytes,
        ),
    ];
    let before: Vec<Vec<u8>> = ranges
        .iter()
        .map(|(buffer, _)| fill(&sess, buffer, &mut rng))
        .collect::<Result<_>>()?;

    // Sources are the first PAIRS blocks, destinations the last PAIRS blocks in reverse order.
    let src: Vec<i32> = (0..PAIRS).collect();
    let dst: Vec<i32> = (0..PAIRS).map(|i| NUM_BLOCKS - 1 - i).collect();
    let buffers = KvCopyBuffers::alloc(&sess, stream)?;
    let pairs = BlockPairs::checked(&src, &dst, NUM_BLOCKS)?;
    buffers.for_each_chunk(&pairs, stream, |chunk| cache.copy_blocks(chunk, stream))?;

    for ((buffer, bytes_per_block), original) in ranges.iter().zip(&before) {
        let after: Vec<u8> = download(&sess, DevicePtr::from_buf(buffer), buffer.len())?;
        let mut expected = original.clone();
        for (&s, &d) in src.iter().zip(&dst) {
            let (s, d) = (s as usize * bytes_per_block, d as usize * bytes_per_block);
            expected[d..d + bytes_per_block].copy_from_slice(&original[s..s + bytes_per_block]);
        }
        assert!(after == expected, "a block range differs after the copy");
    }
    Ok(())
}
