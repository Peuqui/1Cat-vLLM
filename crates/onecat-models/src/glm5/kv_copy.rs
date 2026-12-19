// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Block copies of the GLM KV caches. A speculative verify that crosses a block
// boundary before the scheduler has allocated the next block writes into a reserved staging block;
// once the real block exists the engine asks every stage to copy `staging -> real`. A block of an
// MLA layer is four byte ranges: the INT8 latent rows, their FP32 scales, the pooled indexer keys
// and their scales. Nothing else is per block: the KDA state and the indexer ring belong to the
// sequence slot, and the drafter pages its own ring.

use anyhow::{Result, bail, ensure};
use onecat_ops::mla::{self as ops_mla, KvBlockCopyBytesArgs};
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};

/// The kernel's DCP arguments for a cache without DCP: one rank, no dummy block.
const NO_DCP: i32 = 1;
const NO_DUMMY_BLOCK: i32 = -1;

/// Block pairs one upload carries; longer lists go in several chunks.
const PAIRS_PER_UPLOAD: usize = 256;

/// One byte range of a block, per layer: the buffer and the bytes of one block in it.
pub(super) struct BlockBytes<'a> {
    pub(super) buffer: &'a DeviceBuffer,
    pub(super) bytes_per_block: usize,
}

/// Device copy of `src[i] -> dst[i]` for every pair of `pairs`, over one byte range.
pub(super) fn copy_block_bytes(
    range: &BlockBytes<'_>,
    pairs: &DevicePairs,
    stream: OnecatStream,
) -> Result<()> {
    ops_mla::kv_block_copy_bytes(
        &KvBlockCopyBytesArgs {
            cache_bytes: DeviceMutPtr::from_buf(range.buffer),
            src_vblocks: pairs.src,
            dst_vblocks: pairs.dst,
            num_pairs: pairs.count,
            bytes_per_block: i32::try_from(range.bytes_per_block)?,
            dcp_size: NO_DCP,
            dcp_rank: 0,
            virtual_dummy_block: NO_DUMMY_BLOCK,
            phys_dummy_block: NO_DUMMY_BLOCK,
        },
        stream,
    )
}

/// Block pairs on the device.
#[derive(Clone, Copy)]
pub(super) struct DevicePairs {
    src: DevicePtr,
    dst: DevicePtr,
    count: i32,
}

/// The device lists the copies read their block ids from.
pub(super) struct KvCopyBuffers {
    src: DeviceBuffer,
    dst: DeviceBuffer,
}

impl KvCopyBuffers {
    pub(super) fn alloc(sess: &Session, stream: OnecatStream) -> Result<Self> {
        let bytes = PAIRS_PER_UPLOAD * std::mem::size_of::<i32>();
        Ok(Self {
            src: sess.alloc_zeroed(bytes, stream)?,
            dst: sess.alloc_zeroed(bytes, stream)?,
        })
    }

    /// Uploads `pairs` chunk by chunk and calls `copy` for each chunk on `stream`. The host lists
    /// are pageable memory, which the upload has consumed when it returns, and the chunks and the
    /// copies share the stream, so a later chunk may reuse the device lists at once.
    pub(super) fn for_each_chunk(
        &self,
        pairs: &BlockPairs,
        stream: OnecatStream,
        mut copy: impl FnMut(&DevicePairs) -> Result<()>,
    ) -> Result<()> {
        for (src, dst) in pairs
            .src
            .chunks(PAIRS_PER_UPLOAD)
            .zip(pairs.dst.chunks(PAIRS_PER_UPLOAD))
        {
            self.src.copy_from_host_slice(src, stream)?;
            self.dst.copy_from_host_slice(dst, stream)?;
            copy(&DevicePairs {
                src: DevicePtr::from_buf(&self.src),
                dst: DevicePtr::from_buf(&self.dst),
                count: i32::try_from(src.len())?,
            })?;
        }
        Ok(())
    }
}

/// The pairs of one request that do something: both blocks exist and differ.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct BlockPairs {
    pub(super) src: Vec<i32>,
    pub(super) dst: Vec<i32>,
}

impl BlockPairs {
    /// Checks the request against the `num_blocks` physical blocks of the cache and drops the
    /// pairs that copy a block onto itself. A block id outside the cache is a scheduler bug and
    /// would write outside the buffer, so it is an error, not a skipped pair.
    pub(super) fn checked(src: &[i32], dst: &[i32], num_blocks: i32) -> Result<Self> {
        ensure!(
            src.len() == dst.len(),
            "KV block copy: {} source blocks for {} destination blocks",
            src.len(),
            dst.len()
        );
        let mut pairs = Self {
            src: Vec::with_capacity(src.len()),
            dst: Vec::with_capacity(dst.len()),
        };
        for (&s, &d) in src.iter().zip(dst) {
            if !(0..num_blocks).contains(&s) || !(0..num_blocks).contains(&d) {
                bail!("KV block copy {s} -> {d} is outside the {num_blocks} blocks of the cache");
            }
            if s != d {
                pairs.src.push(s);
                pairs.dst.push(d);
            }
        }
        Ok(pairs)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.src.is_empty()
    }
}
