// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Streams a `.1cw` payload to its destinations: balanced pread + PinnedRing H2D
// into the VRAM arena, and direct pread into the mapped host buffers of host-resident tensors.

use std::fs::File;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, MappedHostBuffer, PinnedRing, Session, stream_sync};

use crate::format::OnecwHeader;
use crate::host_resident::Segment;
use crate::loader::LoadOptions;
use crate::loader_io::{advise_dontneed, advise_sequential, pread_parallel};

/// Page-cache policy of one load: which payload bytes are dropped from the cache after reading.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EvictPolicy {
    /// Low-RAM host or container: drop every chunk right after it is read.
    pub low_ram: bool,
    /// Host-resident PLE tables need the RAM: drop only the payload tail past `retain_bytes`.
    pub ple_evict: bool,
    pub retain_bytes: usize,
}

impl EvictPolicy {
    /// Drops `[file_rel, file_rel + len)` of the payload from the page cache as the policy says.
    fn evict_range(&self, file: &File, header: &OnecwHeader, file_rel: usize, len: usize) {
        if self.low_ram {
            advise_dontneed(file, header.data_offset + file_rel as u64, len as u64);
        } else if self.ple_evict && file_rel + len > self.retain_bytes {
            let start = file_rel.max(self.retain_bytes);
            advise_dontneed(
                file,
                header.data_offset + start as u64,
                (file_rel + len - start) as u64,
            );
        }
    }
}

/// Reads the whole payload: `Segment::Arena` stretches through a pinned ring into `arena`,
/// `Segment::Host` stretches straight into `host`. Returns the payload bytes dropped from the page
/// cache once the pass is over.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stream_payload(
    sess: &Session,
    file: &File,
    header: &OnecwHeader,
    segments: &[Segment],
    arena: &DeviceBuffer,
    host: &[MappedHostBuffer],
    opts: &LoadOptions,
    policy: EvictPolicy,
) -> Result<u64> {
    let payload_bytes = header.data_bytes as usize;
    if payload_bytes == 0 {
        return Ok(0);
    }
    if !policy.low_ram {
        // Aggressive kernel readahead for the sequential pass; with `ple_evict` only the
        // over-budget tail is dropped so resident PLE/Engram tables keep their RAM headroom.
        advise_sequential(file, header.data_offset, payload_bytes as u64);
    }
    let chunk_bytes = opts.chunk_bytes.max(1024 * 1024);
    let ring = PinnedRing::new(sess, opts.ring_slots.max(2), chunk_bytes)?;
    let copy_stream = sess.copy_stream();
    let n_threads = opts.loader_threads.clamp(1, 32);

    for segment in segments {
        match *segment {
            Segment::Arena {
                file_rel,
                len,
                arena_offset,
            } => {
                let mut done = 0usize;
                while done < len {
                    let this_len = (len - done).min(chunk_bytes);
                    let rel = file_rel + done;
                    let (slot_idx, host_ptr) = ring.acquire()?;
                    pread_parallel(
                        file,
                        host_ptr,
                        header.data_offset + rel as u64,
                        this_len,
                        n_threads,
                    )?;
                    policy.evict_range(file, header, rel, this_len);
                    let dst = DeviceMutPtr::from_buf_offset(arena, arena_offset + done);
                    ops_mem::pinned_ring_submit_h2d(&ring, slot_idx, dst, this_len, copy_stream)?;
                    done += this_len;
                }
            }
            Segment::Host {
                file_rel,
                len,
                host_index,
            } => {
                pread_parallel(
                    file,
                    host[host_index].host_mut_ptr(),
                    header.data_offset + file_rel as u64,
                    len,
                    n_threads,
                )?;
                policy.evict_range(file, header, file_rel, len);
            }
        }
    }
    ring.sync_all()?;
    stream_sync(copy_stream)?;
    Ok(final_evict(file, header, policy, payload_bytes))
}

/// Drops what the per-chunk hints left in the cache and reports the dropped payload bytes.
fn final_evict(
    file: &File,
    header: &OnecwHeader,
    policy: EvictPolicy,
    payload_bytes: usize,
) -> u64 {
    if policy.low_ram {
        return payload_bytes as u64;
    }
    if !policy.ple_evict {
        return 0;
    }
    if policy.retain_bytes == 0 {
        ops_mem::fadvise_dontneed(file, 0, 0);
        return payload_bytes as u64;
    }
    let tail_off = header
        .data_offset
        .saturating_add(policy.retain_bytes as u64);
    ops_mem::fadvise_dontneed(file, tail_off as i64, 0);
    (payload_bytes - policy.retain_bytes) as u64
}
