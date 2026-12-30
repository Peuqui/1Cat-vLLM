// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Streams a `.1cw` payload to its destinations: balanced pread + PinnedRing H2D
// into the VRAM arena, and direct pread into the private mapped host buffers of host-resident
// tensors; shared host tensors are read from rank 0's file.

use std::collections::HashSet;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, PinnedBuf, PinnedRing, Session, stream_sync};

use crate::format::{OnecwHeader, OnecwManifest, fnv1a_64};
use crate::host_resident::{HostResidentLayout, HostSpan, Segment};
use crate::host_shared::SharedHostTensors;
use crate::loader::{LoadOptions, WeightArena};
use crate::loader_checksum::PayloadChecks;
use crate::loader_io::{advise_dontneed, advise_sequential, pread_parallel};
use crate::loader_vision::{VisionDrop, drop_for_load, next_read};
use crate::onecw_writer::OnecwFile;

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

/// The payload stretches `ONECAT_VISION=0` leaves out (`loader_vision::drop_for_load`), in
/// positions of the payload that goes to the arena: the `Segment::Arena` stretches laid end to end.
#[derive(Debug, Clone, Default)]
pub(crate) struct SkippedRuns {
    /// Ascending `(start, end)` ranges that are not read.
    pub runs: Vec<(u64, u64)>,
    /// How far the arena offset of the payload's start moved down because skipped runs below it
    /// closed (the arena offsets of the segments were computed before the runs were dropped).
    pub base_drop: usize,
}

impl SkippedRuns {
    /// `ONECAT_VISION=0`: leaves this rank's vision runs out of `manifest`, which already
    /// describes the VRAM arena only (after the host cut), so the runs are positions in the
    /// payload that goes to the arena. With vision on nothing is skipped.
    pub(crate) fn drop_vision(
        manifest: &mut OnecwManifest,
        segments: &[Segment],
        rank: usize,
    ) -> Self {
        Self::from_drop(manifest, segments, |manifest, payload_bytes| {
            drop_for_load(manifest, payload_bytes, rank)
        })
    }

    /// `drop_vision` with the dropping itself passed in, so a test can use `loader_vision::drop_vision`
    /// without the `ONECAT_VISION` environment variable.
    fn from_drop(
        manifest: &mut OnecwManifest,
        segments: &[Segment],
        drop: impl FnOnce(&mut OnecwManifest, u64) -> VisionDrop,
    ) -> Self {
        let base_before = manifest.file_data_offset_in_arena;
        let runs = drop(manifest, arena_payload_bytes(segments)).skips;
        Self {
            runs,
            base_drop: (base_before - manifest.file_data_offset_in_arena) as usize,
        }
    }
}

/// The hash checks of the tensors this rank's payload stream reads: those the arena keeps (the
/// vision tensors a load without vision drops are gone from `arena`) and the private host-resident
/// ones, at their positions in the file (`file`, the manifest before the host cut). A shared
/// host-resident tensor is not streamed; `read_tensor_from_rank0` checks it.
pub(crate) fn payload_checks(
    file: &OnecwManifest,
    arena: &OnecwManifest,
    layout: &HostResidentLayout,
    data_bytes: u64,
    path: &Path,
) -> Result<PayloadChecks> {
    let streamed: HashSet<&str> = arena
        .tensors
        .iter()
        .map(|t| t.name.as_str())
        .chain(
            layout
                .spans()
                .iter()
                .filter(|s| !s.shared)
                .map(|s| s.name.as_str()),
        )
        .collect();
    let mut read = file.clone();
    read.tensors.retain(|t| streamed.contains(t.name.as_str()));
    PayloadChecks::new(&read, &[], data_bytes, path)
}

/// Payload bytes that go to the arena: the sum of the `Segment::Arena` stretches.
pub(crate) fn arena_payload_bytes(segments: &[Segment]) -> u64 {
    segments
        .iter()
        .map(|segment| match segment {
            Segment::Arena { len, .. } => *len as u64,
            Segment::Host { .. } => 0,
        })
        .sum()
}

/// The reads of one load, in file order: every `Segment::Arena` stretch cut into pieces of at most
/// `chunk_bytes` with the skipped runs left out and the arena offsets moved down to the arena
/// without them; `Segment::Host` stretches pass through. A skipped run may cover the end of one
/// arena stretch and the start of the next, so the read position carries over between them.
pub(crate) fn reads(
    segments: &[Segment],
    skipped: &SkippedRuns,
    chunk_bytes: usize,
) -> Vec<Segment> {
    let total = arena_payload_bytes(segments) as usize;
    let mut reads = Vec::new();
    let mut stretch_start = 0usize;
    let mut done = 0usize;
    for segment in segments {
        let Segment::Arena {
            file_rel,
            len,
            arena_offset,
        } = *segment
        else {
            reads.push(*segment);
            continue;
        };
        let stretch_end = stretch_start + len;
        while done < stretch_end {
            // A load without vision: this rank's vision runs are not read (loader_vision).
            let Some((run_len, shift)) = next_read(&mut done, &skipped.runs, total, chunk_bytes)
            else {
                continue;
            };
            let this_len = run_len.min(stretch_end - done);
            let within = done - stretch_start;
            reads.push(Segment::Arena {
                file_rel: file_rel + within,
                len: this_len,
                arena_offset: arena_offset + within - skipped.base_drop - shift as usize,
            });
            done += this_len;
        }
        stretch_start = stretch_end;
    }
    reads
}

/// Reads the whole payload: `Segment::Arena` stretches through a pinned ring into `arena`,
/// `Segment::Host` stretches straight into `host`; the vision runs in `skipped` are not read.
/// Returns the payload bytes dropped from the page cache once the pass is over, the payload bytes
/// it read, and the ring, which the caller frees (none for an empty payload).
#[allow(clippy::too_many_arguments)]
pub(crate) fn stream_payload(
    sess: &Session,
    file: &File,
    header: &OnecwHeader,
    segments: &[Segment],
    arena: &DeviceBuffer,
    host: &[Arc<PinnedBuf<u8>>],
    opts: &LoadOptions,
    policy: EvictPolicy,
    skipped: &SkippedRuns,
    mut checks: PayloadChecks,
    n_threads: usize,
) -> Result<(u64, u64, Option<PinnedRing>)> {
    let payload_bytes = header.data_bytes as usize;
    if payload_bytes == 0 {
        return Ok((0, 0, None));
    }
    if !policy.low_ram {
        // Aggressive kernel readahead for the sequential pass; with `ple_evict` only the
        // over-budget tail is dropped so resident PLE/Engram tables keep their RAM headroom.
        advise_sequential(file, header.data_offset, payload_bytes as u64);
    }
    let chunk_bytes = opts.chunk_bytes.max(1024 * 1024);
    let ring = PinnedRing::new(sess, opts.ring_slots.max(2), chunk_bytes)?;
    let copy_stream = sess.copy_stream();

    let planned = reads(segments, skipped, chunk_bytes);
    let read_bytes = planned
        .iter()
        .map(|read| match *read {
            Segment::Arena { len, .. } | Segment::Host { len, .. } => len as u64,
        })
        .sum();
    for read in planned {
        match read {
            Segment::Arena {
                file_rel,
                len,
                arena_offset,
            } => {
                let (slot_idx, host_ptr) = ring.acquire()?;
                checks.pread(
                    file,
                    host_ptr,
                    header.data_offset + file_rel as u64,
                    file_rel,
                    len,
                    n_threads,
                )?;
                policy.evict_range(file, header, file_rel, len);
                let dst = DeviceMutPtr::from_buf_offset(arena, arena_offset);
                ops_mem::pinned_ring_submit_h2d(&ring, slot_idx, dst, len, copy_stream)?;
            }
            Segment::Host {
                file_rel,
                len,
                host_index,
            } => {
                checks.pread(
                    file,
                    host[host_index].as_host_mut_ptr().as_mut_ptr() as *mut u8,
                    header.data_offset + file_rel as u64,
                    file_rel,
                    len,
                    n_threads,
                )?;
                policy.evict_range(file, header, file_rel, len);
            }
        }
    }
    checks.finish()?;
    ring.sync_all()?;
    stream_sync(copy_stream)?;
    let evicted = final_evict(file, header, policy, payload_bytes);
    Ok((evicted, read_bytes, Some(ring)))
}

/// One mapped host buffer per host-resident tensor of `layout`, in span order. A tensor every rank
/// holds alike comes from `shared`: pinned and read from rank 0's file once for all ranks of the
/// process; a private one is a fresh buffer that the payload stream fills. On a low-RAM host
/// (`low_ram`, the same policy as for the payload) the page cache of a shared tensor's range in
/// rank 0's file is dropped after it was read. Also returns the bytes this call read from rank 0's
/// file, which are none for a buffer another rank has filled.
pub(crate) fn host_buffers(
    layout: &HostResidentLayout,
    shared: &SharedHostTensors,
    pack_dir: &Path,
    n_threads: usize,
    low_ram: bool,
) -> Result<(Vec<Arc<PinnedBuf<u8>>>, u64)> {
    let mut read = 0;
    let buffers = layout
        .spans()
        .iter()
        .map(|span| {
            let nbytes = span.nbytes as usize;
            if span.shared {
                shared.get_or_fill(pack_dir, &span.name, nbytes, |buffer| {
                    let dst = buffer.as_host_mut_ptr().as_mut_ptr() as *mut u8;
                    read += span.nbytes;
                    read_tensor_from_rank0(pack_dir, span, dst, n_threads, low_ram)
                })
            } else {
                Ok(Arc::new(PinnedBuf::zeroed(nbytes)?))
            }
        })
        .collect::<Result<Vec<_>>>()
        .context("failed to prepare the mapped host buffer of a host-resident tensor")?;
    Ok((buffers, read))
}

/// Reads the `span.nbytes` bytes of a replicated tensor from rank 0's file into `dst`; rank 0's
/// file stores every replicated tensor.
pub(crate) fn read_tensor_from_rank0(
    pack_dir: &Path,
    span: &HostSpan,
    dst: *mut u8,
    n_threads: usize,
    drop_cache: bool,
) -> Result<()> {
    let path = WeightArena::rank_file_path(pack_dir, 0);
    let (file, header, manifest) = OnecwFile::read_metadata(&path)?;
    let Some(meta) = manifest.tensors.iter().find(|t| t.name == span.name) else {
        bail!(
            "host-resident tensor '{}' is not in {}",
            span.name,
            path.display()
        );
    };
    if meta.offset != span.start
        || meta.nbytes != span.nbytes
        || meta.offset < manifest.file_data_offset_in_arena
    {
        bail!(
            "rank 0's file {} does not store host-resident tensor '{}' where this rank's manifest places it",
            path.display(),
            span.name
        );
    }
    let file_offset = header.data_offset + (meta.offset - manifest.file_data_offset_in_arena);
    pread_parallel(&file, dst, file_offset, span.nbytes as usize, n_threads)?;
    if meta.fnv64 != 0 {
        // SAFETY: `pread_parallel` has just filled the `nbytes` bytes at `dst`, and nothing writes
        // to them while the slice is alive.
        let bytes = unsafe { std::slice::from_raw_parts(dst, span.nbytes as usize) };
        let got = fnv1a_64(bytes);
        if got != meta.fnv64 {
            bail!(
                "tensor '{}' of {} FNV-1a mismatch: expected {:#018x}, got {got:#018x}",
                span.name,
                path.display(),
                meta.fnv64
            );
        }
    }
    if drop_cache {
        advise_dontneed(&file, file_offset, span.nbytes);
    }
    Ok(())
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

#[cfg(test)]
#[path = "loader_stream_tests.rs"]
mod tests;
