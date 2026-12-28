// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The per-tensor hashes of a pack, checked while its payload is read.

use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::format::{FNV1A_64_BASIS, OnecwManifest, fnv1a_64_update};
use crate::loader_io::pread_parallel;

/// A tensor whose recorded FNV-1a hash is checked while the payload is read.
struct HashedTensor {
    name: String,
    /// Byte range `[start, end)` of the tensor in the file's payload.
    start: u64,
    end: u64,
    /// Payload position of the first byte that is not hashed yet.
    next: u64,
    expected: u64,
    state: u64,
}

/// Checks the per-tensor hashes a pack recorded (`fnv64 != 0`) on the bytes the loader reads
/// anyway, with no second pass over the file. Tensors without a recorded hash are not checked.
/// Every hashed tensor has to arrive completely: `finish` fails the load otherwise.
pub(crate) struct PayloadChecks {
    /// The rank file, named in every refusal.
    path: PathBuf,
    /// In payload order, which is the order the loader reads in.
    hashed: Vec<HashedTensor>,
    /// First tensor that is not complete yet.
    first_open: usize,
}

impl PayloadChecks {
    /// Collects the hashed tensors of the rank file `path` from the manifest the loader uses:
    /// `skips` are the payload ranges it does not read, already closed in the manifest's offsets.
    /// A hashed tensor that does not lie inside the `data_bytes` of payload is refused.
    pub(crate) fn new(
        manifest: &OnecwManifest,
        skips: &[(u64, u64)],
        data_bytes: u64,
        path: &Path,
    ) -> Result<Self> {
        let base = manifest.file_data_offset_in_arena;
        let mut hashed = Vec::new();
        for t in &manifest.tensors {
            if t.fnv64 == 0 || t.nbytes == 0 || t.offset < base {
                continue;
            }
            let mut start = t.offset - base;
            for &(skip_start, skip_end) in skips {
                if start >= skip_start {
                    start += skip_end - skip_start;
                }
            }
            let end = start + t.nbytes;
            if end > data_bytes {
                bail!(
                    "hashed tensor '{}' ends at byte {end} of the {data_bytes}-byte payload of {}",
                    t.name,
                    path.display()
                );
            }
            hashed.push(HashedTensor {
                name: t.name.clone(),
                start,
                end,
                next: start,
                expected: t.fnv64,
                state: FNV1A_64_BASIS,
            });
        }
        hashed.sort_by_key(|h| h.start);
        Ok(Self {
            path: path.to_path_buf(),
            hashed,
            first_open: 0,
        })
    }

    /// Hashes the parts of `bytes`, the payload from byte `file_rel` on, that belong to hashed
    /// tensors, and fails naming the tensor that `bytes` completes with a hash other than the
    /// recorded one. The payload has to arrive in order: a hashed tensor whose next byte lies
    /// before `file_rel` was passed over, and that fails too.
    pub(crate) fn feed(&mut self, file_rel: u64, bytes: &[u8]) -> Result<()> {
        let read_end = file_rel + bytes.len() as u64;
        while let Some(h) = self.hashed.get_mut(self.first_open) {
            if h.next < file_rel {
                bail!(
                    "tensor '{}' was not read completely: bytes {}..{file_rel} of the payload \
                     did not reach its FNV-1a check",
                    h.name,
                    h.next
                );
            }
            let hi = h.end.min(read_end);
            if h.next >= hi {
                break;
            }
            let piece = &bytes[(h.next - file_rel) as usize..(hi - file_rel) as usize];
            h.state = fnv1a_64_update(h.state, piece);
            h.next = hi;
            if hi < h.end {
                break;
            }
            if h.state != h.expected {
                bail!(
                    "tensor '{}' FNV-1a mismatch: expected {:#018x}, got {:#018x}",
                    h.name,
                    h.expected,
                    h.state
                );
            }
            self.first_open += 1;
        }
        Ok(())
    }

    /// Fails when the payload ended before every hashed tensor was complete; the loader calls it
    /// after its last read.
    pub(crate) fn finish(&self) -> Result<()> {
        if let Some(h) = self.hashed.get(self.first_open) {
            bail!(
                "tensor '{}' of {} was not read completely: its FNV-1a check stopped at byte {} \
                 of {}..{}",
                h.name,
                self.path.display(),
                h.next,
                h.start,
                h.end
            );
        }
        Ok(())
    }

    /// `pread_parallel` of the `len` payload bytes from `file_rel` on (at `file_offset` in the
    /// file) into `host_ptr`, hashed as they arrive.
    pub(crate) fn pread(
        &mut self,
        file: &File,
        host_ptr: *mut u8,
        file_offset: u64,
        file_rel: usize,
        len: usize,
        n_threads: usize,
    ) -> Result<()> {
        pread_parallel(file, host_ptr, file_offset, len, n_threads)?;
        // SAFETY: `pread_parallel` has just filled the `len` bytes at `host_ptr`, and nothing
        // writes to them while the slice is alive.
        let bytes = unsafe { std::slice::from_raw_parts(host_ptr, len) };
        self.feed(file_rel as u64, bytes)
            .with_context(|| format!("checking {}", self.path.display()))
    }
}

#[cfg(test)]
#[path = "loader_checksum_tests.rs"]
mod tests;
