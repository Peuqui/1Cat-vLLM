// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Tensors the plan keeps in host RAM instead of the VRAM weight arena.
//
// The `.1cw` format is unchanged: tensors sit 256B-aligned back to back and the file payload mirrors
// the arena. A host-resident tensor is cut out of that mirror. Its bytes are read into a mapped host
// buffer, every later tensor moves down by the cut span (so alignment holds), and the manifest the
// loader keeps describes the smaller VRAM arena. The model code is not told: `WeightArena::get`
// returns the device-visible address of the host buffer.

use anyhow::{Result, bail};
use onecat_ops::OnecatQuantLayout;

use crate::format::{ONECW_TENSOR_ALIGN, OnecwManifest, align_up};

/// One tensor cut out of the arena.
#[derive(Debug, Clone)]
pub(crate) struct HostSpan {
    pub name: String,
    /// Offset of the tensor in the original (uncut) arena.
    pub start: u64,
    pub nbytes: u64,
    /// Arena bytes the tensor occupied: `nbytes` rounded up to the tensor alignment.
    pub span: u64,
}

/// Where a stretch of the file payload goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Segment {
    /// `len` payload bytes at `file_rel` go to the VRAM arena at `arena_offset`.
    Arena {
        file_rel: usize,
        len: usize,
        arena_offset: usize,
    },
    /// `len` payload bytes at `file_rel` fill host buffer number `host_index`.
    Host {
        file_rel: usize,
        len: usize,
        host_index: usize,
    },
}

/// The cut spans of one rank's arena, ordered by their position.
#[derive(Debug, Clone, Default)]
pub(crate) struct HostResidentLayout {
    spans: Vec<HostSpan>,
}

impl HostResidentLayout {
    /// Looks `names` up in the manifest and checks that each can be read straight from this
    /// rank's file as raw rows (no repack touches it) and that no bytes of it are omitted.
    pub(crate) fn resolve(manifest: &OnecwManifest, names: &[String]) -> Result<Self> {
        let mut spans = Vec::with_capacity(names.len());
        for name in names {
            let Some(meta) = manifest.tensors.iter().find(|t| &t.name == name) else {
                bail!("host-resident tensor '{name}' is not in the .1cw pack");
            };
            if meta.parse_layout()? != OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR {
                bail!(
                    "host-resident tensor '{name}' has layout '{}'; only raw row-major tensors can stay in host RAM",
                    meta.layout
                );
            }
            if meta.offset < manifest.file_data_offset_in_arena {
                bail!(
                    "host-resident tensor '{name}' is not stored in this rank's file (replicated bytes omitted \
                     from ranks > 0); repack without --dedup-replicated to keep it in host RAM"
                );
            }
            if spans.iter().any(|s: &HostSpan| &s.name == name) {
                bail!("host-resident tensor '{name}' is listed twice");
            }
            spans.push(HostSpan {
                name: name.clone(),
                start: meta.offset,
                nbytes: meta.nbytes,
                span: align_up(meta.nbytes, ONECW_TENSOR_ALIGN),
            });
        }
        spans.sort_by_key(|s| s.start);
        Ok(Self { spans })
    }

    pub(crate) fn spans(&self) -> &[HostSpan] {
        &self.spans
    }

    /// Arena offset after the cuts: `offset` minus the spans that lie before it.
    pub(crate) fn compact(&self, offset: u64) -> u64 {
        offset
            - self
                .spans
                .iter()
                .filter(|s| s.start < offset)
                .map(|s| s.span)
                .sum::<u64>()
    }

    /// Rewrites the manifest to describe the VRAM arena only: host tensors leave the tensor list,
    /// the others move down, and the arena, replicated prefix and file offset shrink.
    pub(crate) fn apply(&self, manifest: &mut OnecwManifest) {
        manifest
            .tensors
            .retain(|t| !self.spans.iter().any(|s| s.name == t.name));
        for tensor in &mut manifest.tensors {
            tensor.offset = self.compact(tensor.offset);
        }
        manifest.arena_bytes = self.compact(manifest.arena_bytes);
        manifest.replicated_bytes = self.compact(manifest.replicated_bytes);
        manifest.file_data_offset_in_arena = self.compact(manifest.file_data_offset_in_arena);
    }

    /// Splits the file payload (`payload_bytes` long, starting at arena offset `file_arena_start`
    /// of the uncut arena) into the stretches that go to VRAM and the host tensors, in file order.
    pub(crate) fn segments(&self, file_arena_start: u64, payload_bytes: usize) -> Vec<Segment> {
        let mut segments = Vec::with_capacity(2 * self.spans.len() + 1);
        let mut file_rel = 0usize;
        let mut arena_offset = self.compact(file_arena_start) as usize;
        let mut push_arena = |segments: &mut Vec<Segment>, file_rel: usize, end: usize| {
            if end > file_rel {
                segments.push(Segment::Arena {
                    file_rel,
                    len: end - file_rel,
                    arena_offset,
                });
                arena_offset += end - file_rel;
            }
        };
        for (host_index, span) in self.spans.iter().enumerate() {
            let host_rel = (span.start - file_arena_start) as usize;
            push_arena(&mut segments, file_rel, host_rel.min(payload_bytes));
            segments.push(Segment::Host {
                file_rel: host_rel,
                len: span.nbytes as usize,
                host_index,
            });
            file_rel = (host_rel + span.span as usize).min(payload_bytes);
        }
        push_arena(&mut segments, file_rel, payload_bytes);
        segments
    }
}

#[cfg(test)]
#[path = "host_resident_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "host_resident_gpu_tests.rs"]
mod gpu_tests;
