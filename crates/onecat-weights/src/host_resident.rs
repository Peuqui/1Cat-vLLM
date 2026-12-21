// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Tensors the plan keeps in host RAM instead of the VRAM weight arena.
//
// The `.1cw` format is unchanged: tensors sit 256B-aligned back to back and the file payload mirrors
// the arena. A host-resident tensor is cut out of that mirror. Its bytes are read into a mapped host
// buffer, every later tensor moves down by the cut span (so alignment holds), and the manifest the
// loader keeps describes the smaller VRAM arena. The model code is not told: `WeightArena::get`
// returns the device-visible address of the host buffer.

use anyhow::{Result, bail};
use onecat_ops::OnecatQuantLayout;

use crate::format::{ONECW_TENSOR_ALIGN, OnecwManifest, OnecwTensorMeta, align_up};
use crate::loader_vision::{is_vision_tensor, vision_switched_on};

/// One tensor cut out of the arena.
#[derive(Debug, Clone)]
pub(crate) struct HostSpan {
    pub name: String,
    /// Offset of the tensor in the original (uncut) arena.
    pub start: u64,
    pub nbytes: u64,
    /// Arena bytes the tensor occupied: `nbytes` rounded up to the tensor alignment.
    pub span: u64,
    /// Whether this rank's file stores the tensor. A rank > 0 of a pack that deduplicates the
    /// replicated prefix does not; its host copy is read from rank 0's file instead.
    pub in_file: bool,
    /// Whether the tensor lies inside the replicated prefix: every rank holds the same bytes, so
    /// the ranks of one process share one host buffer (`SharedHostTensors`), read from rank 0's
    /// file. Any other tensor is this rank's own shard and gets its own buffer.
    pub shared: bool,
}

/// Where a stretch of the file payload goes. Shared host tensors have no segment: the stretch
/// they leave in the file is skipped, and their buffer is read from rank 0's file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Segment {
    /// `len` payload bytes at `file_rel` go to the VRAM arena at `arena_offset`.
    Arena {
        file_rel: usize,
        len: usize,
        arena_offset: usize,
    },
    /// `len` payload bytes at `file_rel` fill the private host buffer number `host_index`.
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
    /// Looks `names` up in the manifest and checks that each can be read as raw rows (no repack
    /// touches it). A tensor in the replicated prefix that this rank's file omits is marked
    /// `in_file == false`; one that straddles the end of the prefix is refused.
    pub(crate) fn resolve(manifest: &OnecwManifest, names: &[String]) -> Result<Self> {
        Self::resolve_with_vision(manifest, names, vision_switched_on())
    }

    /// `resolve` for a given state of the `ONECAT_VISION` switch. With vision off the loader drops
    /// every vision tensor, which cannot be done to a tensor that already stays in host RAM, so
    /// naming one is refused.
    pub(crate) fn resolve_with_vision(
        manifest: &OnecwManifest,
        names: &[String],
        vision_on: bool,
    ) -> Result<Self> {
        let mut spans = Vec::with_capacity(names.len());
        for name in names {
            if !vision_on && is_vision_tensor(name) {
                bail!(
                    "host-resident tensor '{name}' is a vision tensor, which ONECAT_VISION=0 leaves out of the load"
                );
            }
            let Some(meta) = manifest.tensors.iter().find(|t| &t.name == name) else {
                bail!("host-resident tensor '{name}' is not in the .1cw pack");
            };
            if meta.parse_layout()? != OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR {
                bail!(
                    "host-resident tensor '{name}' has layout '{}'; only raw row-major tensors can stay in host RAM",
                    meta.layout
                );
            }
            let span = align_up(meta.nbytes, ONECW_TENSOR_ALIGN);
            let in_file = meta.offset >= manifest.file_data_offset_in_arena;
            if !in_file && meta.offset + span > manifest.file_data_offset_in_arena {
                bail!(
                    "host-resident tensor '{name}' straddles the end of the replicated prefix this rank's file omits"
                );
            }
            if spans.iter().any(|s: &HostSpan| &s.name == name) {
                bail!("host-resident tensor '{name}' is listed twice");
            }
            spans.push(HostSpan {
                name: name.clone(),
                start: meta.offset,
                nbytes: meta.nbytes,
                span,
                in_file,
                shared: meta.offset + span <= manifest.replicated_bytes,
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
    /// the others move down, and the arena, replicated prefix and file offset shrink. Returns the
    /// entries of the host tensors, which stay addressable by name with a zero offset: their bytes
    /// are not in the arena.
    pub(crate) fn apply(&self, manifest: &mut OnecwManifest) -> Vec<OnecwTensorMeta> {
        let mut host = Vec::new();
        manifest.tensors.retain(|t| {
            let cut = self.spans.iter().any(|s| s.name == t.name);
            if cut {
                host.push(OnecwTensorMeta {
                    offset: 0,
                    ..t.clone()
                });
            }
            !cut
        });
        for tensor in &mut manifest.tensors {
            tensor.offset = self.compact(tensor.offset);
        }
        manifest.arena_bytes = self.compact(manifest.arena_bytes);
        manifest.replicated_bytes = self.compact(manifest.replicated_bytes);
        manifest.file_data_offset_in_arena = self.compact(manifest.file_data_offset_in_arena);
        host
    }

    /// Splits the file payload (`payload_bytes` long, starting at arena offset `file_arena_start`
    /// of the uncut arena) into the stretches that go to VRAM and the private host tensors, in
    /// file order. The stretch of a shared host tensor is skipped.
    pub(crate) fn segments(
        &self,
        file_arena_start: u64,
        payload_bytes: usize,
    ) -> Result<Vec<Segment>> {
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
        for (host_index, span) in self.spans.iter().enumerate().filter(|(_, s)| s.in_file) {
            let host_rel = (span.start - file_arena_start) as usize;
            if host_rel + span.nbytes as usize > payload_bytes {
                bail!(
                    "host-resident tensor '{}' ends at payload byte {}, past the {payload_bytes} bytes this rank's file holds",
                    span.name,
                    host_rel + span.nbytes as usize
                );
            }
            push_arena(&mut segments, file_rel, host_rel);
            if !span.shared {
                segments.push(Segment::Host {
                    file_rel: host_rel,
                    len: span.nbytes as usize,
                    host_index,
                });
            }
            file_rel = (host_rel + span.span as usize).min(payload_bytes);
        }
        push_arena(&mut segments, file_rel, payload_bytes);
        Ok(segments)
    }
}

#[cfg(test)]
#[path = "host_resident_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "host_resident_gpu_tests.rs"]
pub(crate) mod gpu_tests;
