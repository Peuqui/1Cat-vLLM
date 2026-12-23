// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — When the MoE block of a GLM-5.3 layer is cut into row chunks so that the
// all-reduce of one chunk runs under the experts of the next (`Glm5FeedForward::forward`).
//
// Why the gain is small below a few thousand rows (profile of the 2048-row MoE half on two RTX
// 8000, measured on int7 (21.12.2026)): the stream and event dependencies work. The all-reduce of
// chunk 0 starts within 10 us of its experts' end and runs under the first projection of chunk 1.
// But the experts of a call read every weight of the layer whatever the row count (w13 4.7 ms at
// 2048 rows, 3.3 ms at 1024), so the second chunk pays a weight pass of about 3.5 ms for hiding an
// all-reduce of 3.8 ms, and the all-reduce of the last chunk (3.5 ms, bound by the PCIe Gen3 x4
// host staging: 1 MiB per 375 us) is never hidden. The overlap pays when a chunk has enough rows
// that the weight pass is small against its compute.
//
// The size from which it pays was measured per architecture on the whole MoE half
// (`moe_half_time_in_row_chunks`; two cards of one PCIe Gen3 x4 host, 1-min host load 7 to 9),
// measured on int7 (21.12.2026), where an all-reduce of this size went over the copy engines; the
// sizes are not measured with the SM kernels that are the default path of a host-mapped group
// here. ms of rank 0, lower is better, one block -> two chunks:
//
//   rows      512    1024    1536    2048    3072    4096
//   sm70     7.53    13.40   16.83   20.61   28.29   36.08
//    2 chunks 9.67   13.07   20.63   22.93   28.11   33.97
//   sm75     6.97    10.01   13.32   16.74   23.99   31.12
//    2 chunks 12.00  12.11   14.28   16.35   21.67   26.81
//
// On Volta two chunks lose up to 22 % at 1536 and 2048 rows and win from 3072; on Turing they win
// from 2048 (by 2 %, 10 % at 3072). Three or four chunks are never better than two.
// The overlap is not bit-equal to the one-block run (4e-5 to 5.5e-5 of the streams' RMS, the
// kernels sum by the row count of a call), which the end-to-end acceptance of a model run has
// to cover.
//
//
// A chunk never reaches the skinny decode route of the expert kernels (and with it the split of
// that route into two halves): the smallest chunk has half of the smallest overlapped block,
// above `nvfp4_skinny_max_tokens` (`an_overlapped_chunk_is_above_the_skinny_route`).
//
// The attention of a KDA layer is cut the same way (`Glm5Layer::forward_attention`): the
// projections that collapse the streams run over all rows, then the attention runs per row chunk
// and the all-reduce of a chunk's output rows runs under the attention of the next chunk. Rows of
// the attention are independent. What can make them depend on the chunk is the choice of a GEMM
// variant by the row count (measured on int7 (21.12.2026): on Volta the GEMM algorithm is fixed,
// on Turing cuBLAS' heuristic for the FP8 projections is the same for chunks of 512, 1024 and 1536
// rows and not for 384, 640, 704 and 768, hence `ATTENTION_ROW_ALIGN`) and the windows of the KDA
// chunk kernel, which start at the first row of a call. Bit equality of the cut to the one-block
// run was measured on int7, with the recurrent KDA kernel and its GEMMs; with the kernels of this
// tree it is to be proven on the cards
// (`the_attention_of_a_kda_layer_in_row_chunks_is_bit_equal`).
//
// An MLA layer is not cut: on int7 its output was not bit-equal to the one-block run for any cut,
// on either architecture, even in the rows of the first chunk (6e-4 to 2.4e-3 of what the layer
// adds; a repeat of the same cut was bit-equal).
//
// Whole KDA attention half (collapse, attention, all-reduce, expand), ms of rank 0, lower is
// better, one block -> 2 / 3 / 4 chunks, measured on int7 (21.12.2026), all-reduce over the copy
// engines (V100 at 1-min host load 8.1 to 8.8, RTX 8000 at 1.8 to 3.7):
//
//   rows        1024               2048               3072               4096
//   sm70    7.25 6.62 7.06 9.95  13.37 11.68 12.12 12.09  19.35 16.93 16.55 16.70  25.59 21.96 21.58 21.36
//   sm75    6.92 6.06 6.40 9.44  12.88 11.00 11.03 10.86  18.87 15.92 15.54 15.34  25.05 20.90 20.19 19.69
//
// A chunk of 1024 rows or more gains; 512 rows (the fourth chunk of 2048) cost more than they hide.

use anyhow::{Result, bail};
use onecat_ops::device_query;
use onecat_plan::ArchBackend;

/// The chunk count of an overlapped MoE block.
pub(super) const OVERLAP_CHUNKS: i32 = 2;

/// From how many rows of a block the overlap pays, per architecture of the stage. An
/// architecture without a measurement is refused when the stage loads, not run without overlap.
const OVERLAP_MIN_TOKENS: [(ArchBackend, i32); 2] =
    [(ArchBackend::Sm70, 3072), (ArchBackend::Sm75, 2048)];

/// The most row chunks the attention of a KDA layer is cut into: the size of the chunk bounds the
/// layer scratch keeps (`Glm5LayerScratch`).
pub(super) const MAX_ATTENTION_CHUNKS: usize = 4;

/// The rows a step is a multiple of when its attention is cut, and every chunk but the last with
/// it: the chunk sizes for which the GEMM variant of the projections did not change (header).
const ATTENTION_ROW_ALIGN: i32 = 512;

/// From how many rows of a step the attention of a KDA layer is cut, per architecture of the
/// stage, measured like `OVERLAP_MIN_TOKENS`
/// (`attention_half_time_of_a_kda_layer_in_row_chunks`). It is also the size a chunk has when
/// there are more than two.
const ATTENTION_MIN_TOKENS: [(ArchBackend, i32); 2] =
    [(ArchBackend::Sm70, 1024), (ArchBackend::Sm75, 1024)];

/// The decision of one stage, made once when it loads. Every rank of a stage must make the same
/// one, or their all-reduces do not match and hang: `require_uniform_architecture` guarantees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Glm5Overlap {
    min_tokens: i32,
    attention_min_tokens: i32,
}

impl Glm5Overlap {
    /// The decision for a stage that runs on `architecture`.
    pub fn for_architecture(architecture: ArchBackend) -> Result<Self> {
        let moe = OVERLAP_MIN_TOKENS
            .iter()
            .find(|(measured, _)| *measured == architecture);
        let attention = ATTENTION_MIN_TOKENS
            .iter()
            .find(|(measured, _)| *measured == architecture);
        let (Some(&(_, min_tokens)), Some(&(_, attention_min_tokens))) = (moe, attention) else {
            bail!(
                "the overlap of a GLM stage is measured on sm70 and sm75, not on {}",
                architecture.arch_name()
            );
        };
        Ok(Self {
            min_tokens,
            attention_min_tokens,
        })
    }

    /// Row chunks of the attention of a KDA layer over `num_tokens` rows: 1 below the measured
    /// size, without a collective, for anything but one plain sequence (`Glm5Batch`), and for a
    /// row count that is no multiple of `ATTENTION_ROW_ALIGN`; else two at the least.
    pub(super) fn kda_attention_chunks(
        self,
        num_tokens: i32,
        one_plain_sequence: bool,
        has_comm: bool,
    ) -> i32 {
        if !(has_comm && one_plain_sequence)
            || num_tokens < self.attention_min_tokens
            || num_tokens % ATTENTION_ROW_ALIGN != 0
        {
            return 1;
        }
        (num_tokens / self.attention_min_tokens).clamp(2, MAX_ATTENTION_CHUNKS as i32)
    }

    /// The decision for the stage on the card `device_id`.
    pub fn for_device(device_id: i32) -> Result<Self> {
        Self::for_architecture(architecture_of(device_id)?)
    }

    /// Row chunks of a MoE block of `num_tokens` rows: 1 below the measured size and without a
    /// collective (a stage of one card).
    pub(super) fn chunks(self, num_tokens: i32, has_comm: bool) -> i32 {
        if has_comm && num_tokens >= self.min_tokens {
            OVERLAP_CHUNKS
        } else {
            1
        }
    }
}

/// The row ranges `(first row, rows)` of `chunks` chunks of `num_tokens` rows, every chunk but the
/// last a multiple of `ATTENTION_ROW_ALIGN` (so also of the 64 rows of the KDA kernel's blocks).
/// Fewer ranges come back when the rows run out.
pub(super) fn row_ranges(num_tokens: i32, chunks: i32) -> Vec<(i32, i32)> {
    let per_chunk = (num_tokens + chunks - 1) / chunks;
    let per_chunk =
        (per_chunk + ATTENTION_ROW_ALIGN - 1) / ATTENTION_ROW_ALIGN * ATTENTION_ROW_ALIGN;
    (0..num_tokens)
        .step_by(per_chunk as usize)
        .map(|first| (first, per_chunk.min(num_tokens - first)))
        .collect()
}

fn architecture_of(device_id: i32) -> Result<ArchBackend> {
    let info = device_query(device_id)?;
    let Some(architecture) = ArchBackend::from_compute_capability(info.sm_major, info.sm_minor)
    else {
        bail!(
            "card {device_id} ({}) is sm{}{}, which has no GLM backend",
            info.name,
            info.sm_major,
            info.sm_minor
        );
    };
    Ok(architecture)
}

/// The one architecture of the cards of a stage. A stage of several architectures is refused:
/// the ranks would choose different chunk counts and their all-reduces would not match. The
/// stage worker calls it through `check_stage_devices` once the stage's collective group exists.
pub fn require_uniform_architecture(devices: &[i32]) -> Result<ArchBackend> {
    let architectures = devices
        .iter()
        .map(|&device| architecture_of(device))
        .collect::<Result<Vec<_>>>()?;
    uniform(&architectures, devices)
}

fn uniform(architectures: &[ArchBackend], devices: &[i32]) -> Result<ArchBackend> {
    let Some(&first) = architectures.first() else {
        bail!("a stage has no cards");
    };
    if let Some(position) = architectures.iter().position(|&other| other != first) {
        bail!(
            "the cards {devices:?} of a stage are of different architectures ({} on card {}, {} on \
             card {}): a stage of one tensor-parallel group runs on one architecture",
            first.arch_name(),
            devices[0],
            architectures[position].arch_name(),
            devices[position],
        );
    }
    Ok(first)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The expert kernels run a call of up to `nvfp4_skinny_max_tokens` rows on their skinny route,
    /// which may split a decode step into two halves. The chunks of an overlapped block are larger
    /// on every architecture, whatever the library of this build.
    #[test]
    fn an_overlapped_chunk_is_above_the_skinny_route() {
        // GLM-5.3-Flash: 288 experts, 8 of them per token.
        let skinny = onecat_ops::moe::nvfp4_skinny_max_tokens(288, 8);
        assert!(skinny > 0);
        for (architecture, min_tokens) in OVERLAP_MIN_TOKENS {
            assert!(
                min_tokens / OVERLAP_CHUNKS > skinny,
                "{}: a chunk of {} rows may take the skinny route (up to {skinny} rows)",
                architecture.arch_name(),
                min_tokens / OVERLAP_CHUNKS
            );
        }
    }

    #[test]
    fn the_measured_sizes_per_architecture() {
        let volta = Glm5Overlap::for_architecture(ArchBackend::Sm70).unwrap();
        let turing = Glm5Overlap::for_architecture(ArchBackend::Sm75).unwrap();
        // The production chunk of a long prompt (2048 rows) is slower in two chunks on Volta.
        assert_eq!(volta.chunks(2048, true), 1);
        assert_eq!(volta.chunks(3071, true), 1);
        assert_eq!(volta.chunks(3072, true), 2);
        assert_eq!(turing.chunks(1024, true), 1);
        assert_eq!(turing.chunks(2047, true), 1);
        assert_eq!(turing.chunks(2048, true), 2);
        // A stage of one card has no collective to hide.
        assert_eq!(volta.chunks(4096, false), 1);
        // Decode and verification rows stay one block.
        assert_eq!(volta.chunks(8, true), 1);
    }

    #[test]
    fn the_row_ranges_cover_the_rows_in_aligned_chunks() {
        assert_eq!(row_ranges(2048, 2), [(0, 1024), (1024, 1024)]);
        // 683 rows a chunk round up to 1024: two chunks are enough.
        assert_eq!(row_ranges(2048, 3), [(0, 1024), (1024, 1024)]);
        assert_eq!(row_ranges(3072, 3), [(0, 1024), (1024, 1024), (2048, 1024)]);
        assert_eq!(row_ranges(2560, 2), [(0, 1536), (1536, 1024)]);
        // The rows run out before the chunks do.
        assert_eq!(row_ranges(100, 4), [(0, 100)]);
        assert_eq!(row_ranges(3, 2), [(0, 3)]);
        for tokens in [1, 63, 512, 1000, 2048, 2560, 4096, 4097] {
            for chunks in 1..=MAX_ATTENTION_CHUNKS as i32 {
                let ranges = row_ranges(tokens, chunks);
                assert!(ranges.len() <= chunks as usize);
                let mut next = 0;
                for &(first, rows) in &ranges {
                    assert_eq!(first, next);
                    assert!(rows > 0);
                    assert!(first % ATTENTION_ROW_ALIGN == 0);
                    // Every chunk of a multiple of the alignment is one itself.
                    assert!(tokens % ATTENTION_ROW_ALIGN != 0 || rows % ATTENTION_ROW_ALIGN == 0);
                    next = first + rows;
                }
                assert_eq!(next, tokens);
            }
        }
    }

    #[test]
    fn the_attention_is_cut_from_the_measured_size_in_aligned_steps() {
        for architecture in [ArchBackend::Sm70, ArchBackend::Sm75] {
            let stage = Glm5Overlap::for_architecture(architecture).unwrap();
            // The 1024 rows of a short-prompt chunk in two chunks of 512, the 2048 rows of a
            // prefill chunk in two of 1024, 3072 in three, 4096 in four, and never more.
            assert_eq!(stage.kda_attention_chunks(1024, true, true), 2);
            assert_eq!(stage.kda_attention_chunks(1536, true, true), 2);
            assert_eq!(stage.kda_attention_chunks(2048, true, true), 2);
            assert_eq!(stage.kda_attention_chunks(3072, true, true), 3);
            assert_eq!(stage.kda_attention_chunks(4096, true, true), 4);
            assert_eq!(stage.kda_attention_chunks(8192, true, true), 4);
            // Below 1024 rows, with no collective, for several sequences or a KDA replay, and for
            // a row count that is no multiple of 512: one block.
            assert_eq!(stage.kda_attention_chunks(512, true, true), 1);
            assert_eq!(stage.kda_attention_chunks(2048, true, false), 1);
            assert_eq!(stage.kda_attention_chunks(2048, false, true), 1);
            assert_eq!(stage.kda_attention_chunks(2100, true, true), 1);
        }
    }

    #[test]
    fn an_architecture_without_a_measurement_is_refused() {
        let err = Glm5Overlap::for_architecture(ArchBackend::Sm90).unwrap_err();
        assert!(err.to_string().contains("sm90"), "{err}");
    }

    #[test]
    fn a_stage_of_two_architectures_is_refused() {
        let err = uniform(&[ArchBackend::Sm70, ArchBackend::Sm75], &[3, 0]).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("different architectures"), "{text}");
        assert!(
            text.contains("sm70 on card 3") && text.contains("sm75 on card 0"),
            "{text}"
        );
        assert_eq!(
            uniform(&[ArchBackend::Sm75, ArchBackend::Sm75], &[0, 2]).unwrap(),
            ArchBackend::Sm75
        );
        assert!(uniform(&[], &[]).is_err());
    }
}
