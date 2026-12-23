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
// A chunk never reaches the skinny decode route of the expert kernels (and with it the split of
// that route into two halves): the smallest chunk has half of the smallest overlapped block,
// above `nvfp4_skinny_max_tokens` (`an_overlapped_chunk_is_above_the_skinny_route`).

use anyhow::{Result, bail};
use onecat_ops::device_query;
use onecat_plan::ArchBackend;

/// The chunk count of an overlapped MoE block.
pub(super) const OVERLAP_CHUNKS: i32 = 2;

/// From how many rows of a block the overlap pays, per architecture of the stage. An
/// architecture without a measurement is refused when the stage loads, not run without overlap.
const OVERLAP_MIN_TOKENS: [(ArchBackend, i32); 2] =
    [(ArchBackend::Sm70, 3072), (ArchBackend::Sm75, 2048)];

/// The decision of one stage, made once when it loads. Every rank of a stage must make the same
/// one, or their all-reduces do not match and hang: `require_uniform_architecture` guarantees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Glm5Overlap {
    min_tokens: i32,
}

impl Glm5Overlap {
    /// The decision for a stage that runs on `architecture`.
    pub fn for_architecture(architecture: ArchBackend) -> Result<Self> {
        let Some(&(_, min_tokens)) = OVERLAP_MIN_TOKENS
            .iter()
            .find(|(measured, _)| *measured == architecture)
        else {
            bail!(
                "the MoE overlap of a GLM stage is measured on sm70 and sm75, not on {}",
                architecture.arch_name()
            );
        };
        Ok(Self { min_tokens })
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
