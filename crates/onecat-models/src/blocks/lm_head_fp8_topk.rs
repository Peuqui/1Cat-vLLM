// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Full-vocabulary Top-K of `UnifiedLmHead` rows straight from an MXFP8 head (layout `fp8_mx32`:
// E4M3 codes, one E8M0 scale byte per 32 K): FP32 scores from the codes, no logits row and no
// copy of the head. Serves the unary candidates of the DFlash2 candidate selector.

use std::ops::RangeInclusive;
use std::sync::OnceLock;

use anyhow::{Result, bail};
use onecat_ops::lm_head as ops_lm_head;
use onecat_ops::{
    BackendInfo, DeviceMutPtr, DevicePtr, OnecatLmHeadFp8TopkDesc, OnecatQuantLayout, OnecatStream,
};
use onecat_plan::ArchBackend;

use super::{LmHeadWeight, UnifiedLmHead};
use onecat_weights::LinearWeight;

// Which calls the kernel serves: those it is the faster route for. It reads the head's codes once
// per `FP8_TOPK_ROWS_PER_PASS` input rows begun, so its time is a step function of the passes. The
// logits route reads the head once per chunk of rows its logit buffer holds; one read is a GEMM
// (a matrix-vector product for one row, the tensor-core decode kernel for 2 to 16 rows, a
// dequantised cuBLAS product above) plus the local Top-K. Two rules follow, both from `bench_lm_head_topk` (every row count 1..=64 at top-1,
// 8, 16 and 32, heads [154 880, 4096] and [77 440, 4096] with random MXFP8 codes, one CUDA graph
// per route, rounds alternating the route order):
//
// 1. Against a logits route that takes all rows in one read, the kernel is faster inside a row
//    range per architecture: not up to 16 rows, which the decode kernel serves in one read of
//    about the time of one pass (up to 8 rows this kernel took 1.08 to 1.21 times as long on a
//    Tesla V100 and 0.97 to 1.03 times on a Quadro RTX 8000, from 9 rows on about twice as
//    long), and not above the pass count that costs more than the cuBLAS product.
// 2. A logits route that needs at least `FP8_TOPK_HEAD_READS_PER_PASS` reads per kernel pass is
//    slower at every row count: a pass costs less than that many single-row reads (at most 1.29
//    of them on a Tesla V100 and 1.06 on a Quadro RTX 8000, over both heads and the four
//    candidate counts), and a read of more rows costs more than one of a single row.
//
// Both rules hold with the same row ranges at each of the four candidate counts, and they cover
// every count between them: the kernel's work does not fall as top_k grows (a list of k + 1
// entries takes every candidate a list of k takes, and the merge reads k entries per CTA), the
// logits route's GEMM does not depend on top_k, and in every served cell the kernel's slowest
// round at a measured count is below the logits route's fastest round at the next smaller
// measured count. So the rules are taken for every count the kernel accepts. One library serves
// one architecture (`onecat_query_backend_info`), so the range of the linked library is the
// range of every card the process runs on. An architecture without a measurement keeps the
// logits route.

/// Input rows per pass of the kernel over the codes, as its C header states.
const FP8_TOPK_ROWS_PER_PASS: usize = 8;
/// The most input rows and candidates of one kernel call, as its C header states.
const FP8_TOPK_MAX_ROWS: usize = 64;
const FP8_TOPK_MAX_TOP_K: i32 = 32;
/// Head reads of the logits route per kernel pass from which the kernel is faster (rule 2).
const FP8_TOPK_HEAD_READS_PER_PASS: usize = 2;
/// Rule 1 on Volta (Tesla V100): above the decode kernel's 16 rows, to six passes.
const FP8_TOPK_ROWS_VOLTA: RangeInclusive<usize> = 17..=48;
/// Rule 1 on Turing (Quadro RTX 8000): above the decode kernel's 16 rows, to five passes.
const FP8_TOPK_ROWS_TURING: RangeInclusive<usize> = 17..=40;

/// Rule 1 for the library `info` describes, or `None` for an architecture without a measurement.
fn fp8_topk_rows_of(info: &BackendInfo) -> Option<RangeInclusive<usize>> {
    let serves = |arch: ArchBackend| (arch.min_sm(), arch.max_sm()) == (info.min_sm, info.max_sm);
    if serves(ArchBackend::Sm70) {
        Some(FP8_TOPK_ROWS_VOLTA)
    } else if serves(ArchBackend::Sm75) {
        Some(FP8_TOPK_ROWS_TURING)
    } else {
        None
    }
}

/// `fp8_topk_rows_of` the linked backend library, asked once per process.
fn fp8_topk_rows() -> Result<Option<RangeInclusive<usize>>> {
    static ROWS: OnceLock<Option<RangeInclusive<usize>>> = OnceLock::new();
    if let Some(rows) = ROWS.get() {
        return Ok(rows.clone());
    }
    let info = onecat_ops::runtime::query_backend_info()?;
    Ok(ROWS.get_or_init(|| fp8_topk_rows_of(&info)).clone())
}

/// Whether the kernel is the faster route to the Top-K of `rows` rows on an architecture with the
/// rule-1 range `served`, when the logits route reads the head once per `logit_rows_cap` rows.
fn kernel_is_faster(served: &RangeInclusive<usize>, rows: usize, logit_rows_cap: usize) -> bool {
    let passes = rows.div_ceil(FP8_TOPK_ROWS_PER_PASS).max(1);
    let head_reads = rows.div_ceil(logit_rows_cap.max(1));
    served.contains(&rows) || head_reads >= FP8_TOPK_HEAD_READS_PER_PASS * passes
}

/// Whether a call with `rows` rows and `top_k` candidates over `vocab_rows` weight rows is one the
/// kernel accepts.
fn inside_kernel_limits(rows: usize, top_k: i32, vocab_rows: i32) -> bool {
    (1..=FP8_TOPK_MAX_ROWS).contains(&rows)
        && (1..=FP8_TOPK_MAX_TOP_K.min(vocab_rows)).contains(&top_k)
}

/// Whether the kernel takes the Top-`top_k` of `rows` rows over `vocab_rows` weight rows on an
/// architecture with the rule-1 range `served` (`None`: not measured): a call the kernel accepts
/// and is the faster route for.
fn kernel_takes(
    served: Option<&RangeInclusive<usize>>,
    rows: usize,
    top_k: i32,
    vocab_rows: i32,
    logit_rows_cap: usize,
) -> bool {
    inside_kernel_limits(rows, top_k, vocab_rows)
        && served.is_some_and(|served| kernel_is_faster(served, rows, logit_rows_cap))
}

/// The MXFP8 weight of a head the FP8 Top-K kernel scores, with the ids of its vocabulary slice.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Fp8TopkHead {
    codes: DevicePtr,
    scales: DevicePtr,
    vocab_local: i32,
    hidden_size: i32,
    vocab_offset: i32,
    /// Workspace bytes of the call the head was asked for.
    workspace_bytes: usize,
}

/// Workspace bytes of a kernel call with `rows` rows and `top_k` candidates, both inside the
/// kernel's limits. The library answers 0 outside its limits; inside them 0 means that the linked
/// library does not carry the kernel although its architecture is served, which is an error.
fn workspace_bytes_of(rows: usize, top_k: i32) -> Result<usize> {
    let reported = ops_lm_head::lm_head_fp8_topk_workspace_bytes(rows as i32, top_k);
    reported_workspace_bytes(reported, rows, top_k)
}

/// `workspace_bytes_of` from the library's answer `reported`. A library without the symbol answers
/// 0 as well (`onecat_ffi_dispatch`), so 0 never stands for "no workspace needed".
fn reported_workspace_bytes(bytes: usize, rows: usize, top_k: i32) -> Result<usize> {
    if bytes == 0 {
        bail!(
            "FP8 LM head Top-K: the linked backend library reports no workspace size for {rows} \
             rows and top_k {top_k}, a call inside the kernel's limits of {FP8_TOPK_MAX_ROWS} rows \
             and top_k {FP8_TOPK_MAX_TOP_K}: it does not carry onecat_lm_head_fp8_topk"
        );
    }
    Ok(bytes)
}

/// Workspace bytes of the largest call the kernel takes: the bound a model's head workspace is
/// tested against.
#[cfg(test)]
pub(crate) fn fp8_topk_max_workspace_bytes() -> Result<usize> {
    workspace_bytes_of(FP8_TOPK_MAX_ROWS, FP8_TOPK_MAX_TOP_K)
}

/// The kernel scores `n` rows of width `k` read from the weight; the caller addresses the input by
/// `hidden_size` and ids the vocabulary slice by `vocab_local`.
fn check_weight_shape(n: i32, k: i32, vocab_local: i32, hidden_size: i32) -> Result<()> {
    if n != vocab_local || k != hidden_size {
        bail!(
            "FP8 LM head Top-K: weight is [{n}, {k}], the head expects [{vocab_local}, {hidden_size}]"
        );
    }
    Ok(())
}

impl UnifiedLmHead {
    /// The head as the FP8 Top-K kernel takes it, when it serves `top_k` candidates for `rows`
    /// input rows of this head: an MXFP8 weight, a `(rows, top_k)` inside the kernel's limits, a
    /// call the kernel is the faster route for on the linked library's architecture
    /// (`kernel_is_faster`, against this head's logits route), and no
    /// padded vocabulary tail in this rank's slice (the kernel has no row mask). `None` leaves
    /// the call to the caller's other routes; a library of a served architecture that does not
    /// carry the kernel is an error.
    pub(crate) fn fp8_topk_head(&self, rows: usize, top_k: i32) -> Result<Option<Fp8TopkHead>> {
        let LmHeadWeight::Linear(LinearWeight::Fp8 {
            codes,
            scales,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_MX32,
            n,
            k,
            ..
        }) = self.weight
        else {
            return Ok(None);
        };
        let holds_padded_tail = self.unpadded_vocab_size > 0
            && self.vocab_offset + self.vocab_local > self.unpadded_vocab_size;
        let served = fp8_topk_rows()?;
        if !kernel_takes(served.as_ref(), rows, top_k, n, self.max_logit_rows_cap())
            || holds_padded_tail
        {
            return Ok(None);
        }
        check_weight_shape(n, k, self.vocab_local, self.hidden_size)?;
        Ok(Some(Fp8TopkHead {
            codes,
            scales,
            vocab_local: n,
            hidden_size: k,
            vocab_offset: self.vocab_offset,
            workspace_bytes: workspace_bytes_of(rows, top_k)?,
        }))
    }
}

impl Fp8TopkHead {
    /// Writes the `top_k` best vocabulary rows (FP32 score and global id, best first; equal scores
    /// by the smaller id) for each of the `rows` FP16 hidden rows at `input` into `out_vals` /
    /// `out_ids` (`[rows, top_k]`), for the `rows` and `top_k` the head was asked for
    /// (`fp8_topk_head`). `ws_ptr` / `ws_bytes` holds the candidate lists; a workspace smaller
    /// than `lm_head_fp8_topk_workspace_bytes(rows, top_k)` is an error that names both sizes.
    /// CUDA-graph capturable.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn topk_rows(
        &self,
        input: DevicePtr,
        rows: usize,
        top_k: i32,
        out_vals: DeviceMutPtr,
        out_ids: DeviceMutPtr,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if ws_bytes < self.workspace_bytes {
            bail!(
                "FP8 LM head Top-K: {rows} rows and top_k {top_k} need a workspace of {} bytes, \
                 the caller's workspace has {ws_bytes}",
                self.workspace_bytes
            );
        }
        ops_lm_head::lm_head_fp8_topk(
            &OnecatLmHeadFp8TopkDesc {
                input: input.as_ptr(),
                weight_codes: self.codes.as_ptr(),
                weight_scales: self.scales.as_typed_ptr::<u8>(),
                out_vals: out_vals.as_typed_mut_ptr::<f32>(),
                out_ids: out_ids.as_typed_mut_ptr::<i32>(),
                workspace: ws_ptr.as_mut_ptr(),
                workspace_bytes: ws_bytes,
                m: rows as i32,
                n: self.vocab_local,
                k: self.hidden_size,
                vocab_offset: self.vocab_offset,
                top_k,
            },
            stream,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_shape_must_match_the_head() {
        assert!(check_weight_shape(154_880, 4096, 154_880, 4096).is_ok());
        let slice = check_weight_shape(77_440, 4096, 154_880, 4096).unwrap_err();
        assert!(slice.to_string().contains("[77440, 4096]"), "{slice}");
        assert!(check_weight_shape(154_880, 2048, 154_880, 4096).is_err());
    }

    /// The limits this file states are the limits of the linked library: it reports a workspace
    /// size exactly inside them. Fails on a library without the kernel.
    #[test]
    fn the_stated_limits_are_the_limits_of_the_library() {
        let reports = |rows: usize, top_k: i32| {
            ops_lm_head::lm_head_fp8_topk_workspace_bytes(rows as i32, top_k) != 0
        };
        for (rows, top_k) in [
            (1, 1),
            (FP8_TOPK_MAX_ROWS, FP8_TOPK_MAX_TOP_K),
            (FP8_TOPK_MAX_ROWS + 1, 1),
            (1, FP8_TOPK_MAX_TOP_K + 1),
            (0, 1),
            (1, 0),
        ] {
            assert_eq!(
                reports(rows, top_k),
                inside_kernel_limits(rows, top_k, i32::MAX),
                "{rows} rows, top_k {top_k}"
            );
        }
        assert!(fp8_topk_max_workspace_bytes().is_ok());
        // More candidates than the weight has rows is outside the limits whatever the library says.
        assert!(!inside_kernel_limits(2, 16, 15));
    }

    /// A workspace below the need of the call stops before the kernel, with both sizes named.
    #[test]
    fn a_small_workspace_is_refused_with_the_need() {
        let (rows, top_k) = (6, 16);
        let need = workspace_bytes_of(rows, top_k).unwrap();
        let head = Fp8TopkHead {
            codes: DevicePtr::null(),
            scales: DevicePtr::null(),
            vocab_local: 154_880,
            hidden_size: 4096,
            vocab_offset: 0,
            workspace_bytes: need,
        };
        let error = head
            .topk_rows(
                DevicePtr::null(),
                rows,
                top_k,
                DeviceMutPtr::null(),
                DeviceMutPtr::null(),
                DeviceMutPtr::null(),
                need - 1,
                OnecatStream(std::ptr::null_mut()),
            )
            .unwrap_err()
            .to_string();
        assert!(
            error.contains(&format!("need a workspace of {need} bytes"))
                && error.contains(&format!("has {}", need - 1)),
            "{error}"
        );
    }

    #[test]
    fn the_served_rows_follow_the_architecture_of_the_library() {
        let volta = fp8_topk_rows_of(&ArchBackend::Sm70.backend_info());
        assert_eq!(volta, Some(17..=48));
        let turing = fp8_topk_rows_of(&ArchBackend::Sm75.backend_info());
        assert_eq!(turing, Some(17..=40));
        // No measurement, no route: the logits route keeps every other architecture.
        for arch in [
            ArchBackend::Sm80,
            ArchBackend::Sm86,
            ArchBackend::Sm89,
            ArchBackend::Sm90,
        ] {
            assert_eq!(fp8_topk_rows_of(&arch.backend_info()), None, "{arch:?}");
        }
    }

    /// A library that answers 0 for a call inside the limits does not carry the kernel (a missing
    /// symbol answers 0): an error that names the symbol, not a workspace of no bytes.
    #[test]
    fn a_library_without_the_kernel_is_an_error() {
        assert_eq!(reported_workspace_bytes(4096, 6, 16).unwrap(), 4096);
        let error = reported_workspace_bytes(0, 6, 16).unwrap_err().to_string();
        assert!(
            error.contains("6 rows and top_k 16")
                && error.contains("does not carry onecat_lm_head_fp8_topk"),
            "{error}"
        );
    }

    #[test]
    fn the_kernel_is_taken_only_where_it_is_the_faster_route() {
        let (volta, turing) = (17..=48, 17..=40);
        // Rule 1: the logits route takes all rows in one read.
        let one_read = |served, rows| kernel_is_faster(served, rows, 64);
        assert_eq!(
            [1, 16, 17, 48, 49].map(|rows| one_read(&volta, rows)),
            [false, false, true, true, false]
        );
        assert_eq!(
            [1, 16, 17, 40, 41].map(|rows| one_read(&turing, rows)),
            [false, false, true, true, false]
        );
        // Rule 2: a logit buffer of one row costs a head read per row, two reads per pass from two
        // rows on, whatever the row count.
        for served in [&volta, &turing] {
            assert!(!kernel_is_faster(served, 1, 1));
            assert!((2..=64).all(|rows| kernel_is_faster(served, rows, 1)));
        }
        // 48 rows are six passes: twelve reads of four rows are slower, six reads of eight rows
        // only where rule 1 holds.
        assert!(kernel_is_faster(&turing, 48, 4));
        assert!(!kernel_is_faster(&turing, 48, 8));
        assert!(kernel_is_faster(&volta, 48, 8));
        // Three rows in reads of two: two reads against one pass.
        assert!(kernel_is_faster(&turing, 3, 2));
    }

    #[test]
    fn the_kernel_takes_only_calls_inside_its_limits() {
        let volta = Some(17..=48);
        let takes = |served: &Option<RangeInclusive<usize>>, rows, top_k, vocab_rows| {
            kernel_takes(served.as_ref(), rows, top_k, vocab_rows, 1)
        };
        assert!(takes(&volta, 6, 16, 154_880));
        assert!(takes(&volta, 64, 16, 154_880));
        // More rows than one call takes, although rule 2 holds at every row count.
        assert!(!takes(&volta, 65, 16, 154_880));
        // Every candidate count the kernel accepts, none outside.
        for (top_k, taken) in [(0, false), (1, true), (8, true), (32, true), (33, false)] {
            assert_eq!(takes(&volta, 6, top_k, 154_880), taken, "top_k {top_k}");
        }
        // More candidates than the weight has rows.
        assert!(!takes(&volta, 6, 16, 15));
        // An architecture without a measurement.
        assert!(!takes(&None, 6, 16, 154_880));
    }
}
