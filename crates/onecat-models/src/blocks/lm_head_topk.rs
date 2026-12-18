// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Full-vocabulary Top-K of `UnifiedLmHead` rows: the unary candidates of the
// DFlash2 candidate selector. One dispatch by the head's weight: the INT4-QPN4 / INT8-QPN8 copies
// with FP16 certification (FP16 heads that built them), the exact FP8 Top-K straight on a
// block-scaled FP8 head (MXFP8, block-128; no copy, no logits row) for up to `FP8_TOPK_MAX_ROWS`
// rows, or the logits through the head followed by a local Top-K.

use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::lm_head as ops_lm_head;
use onecat_ops::spec as ops_spec;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, OnecatLmHeadFp8TopkDesc, OnecatLmHeadQpnDesc, OnecatLocalTopkDesc,
    OnecatQuantLayout, OnecatStream, Session,
};

use crate::LinearWeight;

use super::{LmHeadWeight, UnifiedLmHead};

/// Most rows the QPN Top-K kernels take per launch.
const TOPK_KERNEL_ROWS: usize = 64;

/// Most input rows for which the exact FP8 Top-K kernel serves a block-scaled FP8 head. The kernel
/// reads the head's codes ceil(rows / 8) times, the logits GEMM plus local Top-K reads them once,
/// so above this row count the logits path wins. Crossover measured with `bench_lm_head_topk` on
/// the real GLM-5.3 head (MXFP8 [154 880, 4096], top-16, CUDA graph, 5 pairs of rounds; one
/// logits GEMM for all rows, the faster of the two paths a head can take): the kernel is faster
/// up to 48 rows on a V100 (5719 against 6336 us) and up to 40 rows on an RTX 8000 (6252 against
/// 6382 us), and slower from 49 / 41 rows on (V100 6625 against 6338 us, RTX 7435 against 6380 us).
/// The smaller of the two crossovers holds on both architectures.
pub(crate) const FP8_TOPK_MAX_ROWS: usize = 40;

const _: () = assert!(FP8_TOPK_MAX_ROWS <= TOPK_KERNEL_ROWS);

/// The FP8 Top-K kernel scores `n` rows of width `k` read from the weight; the caller addresses the
/// input by `hidden_size` and ids the vocabulary slice by `vocab_local`.
fn check_fp8_head_shape(n: i32, k: i32, vocab_local: i32, hidden_size: i32) -> Result<()> {
    if n != vocab_local || k != hidden_size {
        bail!(
            "FP8 LM head Top-K: weight is [{n}, {k}], the head expects [{vocab_local}, {hidden_size}]"
        );
    }
    Ok(())
}

impl UnifiedLmHead {
    /// Writes the `top_k` best vocabulary rows of this rank's slice (FP32 score and global id, best
    /// first) for each of the `rows` FP16 hidden rows at `input` into `out_vals` / `out_ids`
    /// (`[rows, top_k]`). `ws_ptr` / `ws_bytes` is scratch: the projection of the logits path and
    /// the candidate lists of the FP8 path (at least `lm_head_fp8_topk_workspace_bytes(rows, top_k)`
    /// when the FP8 kernel serves the call). CUDA-graph capturable.
    #[allow(clippy::too_many_arguments)]
    pub fn topk_rows(
        &self,
        sess: &Session,
        input: DevicePtr,
        rows: usize,
        top_k: i32,
        out_vals: DeviceMutPtr,
        out_ids: DeviceMutPtr,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let h_bytes = (self.hidden_size as usize) * 2;
        let k = top_k as usize;
        let at = |row: usize| {
            (
                input.byte_add(row * h_bytes),
                out_vals.byte_add(row * k * 4).as_typed_mut_ptr::<f32>(),
                out_ids.byte_add(row * k * 4).as_typed_mut_ptr::<i32>(),
            )
        };
        if rows <= FP8_TOPK_MAX_ROWS
            && let LmHeadWeight::Linear(LinearWeight::Fp8 {
                codes,
                scales,
                layout,
                block_n,
                block_k,
                n,
                k: hidden,
            }) = self.weight
        {
            if !matches!(
                layout,
                OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32
                    | OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR
            ) {
                bail!("FP8 LM head Top-K needs row-major codes, the head has layout {layout:?}");
            }
            check_fp8_head_shape(n, hidden, self.vocab_local, self.hidden_size)?;
            let (x, vals, ids) = at(0);
            return ops_lm_head::lm_head_fp8_topk(
                &OnecatLmHeadFp8TopkDesc {
                    input: x.as_ptr(),
                    weight_codes: codes.as_ptr(),
                    weight_scales: scales.as_typed_ptr::<f32>(),
                    out_vals: vals,
                    out_ids: ids,
                    workspace: ws_ptr.as_mut_ptr(),
                    workspace_bytes: ws_bytes,
                    m: rows as i32,
                    n,
                    k: hidden,
                    block_n,
                    block_k,
                    vocab_offset: self.vocab_offset,
                    top_k,
                },
                stream,
            );
        }

        let fp16_weight = self.weight.as_fp16_ptr();
        let qpn4 = self.qpn4_draft().filter(|_| {
            fp16_weight.is_some()
                && matches!(self.hidden_size, 2048 | 2560)
                && (self.vocab_local % 32) == 0
                && self.vocab_local >= 10_240
        });
        let qpn8 = self.qpn8_target().filter(|_| {
            (self.vocab_local % 32) == 0
                && (self.hidden_size % 128) == 0
                && self.vocab_local >= top_k
        });
        if let Some(packed) = qpn4.or(qpn8) {
            let fp16_w = fp16_weight.map_or(ptr::null(), |p| p.as_ptr());
            for row_off in (0..rows).step_by(TOPK_KERNEL_ROWS) {
                let chunk = (rows - row_off).min(TOPK_KERNEL_ROWS);
                let (x, vals, ids) = at(row_off);
                let desc = OnecatLmHeadQpnDesc {
                    input: x.as_ptr(),
                    codes: packed.codes.as_ptr(),
                    scales_f16: packed.scales_f16.as_ptr(),
                    fp16_weight: fp16_w,
                    out_vals: vals,
                    out_ids: ids,
                    m: chunk as i32,
                    n: self.vocab_local,
                    k: self.hidden_size,
                    vocab_offset: self.vocab_offset,
                    ..Default::default()
                };
                if qpn4.is_some() {
                    ops_lm_head::lm_head_int4_qpn4_topk_sm70(&desc, top_k, stream)?;
                } else {
                    ops_lm_head::lm_head_int8_qpn8_topk_sm70(&desc, top_k, stream)?;
                }
            }
            return Ok(());
        }

        let chunk_cap = self.max_logit_rows_cap().max(1);
        let (local_vocab, vocab_off) = if self.is_sharded() {
            (self.vocab_local, self.vocab_offset)
        } else {
            (self.vocab_size, 0)
        };
        for row_off in (0..rows).step_by(chunk_cap) {
            let chunk = (rows - row_off).min(chunk_cap);
            let (x, vals, ids) = at(row_off);
            self.project_logits_only(sess, x, chunk as i32, ws_ptr, ws_bytes, 8, 0, stream)?;
            ops_spec::local_topk_fp16(
                &OnecatLocalTopkDesc {
                    logits: self.logits_ptr(),
                    temperatures: ptr::null(),
                    probe_token_ids: ptr::null(),
                    out_topk_vals: vals,
                    out_topk_ids: ids,
                    out_local_lse: ptr::null_mut(),
                    out_probe_vals: ptr::null_mut(),
                    out_packed: ptr::null_mut(),
                    num_rows: chunk as i32,
                    local_vocab_size: local_vocab,
                    vocab_offset: vocab_off,
                    k: top_k,
                    rows_per_seq: 1,
                    logits_fp32: false,
                },
                stream,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp8_head_shape_must_match_the_head() {
        assert!(check_fp8_head_shape(154_880, 4096, 154_880, 4096).is_ok());
        let slice = check_fp8_head_shape(77_440, 4096, 154_880, 4096).unwrap_err();
        assert!(slice.to_string().contains("[77440, 4096]"), "{slice}");
        assert!(check_fp8_head_shape(154_880, 2048, 154_880, 4096).is_err());
    }
}
