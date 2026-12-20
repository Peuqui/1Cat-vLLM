// SPDX-License-Identifier: Apache-2.0
//! The INT8 (QPN8) copies of the DFlash2 projections that live in the pack, and the one rule that
//! says which FP16 tensors a pack keeps next to them.
//!
//! The draft runs on 1 to a few dozen rows and reads each projection as per-row signed INT8 with a
//! scale per 128 values of K (`int8_qpn8_quant_pack_concat_kernel`). The packer quantises on the
//! CPU, bit for bit as that kernel does, so the engine neither quantises at load nor keeps an
//! FP16 copy of a projection it never reads.

use anyhow::{Result, bail, ensure};

use crate::gguf_dequant::{f16_to_f32, f32_to_f16};

/// Values of K that share one scale.
pub const M8_K_BLOCK: usize = 128;
/// Rows of N that form one tile of the code layout (and the unit `N` must be a multiple of).
pub const M8_N_TILE: usize = 32;
/// The INT8 kernel serves 1 to this many rows; above it the engine reads the FP16 weight.
pub const M8_MAX_ROWS: usize = 128;
/// `dflash2.m8.meta` row limit of a pack that keeps every FP16 tensor (any row count works).
pub const UNBOUNDED_DRAFT_ROWS: usize = i32::MAX as usize;
/// Name of the int32 tensor `[max_draft_rows, o_scaled]` that marks a pack with INT8 copies.
pub const M8_META_TENSOR: &str = "dflash2.m8.meta";

/// The projections of a draft model that have an INT8 copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftTensor {
    /// Context projection of the tapped hidden states (all taps to `hidden`).
    Fc,
    Q,
    K,
    V,
    O,
    AttnConv,
    MlpConv,
    GateUp,
    Down,
}

/// Whether the engine runs `rows` draft rows through the INT8 copy. The one decision both the
/// engine's dispatch and the packer's [`needs_fp16`] follow.
#[inline]
pub fn uses_m8(rows: usize) -> bool {
    (1..=M8_MAX_ROWS).contains(&rows)
}

/// Whether a pack that serves at most `max_rows` draft rows must keep the FP16 tensor of
/// `tensor`. `Fc`, `K` and `V` also project the context, in chunks of any size, so their FP16 stays.
/// Everything else is read only for draft rows, from the INT8 copy while [`uses_m8`] holds.
/// (Qwen4 reads some of these in FP16 on further paths; its packs are always unbounded.)
#[inline]
pub fn needs_fp16(tensor: DraftTensor, max_rows: usize) -> bool {
    match tensor {
        DraftTensor::Fc | DraftTensor::K | DraftTensor::V => true,
        _ => !uses_m8(max_rows),
    }
}

/// Whether `n` rows of `k` values have an INT8 copy: N in whole tiles, K in whole scale blocks.
#[inline]
pub fn m8_packable(total_n: usize, k: usize) -> bool {
    total_n > 0 && total_n.is_multiple_of(M8_N_TILE) && k > 0 && k.is_multiple_of(M8_K_BLOCK)
}

/// Bytes of the INT8 codes of an `n` x `k` weight.
#[inline]
pub fn m8_code_bytes(total_n: usize, k: usize) -> usize {
    total_n * k
}

/// Bytes of the FP16 scales of an `n` x `k` weight (`k / 128` per row).
#[inline]
pub fn m8_scale_bytes(total_n: usize, k: usize) -> usize {
    (k / M8_K_BLOCK) * total_n * 2
}

/// Tensor names of the INT8 copy `prefix` (`<prefix>.codes`, `<prefix>.scales`).
pub fn m8_names(prefix: &str) -> (String, String) {
    (format!("{prefix}.codes"), format!("{prefix}.scales"))
}

/// What the pack says about its INT8 copies (`dflash2.m8.meta`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct M8Meta {
    /// The most draft rows the pack serves; a pack made for more keeps the FP16 tensors that need it.
    pub max_draft_rows: usize,
    /// The `o_proj` output is carried in FP16 as `actual / 256` (`DFLASH_SM70_WIDE_OUTPUT_SCALE`).
    pub o_scaled: bool,
}

impl M8Meta {
    pub fn encode(self) -> [i32; 2] {
        [
            i32::try_from(self.max_draft_rows).unwrap_or(i32::MAX),
            i32::from(self.o_scaled),
        ]
    }

    pub fn decode(values: &[i32]) -> Result<Self> {
        let &[rows, o_scaled] = values else {
            bail!("{M8_META_TENSOR} holds {} values, expected 2", values.len());
        };
        ensure!(
            rows > 0,
            "{M8_META_TENSOR}: max_draft_rows {rows} must be positive"
        );
        Ok(Self {
            max_draft_rows: rows as usize,
            o_scaled: o_scaled != 0,
        })
    }
}

/// INT8 codes and FP16 scales of one weight, in the layout the INT8 GEMM reads.
pub struct M8Pack {
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
}

/// Quantises `total_n` rows of `k` FP16 values (little endian, rows back to back, so concatenated
/// sources are simply their bytes in a row) exactly as `int8_qpn8_quant_pack_concat_kernel`:
/// per row and block of 128 values `scale = amax / 127`, `q = rne(v / scale)` clamped to +-127, the
/// scale stored times 128 as FP16; codes are `q + 128` in the tile layout of the kernel.
pub fn quantize_m8(fp16: &[u8], total_n: usize, k: usize) -> Result<M8Pack> {
    ensure!(m8_packable(total_n, k), "no INT8 copy for {total_n} x {k}");
    ensure!(
        fp16.len() == total_n * k * 2,
        "INT8 copy of {total_n} x {k} needs {} FP16 bytes, got {}",
        total_n * k * 2,
        fp16.len()
    );
    let groups_k16 = k / 16;
    let mut codes = vec![0u8; m8_code_bytes(total_n, k)];
    let mut scales = vec![0u8; m8_scale_bytes(total_n, k)];
    let mut block = [0.0f32; M8_K_BLOCK];
    for row in 0..total_n {
        let row_bytes = &fp16[row * k * 2..(row + 1) * k * 2];
        for kb in 0..k / M8_K_BLOCK {
            for (i, v) in block.iter_mut().enumerate() {
                let at = (kb * M8_K_BLOCK + i) * 2;
                *v = f16_to_f32(u16::from_le_bytes([row_bytes[at], row_bytes[at + 1]]));
            }
            let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let scale = amax / 127.0f32;
            let inv_scale = if scale > 0.0 { 1.0f32 / scale } else { 0.0 };
            let stored = if scale.is_finite() {
                (scale * 128.0f32).clamp(-65504.0, 65504.0)
            } else {
                0.0
            };
            let at = (kb * total_n + row) * 2;
            scales[at..at + 2].copy_from_slice(&f32_to_f16(stored).to_le_bytes());
            let (tile, c) = (row >> 5, row & 31);
            let q_lane = (c & 3) | (((c >> 3) & 3) << 2) | (((c >> 2) & 1) << 4);
            for (tid, v) in block.iter().enumerate() {
                let q = (v * inv_scale).round_ties_even().clamp(-127.0, 127.0) as i32;
                let lk = tid & 15;
                let position = (lk & 8) + ((lk & 7) >> 1) + ((lk & 1) << 2);
                let g16 = kb * 8 + (tid >> 4);
                let at = ((tile * groups_k16 + g16) * 32 + q_lane) * 16 + position;
                codes[at] = (q + 128) as u8;
            }
        }
    }
    Ok(M8Pack { codes, scales })
}

#[cfg(test)]
#[path = "dflash2_int8_tests.rs"]
mod tests;
