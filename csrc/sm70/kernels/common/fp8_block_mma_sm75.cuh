// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) building block of the MXFP8 / block-scaled FP8 tensor-core
// GEMMs that read row-major E4M3 codes in place: the dense decode GEMM
// (fp8_dense_tc_sm75.cu) and the exact Top-K LM head
// (fp8_lm_head_topk_sm75.cu).
//
// Weights are the MMA operand A (16 rows x 8 K), activations the operand B (8 K
// x 8 rows). Lane (g, t) = (lane >> 2, lane & 3) holds the 8 contiguous code
// bytes [8t, 8t + 8) of one 32-K block for the weight rows g and g + 8, and the
// 8 halves of the same K range of input row g. MMA step s multiplies the K
// pairs s of the four lanes of a quad, which is the dot product of the block
// with K permuted inside it. All four lanes of an MMA lie inside ONE K block,
// so the block factor applies to the FP32 sum of the four steps, per weight
// row; no scale is folded into FP16 weights (a weight times 2^(e - 127) leaves
// the FP16 range). C fragment: c0 c1 = weight row g, input rows 2t and 2t + 1;
// c2 c3 = weight row g + 8. STRICT HYGIENE: Zero Torch / Python / getenv. lmem
// == 0. No HMMA.884.
#pragma once

#include "mma_sm75.cuh"
#include "sm70_common.cuh"
#include "sm70_weight_loaders.cuh"

namespace onecat::sm75 {

// Four half2 pairs of 8 contiguous K (pair s = K 2s, 2s + 1), divided by 256.
struct Fp8BlockPairs {
  uint32_t pair[4];
};

__device__ __forceinline__ Fp8BlockPairs expand_fp8_block(const uint2 codes) {
  half2 h0, h1, h2, h3;
  onecat::sm70::fp8x4_linear_to_half2x2_unscaled(codes.x, h0, h1);
  onecat::sm70::fp8x4_linear_to_half2x2_unscaled(codes.y, h2, h3);
  using onecat::sm70::wload::h2_bits;
  return {{h2_bits(h0), h2_bits(h1), h2_bits(h2), h2_bits(h3)}};
}

// block = (weight rows g, g + 8) x (input rows) of one 32-K block, unscaled:
// four MMAs. `x` is the lane's 8 halves of the block (pair s = word s).
__device__ __forceinline__ void mma_fp8_block(float (&block)[4],
                                              const Fp8BlockPairs& row_g,
                                              const Fp8BlockPairs& row_g8,
                                              const uint4 x) {
  mma_m16n8k8_f16_f32(block, row_g.pair[0], row_g8.pair[0], x.x);
  mma_m16n8k8_f16_f32(block, row_g.pair[1], row_g8.pair[1], x.y);
  mma_m16n8k8_f16_f32(block, row_g.pair[2], row_g8.pair[2], x.z);
  mma_m16n8k8_f16_f32(block, row_g.pair[3], row_g8.pair[3], x.w);
}

}  // namespace onecat::sm75
