// SPDX-License-Identifier: Apache-2.0
// Tensor-core decode GEMM for FP8 E4M3 weights stored row-major [N, K] with
// block scales on a [ceil(N / block_n), ceil(K / block_k)] grid: FP32 scales
// (layouts ONECAT_LAYOUT_FP8_BLOCK32 and ONECAT_LAYOUT_ROW_MAJOR of
// onecat_gemm_fp8: 128 x 128 and 32 x 32 blocks, per-row and per-tensor scales)
// or the E8M0 bytes of 1 x 32 blocks (ONECAT_LAYOUT_FP8_MX32). The scale type
// is a template parameter of the kernels; whatever fixes the summation order is
// the same for both, so the two layouts of one weight give the same bytes. The
// weight is the MMA operand A (rows = output columns), the activations the
// operand B (columns = tokens), so one warp instruction serves 8 tokens at the
// price of one and the time of M = 2 and M = 8 is the weight traffic. The codes
// are read in place (no repack, no workspace); the scale of a block is applied
// as an FP32 factor to the FP32 sum of its MMAs and the result is rounded once,
// to FP16. Limit: the factor is the scale times 256, so E8M0 exponents 247 to
// 254 (FP32 scales from 2^120 on) make it infinite, and a block whose partial
// sum is exactly zero then gives NaN instead of 0, as a zero code does on the
// GEMV. Weights are nowhere near these scales. Volta: mma.m8n8k4 (kernel: fp8_dense_tc_kernels.cuh, launches:
// fp8_dense_tc.cu). Turing: mma.m16n8k8 (fp8_dense_tc_sm75.cu). Each library
// builds the kernel of its architecture; the selection point is the same.
//
// One selection point (`fp8_tc_decode_served` for the call, then
// `fp8_tc_weight_served` for its weight on the device) and one launch entry,
// `launch_fp8_tc_decode`; all called from launch_fp8_direct_kernel
// (fp8_gemm_decode.cu), the path of M <= 16 and of calls without a workspace.
//
// Rows are independent of the call they are part of: the order in which the K
// products of one output are summed depends on N, K, the scale grid and the SM
// count of the device only (the warps that split K and, on Turing, the width
// of the weight loads), never on M or on the position of the row. A row
// therefore gives the same bytes at every M >= 2 this path serves, which is
// what the CUDA-core GEMV it replaces guarantees. M = 1 stays on that GEMV (one
// token wastes seven of the eight MMA columns) and sums in its order.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "onecat/ops_gemm.h"

namespace onecat::sm70::fp8_detail {

// Tokens one MMA column group serves (the n of mma.m8n8k4).
inline constexpr int kFp8TcTokenGroup = 8;
// K one MMA operand load covers (16 code bytes); K is read in these chunks.
inline constexpr int kFp8TcKChunk = 16;
// K of one scale step of the kernel: two chunks share the scale of a 32-K
// block.
inline constexpr int kFp8TcKBlock = 2 * kFp8TcKChunk;
// Rows a launch can address: grid.y counts CTA columns of 16 tokens.
inline constexpr int kFp8TcMaxTokens = 2 * kFp8TcTokenGroup * 65535;

// CTA shape of a launch: warps splitting K, 8-row weight tiles and 8-token
// groups per CTA.
struct Fp8TcShape {
  int warps;
  int row_tiles;
  int token_groups;
};

// log2 of the 32-K blocks one FP32 scale covers along K, for a scale grid the
// kernel can index: block_k a power of two from 32 on, or a single scale column
// (block_k >= k; any shift that maps every block to column 0 serves). -1: the
// kernel does not read this grid.
constexpr int fp8_tc_kb_shift(int k, int block_k) {
  if (block_k >= k) return 30;
  if (block_k < kFp8TcKBlock || (block_k & (block_k - 1)) != 0) return -1;
  int shift = 0;
  while ((kFp8TcKBlock << shift) < block_k) ++shift;
  return shift;
}

// What the kernel reads by the sizes of a call onecat_gemm_fp8 has validated
// (M, N, K >= 1) and resolved (block sizes >= 1): two tokens or more, whole
// 16-K chunks, a scale grid it can index.
constexpr bool fp8_tc_sizes_served(int m, int k, int block_k) {
  return m >= 2 && m <= kFp8TcMaxTokens && k % kFp8TcKChunk == 0 &&
         fp8_tc_kb_shift(k, block_k) >= 0;
}

// K of one step of the kernels' K loop, and the 32-K blocks in it.
inline constexpr int kFp8TcStepK = 128;
inline constexpr int kFp8TcBlocksPerStep = kFp8TcStepK / kFp8TcKBlock;

// Whether every step of an MX32 call finds its four scale bytes in one aligned
// word: whole steps, and a scale base (a row then holds a multiple of four
// bytes) on a word boundary.
inline bool fp8_tc_scale_words(const OnecatGemmFp8Desc* desc) {
  return desc->k % kFp8TcStepK == 0 &&
         (reinterpret_cast<uintptr_t>(desc->weight_scales) & 3u) == 0u;
}

// Turing: whether every step of a call loads the scales of a weight row in one
// access, a word of E8M0 bytes (fp8_tc_scale_words) or, for FP32 scales of 32-K
// blocks, a vector of the four of a step (two of half a step): whole steps, so
// that every row holds a multiple of four scales and no vector reaches past
// it, and a scale base on a 16-byte boundary.
inline bool fp8_tc_sm75_wide_scales(const OnecatGemmFp8Desc* desc,
                                    int block_k) {
  if (desc->layout == ONECAT_LAYOUT_FP8_MX32) return fp8_tc_scale_words(desc);
  return block_k == kFp8TcKBlock && desc->k % kFp8TcStepK == 0 &&
         (reinterpret_cast<uintptr_t>(desc->weight_scales) & 15u) == 0u;
}

// Whether the tensor-core GEMM reads a call: one of the row-major layouts, the
// sizes above and 16-byte aligned codes and input (the kernel loads 16-byte
// vectors). `block_k` is the resolved block size of the call. Everything else
// keeps the CUDA-core GEMV.
inline bool fp8_tc_decode_served(const OnecatGemmFp8Desc* desc, int block_k) {
  if (desc->layout != ONECAT_LAYOUT_FP8_BLOCK32 &&
      desc->layout != ONECAT_LAYOUT_ROW_MAJOR &&
      desc->layout != ONECAT_LAYOUT_FP8_MX32) {
    return false;
  }
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(desc->weight_codes) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(desc->input) & 15u) == 0u);
  return aligned16 && fp8_tc_sizes_served(desc->m, desc->k, block_k);
}

// 16-row weight tiles of N outputs (the m of mma.m16n8k8).
inline constexpr int kFp8TcSm75TileRows = 16;
constexpr int fp8_tc_sm75_tiles(int n) {
  return (n + kFp8TcSm75TileRows - 1) / kFp8TcSm75TileRows;
}

// Turing: the weights the m16n8k8 kernel serves at every M (the route must not
// depend on M, see above), by the 16-row tiles a weight gives every SM of the
// device and by K. Timed against the GEMV on 72 SMs at M = 2, where it gains
// least, the kernel was ahead from more than two tiles per SM on at every K, and
// from K 2048 on at every N. Below K 2048 and up to two tiles per SM it was
// slower for some sizes; those weights keep the GEMV at every M.
inline constexpr int kFp8TcSm75WaveTilesPerSm = 2;
inline constexpr int kFp8TcSm75SmallMinK = 2048;
constexpr bool fp8_tc_sm75_weight_served(int n, int k, int sm_count) {
  return k >= kFp8TcSm75SmallMinK ||
         fp8_tc_sm75_tiles(n) > kFp8TcSm75WaveTilesPerSm * sm_count;
}

// The Volta kernel serves a weight of any size, the Turing kernel those above.
#if defined(ONECAT_TARGET_SM75)
inline constexpr bool kFp8TcServesAnyWeight = false;
#else
inline constexpr bool kFp8TcServesAnyWeight = true;
#endif

// Whether the kernel of this library serves a weight of N outputs and K inputs
// on a device with `sm_count` SMs, at every M of a call `fp8_tc_decode_served`
// accepts.
constexpr bool fp8_tc_weight_served(int n, int k, int sm_count) {
  return kFp8TcServesAnyWeight || fp8_tc_sm75_weight_served(n, k, sm_count);
}

// The CTA shape for a call of M tokens and N outputs on a device with
// `sm_count` SMs.
//  * warps: 4 when the grid of 8-row tiles holds at least two CTAs per SM;
//    a smaller grid leaves SMs idle unless 8 warps share the K range of each
//    CTA. Independent of M: the warps fix the summation order (see above).
//  * token groups: two per CTA from M = 9 on (M <= 16 in one CTA column).
//  * row tiles: two per CTA amortise the activation loads of two token groups
//    as long as the halved grid still gives every SM two CTAs. Such a grid
//    never has 8 warps, so there is no kernel of 8 warps and two row tiles.
constexpr Fp8TcShape select_fp8_tc_shape(int m, int n, int sm_count) {
  const int tiles = (n + 7) / 8;
  const int warps = tiles < 2 * sm_count ? 8 : 4;
  const int token_groups = m > kFp8TcTokenGroup ? 2 : 1;
  const int row_tiles =
      (token_groups == 2 && (n + 15) / 16 >= 2 * sm_count) ? 2 : 1;
  return {warps, row_tiles, token_groups};
}

// CTAs of 4 warps an SM holds at once (the launch bounds of the Volta kernel).
inline constexpr int kFp8TcFourWarpCtasPerSm = 4;
// 8-row tiles per SM from which a grid counts as very large.
inline constexpr int kFp8TcVeryLargeTilesPerSm = 64;

// The Volta CTA shape for E8M0 scales: that of the FP32 scales, except that one
// token group also takes two row tiles per CTA
//  * when the halved grid fills whole waves of resident CTAs, the last one to
//    within a tenth (a half-empty last wave loses more than the second tile
//    saves);
//  * on a very large grid, whose rows are then read in longer runs.
// The warps, and with them the summation order, stay those of the FP32 scales.
constexpr Fp8TcShape select_fp8_tc_shape_mx32(int m, int n, int sm_count) {
  Fp8TcShape shape = select_fp8_tc_shape(m, n, sm_count);
  if (shape.token_groups != 1) return shape;
  const int wave = kFp8TcFourWarpCtasPerSm * sm_count;
  const int halved = (n + 15) / 16;
  const int last = halved % wave;
  const bool fills_waves =
      10 * halved >= 9 * wave && (10 * last <= wave || 10 * last >= 9 * wave);
  if (fills_waves || (n + 7) / 8 >= kFp8TcVeryLargeTilesPerSm * sm_count) {
    shape.row_tiles = 2;
  }
  return shape;
}

// CTA shape of a Turing launch: warps splitting K, 8-token groups per CTA, and
// whether a lane loads 16 contiguous code bytes of a 64-K pair of blocks (else
// the 8 of one 32-K block).
struct Fp8TcShapeSm75 {
  int warps;
  int token_groups;
  bool wide_loads;
};

// The Turing CTA shape for a call of M tokens, N outputs and K inputs with
// scale blocks of `block_k` on a device with `sm_count` SMs.
//  * warps: 8 while the 16-row weight tiles give every SM at most one CTA, so
//    that two warps of a CTA share each half of the K range; from more than one
//    tile per SM on 4. Unlike select_fp8_tc_shape the bound is one tile, not
//    two: with 4 warps an SM runs two CTAs beside each other, and between one
//    and two tiles per SM that was faster than 8 warps in one CTA on each SM.
//  * wide loads: when a scale covers at least the 64-K pair a wide load spans.
//  * token groups: two per CTA from M = 9 on.
// Warps and load width fix the summation order and do not depend on M.
constexpr Fp8TcShapeSm75 select_fp8_tc_shape_sm75(int m, int n, int k,
                                                  int block_k, int sm_count) {
  const int tiles = fp8_tc_sm75_tiles(n);
  return {tiles <= sm_count ? 8 : 4, m > kFp8TcTokenGroup ? 2 : 1,
          fp8_tc_kb_shift(k, block_k) >= 1};
}

// Warps of the Turing kernel an SM holds at once (its launch bounds): 512
// threads, which leaves a thread the 128 registers the kernel needs.
inline constexpr int kFp8TcSm75WarpsPerSm = 16;

// grid.x of a Turing launch over `tiles` 16-row weight tiles and
// `token_columns` CTA columns of tokens (grid.y) with CTAs of `warps` warps: a
// column gets no more CTAs than its share of those the device holds at once,
// and as few as take the same number of tiles each (a CTA takes every grid-th
// tile; fewer CTAs than that number take one less). The CTAs of a larger grid
// that wait for a free SM run behind the others on their own: with 288
// resident CTAs and K 5120, 289 tiles as 289 CTAs took 47.1 us against 43.7 us
// for 288.
constexpr int fp8_tc_sm75_grid(int tiles, int token_columns, int warps,
                               int sm_count) {
  const int resident = sm_count * (kFp8TcSm75WarpsPerSm / warps);
  const int column_share =
      resident > token_columns ? resident / token_columns : 1;
  const int tiles_per_cta = (tiles + column_share - 1) / column_share;
  return (tiles + tiles_per_cta - 1) / tiles_per_cta;
}

// Launches the kernel for a call `fp8_tc_decode_served` accepted, of a weight
// `fp8_tc_weight_served` accepted. `sm_count`: SMs of the device the stream
// runs on (not device 0).
OnecatStatus launch_fp8_tc_decode(const OnecatGemmFp8Desc* desc, int block_n,
                                  int block_k, int sm_count,
                                  cudaStream_t stream);

}  // namespace onecat::sm70::fp8_detail
