// SPDX-License-Identifier: Apache-2.0
// Volta (mma.m8n8k4) tensor-core decode GEMM for block-scaled FP8 weights, and
// the architecture dispatch of the block-scaled FP8 decode path. See
// fp8_dense_tc.h for the shared design.
//
// Fragment mapping. The warp is four quad-pairs (QP q = lane bits 2..3), each
// an independent 8 x 8 x 4 MMA. A thread's index inside its QP is j = (lane &
// 3) + 4 * (lane bit 4): it supplies row j of operand A (a weight row) and
// column j of operand B (a token). All QPs of the warp share the same eight
// rows and eight tokens but take different K: QP q reads the 16 K of chunk q of
// a 64-K window, so the four QPs of a row read 64 contiguous bytes (one 32-byte
// sector per block) and the 32 lanes of one load touch 8 weight rows instead
// of 32. A 16-K chunk lies inside one 32-K block (QP 0, 1 block 2s; QP 2, 3
// block 2s + 1), so the E8M0 factor of a QP's accumulator is one per weight
// row. The C fragment of a thread holds weight rows r and r + 2 and four
// tokens, hence two scale bytes per block; the sums over the four QPs are
// formed once, after the K loop. STRICT HYGIENE: Zero Torch / Python / getenv.
// lmem == 0.

#include "fp8_dense_tc_common.cuh"

#include "../common/sm70_weight_loaders.cuh"

namespace {

using onecat::sm70::fp8x4_linear_to_half2x2_unscaled;
using onecat::sm70::MmaAcc8;
using onecat::sm70::fp8_detail::kFp8TokenGroup;
using onecat::sm70::fp8_detail::load_block_factors;
using onecat::sm70::fp8_detail::ScaleGeometry;
using onecat::sm70::wload::h2_bits;

// A window is 64 K (four 16-K chunks, one per QP); windows per iteration of the
// K loop.
constexpr int kWindowsPerStep = 2;

// Eight half2 of one 16-K chunk of one weight row (pair p = K 2p, 2p + 1),
// divided by 256.
struct ChunkPairs {
  half2 p[8];
};

__device__ __forceinline__ ChunkPairs expand_chunk(const uint4 q) {
  ChunkPairs c;
  fp8x4_linear_to_half2x2_unscaled(q.x, c.p[0], c.p[1]);
  fp8x4_linear_to_half2x2_unscaled(q.y, c.p[2], c.p[3]);
  fp8x4_linear_to_half2x2_unscaled(q.z, c.p[4], c.p[5]);
  fp8x4_linear_to_half2x2_unscaled(q.w, c.p[6], c.p[7]);
  return c;
}

// acc += A(8 rows x 16 K) * B(16 K x 8 tokens): four m8n8k4 steps.
__device__ __forceinline__ void mma_chunk(MmaAcc8& acc, const ChunkPairs& w,
                                          const uint4 x_first,
                                          const uint4 x_second) {
  acc.mma(h2_bits(w.p[0]), h2_bits(w.p[1]), x_first.x, x_first.y);
  acc.mma(h2_bits(w.p[2]), h2_bits(w.p[3]), x_first.z, x_first.w);
  acc.mma(h2_bits(w.p[4]), h2_bits(w.p[5]), x_second.x, x_second.y);
  acc.mma(h2_bits(w.p[6]), h2_bits(w.p[7]), x_second.z, x_second.w);
}

// total += block * (factor of row r for v0 v1 v4 v5, of row r + 2 for v2 v3 v6
// v7).
__device__ __forceinline__ void accumulate_scaled(MmaAcc8& total,
                                                  const MmaAcc8& block,
                                                  float f_row, float f_row2) {
  total.v0 = fmaf(block.v0, f_row, total.v0);
  total.v1 = fmaf(block.v1, f_row, total.v1);
  total.v2 = fmaf(block.v2, f_row2, total.v2);
  total.v3 = fmaf(block.v3, f_row2, total.v3);
  total.v4 = fmaf(block.v4, f_row, total.v4);
  total.v5 = fmaf(block.v5, f_row, total.v5);
  total.v6 = fmaf(block.v6, f_row2, total.v6);
  total.v7 = fmaf(block.v7, f_row2, total.v7);
}

// Sum over the four QPs (lane bits 2 and 3).
__device__ __forceinline__ float sum_quad_pairs(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  return v + __shfl_xor_sync(0xFFFFFFFFu, v, 8);
}

__device__ __forceinline__ void reduce_quad_pairs(MmaAcc8& v) {
  v.v0 = sum_quad_pairs(v.v0);
  v.v1 = sum_quad_pairs(v.v1);
  v.v2 = sum_quad_pairs(v.v2);
  v.v3 = sum_quad_pairs(v.v3);
  v.v4 = sum_quad_pairs(v.v4);
  v.v5 = sum_quad_pairs(v.v5);
  v.v6 = sum_quad_pairs(v.v6);
  v.v7 = sum_quad_pairs(v.v7);
}

// RowTiles: 8-row tiles of weights per CTA; TokenGroups: 8-token groups per CTA
// (M <= 8 * groups). kFloat: FP32 block scales (else E8M0 bytes). kFull: no K
// tail in the 128-K step and, for E8M0, 4-byte aligned scale rows (word loads).
// 16 / Warps CTAs per SM: 512 threads, so a thread has up to 128 registers.
template <int Warps, int RowTiles, int TokenGroups, bool kFloat, bool kFull>
__global__ __launch_bounds__(Warps * 32, 16 / Warps) void fp8_tc_sm70_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const half* __restrict__ input, const half* __restrict__ bias,
    half* __restrict__ output, int m, int n, int k, int row_div,
    int row_stride_bytes, int kb_shift) {
  constexpr int kRows = 8 * RowTiles;
  constexpr int kTokens = kFp8TokenGroup * TokenGroups;
  __shared__ float partials[Warps][kTokens][kRows + 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad_pair = (lane >> 2) & 3;
  const int j = (lane & 3) + ((lane >> 4) & 1) * 4;
  const int blocks_k = k >> 5;
  const int windows = (blocks_k + 1) >> 1;
  const int row0 = static_cast<int>(blockIdx.x) * kRows;
  const int token0 = static_cast<int>(blockIdx.y) * kTokens;

  // Own weight row j of every tile (operand A) and own token j of every group
  // (operand B).
  const uint4* w_ptr[RowTiles];
  const uint8_t* s_row[RowTiles];
  const uint8_t* s_row2[RowTiles];
  // C fragment rows of this thread: r = 4 * (lane bit 4) + (lane & 1), and r
  // + 2.
  const int c_row = 4 * ((lane >> 4) & 1) + (lane & 1);
#pragma unroll
  for (int tile = 0; tile < RowTiles; ++tile) {
    const int own = min(row0 + 8 * tile + j, n - 1);
    w_ptr[tile] =
        reinterpret_cast<const uint4*>(codes + static_cast<size_t>(own) * k) +
        quad_pair;
    s_row[tile] = scales + static_cast<size_t>(
                               min(row0 + 8 * tile + c_row, n - 1) / row_div) *
                               row_stride_bytes;
    s_row2[tile] =
        scales +
        static_cast<size_t>(min(row0 + 8 * tile + c_row + 2, n - 1) / row_div) *
            row_stride_bytes;
  }
  const uint4* x_ptr[TokenGroups];
#pragma unroll
  for (int group = 0; group < TokenGroups; ++group) {
    const int token = min(token0 + 8 * group + j, m - 1);
    x_ptr[group] =
        reinterpret_cast<const uint4*>(input + static_cast<size_t>(token) * k) +
        2 * quad_pair;
  }

  MmaAcc8 total[RowTiles][TokenGroups];
#pragma unroll
  for (int tile = 0; tile < RowTiles; ++tile) {
#pragma unroll
    for (int group = 0; group < TokenGroups; ++group) total[tile][group].zero();
  }

  for (int window0 = warp * kWindowsPerStep; window0 < windows;
       window0 += Warps * kWindowsPerStep) {
    uint4 q[kWindowsPerStep][RowTiles];
    uint4 xa[kWindowsPerStep][TokenGroups], xb[kWindowsPerStep][TokenGroups];
    bool valid[kWindowsPerStep];
#pragma unroll
    for (int u = 0; u < kWindowsPerStep; ++u) {
      const int window = window0 + u;
      const int block = 2 * window + (quad_pair >> 1);
      valid[u] = kFull ? true : (window < windows && block < blocks_k);
      if (valid[u]) {
#pragma unroll
        for (int tile = 0; tile < RowTiles; ++tile)
          q[u][tile] = __ldcs(w_ptr[tile] + 4 * window);
#pragma unroll
        for (int group = 0; group < TokenGroups; ++group) {
          xa[u][group] = __ldg(x_ptr[group] + 8 * window);
          xb[u][group] = __ldg(x_ptr[group] + 8 * window + 1);
        }
      } else {
#pragma unroll
        for (int tile = 0; tile < RowTiles; ++tile)
          q[u][tile] = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int group = 0; group < TokenGroups; ++group) {
          xa[u][group] = make_uint4(0, 0, 0, 0);
          xb[u][group] = make_uint4(0, 0, 0, 0);
        }
      }
    }
    // Factors of the blocks this thread's QP covers in the two windows: blocks
    // 2 * window0 + (quad_pair >> 1) and + 2.
    float f_row[RowTiles][kWindowsPerStep], f_row2[RowTiles][kWindowsPerStep];
#pragma unroll
    for (int tile = 0; tile < RowTiles; ++tile) {
      const int kb = 2 * window0;
      load_block_factors<kFloat, kFull>(s_row[tile], kb, blocks_k, kb_shift,
                                        quad_pair >> 1, 2, f_row[tile]);
      load_block_factors<kFloat, kFull>(s_row2[tile], kb, blocks_k, kb_shift,
                                        quad_pair >> 1, 2, f_row2[tile]);
    }
#pragma unroll
    for (int u = 0; u < kWindowsPerStep; ++u) {
#pragma unroll
      for (int tile = 0; tile < RowTiles; ++tile) {
        const ChunkPairs w = expand_chunk(q[u][tile]);
#pragma unroll
        for (int group = 0; group < TokenGroups; ++group) {
          MmaAcc8 block;
          block.zero();
          mma_chunk(block, w, xa[u][group], xb[u][group]);
          // A window beyond the K tail holds zero weights and activations
          // (above), so it adds 0 times a finite factor.
          accumulate_scaled(total[tile][group], block, f_row[tile][u],
                            f_row2[tile][u]);
        }
      }
    }
  }

  // Sum the four QPs, then the warps. After the shuffles every lane of a
  // row-column position of QP 0 (lane bits 2..3 == 0) holds the sum; those
  // eight lanes write the 8 x 8 tile.
#pragma unroll
  for (int tile = 0; tile < RowTiles; ++tile) {
#pragma unroll
    for (int group = 0; group < TokenGroups; ++group) {
      reduce_quad_pairs(total[tile][group]);
      if (quad_pair == 0) {
        const int c_token = 8 * group + 2 * ((lane >> 1) & 1);
        const int row = 8 * tile + c_row;
        const MmaAcc8& t = total[tile][group];
        partials[warp][c_token + 0][row] = t.v0;
        partials[warp][c_token + 1][row] = t.v1;
        partials[warp][c_token + 0][row + 2] = t.v2;
        partials[warp][c_token + 1][row + 2] = t.v3;
        partials[warp][c_token + 4][row] = t.v4;
        partials[warp][c_token + 5][row] = t.v5;
        partials[warp][c_token + 4][row + 2] = t.v6;
        partials[warp][c_token + 5][row + 2] = t.v7;
      }
    }
  }
  __syncthreads();
  for (int e = tid; e < kTokens * kRows; e += Warps * 32) {
    const int token = e / kRows;
    const int row = e % kRows;
    const int out_row = token0 + token;
    const int col = row0 + row;
    if (out_row < m && col < n) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < Warps; ++w) sum += partials[w][token][row];
      if (bias != nullptr) sum += __half2float(__ldg(bias + col));
      output[static_cast<size_t>(out_row) * n + col] = __float2half_rn(sum);
    }
  }
}

template <int Warps, int RowTiles, int TokenGroups, bool kFloat, bool kFull>
OnecatStatus launch_variant(const OnecatGemmFp8Desc* desc,
                            const ScaleGeometry& scales, cudaStream_t stream) {
  constexpr int kRows = 8 * RowTiles;
  const dim3 grid(
      onecat::sm70::ceil_div(desc->n, kRows),
      onecat::sm70::ceil_div(desc->m, kFp8TokenGroup * TokenGroups));
  fp8_tc_sm70_kernel<Warps, RowTiles, TokenGroups, kFloat, kFull>
      <<<grid, Warps * 32, 0, stream>>>(
          static_cast<const uint8_t*>(desc->weight_codes),
          static_cast<const uint8_t*>(desc->weight_scales),
          static_cast<const half*>(desc->input),
          static_cast<const half*>(desc->bias),
          static_cast<half*>(desc->output), desc->m, desc->n, desc->k,
          scales.row_div, scales.row_stride_bytes, scales.kb_shift);
  return onecat::sm70::check_kernel_launch("fp8_tc_sm70_kernel");
}

template <int Warps, int RowTiles, int TokenGroups>
OnecatStatus launch_by_scale_layout(const OnecatGemmFp8Desc* desc,
                                    cudaStream_t stream) {
  const onecat::sm70::fp8_detail::ScaleGeometry scales =
      onecat::sm70::fp8_detail::scale_geometry(desc);
  const bool full = onecat::sm70::fp8_detail::fp8_tc_full_steps(desc);
  if (scales.is_float) {
    return full ? launch_variant<Warps, RowTiles, TokenGroups, true, true>(
                      desc, scales, stream)
                : launch_variant<Warps, RowTiles, TokenGroups, true, false>(
                      desc, scales, stream);
  }
  return full ? launch_variant<Warps, RowTiles, TokenGroups, false, true>(
                    desc, scales, stream)
              : launch_variant<Warps, RowTiles, TokenGroups, false, false>(
                    desc, scales, stream);
}

template <int Warps, int RowTiles>
OnecatStatus launch_by_token_groups(const OnecatGemmFp8Desc* desc,
                                    cudaStream_t stream) {
  if (onecat::sm70::fp8_detail::fp8_token_groups_per_cta(desc->m) == 1) {
    return launch_by_scale_layout<Warps, RowTiles, 1>(desc, stream);
  }
  return launch_by_scale_layout<Warps, RowTiles, 2>(desc, stream);
}

}  // namespace

namespace onecat::sm70::fp8_detail {

namespace {

// CTAs per SM (of 8 weight rows on Volta, 16 on Turing) from which a call with
// one token group counts as a very large grid, see select_fp8_tc_shape. Per
// architecture and scale layout; kNeverVeryLarge switches the rule off.
constexpr int kNeverVeryLarge = 1 << 16;
constexpr int kVoltaVeryLargeMx32CtasPerSm = 64;
constexpr int kVoltaVeryLargeBlockCtasPerSm = kNeverVeryLarge;
constexpr int kTuringVeryLargeMx32CtasPerSm = kNeverVeryLarge;
constexpr int kTuringVeryLargeBlockCtasPerSm = 48;

// CTAs of the 4-warp variant that are resident per SM (its launch bound is
// 16 / Warps), so one wave of the 4-warp grid.
constexpr int kFourWarpCtasPerSm = 4;
// Smallest K per token group for which the 8-warp CTA beats the 4-warp one on
// a grid larger than one wave (Turing, E8M0 scales): with a shorter K the K
// split over eight warps costs more than it saves.
constexpr int kEightWarpMinKPerTokenGroup = 2560;
// Share of a wave (in percent) by which the last wave of a grid may differ
// from full or empty and still count as filled.
constexpr int kWaveFillTolerancePercent = 10;

// True when `ctas` CTAs fill whole waves of `wave` CTAs: at least a (nearly)
// full wave, and a last wave that is (nearly) full or (nearly) empty.
bool grid_fills_waves(int ctas, int wave) {
  const int last = ctas % wave;
  return ctas * 100 >= (100 - kWaveFillTolerancePercent) * wave &&
         (last * 100 <= kWaveFillTolerancePercent * wave ||
          last * 100 >= (100 - kWaveFillTolerancePercent) * wave);
}

// What the kernels read of a block-scaled call (the descriptor check of
// onecat_gemm_fp8 already guarantees this for MX32): whole 32-K blocks and
// 16-byte aligned codes and input.
bool block_scaled_readable(const OnecatGemmFp8Desc* desc) {
  return fp32_block_scales_ok(desc) && desc->k % 32 == 0 &&
         (reinterpret_cast<uintptr_t>(desc->weight_codes) & 15u) == 0u &&
         (reinterpret_cast<uintptr_t>(desc->input) & 15u) == 0u;
}

}  // namespace

Fp8DecodePath select_fp8_decode_path(KernelArch arch,
                                     const OnecatGemmFp8Desc* desc) {
  if (desc->m == 1) return Fp8DecodePath::kGemv;
  if (desc->layout == ONECAT_LAYOUT_FP8_BLOCK32 &&
      !block_scaled_readable(desc)) {
    return Fp8DecodePath::kGemv;
  }
  return arch == KernelArch::kSm75 ? Fp8DecodePath::kTensorCoreSm75
                                   : Fp8DecodePath::kTensorCoreSm70;
}

OnecatStatus launch_fp8_tc(const OnecatGemmFp8Desc* desc, Fp8DecodePath path,
                           const Fp8TcShape& shape, cudaStream_t stream) {
  if (path == Fp8DecodePath::kTensorCoreSm75) {
    return onecat::sm75::launch_fp8_tc(desc, shape, stream);
  }
  if (shape.warps == 8 && shape.row_tiles == 1)
    return launch_by_token_groups<8, 1>(desc, stream);
  if (shape.warps == 8 && shape.row_tiles == 2)
    return launch_by_token_groups<8, 2>(desc, stream);
  if (shape.warps == 4 && shape.row_tiles == 1)
    return launch_by_token_groups<4, 1>(desc, stream);
  if (shape.warps == 4 && shape.row_tiles == 2)
    return launch_by_token_groups<4, 2>(desc, stream);
  onecat::detail::set_last_error(
      "fp8 tensor-core decode: unsupported CTA shape");
  return ONECAT_ERR_INVALID_ARG;
}

// The CTA shape of a call, from bench_fp8_dense_decode in sweep mode (V100 and
// RTX 8000, n 512 .. 154880, k 1536 .. 17408, M = 1 .. 16, both scale layouts,
// logs q-sweep-*, q-wave-*, fx-abab-*). What decides it is how the CTAs of the
// call fill the waves of CTAs that fit on the SMs:
//  * row tiles (Volta only; a second Turing tile does not fit in 128
//    registers): two tiles per CTA amortise the activation loads of two token
//    groups (M > 8) as long as the halved grid still gives every SM a CTA. With
//    one token group the second tile wins (up to 35 % at n = 5120) when the
//    halved grid fills whole waves of 4-warp CTAs (n = 4864, 5120, 5248,
//    10240) and loses (up to 13 %) when its last wave is half empty (n = 3072,
//    7680, 8704).
//  * very large grids (one token group): two row tiles on Volta (the weights
//    of a row tile are read in longer runs per CTA) and 8 warps on Turing.
//    E8M0 scales: n >= 40960 on the V100 (64 CTAs per SM; 0.4 to 5.7 %
//    faster, measured from n = 49152). With FP32
//    block scales a scale covers 128 K: on Volta the same switch is 1 to
//    1.3 % slower, so it stays off. On Turing the 8 warps are neutral up to
//    n = 98304 and 0.9 % faster at n = 154880 (M = 7, 8), and the wide FP32-
//    block loads, which win below n = 32768, cost 0.4 to 1.2 % from n = 65536
//    on (DRAM bound), so a very large grid (n >= 55296) takes 8 warps with the
//    narrow loads.
//  * warps on Volta: 4 warps when the grid holds at least two CTAs per SM; a
//    smaller grid leaves SMs idle unless 8 warps share the K range of each CTA.
//  * warps on Turing with E8M0 scales: 4 warps while the grid fits one wave of
//    4-warp CTAs and reaches every SM, 8 warps otherwise if K is long enough.
//    A grid slightly over one wave (n = 4864 ..) leaves a nearly empty second
//    wave of 4-warp CTAs, which the 8-warp grid avoids: 5 to 20 % faster for
//    the 27B shapes n >= 5120 (n = 17408: 157.7 against 180.6 us at M = 1 ..
//    8), while below one wave 4 warps are 5 to 10 % faster (n = 1536 .. 4096).
//    With k = 1536 and 2048 the 8-warp variant is 0 to 5 % slower at any n,
//    from k = 3072 it is 1 to 11 % faster (k = 5120: 8 to 22 %); with two
//    token groups k = 4096 and below is 1 to 3 % slower. With FP32 block
//    scales the same lower limit applies; the upper one is the very large grid
//    above (8 warps there are neutral up to that size).
Fp8TcShape select_fp8_tc_shape(KernelArch arch, const OnecatGemmFp8Desc* desc,
                               int sm_count) {
  const bool turing = arch == KernelArch::kSm75;
  const int rows_per_tile = turing ? 16 : 8;
  const bool one_token_group = fp8_token_groups_per_cta(desc->m) == 1;
  const bool block_scaled = desc->layout != ONECAT_LAYOUT_FP8_MX32;
  // CTAs per SM from which a grid counts as very large.
  const int very_large_grid =
      turing ? (block_scaled ? kTuringVeryLargeBlockCtasPerSm
                             : kTuringVeryLargeMx32CtasPerSm)
             : (block_scaled ? kVoltaVeryLargeBlockCtasPerSm
                             : kVoltaVeryLargeMx32CtasPerSm);
  const bool very_large = one_token_group && ceil_div(desc->n, rows_per_tile) >=
                                                 very_large_grid * sm_count;
  const int four_warp_wave = kFourWarpCtasPerSm * sm_count;
  const int two_tile_ctas = ceil_div(desc->n, 2 * rows_per_tile);
  int row_tiles = 1;
  if (!turing &&
      (very_large ||
       (one_token_group ? grid_fills_waves(two_tile_ctas, four_warp_wave)
                        : two_tile_ctas >= sm_count))) {
    row_tiles = 2;
  }
  const int ctas = ceil_div(desc->n, rows_per_tile * row_tiles);
  bool eight_warps = false;
  if (!turing) {
    eight_warps = ctas < 2 * sm_count;
  } else if (block_scaled) {
    eight_warps = ctas < sm_count || very_large;
  } else {
    eight_warps =
        ctas < sm_count || (ctas > four_warp_wave &&
                            desc->k >= kEightWarpMinKPerTokenGroup *
                                           fp8_token_groups_per_cta(desc->m));
  }
  // Wide FP32-block loads: not on a very large grid and not with 8 warps and
  // two token groups (5 to 14 % slower than the narrow loads, n = 256 .. 1152,
  // M = 12, 16).
  const bool wide_loads = !very_large && (one_token_group || !eight_warps);
  return {eight_warps ? 8 : 4, row_tiles, wide_loads};
}

}  // namespace onecat::sm70::fp8_detail
