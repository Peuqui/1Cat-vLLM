// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) twin of fp8_dense_tc.cu: the block-scaled FP8 tensor-core
// decode GEMM on mma.sync.m16n8k8 (design: fp8_dense_tc.h). Built into the
// Turing library only. STRICT HYGIENE: Zero Torch / Python / getenv.
// lmem == 0. No HMMA.884.
//
// Weights are the MMA operand A (16 rows x 8 K), activations the operand B
// (8 K x 8 tokens). Lane (g, t) = (lane >> 2, lane & 3) holds 8 contiguous
// code bytes of the weight rows g and g + 8 and the 8 halves of the same K
// range of token g. MMA step s multiplies the K pairs s of the four lanes of a
// row, so four steps are the dot product over the 32 K the four lanes hold,
// with K permuted inside it. Those 32 K lie under ONE scale, so the factor
// applies to the FP32 sum of the four steps, per weight row. C fragment: c0 c1
// = weight row g, tokens 2t and 2t + 1; c2 c3 = weight row g + 8.
//  * narrow loads: the 32 K are one 32-K block; lane t reads its bytes
//    [8t, 8t + 8).
//  * wide loads (a scale covers at least 64 K): lane t reads the 16 bytes
//    [16t, 16t + 16) of a 64-K pair of blocks in one load, four lanes read 64
//    contiguous bytes of a row; the two halves of the load are two MMA groups
//    that each span the pair.
//  * wide scales (fp8_tc_sm75_wide_scales): narrow loads of the codes, the
//    scales of a weight row and step in one access.
// The K loop advances in whole 128-K steps without a mask; what K leaves
// behind the last whole step is one tail step with narrow loads, in which a
// lane behind the end of K loads nothing (K ends on a 16-K chunk, so the last
// 32-K block may be half filled).
//
// grid.y counts CTA columns of tokens. Along x a CTA takes every gridDim.x-th
// 16-row weight tile, so a launch has no more CTAs than the device holds at
// once while its token columns are fewer than those (fp8_tc_sm75_grid).

#include <cuda_fp16.h>

#include <cstdint>

#include "../common/mma_sm75.cuh"
#include "../common/sm70_common.cuh"
#include "../common/sm70_weight_loaders.cuh"
#include "fp8_dense_tc.h"
#include "fp8_gemm_common.cuh"

namespace onecat::sm70::fp8_detail {
namespace {

// 32-K groups per iteration of the K loop of a warp (128 K).
constexpr int kBlocksPerStep = kFp8TcBlocksPerStep;
// Weight rows of one MMA tile.
constexpr int kRowsPerTile = kFp8TcSm75TileRows;

// Four half2 pairs of 8 contiguous K (pair s = K 2s, 2s + 1), divided by
// kFp8UnscaledGain.
struct BlockPairs {
  uint32_t pair[4];
};

__device__ __forceinline__ BlockPairs expand_block(const uint2 codes) {
  half2 h0, h1, h2, h3;
  onecat::sm70::fp8x4_linear_to_half2x2_unscaled(codes.x, h0, h1);
  onecat::sm70::fp8x4_linear_to_half2x2_unscaled(codes.y, h2, h3);
  using onecat::sm70::wload::h2_bits;
  return {{h2_bits(h0), h2_bits(h1), h2_bits(h2), h2_bits(h3)}};
}

// block = (weight rows g, g + 8) x (tokens) over the 32 K of one group,
// unscaled: four MMAs. `x` is the lane's 8 halves of the group (pair s = word
// s).
__device__ __forceinline__ void mma_block(float (&block)[4],
                                          const BlockPairs& row_g,
                                          const BlockPairs& row_g8,
                                          const uint4 x) {
  using onecat::sm75::mma_m16n8k8_f16_f32;
  mma_m16n8k8_f16_f32(block, row_g.pair[0], row_g8.pair[0], x.x);
  mma_m16n8k8_f16_f32(block, row_g.pair[1], row_g8.pair[1], x.y);
  mma_m16n8k8_f16_f32(block, row_g.pair[2], row_g8.pair[2], x.z);
  mma_m16n8k8_f16_f32(block, row_g.pair[3], row_g8.pair[3], x.w);
}

// What the whole steps of a kernel load wide (see the head).
enum class WideLoad { kNone, kCodes, kScales };

// The factors of the `Blocks` groups of a stage for one weight row: single
// scales, converted as they are loaded.
template <typename ScaleT, int Blocks, bool kWideScales>
struct StageFactors {
  float value[Blocks];

  __device__ __forceinline__ void load(int u, const ScaleT* row, int col) {
    value[u] = block_scale_f32(__ldg(row + col)) * kFp8UnscaledGain;
  }
  __device__ __forceinline__ float operator[](int u) const { return value[u]; }
};

// The four E8M0 bytes of a step as one word, converted where they are used: a
// stage in flight holds one register per weight row instead of four.
template <int Blocks>
struct StageFactors<uint8_t, Blocks, true> {
  static_assert(Blocks == kBlocksPerStep);
  uint32_t word;

  __device__ __forceinline__ void load_step(const uint8_t* row, int kb) {
    word = __ldg(reinterpret_cast<const uint32_t*>(row + kb));
  }
  __device__ __forceinline__ float operator[](int u) const {
    return block_scale_f32(word, u) * kFp8UnscaledGain;
  }
};

// The FP32 scales of the 32-K blocks of a stage as one vector.
template <int Blocks>
struct StageFactors<float, Blocks, true> {
  static_assert(Blocks == 2 || Blocks == 4);
  float value[Blocks];

  __device__ __forceinline__ void load_step(const float* row, int kb) {
    if constexpr (Blocks == 4) {
      const float4 s = __ldg(reinterpret_cast<const float4*>(row + kb));
      value[0] = s.x * kFp8UnscaledGain;
      value[1] = s.y * kFp8UnscaledGain;
      value[2] = s.z * kFp8UnscaledGain;
      value[3] = s.w * kFp8UnscaledGain;
    } else {
      const float2 s = __ldg(reinterpret_cast<const float2*>(row + kb));
      value[0] = s.x * kFp8UnscaledGain;
      value[1] = s.y * kFp8UnscaledGain;
    }
  }
  __device__ __forceinline__ float operator[](int u) const { return value[u]; }
};

// Warps: warps splitting K; TokenGroups: 8-token groups per CTA; kWide: what
// the whole steps load wide, the codes (FP32 scales, which need a scale per
// 64 K or more) or the scales (needs fp8_tc_sm75_wide_scales); ScaleT: float
// or uint8_t (E8M0). `scales` is the grid with `scale_cols` columns, a scale
// row per `block_n` weight rows; `kb_shift` as fp8_tc_kb_shift.
template <int Warps, int TokenGroups, WideLoad kWide, typename ScaleT>
__global__ __launch_bounds__(Warps * 32, kFp8TcSm75WarpsPerSm / Warps) void
fp8_block_tc_sm75_kernel(const uint8_t* __restrict__ codes,
                         const ScaleT* __restrict__ scales,
                         const half* __restrict__ input,
                         const half* __restrict__ bias,
                         half* __restrict__ output, int m, int n, int k,
                         int block_n, int scale_cols, int kb_shift) {
  constexpr int kRows = kRowsPerTile;
  constexpr int kTokens = kFp8TcTokenGroup * TokenGroups;
  // 32-K groups a lane loads and multiplies at a time: the step of one token
  // group, half a step of two, whose second set of activations and sums takes
  // the registers of the other half (128 per thread under the launch bounds).
  // The groups of a step are summed in the same order either way. Scale words
  // leave the registers for the whole step.
  constexpr bool kWideCodes = kWide == WideLoad::kCodes;
  constexpr bool kWideScales = kWide == WideLoad::kScales;
  constexpr bool kScaleWords = kWideScales && std::is_same_v<ScaleT, uint8_t>;
  constexpr int kStageBlocks =
      kScaleWords ? kBlocksPerStep : kBlocksPerStep / TokenGroups;
  __shared__ float partials[Warps][kTokens][kRows + 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  // 32-K blocks of K (the last one may be half filled) and those of them in
  // whole 128-K steps.
  const int blocks_k = (k + kFp8TcKBlock - 1) / kFp8TcKBlock;
  const int whole_blocks =
      k / (kBlocksPerStep * kFp8TcKBlock) * kBlocksPerStep;
  const int tiles = (n + kRows - 1) / kRows;
  const int tile_stride = static_cast<int>(gridDim.x);
  const int token0 = static_cast<int>(blockIdx.y) * kTokens;

  for (int tile = static_cast<int>(blockIdx.x); tile < tiles;
       tile += tile_stride) {
    const int row0 = tile * kRows;

    const int row_lo = min(row0 + g, n - 1);
    const int row_hi = min(row0 + g + 8, n - 1);
    const uint8_t* w_lo = codes + static_cast<size_t>(row_lo) * k;
    const uint8_t* w_hi = codes + static_cast<size_t>(row_hi) * k;
    const ScaleT* s_lo =
        scales + static_cast<size_t>(scale_row_block<ScaleT>(row_lo, block_n)) *
                     scale_cols;
    const ScaleT* s_hi =
        scales + static_cast<size_t>(scale_row_block<ScaleT>(row_hi, block_n)) *
                     scale_cols;
    const uint4* x_ptr[TokenGroups];
#pragma unroll
    for (int group = 0; group < TokenGroups; ++group) {
      const int token = min(token0 + 8 * group + g, m - 1);
      x_ptr[group] = reinterpret_cast<const uint4*>(
          input + static_cast<size_t>(token) * k);
    }

    float total[TokenGroups][4];
#pragma unroll
    for (int group = 0; group < TokenGroups; ++group) {
      total[group][0] = total[group][1] = 0.0f;
      total[group][2] = total[group][3] = 0.0f;
    }

    // Software pipeline: the weight and scale loads of the next stage are in
    // flight while the MMAs of the current one run. A stage is kStageBlocks
    // MMA groups from group `kb` of a step on; what the tail step does not
    // load stays zero.
    struct Stage {
      uint2 q_lo[kStageBlocks], q_hi[kStageBlocks];
      StageFactors<ScaleT, kStageBlocks, kWideScales> f_lo, f_hi;
    };
    auto load_stage = [&](Stage& stage, int kb) {
      if constexpr (kWideScales) {  // no tail step
        stage.f_lo.load_step(s_lo, kb);
        stage.f_hi.load_step(s_hi, kb);
#pragma unroll
        for (int u = 0; u < kStageBlocks; ++u) {
          const int at = 4 * (kb + u) + t;
          stage.q_lo[u] = __ldcs(reinterpret_cast<const uint2*>(w_lo) + at);
          stage.q_hi[u] = __ldcs(reinterpret_cast<const uint2*>(w_hi) + at);
        }
      } else if (kb < whole_blocks) {
#pragma unroll
        for (int u = 0; u < kStageBlocks; ++u) {
          const int scale_col = (kb + u) >> kb_shift;
          stage.f_lo.load(u, s_lo, scale_col);
          stage.f_hi.load(u, s_hi, scale_col);
        }
        if constexpr (kWideCodes) {
#pragma unroll
          for (int pair = 0; pair < kStageBlocks / 2; ++pair) {
            const int at = 4 * (kb / 2 + pair) + t;
            const uint4 lo = __ldcs(reinterpret_cast<const uint4*>(w_lo) + at);
            const uint4 hi = __ldcs(reinterpret_cast<const uint4*>(w_hi) + at);
            stage.q_lo[2 * pair] = make_uint2(lo.x, lo.y);
            stage.q_lo[2 * pair + 1] = make_uint2(lo.z, lo.w);
            stage.q_hi[2 * pair] = make_uint2(hi.x, hi.y);
            stage.q_hi[2 * pair + 1] = make_uint2(hi.z, hi.w);
          }
        } else {
#pragma unroll
          for (int u = 0; u < kStageBlocks; ++u) {
            const int at = 4 * (kb + u) + t;
            stage.q_lo[u] = __ldcs(reinterpret_cast<const uint2*>(w_lo) + at);
            stage.q_hi[u] = __ldcs(reinterpret_cast<const uint2*>(w_hi) + at);
          }
        }
      } else {
#pragma unroll
        for (int u = 0; u < kStageBlocks; ++u) {
          const int at = 4 * (kb + u) + t;
          if (kb + u < blocks_k) {
            const int scale_col = (kb + u) >> kb_shift;
            stage.f_lo.load(u, s_lo, scale_col);
            stage.f_hi.load(u, s_hi, scale_col);
          }
          if (8 * at < k) {
            stage.q_lo[u] = __ldcs(reinterpret_cast<const uint2*>(w_lo) + at);
            stage.q_hi[u] = __ldcs(reinterpret_cast<const uint2*>(w_hi) + at);
          }
        }
      }
    };
    // The activations are shared by every CTA of the column and stay in L1/L2;
    // they are loaded once per stage, ahead of the next stage's weight loads,
    // so only the weights and scales are held twice. x[u] is the lane's 8
    // halves of the K its codes of group u of the stage cover.
    auto load_x = [&](uint4(&x)[kStageBlocks][TokenGroups], int kb) {
#pragma unroll
      for (int u = 0; u < kStageBlocks; ++u) {
        const int block = kb + u;
        // Wide: the two 8-K halves of lane t's 16 K of a pair are adjacent.
        const int wide_at = 8 * (block >> 1) + 2 * t + (block & 1);
        const int narrow_at = 4 * block + t;
        const bool whole = kWideScales || kb < whole_blocks;
        const int at = (kWideCodes && whole) ? wide_at : narrow_at;
        const bool lane_in_k = whole || 8 * narrow_at < k;
#pragma unroll
        for (int group = 0; group < TokenGroups; ++group) {
          x[u][group] =
              lane_in_k ? __ldg(x_ptr[group] + at) : make_uint4(0, 0, 0, 0);
        }
      }
    };
    auto consume_stage = [&](const Stage& stage,
                             const uint4(&x)[kStageBlocks][TokenGroups]) {
#pragma unroll
      for (int u = 0; u < kStageBlocks; ++u) {
        const BlockPairs lo = expand_block(stage.q_lo[u]);
        const BlockPairs hi = expand_block(stage.q_hi[u]);
        const float f_lo = stage.f_lo[u];
        const float f_hi = stage.f_hi[u];
#pragma unroll
        for (int group = 0; group < TokenGroups; ++group) {
          float block[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          mma_block(block, lo, hi, x[u][group]);
          total[group][0] = fmaf(block[0], f_lo, total[group][0]);
          total[group][1] = fmaf(block[1], f_lo, total[group][1]);
          total[group][2] = fmaf(block[2], f_hi, total[group][2]);
          total[group][3] = fmaf(block[3], f_hi, total[group][3]);
        }
      }
    };

    constexpr int kStride = Warps * kBlocksPerStep;
    int kb = warp * kBlocksPerStep;
    if (kb < blocks_k) {
      Stage current{};
      load_stage(current, kb);
      for (; kb < blocks_k; kb += kStride) {
#pragma unroll
        for (int first = 0; first < kBlocksPerStep; first += kStageBlocks) {
          uint4 x[kStageBlocks][TokenGroups];
          load_x(x, kb + first);
          // The stage behind this one: the rest of the step, or the first of
          // the warp's next step.
          const int ahead = first + kStageBlocks < kBlocksPerStep
                                ? kb + first + kStageBlocks
                                : kb + kStride;
          Stage next{};
          if (ahead < blocks_k) load_stage(next, ahead);
          consume_stage(current, x);
          current = next;
        }
      }
    }

#pragma unroll
    for (int group = 0; group < TokenGroups; ++group) {
      partials[warp][8 * group + 2 * t][g] = total[group][0];
      partials[warp][8 * group + 2 * t + 1][g] = total[group][1];
      partials[warp][8 * group + 2 * t][g + 8] = total[group][2];
      partials[warp][8 * group + 2 * t + 1][g + 8] = total[group][3];
    }
    __syncthreads();
    for (int e = tid; e < kTokens * kRows; e += Warps * 32) {
      const int out_token = token0 + e / kRows;
      const int row = e % kRows;
      const int col = row0 + row;
      if (out_token < m && col < n) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < Warps; ++w) sum += partials[w][e / kRows][row];
        if (bias != nullptr) sum += __half2float(__ldg(bias + col));
        output[static_cast<size_t>(out_token) * n + col] =
            __float2half_rn(sum);
      }
    }
    // The partial sums are read before the next tile of the CTA writes them.
    if (tile + tile_stride < tiles) __syncthreads();
  }
}

template <int Warps, int TokenGroups, WideLoad kWide, typename ScaleT>
OnecatStatus launch_variant(const OnecatGemmFp8Desc* desc, int block_n,
                            int block_k, int sm_count, cudaStream_t stream) {
  const int token_columns =
      onecat::sm70::ceil_div(desc->m, kFp8TcTokenGroup * TokenGroups);
  const dim3 grid(
      static_cast<unsigned>(fp8_tc_sm75_grid(
          fp8_tc_sm75_tiles(desc->n), token_columns, Warps, sm_count)),
      static_cast<unsigned>(token_columns));
  fp8_block_tc_sm75_kernel<Warps, TokenGroups, kWide, ScaleT>
      <<<grid, Warps * 32, 0, stream>>>(
          static_cast<const uint8_t*>(desc->weight_codes),
          static_cast<const ScaleT*>(desc->weight_scales),
          static_cast<const half*>(desc->input),
          static_cast<const half*>(desc->bias),
          static_cast<half*>(desc->output), desc->m, desc->n, desc->k, block_n,
          onecat::sm70::ceil_div(desc->k, block_k),
          fp8_tc_kb_shift(desc->k, block_k));
  return onecat::sm70::check_kernel_launch("fp8_block_tc_sm75_kernel");
}

// Wide loads of the codes need FP32 scales of 64 K or more; byte scales cover
// 32 K each. The other calls load the scales of a step wide where they can, but
// FP32 scales with two token groups only on a grid of more than two tiles per
// SM: on smaller grids the vectors of half a step took up to 6 % longer than
// single scales.
template <int Warps, int TokenGroups, typename ScaleT>
OnecatStatus launch_by_loads(const OnecatGemmFp8Desc* desc, int block_n,
                             int block_k, int sm_count, bool wide_codes,
                             cudaStream_t stream) {
  if constexpr (std::is_same_v<ScaleT, float>) {
    if (wide_codes) {
      return launch_variant<Warps, TokenGroups, WideLoad::kCodes, ScaleT>(
          desc, block_n, block_k, sm_count, stream);
    }
  }
  // Grids that large run with 4 warps, so 8 warps and two token groups of FP32
  // scales need no kernel with wide scales.
  if constexpr (std::is_same_v<ScaleT, uint8_t> || Warps == 4 ||
                TokenGroups == 1) {
    const bool vectors_pay =
        std::is_same_v<ScaleT, uint8_t> || TokenGroups == 1 ||
        fp8_tc_sm75_tiles(desc->n) > kFp8TcSm75WaveTilesPerSm * sm_count;
    if (vectors_pay && fp8_tc_sm75_wide_scales(desc, block_k)) {
      return launch_variant<Warps, TokenGroups, WideLoad::kScales, ScaleT>(
          desc, block_n, block_k, sm_count, stream);
    }
  }
  return launch_variant<Warps, TokenGroups, WideLoad::kNone, ScaleT>(
      desc, block_n, block_k, sm_count, stream);
}

template <typename ScaleT>
OnecatStatus launch_by_shape(const OnecatGemmFp8Desc* desc, int block_n,
                             int block_k, int sm_count, cudaStream_t stream) {
  const Fp8TcShapeSm75 shape = select_fp8_tc_shape_sm75(
      desc->m, desc->n, desc->k, block_k, sm_count);
  if (shape.warps == 8) {
    return shape.token_groups == 2
               ? launch_by_loads<8, 2, ScaleT>(desc, block_n, block_k, sm_count,
                                               shape.wide_loads, stream)
               : launch_by_loads<8, 1, ScaleT>(desc, block_n, block_k, sm_count,
                                               shape.wide_loads, stream);
  }
  return shape.token_groups == 2
             ? launch_by_loads<4, 2, ScaleT>(desc, block_n, block_k, sm_count,
                                             shape.wide_loads, stream)
             : launch_by_loads<4, 1, ScaleT>(desc, block_n, block_k, sm_count,
                                             shape.wide_loads, stream);
}

}  // namespace

OnecatStatus launch_fp8_tc_decode(const OnecatGemmFp8Desc* desc, int block_n,
                                  int block_k, int sm_count,
                                  cudaStream_t stream) {
  return desc->layout == ONECAT_LAYOUT_FP8_MX32
             ? launch_by_shape<uint8_t>(desc, block_n, block_k, sm_count,
                                        stream)
             : launch_by_shape<float>(desc, block_n, block_k, sm_count, stream);
}

}  // namespace onecat::sm70::fp8_detail
