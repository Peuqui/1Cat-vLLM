// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// L2 Turing (sm_75) stage of the exact Top-K over an MXFP8 LM head:
// mma.m16n8k8 with 16 code rows as A and up to 8 input rows as B, four 16-row
// blocks per 64-row tile. Per 32-wide K slice lane (g, t) holds bytes
// 8t..8t+7 of code rows g and g + 8 and halves 8t..8t+7 of input row g; step s
// multiplies their pairs s, which is the same dot product with K permuted
// inside the slice. Its C rows are the code rows it loaded, so each lane scales
// its own accumulators.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.
// lmem == 0.

#include "kernels/gemm/fp8_lm_head_topk_sm75.h"

#include "kernels/common/mma_sm75.cuh"

namespace onecat::sm75 {
namespace {

using onecat::lm_topk::kCtasPerSm;
using onecat::lm_topk::kKSlice;
using onecat::lm_topk::kRows;
using onecat::lm_topk::kThreads;
using onecat::lm_topk::kTileN;
using onecat::lm_topk::kWarps;
using onecat::lm_topk::PartialTile;
using onecat::lm_topk::Stage1Args;
using onecat::lm_topk::word;
using onecat::sm70::fp8x4_linear_to_half2x2_unscaled;

constexpr int kBlocks = kTileN / 16;
// Slices of a warp whose scale bytes are loaded together, one per lane t of a
// quad: a warp takes every eighth byte of a scale row, so four of them share a
// 32-byte sector and one load instruction per code row fetches it once.
constexpr int kScaleGroup = 4;

__device__ __forceinline__ uint32_t as_u32(half2 h) {
  return *reinterpret_cast<const uint32_t*>(&h);
}

__global__ __launch_bounds__(
    kThreads,
    kCtasPerSm) void lm_head_fp8_topk_stage1_sm75_kernel(Stage1Args a) {
  __shared__ PartialTile part;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row_base = static_cast<int>(blockIdx.y) * kRows;
  const int num_slices = a.k / kKSlice;
  const half* x_row =
      (row_base + g < a.m)
          ? a.input + static_cast<size_t>(row_base + g) * a.k + 8 * t
          : nullptr;

  auto fill = [&](PartialTile& p, int tile_base) {
    float total[kBlocks][4] = {};
    // Code row (b, h) of this lane is tile_base + 16 b + 8 h + g: one base
    // pointer, a fixed stride, and 32-bit scale row offsets keep the slice
    // loop free of spills.
    const uint8_t* w_base =
        a.codes + static_cast<size_t>(tile_base + g) * a.k + 8 * t;
    const size_t w_step = static_cast<size_t>(8) * a.k;
    int32_t s_off[kBlocks][2];
    bool valid[kBlocks][2];
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int vocab_row = tile_base + 16 * b + 8 * h + g;
        valid[b][h] = vocab_row < a.n;
        s_off[b][h] = vocab_row * num_slices;
      }
    }
    for (int first = warp; first < num_slices; first += kScaleGroup * kWarps) {
      float group_scale[kBlocks][2];
      const int own = first + t * kWarps;
#pragma unroll
      for (int b = 0; b < kBlocks; ++b) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          group_scale[b][h] = (valid[b][h] && own < num_slices)
                                  ? onecat::lm_topk::slice_scale(
                                        __ldg(a.scales + s_off[b][h] + own))
                                  : 0.0f;
        }
      }
      // Two slices per pass keep twice the code bytes in flight. All four of a
      // group in one pass are faster at K 3072 and 5120 but lose the lead over
      // the Volta stage at K 1024 with one or two rows.
#pragma unroll 2
      for (int q = 0; q < kScaleGroup; ++q) {
        const int slice = first + q * kWarps;
        if (slice >= num_slices) break;
        const int k0 = slice * kKSlice;
        const uint4 xq = (x_row != nullptr)
                             ? __ldg(reinterpret_cast<const uint4*>(x_row + k0))
                             : uint4{};
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
          uint2 wc[2] = {};
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            if (valid[b][h]) {
              wc[h] = __ldg(reinterpret_cast<const uint2*>(
                  w_base + (2 * b + h) * w_step + k0));
            }
          }
          const int src = (lane & 28) | q;
          const float sc0 =
              __shfl_sync(onecat::lm_topk::kFull, group_scale[b][0], src);
          const float sc1 =
              __shfl_sync(onecat::lm_topk::kFull, group_scale[b][1], src);
          half2 lo[2][4];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            fp8x4_linear_to_half2x2_unscaled(wc[h].x, lo[h][0], lo[h][1]);
            fp8x4_linear_to_half2x2_unscaled(wc[h].y, lo[h][2], lo[h][3]);
          }
          float blk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            mma_m16n8k8_f16_f32(blk, as_u32(lo[0][s]), as_u32(lo[1][s]),
                                word(xq, s));
          }
          using onecat::lm_topk::add_slice;
          total[b][0] = add_slice(total[b][0], blk[0], sc0);
          total[b][1] = add_slice(total[b][1], blk[1], sc0);
          total[b][2] = add_slice(total[b][2], blk[2], sc1);
          total[b][3] = add_slice(total[b][3], blk[3], sc1);
        }
      }
    }
    // C: c0, c1 = (code row g, input rows 2t, 2t + 1); c2, c3 = code row g + 8.
    // Rows from m on have no list, so their scores are not stored.
    if (row_base + 2 * t >= a.m) return;
#pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
      p[warp][2 * t][16 * b + g] = total[b][0];
      p[warp][2 * t + 1][16 * b + g] = total[b][1];
      p[warp][2 * t][16 * b + 8 + g] = total[b][2];
      p[warp][2 * t + 1][16 * b + 8 + g] = total[b][3];
    }
  };
  onecat::lm_topk::run_stage1(a, part, fill);
}

}  // namespace

OnecatStatus lm_head_fp8_topk_stage1(const Stage1Args& args, dim3 grid,
                                     cudaStream_t stream) {
  lm_head_fp8_topk_stage1_sm75_kernel<<<grid, kThreads, 0, stream>>>(args);
  return onecat::sm70::check_kernel_launch("lm_head_fp8_topk_stage1_sm75");
}

}  // namespace onecat::sm75
