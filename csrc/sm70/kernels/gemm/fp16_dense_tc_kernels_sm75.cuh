// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The kernel of the FP16 tensor-core decode GEMM on Turing (design: fp16_dense_tc.h), with the CTA
// shape as template parameters. Included by fp16_dense_tc_sm75.cu (the launches) and, for the
// walk over the K windows and one warp's products, by fp16_dense_tc_m8_band_sm75.cu.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.
//
// Turing fragment mapping (mma.m16n8k8, helpers: ../common/mma_sm75.cuh): the weights are the
// operand A (16 weight rows per MMA), the activations the operand B (8 tokens per MMA), as on
// Volta. Lane (g, t) of a warp (g = lane / 4, t = lane % 4) supplies weight rows g and g + 8 and
// token g. Its fragments pair K positions (2t, 2t + 1) of each 8-K MMA step; here lane t instead
// reads 16 consecutive K of a 64-K window (two 16-byte loads per row) and MMA step s takes the
// s-th half2 of each load. The K positions of weights and activations are permuted the same way,
// and the sum over K does not depend on the order of its terms, so the product is unchanged while
// every load is a full 16-byte vector of one row.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

#include "../common/mma_sm75.cuh"
#include "../common/sm70_common.cuh"
#include "fp16_dense_tc.h"

namespace onecat::sm70::fp16_detail {
namespace {  // internal linkage: every includer holds its own instantiations

inline constexpr int kTcTokenGroup = 8;  // tokens one MMA column group serves

// acc += A(16 rows x 32 K) * B(32 K x 8 tokens) for the 16 K one lane holds per row: `w_lo` is
// row g, `w_hi` row g + 8, `x` token g; four m16n8k8 steps, each over the s-th half2 of the loads.
__device__ __forceinline__ void mma_k16_sm75(float (&acc)[4], const uint4 w_lo, const uint4 w_hi,
                                             const uint4 x) {
  onecat::sm75::mma_m16n8k8_f16_f32(acc, w_lo.x, w_hi.x, x.x);
  onecat::sm75::mma_m16n8k8_f16_f32(acc, w_lo.y, w_hi.y, x.y);
  onecat::sm75::mma_m16n8k8_f16_f32(acc, w_lo.z, w_hi.z, x.z);
  onecat::sm75::mma_m16n8k8_f16_f32(acc, w_lo.w, w_hi.w, x.w);
}

// Windows a warp keeps in flight, or kTcLoadPerStep: it loads the windows of a step, then
// computes them.
inline constexpr int kTcLoadPerStep = 0;

// Walks the K windows of one chain in the order of the load steps (kWindowsPerStep consecutive
// windows from `first`, then from `first + stride`, ... below `end`) with kInFlight of them in
// flight: `load(slot, window)` starts the loads of a window, `multiply(slot)` uses them, and the
// slot takes the next window at once.
template <int kWindowsPerStep, int kInFlight, class Load, class Multiply>
__device__ __forceinline__ void tc_roll_windows_sm75(int first, int end, int stride, Load load,
                                                     Multiply multiply) {
  // The j-th window of the chain.
  const auto window_at = [&](int j) {
    return first + (j / kWindowsPerStep) * stride + j % kWindowsPerStep;
  };
#pragma unroll
  for (int slot = 0; slot < kInFlight; ++slot) {
    if (window_at(slot) < end) load(slot, window_at(slot));
  }
  for (int j0 = 0; window_at(j0) < end; j0 += kInFlight) {
#pragma unroll
    for (int slot = 0; slot < kInFlight; ++slot) {
      if (window_at(j0 + slot) < end) {
        multiply(slot);
        const int next = window_at(j0 + slot + kInFlight);
        if (next < end) load(slot, next);
      }
    }
  }
}

// Adds one warp's products to its accumulators: the 16-row tile from `row0` times the eight tokens
// over the K windows `first`, `first + stride`, ... below `end`, each step kWindowsPerStep
// consecutive windows. With kTcLoadPerStep the windows of a step are the ones a warp loads before
// it computes (the memory-level parallelism of the weight stream), else kInFlight are in flight.
// Both add the windows in the same order: the sums are the same bits.
// Two accumulators (the two 16-byte loads of a window) so consecutive MMAs do not wait for each
// other. Their C fragment: c0, c1 = rows g, tokens 2t, 2t + 1; c2, c3 = the same tokens of row
// g + 8.
template <int kWindowsPerStep, int kInFlight>
__device__ __forceinline__ void tc_warp_accumulate_sm75(
    float (&acc_a)[4], float (&acc_b)[4], const half* __restrict__ weight,
    const half* __restrict__ input, int m, int n, int k, int row0, int lane, int first, int end,
    int stride) {
  const int g = lane >> 2;
  const int t = lane & 3;
  // Own weight rows g and g + 8 (operand A) and own token g (operand B); the 16-K slice of this
  // lane is two 16-byte loads per row.
  const int row_lo = min(row0 + g, n - 1);
  const int row_hi = min(row0 + g + 8, n - 1);
  const uint4* w_lo_ptr =
      reinterpret_cast<const uint4*>(weight + static_cast<size_t>(row_lo) * k) + 2 * t;
  const uint4* w_hi_ptr =
      reinterpret_cast<const uint4*>(weight + static_cast<size_t>(row_hi) * k) + 2 * t;
  const int token = min(g, m - 1);
  const uint4* x_ptr =
      reinterpret_cast<const uint4*>(input + static_cast<size_t>(token) * k) + 2 * t;

  if constexpr (kInFlight != kTcLoadPerStep) {
    uint4 w_lo[kInFlight][2], w_hi[kInFlight][2], xv[kInFlight][2];
    tc_roll_windows_sm75<kWindowsPerStep, kInFlight>(
        first, end, stride,
        [&](int slot, int window) {
          w_lo[slot][0] = __ldcs(w_lo_ptr + 8 * window);
          w_lo[slot][1] = __ldcs(w_lo_ptr + 8 * window + 1);
          w_hi[slot][0] = __ldcs(w_hi_ptr + 8 * window);
          w_hi[slot][1] = __ldcs(w_hi_ptr + 8 * window + 1);
          xv[slot][0] = __ldg(x_ptr + 8 * window);
          xv[slot][1] = __ldg(x_ptr + 8 * window + 1);
        },
        [&](int slot) {
          mma_k16_sm75(acc_a, w_lo[slot][0], w_hi[slot][0], xv[slot][0]);
          mma_k16_sm75(acc_b, w_lo[slot][1], w_hi[slot][1], xv[slot][1]);
        });
  } else {
    for (int window0 = first; window0 < end; window0 += stride) {
      uint4 w_lo[kWindowsPerStep][2], w_hi[kWindowsPerStep][2], xv[kWindowsPerStep][2];
#pragma unroll
      for (int u = 0; u < kWindowsPerStep; ++u) {
        const int window = window0 + u;
        if (window < end) {
          w_lo[u][0] = __ldcs(w_lo_ptr + 8 * window);
          w_lo[u][1] = __ldcs(w_lo_ptr + 8 * window + 1);
          w_hi[u][0] = __ldcs(w_hi_ptr + 8 * window);
          w_hi[u][1] = __ldcs(w_hi_ptr + 8 * window + 1);
          xv[u][0] = __ldg(x_ptr + 8 * window);
          xv[u][1] = __ldg(x_ptr + 8 * window + 1);
        } else {
          w_lo[u][0] = w_lo[u][1] = w_hi[u][0] = w_hi[u][1] = make_uint4(0, 0, 0, 0);
          xv[u][0] = xv[u][1] = make_uint4(0, 0, 0, 0);
        }
      }
#pragma unroll
      for (int u = 0; u < kWindowsPerStep; ++u) {
        mma_k16_sm75(acc_a, w_lo[u][0], w_hi[u][0], xv[u][0]);
        mma_k16_sm75(acc_b, w_lo[u][1], w_hi[u][1], xv[u][1]);
      }
    }
  }
}

// The partial sums of one warp into the CTA's `partials[warp]` (tc_warp_accumulate_sm75).
template <int kWindowsPerStep>
__device__ __forceinline__ void tc_warp_partials_sm75(
    float (&partials)[kTcTokenGroup][kTcRowTile + 1], const half* __restrict__ weight,
    const half* __restrict__ input, int m, int n, int k, int row0, int lane, int first, int end,
    int stride) {
  const int g = lane >> 2;
  const int t = lane & 3;
  float acc_a[4] = {0.f, 0.f, 0.f, 0.f};
  float acc_b[4] = {0.f, 0.f, 0.f, 0.f};
  tc_warp_accumulate_sm75<kWindowsPerStep, kTcLoadPerStep>(
      acc_a, acc_b, weight, input, m, n, k, row0, lane, first, end, stride);
  partials[2 * t][g] = acc_a[0] + acc_b[0];
  partials[2 * t + 1][g] = acc_a[1] + acc_b[1];
  partials[2 * t][g + 8] = acc_a[2] + acc_b[2];
  partials[2 * t + 1][g + 8] = acc_a[3] + acc_b[3];
}

// Warps: warps splitting K; kWindowsPerStep: 64-K windows per load step; kOutFp32: FP32 output
// (else FP16). One 16-row tile of weights and the eight tokens of one MMA column group per CTA.
template <int Warps, int kWindowsPerStep, bool kOutFp32>
__global__ __launch_bounds__(Warps * 32, onecat::sm70::min_blocks_per_sm(Warps * 32, 16 / Warps))
    void fp16_tc_kernel_sm75(const half* __restrict__ weight, const half* __restrict__ input,
                             void* __restrict__ output, int m, int n, int k, float alpha) {
  __shared__ float partials[Warps][kTcTokenGroup][kTcRowTile + 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int row0 = static_cast<int>(blockIdx.x) * kTcRowTile;
  tc_warp_partials_sm75<kWindowsPerStep>(partials[warp], weight, input, m, n, k, row0, tid & 31,
                                         warp * kWindowsPerStep, k / kTcKWindow,
                                         Warps * kWindowsPerStep);
  __syncthreads();
  // Sum the warps.
  for (int e = tid; e < kTcTokenGroup * kTcRowTile; e += Warps * 32) {
    const int out_token = e / kTcRowTile;
    const int row = e % kTcRowTile;
    const int col = row0 + row;
    if (out_token < m && col < n) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < Warps; ++w) sum += partials[w][out_token][row];
      if constexpr (kOutFp32) {
        static_cast<float*>(output)[static_cast<size_t>(out_token) * n + col] = alpha * sum;
      } else {
        static_cast<half*>(output)[static_cast<size_t>(out_token) * n + col] =
            __float2half_rn(alpha * sum);
      }
    }
  }
}

// Elements of a tile's result: the 8 tokens times the 16 rows.
inline constexpr int kTcTileElems = kTcTokenGroup * kTcRowTile;
static_assert(kTcSplitWarps * 32 == kTcTileElems, "one thread of a slice CTA per tile element");

// K split over CTAs (select_fp16_tc_k_slices_sm75): gridDim.y CTAs per tile, each summing one
// slice of the K windows with kTcSplitWarps warps. A CTA stores its slice sums in `slice_sums`
// ([tile][slice][kTcTileElems] floats) and counts itself in `slices_done[tile]`; the CTA that
// completes the count adds the slices in the order of their index, so the result does not depend
// on which CTA finished last, and zeroes the counter for the next call. Thread e of a CTA owns
// element e of the tile (token e / 16, row e % 16).
template <bool kOutFp32>
__global__ __launch_bounds__(kTcSplitWarps * 32,
                             onecat::sm70::min_blocks_per_sm(kTcSplitWarps * 32, 16 / kTcSplitWarps))
    void fp16_tc_splitk_kernel_sm75(const half* __restrict__ weight,
                                    const half* __restrict__ input, void* __restrict__ output,
                                    float* __restrict__ slice_sums,
                                    unsigned int* __restrict__ slices_done, int m, int n, int k,
                                    float alpha) {
  __shared__ float partials[kTcSplitWarps][kTcTokenGroup][kTcRowTile + 1];
  __shared__ unsigned int completes_tile;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int tile = static_cast<int>(blockIdx.x);
  const int row0 = tile * kTcRowTile;
  const int slices = static_cast<int>(gridDim.y);
  const int slice = static_cast<int>(blockIdx.y);
  const int windows = k / kTcKWindow;
  const int windows_per_slice = onecat::sm70::ceil_div(windows, slices);
  const int begin = slice * windows_per_slice;
  const int end = min(windows, begin + windows_per_slice);
  tc_warp_partials_sm75<kTcSplitWindowsPerStep>(partials[warp], weight, input, m, n, k, row0,
                                                tid & 31, begin + warp * kTcSplitWindowsPerStep,
                                                end, kTcSplitWarps * kTcSplitWindowsPerStep);
  __syncthreads();
  const int out_token = tid / kTcRowTile;
  const int row = tid % kTcRowTile;
  float sum = 0.0f;
#pragma unroll
  for (int w = 0; w < kTcSplitWarps; ++w) sum += partials[w][out_token][row];
  float* tile_sums = slice_sums + static_cast<size_t>(tile) * slices * kTcTileElems;
  tile_sums[slice * kTcTileElems + tid] = sum;
  // The sums of this CTA are visible to the other CTAs of the tile before it counts itself.
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const bool last = atomicAdd(&slices_done[tile], 1u) == static_cast<unsigned int>(slices - 1);
    if (last) slices_done[tile] = 0u;
    completes_tile = last ? 1u : 0u;
  }
  __syncthreads();
  const int col = row0 + row;
  if (completes_tile == 0u || out_token >= m || col >= n) return;
  float total = 0.0f;
  for (int s = 0; s < slices; ++s) total += __ldcg(&tile_sums[s * kTcTileElems + tid]);
  if constexpr (kOutFp32) {
    static_cast<float*>(output)[static_cast<size_t>(out_token) * n + col] = alpha * total;
  } else {
    static_cast<half*>(output)[static_cast<size_t>(out_token) * n + col] =
        __float2half_rn(alpha * total);
  }
}

// Launches of a call (`desc` as OnecatGemmFp16Desc: a = activations, b = weights).
template <int Warps, int kWindowsPerStep>
OnecatStatus launch_fp16_tc_kernel_sm75(const OnecatGemmFp16Desc* desc, cudaStream_t stream) {
  const unsigned grid = static_cast<unsigned>(onecat::sm70::ceil_div(desc->n, kTcRowTile));
  const auto* weight = static_cast<const half*>(desc->b);
  const auto* input = static_cast<const half*>(desc->a);
  if (desc->out_fp32) {
    fp16_tc_kernel_sm75<Warps, kWindowsPerStep, true><<<grid, Warps * 32, 0, stream>>>(
        weight, input, desc->c, desc->m, desc->n, desc->k, desc->alpha);
  } else {
    fp16_tc_kernel_sm75<Warps, kWindowsPerStep, false><<<grid, Warps * 32, 0, stream>>>(
        weight, input, desc->c, desc->m, desc->n, desc->k, desc->alpha);
  }
  return onecat::sm70::check_kernel_launch("fp16_tc_kernel_sm75");
}

}  // namespace
}  // namespace onecat::sm70::fp16_detail
