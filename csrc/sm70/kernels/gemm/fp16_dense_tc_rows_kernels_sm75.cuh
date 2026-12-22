// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The kernels of the FP16 tensor-core GEMM on Turing for calls of more rows than one MMA column
// group (design: fp16_dense_tc.h, "Rows"). Included by fp16_dense_tc_sm75.cu (the launches).
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.
//
// Every kernel here sums K for an output element in the order of the kernel that serves the first
// eight rows of the same weights (fp16_dense_tc_kernels_sm75.cuh): chain c of a section takes the
// K windows w with (w - begin) / step % chains == c in ascending order, with one FP32 accumulator
// for the first and one for the second 16-byte load of a window; the chains are added in the order
// of their index, then the sections. Row r is always token r % 8 of token group r / 8, so its
// result is the same bits at any number of rows of the call.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

#include "fp16_dense_tc_kernels_sm75.cuh"

namespace onecat::sm70::fp16_detail {
namespace {  // internal linkage: every includer holds its own instantiations

template <bool kOutFp32>
__device__ __forceinline__ void tc_store_sm75(void* __restrict__ output, size_t at, float value) {
  if constexpr (kOutFp32) {
    static_cast<float*>(output)[at] = value;
  } else {
    static_cast<half*>(output)[at] = __float2half_rn(value);
  }
}

// Wide schedule, unsplit K: fp16_tc_kernel_sm75 with the token groups as the second grid
// dimension (one 16-row tile and one token group per CTA). `Chains` and `kWindowsPerStep` are the
// warps and the windows per load step of that kernel. Only the chains with K windows are summed
// (the others are +0.0 there). A CTA has `MaxWarps` warps, or one per such chain if they are
// fewer; warp w takes the chains w, w + MaxWarps, ...
template <int MaxWarps, int Chains, int kWindowsPerStep, bool kOutFp32>
__global__ __launch_bounds__(MaxWarps * 32,
                             onecat::sm70::min_blocks_per_sm(MaxWarps * 32, 16 / MaxWarps))
    void fp16_tc_rows_kernel_sm75(const half* __restrict__ weight, const half* __restrict__ input,
                                  void* __restrict__ output, int m, int n, int k, float alpha) {
  __shared__ float partials[Chains][kTcTokenGroup][kTcRowTile + 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int row0 = static_cast<int>(blockIdx.x) * kTcRowTile;
  const int token0 = static_cast<int>(blockIdx.y) * kTcTokenGroup;
  const int group_m = m - token0;
  const int active = fp16_tc_active_chains(Chains, kWindowsPerStep, k / kTcKWindow);
  for (int chain = warp; chain < active; chain += MaxWarps) {
    tc_warp_partials_sm75<kWindowsPerStep>(partials[chain], weight,
                                           input + static_cast<size_t>(token0) * k, group_m, n, k,
                                           row0, tid & 31, chain * kWindowsPerStep, k / kTcKWindow,
                                           Chains * kWindowsPerStep);
  }
  __syncthreads();
  for (int e = tid; e < kTcTileElems; e += static_cast<int>(blockDim.x)) {
    const int out_token = e / kTcRowTile;
    const int row = e % kTcRowTile;
    const int col = row0 + row;
    if (out_token < group_m && col < n) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < Chains; ++w) {
        if (w < active) sum += partials[w][out_token][row];
      }
      tc_store_sm75<kOutFp32>(output, static_cast<size_t>(token0 + out_token) * n + col,
                              alpha * sum);
    }
  }
}

// Wide schedule, K split over CTAs: fp16_tc_splitk_kernel_sm75 with the token groups as the third
// grid dimension. `slices_done` holds one zeroed counter per tile and token group (a unit);
// `slice_sums` holds the N columns of the eight tokens of a group per slice (groups * slices *
// kTcTokenGroup * n floats), so a tile that N does not fill takes the room of its rows only.
template <bool kOutFp32>
__global__ __launch_bounds__(kTcSplitWarps * 32,
                             onecat::sm70::min_blocks_per_sm(kTcSplitWarps * 32, 16 / kTcSplitWarps))
    void fp16_tc_rows_splitk_kernel_sm75(const half* __restrict__ weight,
                                         const half* __restrict__ input,
                                         void* __restrict__ output, float* __restrict__ slice_sums,
                                         unsigned int* __restrict__ slices_done, int m, int n,
                                         int k, float alpha) {
  __shared__ float partials[kTcSplitWarps][kTcTokenGroup][kTcRowTile + 1];
  __shared__ unsigned int completes_unit;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int row0 = static_cast<int>(blockIdx.x) * kTcRowTile;
  const int unit = static_cast<int>(blockIdx.z * gridDim.x + blockIdx.x);
  const int token0 = static_cast<int>(blockIdx.z) * kTcTokenGroup;
  const int group_m = m - token0;
  const int slices = static_cast<int>(gridDim.y);
  const int slice = static_cast<int>(blockIdx.y);
  const int windows = k / kTcKWindow;
  const int windows_per_slice = onecat::sm70::ceil_div(windows, slices);
  const int begin = slice * windows_per_slice;
  const int end = min(windows, begin + windows_per_slice);
  tc_warp_partials_sm75<kTcSplitWindowsPerStep>(
      partials[warp], weight, input + static_cast<size_t>(token0) * k, group_m, n, k, row0,
      tid & 31, begin + warp * kTcSplitWindowsPerStep, end,
      kTcSplitWarps * kTcSplitWindowsPerStep);
  __syncthreads();
  const int out_token = tid / kTcRowTile;
  const int row = tid % kTcRowTile;
  float sum = 0.0f;
#pragma unroll
  for (int w = 0; w < kTcSplitWarps; ++w) sum += partials[w][out_token][row];
  const int col = row0 + row;
  const size_t slice_elems = static_cast<size_t>(kTcTokenGroup) * n;
  float* group_sums = slice_sums + static_cast<size_t>(blockIdx.z) * slices * slice_elems;
  const size_t at = static_cast<size_t>(out_token) * n + col;
  if (col < n) group_sums[slice * slice_elems + at] = sum;
  // The sums of this CTA are visible to the other CTAs of the unit before it counts itself.
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const bool last = atomicAdd(&slices_done[unit], 1u) == static_cast<unsigned int>(slices - 1);
    if (last) slices_done[unit] = 0u;
    completes_unit = last ? 1u : 0u;
  }
  __syncthreads();
  if (completes_unit == 0u || out_token >= group_m || col >= n) return;
  float total = 0.0f;
  for (int s = 0; s < slices; ++s) total += __ldcg(&group_sums[s * slice_elems + at]);
  tc_store_sm75<kOutFp32>(output, static_cast<size_t>(token0 + out_token) * n + col,
                          alpha * total);
}

// Wide schedule, K split in the order of fp16_tc_splitk_kernel_sm75 without its scratch: the CTA
// of a tile and token group takes the `slices` in rounds of `Abreast`, with kTcSplitWarps warps
// for each slice of a round; the threads of the first slice own the elements of the tile.
template <int Abreast, bool kOutFp32>
__global__ __launch_bounds__(Abreast * kTcSplitWarps * 32,
                             onecat::sm70::min_blocks_per_sm(Abreast * kTcSplitWarps * 32,
                                                             16 / kTcSplitWarps))
    void fp16_tc_rows_slices_in_turn_kernel_sm75(const half* __restrict__ weight,
                                                 const half* __restrict__ input,
                                                 void* __restrict__ output, int m, int n, int k,
                                                 float alpha, int slices) {
  __shared__ float partials[Abreast * kTcSplitWarps][kTcTokenGroup][kTcRowTile + 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int place = warp / kTcSplitWarps;
  const int chain = warp % kTcSplitWarps;
  const int row0 = static_cast<int>(blockIdx.x) * kTcRowTile;
  const int token0 = static_cast<int>(blockIdx.y) * kTcTokenGroup;
  const int group_m = m - token0;
  const int windows = k / kTcKWindow;
  const int windows_per_slice = onecat::sm70::ceil_div(windows, slices);
  const int out_token = tid / kTcRowTile;
  const int row = tid % kTcRowTile;
  float total = 0.0f;
  for (int round0 = 0; round0 < slices; round0 += Abreast) {
    const int slice = round0 + place;
    if (slice < slices) {
      const int begin = slice * windows_per_slice;
      const int end = min(windows, begin + windows_per_slice);
      tc_warp_partials_sm75<kTcSplitWindowsPerStep>(
          partials[warp], weight, input + static_cast<size_t>(token0) * k, group_m, n, k, row0,
          tid & 31, begin + chain * kTcSplitWindowsPerStep, end,
          kTcSplitWarps * kTcSplitWindowsPerStep);
    }
    __syncthreads();
    if (tid < kTcTileElems) {
      const int round_slices = min(Abreast, slices - round0);
      for (int s = 0; s < round_slices; ++s) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < kTcSplitWarps; ++w) {
          sum += partials[s * kTcSplitWarps + w][out_token][row];
        }
        total += sum;
      }
    }
    // The warps overwrite `partials` in the next round.
    __syncthreads();
  }
  const int col = row0 + row;
  if (tid < kTcTileElems && out_token < group_m && col < n) {
    tc_store_sm75<kOutFp32>(output, static_cast<size_t>(token0 + out_token) * n + col,
                            alpha * total);
  }
}

inline constexpr int kTcWindowLoads = 8;  // 16-byte loads of a 64-K window of one row
static_assert(kTcWindowLoads * 8 == kTcKWindow, "a 16-byte load is 8 FP16 values");

// Tiled schedule: a warp multiplies one 16-row tile with kTcTiledGroups token groups and walks K
// alone, in the order described at the head of this file: its weight fragments serve the MMAs of
// all its token groups, so a call of many rows reads the weights once per kTcTiledGroups token
// groups. A CTA holds kTcTiledWarps warps side by side over the tiles. No scratch.
// `windows_per_section` is the K windows of a slice of the split-K kernel, or all windows of the
// call for the unsplit one; `chains` and `chain_step` are the warps and the windows per load step
// of the kernel whose order is reproduced.
// The sums of a section and of the call live in shared memory, one column per thread: the
// accumulators of the chain and the operands of a load fill the 128 registers of a thread that
// four CTAs per SM leave (the bound of `onecat audit-ptx`).
inline constexpr int kTcTiledGroups = 4;
inline constexpr int kTcTiledWarps = 4;
template <bool kOutFp32>
__global__ __launch_bounds__(kTcTiledWarps * 32, 4)
    void fp16_tc_rows_tiled_kernel_sm75(const half* __restrict__ weight,
                                        const half* __restrict__ input, void* __restrict__ output,
                                        int m, int n, int k, float alpha, int windows_per_section,
                                        int chains, int chain_step) {
  constexpr int kElems = kTcTiledGroups * 4;
  __shared__ float section_sums[kElems][kTcTiledWarps * 32];
  __shared__ float total_sums[kElems][kTcTiledWarps * 32];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int row0 = (static_cast<int>(blockIdx.y) * kTcTiledWarps + (tid >> 5)) * kTcRowTile;
  const int token0 = static_cast<int>(blockIdx.x) * (kTcTiledGroups * kTcTokenGroup);
  if (row0 >= n) return;
  // A fragment: rows g and g + 8 of the tile; B fragment: token g of a group; both at the loads
  // 2t and 2t + 1 of a window. The rows behind N and the tokens behind M repeat the last one and
  // are not stored.
  const int g = lane >> 2;
  const int t = lane & 3;
  const uint4* w_lo_ptr =
      reinterpret_cast<const uint4*>(weight + static_cast<size_t>(min(row0 + g, n - 1)) * k) +
      2 * t;
  const uint4* w_hi_ptr =
      reinterpret_cast<const uint4*>(weight + static_cast<size_t>(min(row0 + g + 8, n - 1)) * k) +
      2 * t;
  const uint4* x_ptr[kTcTiledGroups];
#pragma unroll
  for (int j = 0; j < kTcTiledGroups; ++j) {
    const int token = token0 + j * kTcTokenGroup + g;
    x_ptr[j] =
        reinterpret_cast<const uint4*>(input + static_cast<size_t>(min(token, m - 1)) * k) + 2 * t;
  }

#pragma unroll
  for (int e = 0; e < kElems; ++e) total_sums[e][tid] = 0.0f;
  const int windows = k / kTcKWindow;
  const int chain_stride = chains * chain_step;
  for (int begin = 0; begin < windows; begin += windows_per_section) {
    const int end = min(windows, begin + windows_per_section);
#pragma unroll
    for (int e = 0; e < kElems; ++e) section_sums[e][tid] = 0.0f;
    for (int chain = 0; chain < chains; ++chain) {
      float acc_a[kTcTiledGroups][4], acc_b[kTcTiledGroups][4];
#pragma unroll
      for (int j = 0; j < kTcTiledGroups; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc_a[j][i] = acc_b[j][i] = 0.0f;
      }
      for (int window0 = begin + chain * chain_step; window0 < end; window0 += chain_stride) {
        const int step_end = min(end, window0 + chain_step);
        for (int window = window0; window < step_end; ++window) {
#pragma unroll
          for (int half_window = 0; half_window < 2; ++half_window) {
            const int at = kTcWindowLoads * window + half_window;
            const uint4 w_lo = __ldg(w_lo_ptr + at);
            const uint4 w_hi = __ldg(w_hi_ptr + at);
            uint4 x[kTcTiledGroups];
#pragma unroll
            for (int j = 0; j < kTcTiledGroups; ++j) x[j] = __ldg(x_ptr[j] + at);
#pragma unroll
            for (int j = 0; j < kTcTiledGroups; ++j) {
              mma_k16_sm75(half_window == 0 ? acc_a[j] : acc_b[j], w_lo, w_hi, x[j]);
            }
          }
        }
      }
#pragma unroll
      for (int j = 0; j < kTcTiledGroups; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) section_sums[j * 4 + i][tid] += acc_a[j][i] + acc_b[j][i];
      }
    }
#pragma unroll
    for (int e = 0; e < kElems; ++e) total_sums[e][tid] += section_sums[e][tid];
  }

  // C fragment: c0, c1 = row g, tokens 2t, 2t + 1; c2, c3 = the same tokens of row g + 8.
#pragma unroll
  for (int j = 0; j < kTcTiledGroups; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int out_token = token0 + j * kTcTokenGroup + 2 * t + (i & 1);
      const int col = row0 + g + 8 * (i >> 1);
      if (out_token < m && col < n) {
        tc_store_sm75<kOutFp32>(output, static_cast<size_t>(out_token) * n + col,
                                alpha * total_sums[j * 4 + i][tid]);
      }
    }
  }
}

// Launches of a call of more than kTcTokenGroup rows (`desc` as OnecatGemmFp16Desc: a =
// activations, b = weights).
// `warps`: the warps of a CTA, at most `MaxWarps` (select_fp16_tc_rows_warps_sm75).
template <int MaxWarps, int Chains, int kWindowsPerStep>
OnecatStatus launch_fp16_tc_rows_kernel_sm75(const OnecatGemmFp16Desc* desc, int warps,
                                             cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>(onecat::sm70::ceil_div(desc->n, kTcRowTile)),
                  static_cast<unsigned>(onecat::sm70::ceil_div(desc->m, kTcTokenGroup)));
  const unsigned threads = static_cast<unsigned>(warps) * 32u;
  const auto* weight = static_cast<const half*>(desc->b);
  const auto* input = static_cast<const half*>(desc->a);
  if (desc->out_fp32) {
    fp16_tc_rows_kernel_sm75<MaxWarps, Chains, kWindowsPerStep, true>
        <<<grid, threads, 0, stream>>>(weight, input, desc->c, desc->m, desc->n, desc->k,
                                       desc->alpha);
  } else {
    fp16_tc_rows_kernel_sm75<MaxWarps, Chains, kWindowsPerStep, false>
        <<<grid, threads, 0, stream>>>(weight, input, desc->c, desc->m, desc->n, desc->k,
                                       desc->alpha);
  }
  return onecat::sm70::check_kernel_launch("fp16_tc_rows_kernel_sm75");
}

inline OnecatStatus launch_fp16_tc_rows_splitk_kernel_sm75(const OnecatGemmFp16Desc* desc,
                                                           int slices, float* slice_sums,
                                                           unsigned int* slices_done,
                                                           cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>(onecat::sm70::ceil_div(desc->n, kTcRowTile)),
                  static_cast<unsigned>(slices),
                  static_cast<unsigned>(onecat::sm70::ceil_div(desc->m, kTcTokenGroup)));
  const auto* weight = static_cast<const half*>(desc->b);
  const auto* input = static_cast<const half*>(desc->a);
  if (desc->out_fp32) {
    fp16_tc_rows_splitk_kernel_sm75<true><<<grid, kTcSplitWarps * 32, 0, stream>>>(
        weight, input, desc->c, slice_sums, slices_done, desc->m, desc->n, desc->k, desc->alpha);
  } else {
    fp16_tc_rows_splitk_kernel_sm75<false><<<grid, kTcSplitWarps * 32, 0, stream>>>(
        weight, input, desc->c, slice_sums, slices_done, desc->m, desc->n, desc->k, desc->alpha);
  }
  return onecat::sm70::check_kernel_launch("fp16_tc_rows_splitk_kernel_sm75");
}

template <int Abreast>
OnecatStatus launch_fp16_tc_rows_slices_in_turn_kernel_sm75(const OnecatGemmFp16Desc* desc,
                                                            int slices, cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>(onecat::sm70::ceil_div(desc->n, kTcRowTile)),
                  static_cast<unsigned>(onecat::sm70::ceil_div(desc->m, kTcTokenGroup)));
  const unsigned threads = Abreast * kTcSplitWarps * 32;
  const auto* weight = static_cast<const half*>(desc->b);
  const auto* input = static_cast<const half*>(desc->a);
  if (desc->out_fp32) {
    fp16_tc_rows_slices_in_turn_kernel_sm75<Abreast, true><<<grid, threads, 0, stream>>>(
        weight, input, desc->c, desc->m, desc->n, desc->k, desc->alpha, slices);
  } else {
    fp16_tc_rows_slices_in_turn_kernel_sm75<Abreast, false><<<grid, threads, 0, stream>>>(
        weight, input, desc->c, desc->m, desc->n, desc->k, desc->alpha, slices);
  }
  return onecat::sm70::check_kernel_launch("fp16_tc_rows_slices_in_turn_kernel_sm75");
}

inline OnecatStatus launch_fp16_tc_rows_tiled_kernel_sm75(const OnecatGemmFp16Desc* desc,
                                                          int windows_per_section, int chains,
                                                          int chain_step, cudaStream_t stream) {
  const int tiles = onecat::sm70::ceil_div(desc->n, kTcRowTile);
  const dim3 grid(
      static_cast<unsigned>(onecat::sm70::ceil_div(desc->m, kTcTiledGroups * kTcTokenGroup)),
      static_cast<unsigned>(onecat::sm70::ceil_div(tiles, kTcTiledWarps)));
  const unsigned threads = kTcTiledWarps * 32;
  const auto* weight = static_cast<const half*>(desc->b);
  const auto* input = static_cast<const half*>(desc->a);
  if (desc->out_fp32) {
    fp16_tc_rows_tiled_kernel_sm75<true><<<grid, threads, 0, stream>>>(
        weight, input, desc->c, desc->m, desc->n, desc->k, desc->alpha, windows_per_section,
        chains, chain_step);
  } else {
    fp16_tc_rows_tiled_kernel_sm75<false><<<grid, threads, 0, stream>>>(
        weight, input, desc->c, desc->m, desc->n, desc->k, desc->alpha, windows_per_section,
        chains, chain_step);
  }
  return onecat::sm70::check_kernel_launch("fp16_tc_rows_tiled_kernel_sm75");
}

}  // namespace
}  // namespace onecat::sm70::fp16_detail
