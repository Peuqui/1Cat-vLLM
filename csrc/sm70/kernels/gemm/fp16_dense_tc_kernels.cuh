// SPDX-License-Identifier: Apache-2.0
// The kernels of the FP16 tensor-core decode GEMM (design: fp16_dense_tc.h), with the CTA shape as
// template parameters. Included by fp16_dense_tc.cu (Volta launches), fp16_dense_tc_sm75.cu
// (Turing launches) and by tests/bench_glm_fuse.cu, which sweeps the shapes the library picks
// from. STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.
//
// Volta fragment mapping: see fp8_dense_tc.cu (shared helpers: dense_tc_mma_sm70.cuh). The warp is
// four quad pairs, QP q reads the 16 K of chunk q of a 64-K window, a thread supplies row j of
// operand A (a weight row) and column j of operand B (a token).
//
// Turing: lane (g = lane >> 2, t = lane & 3) holds weight rows g and g + 8 of a 16-row tile
// (operand A) and the token g of the eight tokens (operand B). The k8 of MMA step s takes, from
// lane t, the K pair 8t + 2s, 8t + 2s + 1 of both operands: a lane reads 16 contiguous bytes of
// each of its rows (K 8t .. 8t + 7) and uses them for the four steps of a 32-K step, so four lanes
// read 64 contiguous bytes of a row per load. Any consistent assignment of K to the k8 positions
// gives the same product.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

#include "../common/mma_sm75.cuh"
#include "../common/sm70_common.cuh"
#include "dense_tc_mma_sm70.cuh"

namespace onecat::sm70::fp16_detail {
namespace {  // internal linkage: every includer holds its own instantiations

inline constexpr int kTcTokenGroup = 8;      // tokens one MMA column group serves
inline constexpr int kVoltaWindow = 64;      // K of a Volta window: four 16-K chunks, one per QP
inline constexpr int kTuringRowsPerTile = 16;
inline constexpr int kTuringKStep = 32;      // K of one Turing load: four MMA steps

// Warps: warps splitting K; kWindowsPerStep: 64-K windows a warp loads before it computes (the
// memory-level parallelism of the weight stream); kOutFp32: FP32 output (else FP16). One 8-row
// tile of weights and the eight tokens of one MMA column group per CTA.
template <int Warps, int kWindowsPerStep, bool kOutFp32>
__global__ __launch_bounds__(Warps * 32, 16 / Warps) void fp16_tc_sm70_kernel(
    const half* __restrict__ weight, const half* __restrict__ input, void* __restrict__ output,
    int m, int n, int k, float alpha) {
  constexpr int kRows = 8;
  __shared__ float partials[Warps][kTcTokenGroup][kRows + 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad_pair = (lane >> 2) & 3;
  const int j = (lane & 3) + ((lane >> 4) & 1) * 4;
  const int windows = k / kVoltaWindow;
  const int row0 = static_cast<int>(blockIdx.x) * kRows;

  // Own weight row j (operand A) and own token j (operand B); the 16-K chunk of this QP is two
  // 16-byte loads.
  const int own_row = min(row0 + j, n - 1);
  const uint4* w_ptr =
      reinterpret_cast<const uint4*>(weight + static_cast<size_t>(own_row) * k) + 2 * quad_pair;
  const int token = min(j, m - 1);
  const uint4* x_ptr =
      reinterpret_cast<const uint4*>(input + static_cast<size_t>(token) * k) + 2 * quad_pair;
  // C fragment rows of this thread: r = 4 * (lane bit 4) + (lane & 1), and r + 2.
  const int c_row = 4 * ((lane >> 4) & 1) + (lane & 1);

  onecat::sm70::MmaAcc8 total;
  total.zero();
  for (int window0 = warp * kWindowsPerStep; window0 < windows;
       window0 += Warps * kWindowsPerStep) {
    uint4 q[kWindowsPerStep][2], xa[kWindowsPerStep], xb[kWindowsPerStep];
#pragma unroll
    for (int u = 0; u < kWindowsPerStep; ++u) {
      const int window = window0 + u;
      if (window < windows) {
        q[u][0] = __ldcs(w_ptr + 8 * window);
        q[u][1] = __ldcs(w_ptr + 8 * window + 1);
        xa[u] = __ldg(x_ptr + 8 * window);
        xb[u] = __ldg(x_ptr + 8 * window + 1);
      } else {
        q[u][0] = q[u][1] = xa[u] = xb[u] = make_uint4(0, 0, 0, 0);
      }
    }
#pragma unroll
    for (int u = 0; u < kWindowsPerStep; ++u) {
      onecat::sm70::dense_tc::mma_chunk_fp16(total, q[u][0], q[u][1], xa[u], xb[u]);
    }
  }

  // Sum the four QPs, then the warps. After the shuffles every lane of a row-column position of
  // QP 0 (lane bits 2..3 == 0) holds the sum; those eight lanes write the 8 x 8 tile.
  onecat::sm70::dense_tc::reduce_quad_pairs(total);
  if (quad_pair == 0) {
    const int c_token = 2 * ((lane >> 1) & 1);
    partials[warp][c_token + 0][c_row] = total.v0;
    partials[warp][c_token + 1][c_row] = total.v1;
    partials[warp][c_token + 0][c_row + 2] = total.v2;
    partials[warp][c_token + 1][c_row + 2] = total.v3;
    partials[warp][c_token + 4][c_row] = total.v4;
    partials[warp][c_token + 5][c_row] = total.v5;
    partials[warp][c_token + 4][c_row + 2] = total.v6;
    partials[warp][c_token + 5][c_row + 2] = total.v7;
  }
  __syncthreads();
  for (int e = tid; e < kTcTokenGroup * kRows; e += Warps * 32) {
    const int out_token = e / kRows;
    const int row = e % kRows;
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

// Warps: warps splitting K; kSteps: 32-K steps a warp loads before it computes, each with its own
// accumulators (independent MMA chains); kOutFp32: FP32 output (else FP16). One 16-row tile of
// weights and the eight tokens of the MMA's n8 per CTA.
template <int Warps, int kSteps, bool kOutFp32>
__global__ __launch_bounds__(Warps * 32, 16 / Warps) void fp16_tc_sm75_kernel(
    const half* __restrict__ weight, const half* __restrict__ input, void* __restrict__ output,
    int m, int n, int k, float alpha) {
  __shared__ float partials[Warps][kTcTokenGroup][kTuringRowsPerTile + 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int ksteps = k / kTuringKStep;
  const int row0 = static_cast<int>(blockIdx.x) * kTuringRowsPerTile;

  const uint4* w_lo =
      reinterpret_cast<const uint4*>(weight + static_cast<size_t>(min(row0 + g, n - 1)) * k) + t;
  const uint4* w_hi =
      reinterpret_cast<const uint4*>(weight + static_cast<size_t>(min(row0 + g + 8, n - 1)) * k) +
      t;
  const uint4* x_ptr =
      reinterpret_cast<const uint4*>(input + static_cast<size_t>(min(g, m - 1)) * k) + t;

  float total[kSteps][4];
#pragma unroll
  for (int u = 0; u < kSteps; ++u) {
    total[u][0] = total[u][1] = total[u][2] = total[u][3] = 0.0f;
  }

  for (int step0 = warp * kSteps; step0 < ksteps; step0 += Warps * kSteps) {
    uint4 lo[kSteps], hi[kSteps], x[kSteps];
#pragma unroll
    for (int u = 0; u < kSteps; ++u) {
      const int step = step0 + u;
      if (step < ksteps) {
        lo[u] = __ldcs(w_lo + 4 * step);
        hi[u] = __ldcs(w_hi + 4 * step);
        x[u] = __ldg(x_ptr + 4 * step);
      } else {
        lo[u] = hi[u] = x[u] = make_uint4(0, 0, 0, 0);
      }
    }
#pragma unroll
    for (int u = 0; u < kSteps; ++u) {
      onecat::sm75::mma_m16n8k8_f16_f32(total[u], lo[u].x, hi[u].x, x[u].x);
      onecat::sm75::mma_m16n8k8_f16_f32(total[u], lo[u].y, hi[u].y, x[u].y);
      onecat::sm75::mma_m16n8k8_f16_f32(total[u], lo[u].z, hi[u].z, x[u].z);
      onecat::sm75::mma_m16n8k8_f16_f32(total[u], lo[u].w, hi[u].w, x[u].w);
    }
  }

  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
#pragma unroll
  for (int u = 0; u < kSteps; ++u) {
    c0 += total[u][0];
    c1 += total[u][1];
    c2 += total[u][2];
    c3 += total[u][3];
  }
  partials[warp][2 * t][g] = c0;
  partials[warp][2 * t + 1][g] = c1;
  partials[warp][2 * t][g + 8] = c2;
  partials[warp][2 * t + 1][g + 8] = c3;
  __syncthreads();
  for (int e = tid; e < kTcTokenGroup * kTuringRowsPerTile; e += Warps * 32) {
    const int token = e / kTuringRowsPerTile;
    const int row = e % kTuringRowsPerTile;
    const int col = row0 + row;
    if (token < m && col < n) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < Warps; ++w) sum += partials[w][token][row];
      if constexpr (kOutFp32) {
        static_cast<float*>(output)[static_cast<size_t>(token) * n + col] = alpha * sum;
      } else {
        static_cast<half*>(output)[static_cast<size_t>(token) * n + col] =
            __float2half_rn(alpha * sum);
      }
    }
  }
}

// Launches of a call (`desc` as OnecatGemmFp16Desc: a = activations, b = weights).
template <int Warps, int kWindowsPerStep>
OnecatStatus launch_fp16_tc_sm70(const OnecatGemmFp16Desc* desc, cudaStream_t stream) {
  const unsigned grid = static_cast<unsigned>(onecat::sm70::ceil_div(desc->n, 8));
  const auto* weight = static_cast<const half*>(desc->b);
  const auto* input = static_cast<const half*>(desc->a);
  if (desc->out_fp32) {
    fp16_tc_sm70_kernel<Warps, kWindowsPerStep, true><<<grid, Warps * 32, 0, stream>>>(
        weight, input, desc->c, desc->m, desc->n, desc->k, desc->alpha);
  } else {
    fp16_tc_sm70_kernel<Warps, kWindowsPerStep, false><<<grid, Warps * 32, 0, stream>>>(
        weight, input, desc->c, desc->m, desc->n, desc->k, desc->alpha);
  }
  return onecat::sm70::check_kernel_launch("fp16_tc_sm70_kernel");
}

template <int Warps, int kSteps>
OnecatStatus launch_fp16_tc_sm75(const OnecatGemmFp16Desc* desc, cudaStream_t stream) {
  const unsigned grid = static_cast<unsigned>(onecat::sm70::ceil_div(desc->n, kTuringRowsPerTile));
  const auto* weight = static_cast<const half*>(desc->b);
  const auto* input = static_cast<const half*>(desc->a);
  if (desc->out_fp32) {
    fp16_tc_sm75_kernel<Warps, kSteps, true><<<grid, Warps * 32, 0, stream>>>(
        weight, input, desc->c, desc->m, desc->n, desc->k, desc->alpha);
  } else {
    fp16_tc_sm75_kernel<Warps, kSteps, false><<<grid, Warps * 32, 0, stream>>>(
        weight, input, desc->c, desc->m, desc->n, desc->k, desc->alpha);
  }
  return onecat::sm70::check_kernel_launch("fp16_tc_sm75_kernel");
}

}  // namespace
}  // namespace onecat::sm70::fp16_detail
