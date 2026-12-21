// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) signed-INT8 QPN8 GEMM, K % 128 == 0, M <= 8 (the only M the
// generic launcher reaches this kernel with; larger M go to the WMMA and tiled
// kernels first).
//
// Mathematically the same GEMM as int8_qpn8_tile16_gen_k_kernel
// (fp8_qpn8_splitk.cu): same QPN8 weight pre-pack, per-128-K-block column
// scales, split outputs and epilogue; the products run on mma.sync.m16n8k8
// instead of the emulated Volta mma.m8n8k4 (HMMA.884). Weights are the A
// operand (16 output columns x 8 k), the activations the B operand
// (8 tokens x 8 k).
//
// Fragment mapping without shuffles: lane (g, t) = (lane >> 2, lane & 3) owns
// columns g and g + 8 of the CTA's 16 columns. It loads the 16-byte QPN8 vector
// of those two columns for the k16 groups t and t + 4 of every 128-K block (a
// QPN8 vector holds 16 k of one column), so the k values the A operand of lane
// (g, t) covers are the 16 k of group t (and t + 4). The B operand of the same
// lane is token g's activations for exactly those k, so the sum over k is
// unchanged. Products are exact in FP32; only the FP32 summation order
// differs from the Volta kernel: a 128-K block is summed as two 64-K halves,
// and a CTA keeps one running total per warp where the Volta kernel keeps two.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "fp8_qpn8_gen_k_sm75.h"

#include "../common/mma_sm75.cuh"

namespace onecat::sm75 {
namespace {

using onecat::sm70::check_kernel_launch;
using onecat::sm70::qpn8_lane_from_col;
using onecat::sm70::fp8_detail::int8x8_to_u32x4_fast;
using onecat::sm70::fp8_detail::qpn8_gen_k_warps;
using onecat::sm70::fp8_detail::qpn8_store_elem;
using onecat::sm70::fp8_detail::SplitOutPod;

// Token rows one launch covers (the N extent of m16n8k8).
constexpr int kRows = 8;

// Eight k pairs (two int8 -> half2 each) of one 16-k group of one column.
struct WeightPairs {
  unsigned p[8];
};

__device__ __forceinline__ WeightPairs expand_codes(const uint4 packed) {
  WeightPairs w;
  int8x8_to_u32x4_fast(make_uint2(packed.x, packed.y), w.p[0], w.p[1],
                       w.p[2], w.p[3]);
  int8x8_to_u32x4_fast(make_uint2(packed.z, packed.w), w.p[4], w.p[5],
                       w.p[6], w.p[7]);
  return w;
}

// acc += W[16 cols x 16 k] * X^T for one k16 group: eight m16n8k8 steps.
__device__ __forceinline__ void mma_group(float (&acc)[4],
                                          const WeightPairs& lo,
                                          const WeightPairs& hi,
                                          const uint4 x_first,
                                          const uint4 x_second) {
  mma_m16n8k8_f16_f32(acc, lo.p[0], hi.p[0], x_first.x);
  mma_m16n8k8_f16_f32(acc, lo.p[1], hi.p[1], x_first.y);
  mma_m16n8k8_f16_f32(acc, lo.p[2], hi.p[2], x_first.z);
  mma_m16n8k8_f16_f32(acc, lo.p[3], hi.p[3], x_first.w);
  mma_m16n8k8_f16_f32(acc, lo.p[4], hi.p[4], x_second.x);
  mma_m16n8k8_f16_f32(acc, lo.p[5], hi.p[5], x_second.y);
  mma_m16n8k8_f16_f32(acc, lo.p[6], hi.p[6], x_second.z);
  mma_m16n8k8_f16_f32(acc, lo.p[7], hi.p[7], x_second.w);
}

template <int Warps, bool kSplitOut>
__global__ __launch_bounds__(Warps * 32, 4) void int8_qpn8_gen_k_sm75_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, half* __restrict__ output,
    SplitOutPod split_pod, int n, int k, int m, float alpha) {
  alignas(16) __shared__ float partials[Warps][kRows][17];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int tile32 = static_cast<int>(blockIdx.x) >> 1;
  const int half_out = static_cast<int>(blockIdx.x) & 1;
  const int groups_k16 = k >> 4;
  const int k_blocks = k >> 7;
  const int col_base = tile32 * 32 + half_out * 16;
  const int col_lo = col_base + g;
  const int col_hi = col_lo + 8;

  // 16-byte vector of column col_lo / col_hi for k16 group `group`.
  const uint4* tile_codes = reinterpret_cast<const uint4*>(codes) +
                            static_cast<size_t>(tile32) * groups_k16 * 32;
  const uint4* code_lo = tile_codes + qpn8_lane_from_col(half_out * 16 + g);
  const uint4* code_hi =
      tile_codes + qpn8_lane_from_col(half_out * 16 + g + 8);

  // Token rows beyond M read row M - 1 (never stored).
  const half* x_row = input + static_cast<size_t>(g < m ? g : m - 1) * k;
  float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  // Warp-uniform loop: every lane executes every mma.sync.
  for (int kb = warp; kb < k_blocks; kb += Warps) {
    const int group_a = kb * 8 + t;
    const int group_b = group_a + 4;
    const size_t off_a = static_cast<size_t>(group_a) * 32;
    const size_t off_b = static_cast<size_t>(group_b) * 32;
    const uint4 lo_a = __ldcs(code_lo + off_a);
    const uint4 hi_a = __ldcs(code_hi + off_a);
    const uint4 lo_b = __ldcs(code_lo + off_b);
    const uint4 hi_b = __ldcs(code_hi + off_b);
    const half* sc_row = group_scales + static_cast<size_t>(kb) * n;
    const float sc_lo = __half2float(__ldg(sc_row + col_lo));
    const float sc_hi = __half2float(__ldg(sc_row + col_hi));

    const WeightPairs wlo_a = expand_codes(lo_a);
    const WeightPairs whi_a = expand_codes(hi_a);
    const WeightPairs wlo_b = expand_codes(lo_b);
    const WeightPairs whi_b = expand_codes(hi_b);
    const uint4* xa = reinterpret_cast<const uint4*>(x_row + group_a * 16);
    const uint4* xb = reinterpret_cast<const uint4*>(x_row + group_b * 16);
    float sub_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sub_b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    mma_group(sub_a, wlo_a, whi_a, __ldg(xa), __ldg(xa + 1));
    mma_group(sub_b, wlo_b, whi_b, __ldg(xb), __ldg(xb + 1));
    // c0/c1: column col_lo, tokens 2t / 2t+1; c2/c3: column col_hi.
    tot[0] = fmaf(sub_a[0] + sub_b[0], sc_lo, tot[0]);
    tot[1] = fmaf(sub_a[1] + sub_b[1], sc_lo, tot[1]);
    tot[2] = fmaf(sub_a[2] + sub_b[2], sc_hi, tot[2]);
    tot[3] = fmaf(sub_a[3] + sub_b[3], sc_hi, tot[3]);
  }

  partials[warp][2 * t][g] = tot[0];
  partials[warp][2 * t + 1][g] = tot[1];
  partials[warp][2 * t][g + 8] = tot[2];
  partials[warp][2 * t + 1][g + 8] = tot[3];
  __syncthreads();
  if (tid < kRows * 16) {
    const int row = tid >> 4;
    const int c_loc = tid & 15;
    if (row < m) {
      float val = 0.0f;
#pragma unroll
      for (int w = 0; w < Warps; ++w) val += partials[w][row][c_loc];
      qpn8_store_elem<kSplitOut>(output, split_pod, row, col_base + c_loc, n,
                                 val, alpha);
    }
  }
}

template <int Warps>
void launch_gen_k(const half* input, const uint8_t* codes,
                  const half* group_scales, half* output,
                  const SplitOutPod& split_pod, int32_t total_n, int32_t m,
                  int32_t k, float alpha, bool split_out,
                  cudaStream_t stream) {
  const unsigned int ctas = static_cast<unsigned int>(total_n >> 4);
  if (split_out) {
    int8_qpn8_gen_k_sm75_kernel<Warps, true>
        <<<ctas, Warps * 32, 0, stream>>>(codes, group_scales, input, output,
                                          split_pod, total_n, k, m, alpha);
  } else {
    int8_qpn8_gen_k_sm75_kernel<Warps, false>
        <<<ctas, Warps * 32, 0, stream>>>(codes, group_scales, input, output,
                                          split_pod, total_n, k, m, alpha);
  }
}

}  // namespace

OnecatStatus launch_int8_qpn8_gen_k(const half* input, const uint8_t* codes,
                                    const half* group_scales, half* output,
                                    const SplitOutPod& split_pod,
                                    int32_t total_n, int32_t m, int32_t k,
                                    float alpha, bool split_out,
                                    cudaStream_t stream) {
  // One launch covers kRows token rows; the Volta twin walks larger M over
  // grid.y, this kernel does not.
  if (m < 1 || m > kRows) {
    onecat::detail::set_last_error(
        "launch_int8_qpn8_gen_k: m must be in 1..8");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (qpn8_gen_k_warps(k >> 7) == 8) {
    launch_gen_k<8>(input, codes, group_scales, output, split_pod, total_n, m,
                    k, alpha, split_out, stream);
  } else {
    launch_gen_k<4>(input, codes, group_scales, output, split_pod, total_n, m,
                    k, alpha, split_out, stream);
  }
  return check_kernel_launch("int8_qpn8_gen_k_sm75_kernel");
}

}  // namespace onecat::sm75
