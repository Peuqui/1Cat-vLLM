// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) tensor-core decode GEMM for MXFP8 weights on mma.sync.m16n8k8. See
// fp8_dense_tc.h for the shared design; the Volta twin is fp8_dense_tc.cu.
//
// Weights are operand A (16 rows = output columns x 8 K), activations operand B (8 K x 8 tokens).
// Lane (g, t) = (lane >> 2, lane & 3) owns weight rows g and g + 8 and token g. The four lanes t of
// a row supply the 8 K of one MMA, and the K order inside a 32-K block is free as long as A and B
// agree: lane t reads the 8 contiguous bytes [8t, 8t + 8) of the block, so the four lanes read one
// 32-byte sector and, more importantly, all four lanes of an MMA lie inside ONE 32-K block. The
// per-block E8M0 factor is therefore applied to the FP32 sum of that block (four MMAs), once per
// weight row, exactly as the FP32 GEMV does; no scale is folded into FP16 weights (an FP16 weight
// times 2^(e - 127) leaves the FP16 range for common exponents).
// C fragment: c0 c1 = row g, tokens 2t 2t + 1; c2 c3 = row g + 8.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0. No HMMA.884.

#include "fp8_dense_tc_common.cuh"

#include "../common/mma_sm75.cuh"

namespace onecat::sm75 {
namespace {

using onecat::sm70::fp8x4_linear_to_half2x2_unscaled;
using onecat::sm70::fp8_detail::kFp8TokenGroup;
using onecat::sm70::fp8_detail::load_block_factors;
using onecat::sm70::fp8_detail::ScaleGeometry;

constexpr int kBlocksPerStep = 4;  // 128 K per iteration of the K loop (one scale word)
constexpr int kRowsPerCta = 16;

__device__ __forceinline__ uint32_t as_u32(half2 v) {
  return *reinterpret_cast<const uint32_t*>(&v);
}

// Four half2 pairs of 8 contiguous K (pair j = K 2j, 2j + 1), divided by 256.
struct QuadPairs {
  uint32_t p[4];
};

__device__ __forceinline__ QuadPairs expand_codes(const uint2 q) {
  half2 h0, h1, h2, h3;
  fp8x4_linear_to_half2x2_unscaled(q.x, h0, h1);
  fp8x4_linear_to_half2x2_unscaled(q.y, h2, h3);
  return {{as_u32(h0), as_u32(h1), as_u32(h2), as_u32(h3)}};
}

// kFloat: FP32 block scales (else E8M0 bytes). kFull: no K tail in the 128-K step and, for E8M0,
// 4-byte aligned scale rows (word loads).
template <int Warps, int TokenGroups, bool kFloat, bool kFull>
__global__ __launch_bounds__(Warps * 32, 2) void fp8_tc_sm75_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const half* __restrict__ input, const half* __restrict__ bias,
    half* __restrict__ output, int m, int n, int k, int row_div, int row_stride_bytes,
    int kb_shift) {
  constexpr int kTokens = kFp8TokenGroup * TokenGroups;
  __shared__ float partials[Warps][kTokens][kRowsPerCta + 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int blocks_k = k >> 5;
  const int row0 = static_cast<int>(blockIdx.x) * kRowsPerCta;
  const int token0 = static_cast<int>(blockIdx.y) * kTokens;

  const int row_lo = min(row0 + g, n - 1);
  const int row_hi = min(row0 + g + 8, n - 1);
  const uint2* w_lo = reinterpret_cast<const uint2*>(codes + static_cast<size_t>(row_lo) * k) + t;
  const uint2* w_hi = reinterpret_cast<const uint2*>(codes + static_cast<size_t>(row_hi) * k) + t;
  const uint8_t* s_lo = scales + static_cast<size_t>(row_lo / row_div) * row_stride_bytes;
  const uint8_t* s_hi = scales + static_cast<size_t>(row_hi / row_div) * row_stride_bytes;
  const uint4* x_ptr[TokenGroups];
#pragma unroll
  for (int group = 0; group < TokenGroups; ++group) {
    const int token = min(token0 + 8 * group + g, m - 1);
    x_ptr[group] = reinterpret_cast<const uint4*>(input + static_cast<size_t>(token) * k) + t;
  }

  float total[TokenGroups][4];
#pragma unroll
  for (int group = 0; group < TokenGroups; ++group) {
    total[group][0] = total[group][1] = total[group][2] = total[group][3] = 0.0f;
  }

  for (int kb = warp * kBlocksPerStep; kb < blocks_k; kb += Warps * kBlocksPerStep) {
    const int count = min(kBlocksPerStep, blocks_k - kb);
    uint2 q_lo[kBlocksPerStep], q_hi[kBlocksPerStep];
    uint4 x[kBlocksPerStep][TokenGroups];
#pragma unroll
    for (int u = 0; u < kBlocksPerStep; ++u) {
      if (kFull || u < count) {
        q_lo[u] = __ldcs(w_lo + 4 * (kb + u));
        q_hi[u] = __ldcs(w_hi + 4 * (kb + u));
#pragma unroll
        for (int group = 0; group < TokenGroups; ++group) x[u][group] = __ldg(x_ptr[group] + 4 * (kb + u));
      }
    }
    float factor_lo[kBlocksPerStep], factor_hi[kBlocksPerStep];
    load_block_factors<kFloat, kFull>(s_lo, kb, blocks_k, kb_shift, 0, 1, factor_lo);
    load_block_factors<kFloat, kFull>(s_hi, kb, blocks_k, kb_shift, 0, 1, factor_hi);
#pragma unroll
    for (int u = 0; u < kBlocksPerStep; ++u) {
      if (kFull || u < count) {
        const QuadPairs lo = expand_codes(q_lo[u]);
        const QuadPairs hi = expand_codes(q_hi[u]);
        const float f_lo = factor_lo[u];
        const float f_hi = factor_hi[u];
#pragma unroll
        for (int group = 0; group < TokenGroups; ++group) {
          float block[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          mma_m16n8k8_f16_f32(block, lo.p[0], hi.p[0], x[u][group].x);
          mma_m16n8k8_f16_f32(block, lo.p[1], hi.p[1], x[u][group].y);
          mma_m16n8k8_f16_f32(block, lo.p[2], hi.p[2], x[u][group].z);
          mma_m16n8k8_f16_f32(block, lo.p[3], hi.p[3], x[u][group].w);
          total[group][0] = fmaf(block[0], f_lo, total[group][0]);
          total[group][1] = fmaf(block[1], f_lo, total[group][1]);
          total[group][2] = fmaf(block[2], f_hi, total[group][2]);
          total[group][3] = fmaf(block[3], f_hi, total[group][3]);
        }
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
  for (int e = tid; e < kTokens * kRowsPerCta; e += Warps * 32) {
    const int token = e / kRowsPerCta;
    const int row = e % kRowsPerCta;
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

template <int Warps, int TokenGroups, bool kFloat, bool kFull>
OnecatStatus launch_variant(const OnecatGemmFp8Desc* desc, const ScaleGeometry& scales,
                            cudaStream_t stream) {
  const dim3 grid(onecat::sm70::ceil_div(desc->n, kRowsPerCta),
                  onecat::sm70::ceil_div(desc->m, kFp8TokenGroup * TokenGroups));
  fp8_tc_sm75_kernel<Warps, TokenGroups, kFloat, kFull><<<grid, Warps * 32, 0, stream>>>(
      static_cast<const uint8_t*>(desc->weight_codes),
      static_cast<const uint8_t*>(desc->weight_scales),
      static_cast<const half*>(desc->input), static_cast<const half*>(desc->bias),
      static_cast<half*>(desc->output), desc->m, desc->n, desc->k, scales.row_div,
      scales.row_stride_bytes, scales.kb_shift);
  return onecat::sm70::check_kernel_launch("fp8_tc_sm75_kernel");
}

template <int TokenGroups>
OnecatStatus launch_by_scale_layout(const OnecatGemmFp8Desc* desc, cudaStream_t stream) {
  const ScaleGeometry scales = onecat::sm70::fp8_detail::scale_geometry(desc);
  const bool full = onecat::sm70::fp8_detail::fp8_tc_full_steps(desc);
  if (scales.is_float) {
    return full ? launch_variant<8, TokenGroups, true, true>(desc, scales, stream)
                : launch_variant<8, TokenGroups, true, false>(desc, scales, stream);
  }
  return full ? launch_variant<8, TokenGroups, false, true>(desc, scales, stream)
              : launch_variant<8, TokenGroups, false, false>(desc, scales, stream);
}

}  // namespace

OnecatStatus launch_fp8_tc(const OnecatGemmFp8Desc* desc, cudaStream_t stream) {
  if (onecat::sm70::fp8_detail::fp8_token_groups_per_cta(desc->m) == 1) {
    return launch_by_scale_layout<1>(desc, stream);
  }
  return launch_by_scale_layout<2>(desc, stream);
}

}  // namespace onecat::sm75
