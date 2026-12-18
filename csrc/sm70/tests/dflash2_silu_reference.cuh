// SPDX-License-Identifier: Apache-2.0
// Bit reference of the DFlash2 SwiGLU (`onecat_spec_silu_mul_sm70`) shared by the concurrency test
// and the benchmark: the previous general kernel with one CTA per row, unchanged.
#pragma once

#include "onecat/ops_norm_quant.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"
#include "kernels/norm_quant/hc_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace dflash2_silu_reference {

using onecat::sm70::hc_detail::round_f32_to_bf16_rne;
using onecat::sm70::hc_detail::silu_f32;

// The previous general BF16-RNE SwiGLU kernel with per-row power-of-2 transport scale (one CTA per
// row; handles unaligned buffers and any n_cols), kept unchanged as the bit reference.
__global__ __launch_bounds__(256, 4) void qwen4_dflash2_silu_mul_sm70_kernel(
    const __half* __restrict__ gate_up, __half* __restrict__ out,
    float* __restrict__ out_row_scales, int32_t num_tokens, int32_t n_cols,
    float gate_up_scale, float min_row_scale) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_tokens) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  __shared__ float s_warp[8];
  __shared__ float s_inv_scale;

  const __half* g_row = gate_up + static_cast<int64_t>(row) * (2 * n_cols);
  const __half* u_row = g_row + n_cols;
  __half* o_row = out + static_cast<int64_t>(row) * n_cols;

  if (n_cols <= 2048) {
    float y_reg[8];
    float local_max = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int32_t c = tid + i * 256;
      float y = 0.0f;
      if (c < n_cols) {
        const float g = round_f32_to_bf16_rne(__half2float(__ldg(g_row + c)) *
                                              gate_up_scale);
        const float u = round_f32_to_bf16_rne(__half2float(__ldg(u_row + c)) *
                                              gate_up_scale);
        const float act = round_f32_to_bf16_rne(silu_f32(g));
        y = round_f32_to_bf16_rne(act * u);
        local_max = fmaxf(local_max, fabsf(y));
      }
      y_reg[i] = y;
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      local_max =
          fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, offset));
    }
    if (lane == 0) {
      s_warp[warp] = local_max;
    }
    __syncthreads();
    if (warp == 0) {
      float mx = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
      for (int offset = 4; offset > 0; offset >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, offset));
      }
      if (lane == 0) {
        const float ratio = fmaxf(mx / 32752.0f, min_row_scale);
        const float rscale = exp2f(ceilf(log2f(ratio)));
        out_row_scales[row] = rscale;
        s_inv_scale = 1.0f / rscale;
      }
    }
    __syncthreads();
    const float inv_scale = s_inv_scale;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int32_t c = tid + i * 256;
      if (c < n_cols) {
        o_row[c] = __float2half_rn(y_reg[i] * inv_scale);
      }
    }
    return;
  }

  float local_max = 0.0f;
  for (int32_t c = tid; c < n_cols; c += 256) {
    const float g =
        round_f32_to_bf16_rne(__half2float(__ldg(g_row + c)) * gate_up_scale);
    const float u =
        round_f32_to_bf16_rne(__half2float(__ldg(u_row + c)) * gate_up_scale);
    const float act = round_f32_to_bf16_rne(silu_f32(g));
    const float y = round_f32_to_bf16_rne(act * u);
    local_max = fmaxf(local_max, fabsf(y));
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_max =
        fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, offset));
  }
  if (lane == 0) {
    s_warp[warp] = local_max;
  }
  __syncthreads();
  if (warp == 0) {
    float mx = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, offset));
    }
    if (lane == 0) {
      const float ratio = fmaxf(mx / 32752.0f, min_row_scale);
      const float rscale = exp2f(ceilf(log2f(ratio)));
      out_row_scales[row] = rscale;
      s_inv_scale = 1.0f / rscale;
    }
  }
  __syncthreads();
  const float inv_scale = s_inv_scale;

  for (int32_t c = tid; c < n_cols; c += 256) {
    const float g =
        round_f32_to_bf16_rne(__half2float(__ldg(g_row + c)) * gate_up_scale);
    const float u =
        round_f32_to_bf16_rne(__half2float(__ldg(u_row + c)) * gate_up_scale);
    const float act = round_f32_to_bf16_rne(silu_f32(g));
    const float y = round_f32_to_bf16_rne(act * u);
    o_row[c] = __float2half_rn(y * inv_scale);
  }
}

// Reference call: the vec8 path of the library where it applies (the reference has no separate
// kernel for it), otherwise the one-CTA-per-row kernel above. `scratch` only serves the library call.
inline OnecatStatus launch(const void* gate_up, void* out, void* out_row_scales, void* scratch,
                           size_t scratch_bytes, int32_t num_tokens, int32_t n_cols,
                           float gate_up_scale, float min_row_scale, OnecatStream stream) {
  const bool vec8 = n_cols <= 2048 && (n_cols & 7) == 0 &&
                    (reinterpret_cast<uintptr_t>(gate_up) & 15u) == 0u &&
                    (reinterpret_cast<uintptr_t>(out) & 15u) == 0u;
  if (vec8) {
    return onecat_spec_silu_mul_sm70(gate_up, out, out_row_scales, scratch, scratch_bytes,
                                     num_tokens, n_cols, gate_up_scale, min_row_scale, stream);
  }
  qwen4_dflash2_silu_mul_sm70_kernel<<<num_tokens, 256, 0, onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(gate_up), static_cast<__half*>(out),
      static_cast<float*>(out_row_scales), num_tokens, n_cols, gate_up_scale, min_row_scale);
  return ONECAT_OK;
}

}  // namespace dflash2_silu_reference
