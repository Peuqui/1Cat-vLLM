// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Core Norm: Sparse Gated N-Gram Residual Injection (SM70).
// STRICT HYGIENE: Zero Torch / Python / getenv. Zero local/stack memory spills.

#include "kernels/common/core_common.cuh"
#include "onecat/ops_norm_quant.h"

#include <cstdint>

namespace {

using onecat::sm70::warp_reduce_sum;

// Warp + block reduce of a pair of FP32 values using smem[16]
// (8 warps x 2 values). Broadcasts both totals to all threads.
__device__ __forceinline__ void reduce_pair_256(float a, float b, float* smem,
                                                float& out_a, float& out_b) {
  const int32_t lane = threadIdx.x & 31;
  const int32_t warp = threadIdx.x >> 5;
  a = warp_reduce_sum(a);
  b = warp_reduce_sum(b);
  if (lane == 0) {
    smem[warp] = a;
    smem[8 + warp] = b;
  }
  __syncthreads();
  if (warp == 0) {
    float ta = (lane < 8) ? smem[lane] : 0.0f;
    float tb = (lane < 8) ? smem[8 + lane] : 0.0f;
    ta = warp_reduce_sum(ta);
    tb = warp_reduce_sum(tb);
    if (lane == 0) {
      smem[0] = ta;
      smem[8] = tb;
    }
  }
  __syncthreads();
  out_a = smem[0];
  out_b = smem[8];
  __syncthreads();
}

__global__ __launch_bounds__(256, 2) void ngram_sparse_gate_add_fp16_kernel(
    __half* __restrict__ h_inout, const __half* __restrict__ k_proj,
    const __half* __restrict__ v_proj, const __half* __restrict__ norm_h_w,
    const __half* __restrict__ norm_k_w, const uint8_t* __restrict__ valid_mask,
    int32_t num_tokens, int32_t hidden_size, float eps, float gate_bias,
    float tau, float scale) {
  __shared__ float smem[16];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) {
    return;
  }
  if (valid_mask != nullptr && valid_mask[tok] == 0) {
    return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t row_off = static_cast<int64_t>(tok) * hidden_size;
  const __half* h_row = h_inout + row_off;
  const __half* k_row = k_proj + row_off;
  const __half* v_row = v_proj + row_off;

  // Pass 1: RMS scales for h and k rows.
  float sum_h2 = 0.0f;
  float sum_k2 = 0.0f;
  for (int32_t j = tid; j < hidden_size; j += 256) {
    const float hv = __half2float(__ldg(h_row + j));
    const float kv = __half2float(__ldg(k_row + j));
    sum_h2 = fmaf(hv, hv, sum_h2);
    sum_k2 = fmaf(kv, kv, sum_k2);
  }
  float total_h2 = 0.0f;
  float total_k2 = 0.0f;
  reduce_pair_256(sum_h2, sum_k2, smem, total_h2, total_k2);
  const float inv_d = 1.0f / static_cast<float>(hidden_size);
  const float inv_h = rsqrtf(total_h2 * inv_d + eps);
  const float inv_k = rsqrtf(total_k2 * inv_d + eps);

  // Pass 2: gated dot of the weighted RMS-normalized rows.
  float dot = 0.0f;
  for (int32_t j = tid; j < hidden_size; j += 256) {
    const float hn = __half2float(__ldg(h_row + j)) * inv_h *
                     __half2float(__ldg(norm_h_w + j));
    const float kn = __half2float(__ldg(k_row + j)) * inv_k *
                     __half2float(__ldg(norm_k_w + j));
    dot = fmaf(hn, kn, dot);
  }
  float total_dot = 0.0f;
  float unused = 0.0f;
  reduce_pair_256(dot, 0.0f, smem, total_dot, unused);
  const float z = total_dot * rsqrtf(static_cast<float>(hidden_size)) + gate_bias;
  const float g = fmaxf(1.0f / (1.0f + expf(-z)) - tau, 0.0f);
  const float eff = scale * g;
  if (eff == 0.0f) {
    return;
  }

  // Pass 3: gated residual injection.
  __half* h_out_row = h_inout + row_off;
  for (int32_t j = tid; j < hidden_size; j += 256) {
    h_out_row[j] = __float2half_rn(
        __half2float(__ldg(h_out_row + j)) +
        eff * __half2float(__ldg(v_row + j)));
  }
}

}  // namespace

extern "C" {

OnecatStatus onecat_ngram_sparse_gate_add_fp16(
    const OnecatNgramSparseGateDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_ngram_sparse_gate_add_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0 || desc->scale == 0.0f) {
    return ONECAT_OK;
  }
  if (desc->hidden_inout == nullptr || desc->k_proj == nullptr ||
      desc->v_proj == nullptr || desc->norm_h_w == nullptr ||
      desc->norm_k_w == nullptr || desc->hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_ngram_sparse_gate_add_fp16: null pointer or invalid hidden_size");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_ngram_sparse_gate_add_fp16");
  }
  ngram_sparse_gate_add_fp16_kernel
      <<<static_cast<unsigned int>(desc->num_tokens), 256, 0,
         onecat::detail::unwrap_stream(stream)>>>(
          static_cast<__half*>(desc->hidden_inout),
          static_cast<const __half*>(desc->k_proj),
          static_cast<const __half*>(desc->v_proj),
          static_cast<const __half*>(desc->norm_h_w),
          static_cast<const __half*>(desc->norm_k_w), desc->valid_mask,
          desc->num_tokens, desc->hidden_size, desc->eps, desc->gate_bias,
          desc->tau, desc->scale);
  return onecat::sm70::check_kernel_launch(
      "onecat_ngram_sparse_gate_add_fp16");
}

}  // extern "C"
