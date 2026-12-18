// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: Common MLA Indexer & V4.1 Device Helpers.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups.
// Zero local-memory stack spills (LOCAL == 0, STACK == 0) on SM70.
#pragma once

#include "../common/sm70_common.cuh"

#include <mma.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>

// ============================================================================
// Canonical SM70 Primitives Imported from sm70_common.cuh (lmem == 0)
// ============================================================================

using onecat::sm70::bf16x2_to_f32x2;
using onecat::sm70::float_to_ordered_u32;
using onecat::sm70::warp_reduce_sum;

template <int kWarps>
static __device__ __forceinline__ float v41_block_reduce_sum(float val,
                                                             float* s_red) {
  return onecat::sm70::block_reduce_sum<kWarps>(val, s_red);
}

static __device__ __forceinline__ float v41_sigmoid_f32(float x) {
  return onecat::sm70::sigmoid_f32(x);
}


static __device__ __forceinline__ float v41_attn_fp8_round(float value) {
  const float magnitude = fminf(fabsf(value), 448.0f);
  float rounded;
  if (magnitude < 0x1p-6f) {
    rounded = static_cast<float>(__float2int_rn(magnitude * 512.0f)) * 0x1p-9f;
  } else {
    const unsigned exponent = (__float_as_uint(magnitude) >> 23) & 255u;
    const float step = __uint_as_float((exponent - 3u) << 23);
    const float reciprocal = __uint_as_float((257u - exponent) << 23);
    rounded = static_cast<float>(__float2int_rn(magnitude * reciprocal)) * step;
  }
  return copysignf(rounded, value);
}


namespace onecat::mla_detail {

// Per-64-group INT8 latent/pool rows (`onecat_attn_paged_latent_write_int8`)
// dequantised to FP16 pairs: one place for the DCP attention, the INT8
// indexer and the GLM latent attention, so all three read the format alike.
static __device__ __forceinline__ uint4 dequant_i8x8_to_h2x4(uint2 raw8,
                                                             float sc) {
  const int32_t w0 = static_cast<int32_t>(raw8.x),
                w1 = static_cast<int32_t>(raw8.y);
  const half2 h0 = __floats2half2_rn(float(int8_t(w0 & 0xFF)) * sc,
                                     float(int8_t((w0 >> 8) & 0xFF)) * sc);
  const half2 h1 = __floats2half2_rn(float(int8_t((w0 >> 16) & 0xFF)) * sc,
                                     float(int8_t((w0 >> 24) & 0xFF)) * sc);
  const half2 h2 = __floats2half2_rn(float(int8_t(w1 & 0xFF)) * sc,
                                     float(int8_t((w1 >> 8) & 0xFF)) * sc);
  const half2 h3 = __floats2half2_rn(float(int8_t((w1 >> 16) & 0xFF)) * sc,
                                     float(int8_t((w1 >> 24) & 0xFF)) * sc);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

OnecatStatus launch_v41_mhc_transition_sh5(
    const void* prev_block_out, float* hidden_inout_fp32,
    const float* prev_post_fp32, const float* prev_comb_fp32,
    const float* collapse_pre_fp32, float* collapse_cbuf_fp32,
    float* collapse_inv_rms_fp32, const void* next_fn_weight_fp16,
    const float* next_scale_fp32, const float* next_base_fp32,
    float* out_pre_fp32, float* out_post_fp32, float* out_comb_fp32,
    float* ws_mixes_fp32, int32_t num_tokens, int32_t hidden_size,
    bool prev_block_out_fp32, float norm_eps, float hc_eps,
    int32_t sinkhorn_iters, cudaStream_t cu_stream);

OnecatStatus launch_v41_mhc_transition_proj80(
    const void* prev_block_out, float* hidden_inout_fp32,
    const float* prev_post_fp32, const float* prev_comb_fp32,
    const float* collapse_pre_fp32, const void* collapse_norm_w_fp16,
    void* collapse_out_fp16, float* collapse_cbuf_fp32,
    const void* next_fn_weight_fp16, const float* next_scale_fp32,
    const float* next_base_fp32, float* out_pre_fp32, float* out_post_fp32,
    float* out_comb_fp32, float* ws_mixes_fp32, int32_t num_tokens,
    bool prev_block_out_fp32, float norm_eps, float hc_eps,
    int32_t sinkhorn_iters, cudaStream_t cu_stream);

}  // namespace onecat::mla_detail
