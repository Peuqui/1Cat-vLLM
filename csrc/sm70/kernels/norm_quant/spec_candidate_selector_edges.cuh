// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Shared memory staging of the bilinear edge scoring for top_k 16 and rank 256,
// used by the Volta kernel (spec_candidate_selector.cu) and the Turing kernel
// (spec_candidate_selector_sm75.cu).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace onecat::spec_selector {

__device__ __forceinline__ uint4 sel_hmul_u4(uint4 a, uint4 b) {
  const half2 h0 = __hmul2(*reinterpret_cast<const half2*>(&a.x),
                           *reinterpret_cast<const half2*>(&b.x));
  const half2 h1 = __hmul2(*reinterpret_cast<const half2*>(&a.y),
                           *reinterpret_cast<const half2*>(&b.y));
  const half2 h2 = __hmul2(*reinterpret_cast<const half2*>(&a.z),
                           *reinterpret_cast<const half2*>(&b.z));
  const half2 h3 = __hmul2(*reinterpret_cast<const half2*>(&a.w),
                           *reinterpret_cast<const half2*>(&b.w));
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

// Fills s_pred[p][0 .. 255] with pred[p] * h and s_succ[c][0 .. 255] with succ[c]
// of CTA `bl` (sequence b = bl / steps, step l = bl % steps). 128 threads; the caller
// synchronises the block afterwards.
template <bool kSharded, int kStride>
__device__ __forceinline__ void sel_load_edges_k16_r256(
    half (&s_pred)[16][kStride], half (&s_succ)[16][kStride],
    const half* __restrict__ hidden_proj,
    const half* __restrict__ lookup_reduced,
    const half* __restrict__ pred_table, const half* __restrict__ succ_table,
    const int32_t* __restrict__ candidate_ids,
    const int32_t* __restrict__ anchor_ids, int32_t steps, int32_t vocab_size,
    int32_t anchor_stride, int32_t bl, int32_t b, int32_t l, int32_t warp,
    int32_t lane) {
  const uint4 h_vec = __ldg(
      reinterpret_cast<const uint4*>(hidden_proj + static_cast<int64_t>(bl) * 256) +
      lane);

  const int32_t rows_succ_per_b = steps * 16;
  const int32_t rows_pred_per_b = 1 + (steps - 1) * 16;
  const int32_t rows_per_b = rows_succ_per_b + rows_pred_per_b;

#pragma unroll
  for (int iter = 0; iter < 4; ++iter) {
    const int32_t c = iter * 4 + warp;
    const half* src = nullptr;
    if constexpr (kSharded) {
      src = lookup_reduced +
            static_cast<int64_t>(b * rows_per_b + l * 16 + c) * 256;
    } else {
      int32_t cid = __ldg(candidate_ids + static_cast<int64_t>(bl) * 16 + c);
      cid = (cid < 0) ? 0 : ((cid >= vocab_size) ? (vocab_size - 1) : cid);
      src = succ_table + static_cast<int64_t>(cid) * 256;
    }
    *reinterpret_cast<uint4*>(&s_succ[c][lane * 8]) =
        __ldg(reinterpret_cast<const uint4*>(src) + lane);
  }

  if (l == 0) {
    const half* src = nullptr;
    if constexpr (kSharded) {
      src = lookup_reduced +
            static_cast<int64_t>(b * rows_per_b + rows_succ_per_b) * 256;
    } else {
      int32_t aid = __ldg(anchor_ids + static_cast<int64_t>(b) * anchor_stride);
      aid = (aid < 0) ? 0 : ((aid >= vocab_size) ? (vocab_size - 1) : aid);
      src = pred_table + static_cast<int64_t>(aid) * 256;
    }
    const uint4 pv_scaled = sel_hmul_u4(
        __ldg(reinterpret_cast<const uint4*>(src) + lane), h_vec);
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      *reinterpret_cast<uint4*>(&s_pred[iter * 4 + warp][lane * 8]) = pv_scaled;
    }
  } else {
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
      const int32_t p = iter * 4 + warp;
      const half* src = nullptr;
      if constexpr (kSharded) {
        src = lookup_reduced +
              static_cast<int64_t>(b * rows_per_b + rows_succ_per_b + 1 +
                                   (l - 1) * 16 + p) *
                  256;
      } else {
        int32_t pid =
            __ldg(candidate_ids + static_cast<int64_t>(bl - 1) * 16 + p);
        pid = (pid < 0) ? 0 : ((pid >= vocab_size) ? (vocab_size - 1) : pid);
        src = pred_table + static_cast<int64_t>(pid) * 256;
      }
      const uint4 pv = __ldg(reinterpret_cast<const uint4*>(src) + lane);
      *reinterpret_cast<uint4*>(&s_pred[p][lane * 8]) = sel_hmul_u4(pv, h_vec);
    }
  }
}

}  // namespace onecat::spec_selector
