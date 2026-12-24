// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) grouped-GQA split-K decode/verify attention: launcher.
// Same arguments, grid, split-K partial layout and epilogue as the generic
// Volta kernel flash_v100_paged_gqa_decode_kernel (paged_attn_decode_gqa.cu);
// implemented with mma.m16n8k8 and ldmatrix instead of the emulated mma.m8n8k4.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "onecat/types.h"

namespace onecat::sm75 {

// The arguments of flash_v100_paged_gqa_decode_kernel.
struct PagedGqaDecodeArgs {
  const __half* q;
  const void* k_cache;
  const void* v_cache;
  const float* k_scales;
  const float* v_scales;
  const int32_t* block_table;
  const int32_t* seq_lens;
  const int32_t* query_start_loc;
  __half* output;
  __half* partial_o;
  float* partial_lse;
  int32_t max_blocks_per_seq;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t block_size;
  int32_t sliding_window;
  float softmax_scale;
  bool is_causal;
  int32_t num_splits;
};

// Grouped queries per KV head (max_q_len x q_heads / kv_heads) up to which
// this kernel beats the Volta kernel on Turing, per KV codec (A/B on a Quadro
// RTX 8000, time against the Volta kernel): FP16 KV 0.75 to 0.90 up to 16 and
// 0.72 to 0.96 from 17 to 32 (wide form); INT8 / FP8 KV 0.83 to 0.98 up to 8,
// but 1.006 to 1.027 in four of ten cells at 16. Without the wide form 1.04 to
// 1.17 at 32 and 64 (FP16, INT8).
constexpr int32_t paged_gqa_decode_max_group_queries(OnecatKvCodec codec) {
  return codec == ONECAT_KV_FP16 ? 32 : 8;
}

// Above 16 grouped queries all four warps of a CTA work. Its "wide" form
// stages Q in shared memory once instead of reading it from global memory in
// every KV tile, and takes its own split-K target.
constexpr bool paged_gqa_decode_wide(int32_t max_group_queries) {
  return max_group_queries > 16;
}

// CTAs per SM the split-K of the wide form aims for.
constexpr int32_t kPagedGqaDecodeWideCtasPerSm = 2;

// Whether a call takes this kernel: it reads Q fragments as 32-bit words, so Q
// must be 4-byte aligned, and it runs at most
// paged_gqa_decode_max_group_queries(codec) grouped queries per KV head.
inline bool paged_gqa_decode_takes(const void* q, OnecatKvCodec codec,
                                   int32_t max_group_queries) {
  return (reinterpret_cast<uintptr_t>(q) & 3u) == 0u &&
         max_group_queries <= paged_gqa_decode_max_group_queries(codec);
}

// kHeadDim 64 or 128; kCodec FP16, INT8_PER_TOKEN_HEAD or FP8_E4M3
// (instantiated for exactly these; the wide form for FP16). 128 threads per
// CTA on the grid of the Volta launch.
template <int kHeadDim, OnecatKvCodec kCodec>
OnecatStatus launch_paged_gqa_decode(dim3 grid, const PagedGqaDecodeArgs& args,
                                     bool wide, cudaStream_t stream);

}  // namespace onecat::sm75
