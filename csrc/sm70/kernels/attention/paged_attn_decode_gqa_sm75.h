// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) grouped-GQA split-K decode/verify attention: launcher.
// Same arguments, grid, split-K partial layout and epilogue as the generic Volta kernel
// flash_v100_paged_gqa_decode_kernel (paged_attn_decode_gqa.cu); implemented with mma.m16n8k8
// and ldmatrix instead of the emulated mma.m8n8k4.
#pragma once

#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace onecat::sm75 {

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

// head_dim 64 or 128; codec FP16, INT8_PER_TOKEN_HEAD or FP8_E4M3. 128 threads per CTA.
OnecatStatus launch_paged_gqa_decode(int head_dim, OnecatKvCodec codec,
                                     dim3 grid, const PagedGqaDecodeArgs& args,
                                     cudaStream_t stream);

}  // namespace onecat::sm75
