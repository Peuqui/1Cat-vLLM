// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) QK^T + softmax + PV stage of the v37 head_dim 256 paged prefill: same tile,
// phases, shared-memory map and split-KV grid as the Volta kernel in
// paged_attn_prefill_d256_v37.cu, which plans the call and runs the stages before and after it.
#pragma once

#include "onecat/ops_attention.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace onecat::sm75 {

// One KV head of a call: m_tiles x split_k CTAs of 128 grouped query rows.
struct V37PrefillStage {
  const __half* q;    // [m_tiles * 128, 256], 16-byte aligned
  float* o_partial;   // [split_k, m_rows, 256]
  float* m_partial;   // [split_k, m_rows] running row maximum (log2)
  float* l_partial;   // [split_k, m_rows] sum of the row's weights
  int32_t m_rows;     // query tokens * query heads per KV head
  int32_t m_tiles;
  int32_t split_k;
  int32_t kv_head;
};

OnecatStatus launch_v37_prefill_stage(const OnecatPagedAttnDesc& desc,
                                      const V37PrefillStage& stage,
                                      cudaStream_t stream);

}  // namespace onecat::sm75
