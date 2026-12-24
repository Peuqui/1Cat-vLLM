// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) bilinear edge scoring for top_k 16 and rank 256: launcher.
// Same arguments, staging and result layout as the Volta kernel of
// spec_candidate_selector.cu; mma.m16n8k8 instead of the emulated mma.m8n8k4.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace onecat::sm75 {

// The arguments of spec_selector_score_edges_k16_r256_kernel.
struct ScoreEdgesArgs {
  float* scores_out;
  const half* hidden_proj;
  const float* unary_logits;
  const half* lookup_reduced;  // nullptr: read pred_table / succ_table
  const half* pred_table;
  const half* succ_table;
  const int32_t* candidate_ids;
  const int32_t* anchor_ids;
  int32_t steps;
  int32_t vocab_size;
  int32_t anchor_stride;
};

// One CTA of 128 threads per (sequence, step).
void launch_score_edges_k16_r256(const ScoreEdgesArgs& args, int32_t total_bl,
                                 cudaStream_t stream);

}  // namespace onecat::sm75
