// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) bilinear edge scoring for top_k 16 and rank 256:
// score[p][c] = unary[c] + fp16(dot(pred[p] * h, succ[c])), accumulated in FP32.

#include "spec_candidate_selector_sm75.h"

#include "../common/ldmatrix_sm75.cuh"
#include "../common/mma_sm75.cuh"
#include "spec_candidate_selector_edges.cuh"

namespace {

using onecat::sm75::ldmatrix_x2;
using onecat::sm75::ldmatrix_x4;
using onecat::sm75::mma_m16n8k8_f16_f32;
using onecat::spec_selector::sel_load_edges_k16_r256;

// Rows of 264 halves: the eight rows one ldmatrix reads fall into 32 different
// shared memory banks.
constexpr int32_t kRowStride = 264;

template <bool kSharded>
__global__ __launch_bounds__(128, 4) void spec_selector_score_edges_k16_r256_sm75_kernel(
    onecat::sm75::ScoreEdgesArgs a) {
  __shared__ alignas(16) half s_pred[16][kRowStride];
  __shared__ alignas(16) half s_succ[16][kRowStride];

  const int32_t bl = static_cast<int32_t>(blockIdx.x);
  const int32_t b = bl / a.steps;
  const int32_t l = bl - b * a.steps;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  sel_load_edges_k16_r256<kSharded>(
      s_pred, s_succ, a.hidden_proj, a.lookup_reduced, a.pred_table,
      a.succ_table, a.candidate_ids, a.anchor_ids, a.steps, a.vocab_size,
      a.anchor_stride, bl, b, l, warp, lane);
  __syncthreads();

  // Warp 0 scores successors 0..7, warp 1 successors 8..15, each against all
  // 16 predecessors: two K steps of 8 per round.
  if (warp >= 2) return;
  const int32_t c_base = warp * 8;
  const half* a_row = &s_pred[lane & 15][(lane >> 4) * 8];
  const half* b_row = &s_succ[c_base + (lane & 7)][((lane >> 3) & 1) * 8];
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int32_t k = 0; k < 256; k += 16) {
    uint32_t af[4];
    uint32_t bf[2];
    ldmatrix_x4(af, a_row + k);
    ldmatrix_x2(bf, b_row + k);
    mma_m16n8k8_f16_f32(acc, af[0], af[1], bf[0]);
    mma_m16n8k8_f16_f32(acc, af[2], af[3], bf[1]);
  }

  // Fragment: rows p and p + 8, columns c and c + 1.
  const int32_t p = lane >> 2;
  const int32_t c = c_base + (lane & 3) * 2;
  const float* unary = a.unary_logits + static_cast<int64_t>(bl) * 16 + c;
  float* out = a.scores_out + static_cast<int64_t>(bl) * 256 + p * 16 + c;
  const float u0 = __ldg(unary);
  const float u1 = __ldg(unary + 1);
  out[0] = u0 + __half2float(__float2half_rn(acc[0]));
  out[1] = u1 + __half2float(__float2half_rn(acc[1]));
  out[8 * 16] = u0 + __half2float(__float2half_rn(acc[2]));
  out[8 * 16 + 1] = u1 + __half2float(__float2half_rn(acc[3]));
}

}  // namespace

namespace onecat::sm75 {

void launch_score_edges_k16_r256(const ScoreEdgesArgs& args, int32_t total_bl,
                                 cudaStream_t stream) {
  if (args.lookup_reduced != nullptr) {
    spec_selector_score_edges_k16_r256_sm75_kernel<true>
        <<<total_bl, 128, 0, stream>>>(args);
  } else {
    spec_selector_score_edges_k16_r256_sm75_kernel<false>
        <<<total_bl, 128, 0, stream>>>(args);
  }
}

}  // namespace onecat::sm75
