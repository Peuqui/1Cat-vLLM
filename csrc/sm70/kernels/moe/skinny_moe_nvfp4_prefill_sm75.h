// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) NVFP4 MoE prefill: grouped GEMM launchers. The kernels read
// ONECAT_LAYOUT_NVFP4_FRAG75 only; the 64-row expert tile schedule and the
// numerics are those of the Volta kernels in skinny_moe_nvfp4_prefill.cu,
// implemented with mma.m16n8k8 + ldmatrix in the shared Turing prefill core
// (moe_prefill_sm75_core.cuh).
#pragma once

#include "onecat/ops_moe.h"
#include "skinny_moe_fp8_prefill_sm75.h"

namespace onecat::sm75 {

// act_sorted[row][c] = act(gate, up) for the rows of every tile (W13 + SwiGLU /
// GeGLU), scaled by the per-expert global scale of W13.
OnecatStatus moe_nvfp4_prefill_w13_act(const OnecatMoeNvfp4GroupedDesc& desc,
                                       half* act_sorted,
                                       const int32_t* sorted_tok,
                                       const MoeTileSchedule& plan,
                                       cudaStream_t stream);

// y_slots[row][c] = act_sorted[row] . W2 (times global scale and
// per_expert_scale) for output columns [n_blk_base * 128, + y_stride): one
// column strip.
OnecatStatus moe_nvfp4_prefill_w2(const OnecatMoeNvfp4GroupedDesc& desc,
                                  const half* act_sorted, half* y_slots,
                                  const MoeTileSchedule& plan, int n_blk_base,
                                  int y_stride, cudaStream_t stream);

}  // namespace onecat::sm75
