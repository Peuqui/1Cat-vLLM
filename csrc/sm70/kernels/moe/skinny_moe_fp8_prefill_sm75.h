// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) FP8 block-128 MoE prefill: grouped GEMM launchers.
// Same weight pre-pack and tile schedule as the generic Volta kernels in
// skinny_moe_fp8.cu; implemented with mma.m16n8k8 + ldmatrix.
#pragma once

#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace onecat::sm75 {

inline constexpr int kPrefillTileRows = 64;  // tokens per expert tile

// Expert-sorted 64-row tile schedule produced by the prefill scan kernel
// (shared by the FP8 and NVFP4 Turing prefill launchers).
struct MoeTileSchedule {
  const int32_t* tile_exp;
  const int32_t* tile_start;
  const int32_t* tile_count;
  const int32_t* num_tiles;  // device scalar: number of valid tiles
  int max_tiles;             // upper bound used for the grid size
};

// act_sorted[row][c] = silu(gate) * up for the rows of every tile (W13 + SwiGLU).
OnecatStatus moe_fp8_prefill_w13_swiglu(
    const uint8_t* w13_qcodes, const uint8_t* w13_scales_f16, const half* x,
    half* act_sorted, const int32_t* sorted_tok, const MoeTileSchedule& plan,
    int n13, int hidden_size, float swiglu_limit, cudaStream_t stream);

// y_slots[row][c] = act_sorted[row] . W2 for output columns
// [n_blk_base * 128, n_blk_base * 128 + y_stride) (W2, one column strip).
OnecatStatus moe_fp8_prefill_w2(
    const uint8_t* w2_qcodes, const uint8_t* w2_scales_f16,
    const half* act_sorted, half* y_slots, const MoeTileSchedule& plan,
    int hidden_size, int inter_size, int n_blk_base, int y_stride,
    cudaStream_t stream);

}  // namespace onecat::sm75
