// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) NVFP4 MoE skinny kernels (decode and mid-batch): W13 +
// gated activation and W2 over expert groups of the compact plan
// (perm / gids / goff), mma.m16n8k8 with the weights as the A operand.
#pragma once

#include "onecat/ops_moe.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace onecat::sm75 {

// inter_slots[slot][c] = act(gate, up); same contract as
// launch_skinny_nvfp4_w13_ex (arguments validated by the caller).
OnecatStatus moe_nvfp4_skinny_w13_act(const OnecatMoeSkinnyNvfp4W13Desc& d,
                                      int32_t activation, cudaStream_t stream);

// ws_y[slot][strip_col] = inter_slots[slot] . W2 (times global scale and
// per_expert_scale) for the output tiles [tile_offset, tile_offset +
// strip_tiles); one column strip of the workspace layout of the Volta kernel.
OnecatStatus moe_nvfp4_skinny_w2(const OnecatMoeSkinnyNvfp4W2Desc& d,
                                 const float* per_expert_scale, half* ws_y,
                                 int max_groups, int tile_offset,
                                 int strip_tiles, cudaStream_t stream);

}  // namespace onecat::sm75
