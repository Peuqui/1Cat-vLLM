// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) stage of onecat_lm_head_fp8_topk (mma.m16n8k8), launched on devices whose
// kernel_arch is kSm75. Arguments are validated by the caller.
#pragma once

#include "fp8_lm_head_topk_common.cuh"

namespace onecat::sm75 {

// Resident CTAs of the Turing stage per SM on `device` (0 when the query fails).
int lm_head_fp8_topk_ctas_per_sm(int device);

OnecatStatus lm_head_fp8_topk_stage1(const onecat::lm_topk::Stage1Args& args, dim3 grid,
                                     cudaStream_t stream);

}  // namespace onecat::sm75
