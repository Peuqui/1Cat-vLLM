// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) stage of onecat_lm_head_fp8_topk (mma.m16n8k8). Same work
// split, candidate lists and merge as the generic stage in
// fp8_lm_head_topk.cu; the arguments are validated by the caller.
#pragma once

#include "kernels/gemm/fp8_lm_head_topk_common.cuh"

namespace onecat::sm75 {

OnecatStatus lm_head_fp8_topk_stage1(const onecat::lm_topk::Stage1Args& args,
                                     dim3 grid, cudaStream_t stream);

}  // namespace onecat::sm75
