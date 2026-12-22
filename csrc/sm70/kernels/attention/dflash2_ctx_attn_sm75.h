// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) DFlash2 paged GQA M=8 attention: launchers. Same argument
// block, grids, split-K workspace and merge as the Volta kernels of
// dflash2_ctx_attn.cu; mma.m16n8k8 on ldmatrix fragments instead of the
// emulated mma.m8n8k4.
#pragma once

#include "dflash2_ctx_attn_common.cuh"

#include <cuda_runtime.h>

namespace onecat::sm75 {

// One query head per CTA: grid (query heads, splits, sequences), 128 threads.
void launch_dflash2_paged_gqa_m8_h1(
    const onecat::dflash2_detail::DfPagedGqaM8Args& args, dim3 grid,
    cudaStream_t stream);

// Four query heads per CTA: grid (query heads / 4, splits, sequences), 256
// threads.
void launch_dflash2_paged_gqa_m8_g4(
    const onecat::dflash2_detail::DfPagedGqaM8Args& args, dim3 grid,
    cudaStream_t stream);

}  // namespace onecat::sm75
