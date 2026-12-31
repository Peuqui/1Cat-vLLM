// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75): FP16 decode GEMM of a few rows on tensor cores (fp16_tc_sm75.cu).
#pragma once

#include <cuda_runtime.h>

#include "onecat/ops_gemm.h"

namespace onecat::sm75::fp16_tc {

// From this N on fp16_decode_sm75.cu takes another kernel for five rows than
// for one.
inline constexpr int kTcMainStepMinN = 256;

// The tensor-core GEMM of up to eight rows: K a multiple of 64, a and b on
// 16 bytes, beta 0 and no bias. Its kernel and shape follow N, K and the
// current device, never M.
OnecatStatus launch_rows(const OnecatGemmFp16Desc* desc, cudaStream_t stream);

// Launches the call if the tensor cores serve it (*handled then is true), else leaves it to the
// caller's kernels. The current device is the one of `stream`.
OnecatStatus try_launch(const OnecatGemmFp16Desc* desc, cudaStream_t stream, bool* handled);

}  // namespace onecat::sm75::fp16_tc
