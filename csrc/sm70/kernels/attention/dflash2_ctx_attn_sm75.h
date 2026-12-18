// SPDX-License-Identifier: Apache-2.0
// Turing-native (sm_75) DFlash2 paged GQA M=8 attention: mma.sync.m16n8k8 and
// ldmatrix instead of the Volta HMMA.884 (m8n8k4) path of `dflash2_ctx_attn.cu`.
// Same argument block, split-K workspace layout and results contract.
#pragma once

#include "dflash2_ctx_attn_common.cuh"
#include "../common/device_caps.hpp"
#include "onecat/ops_attention.h"

#include <cuda_runtime.h>

namespace onecat::sm75 {

// `use_h1` selects the 1-head-per-CTA kernel (grid.x = query heads, 128
// threads); otherwise the 4-heads-per-CTA kernel (grid.x = query heads / 4,
// 256 threads). Returns cudaGetLastError() of the launch.
cudaError_t launch_dflash2_paged_gqa_m8(
    const onecat::dflash2_detail::DfPagedGqaM8Args& args, bool use_h1,
    dim3 grid, cudaStream_t stream);

}  // namespace onecat::sm75

namespace onecat::dflash2_detail {

// Public `onecat_spec_paged_gqa_fp16` with an explicit kernel architecture
// (A/B benchmarks and tests); the public entry picks it from the device.
OnecatStatus spec_paged_gqa_fp16_arch(const OnecatSpecPagedGqaDesc* desc,
                                      int device, cudaStream_t stream,
                                      onecat::sm70::KernelArch arch);

}  // namespace onecat::dflash2_detail
