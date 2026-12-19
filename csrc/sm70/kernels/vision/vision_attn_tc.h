// SPDX-License-Identifier: Apache-2.0
// Tensor-core varlen vision self-attention (`onecat_vision_varlen_sdpa_tc_fp16`): bidirectional, no
// mask, one attention window per image (`cu_seqlens`), head_dim 64, FP16 in/out, FP32 accumulation
// and online softmax. Volta kernel (mma.m8n8k4) in vision_attn_tc.cu, Turing kernel (mma.m16n8k8,
// ldmatrix) in vision_attn_tc_sm75.cu; `vit_ops.cu` keeps the FP32 CUDA-core kernel as the reference.
#pragma once

#include "../common/device_caps.hpp"
#include "onecat/ops_vision.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace onecat::vision {

// Kernel arguments after validation (pointers 16-byte aligned, `[total_tokens, num_heads, 64]`).
struct VarlenSdpaTcArgs {
  const __half* q;
  const __half* k;
  const __half* v;
  const int32_t* cu_seqlens;
  __half* output;
  int32_t total_tokens;
  int32_t num_images;
  int32_t num_heads;
  float softmax_scale;
};

inline constexpr int32_t kVarlenSdpaTcHeadDim = 64;

// Public `onecat_vision_varlen_sdpa_tc_fp16` with an explicit kernel architecture (A/B tests and
// benchmarks); the public entry picks it from the stream's device.
OnecatStatus varlen_sdpa_tc_arch(const OnecatVisionSdpaDesc* desc,
                                 OnecatStream stream,
                                 onecat::sm70::KernelArch arch);

}  // namespace onecat::vision

namespace onecat::sm75 {

// Turing launcher: grid (ceil(total_tokens / 64), num_heads), 128 threads.
OnecatStatus launch_vision_varlen_sdpa_tc(
    const onecat::vision::VarlenSdpaTcArgs& args, cudaStream_t stream);

}  // namespace onecat::sm75
