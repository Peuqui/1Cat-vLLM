// SPDX-License-Identifier: Apache-2.0
// Tensor-core decode GEMM for MXFP8 weights (layout ONECAT_LAYOUT_FP8_MX32): row-major FP8 E4M3
// codes [N, K] with one E8M0 byte per row and 32 K (scale = 2^(e - 127), read natively, no FP32 or
// FP16 copy of the scales). The weight is the MMA operand A (rows = output columns), the
// activations the operand B (columns = tokens), so one warp instruction serves 8 tokens at the
// price of one; the time of M = 1 and M = 8 is the weight traffic.
//
//   Volta   (fp8_mx32_tc.cu)       mma.m8n8k4 (HMMA.884), 32 K per block as 8 MMA per 8 rows
//   Turing  (fp8_mx32_tc_sm75.cu)  mma.m16n8k8 (HMMA.1688)
//
// One selection point: `select_mx32_decode_path`, called by `launch_fp8_direct_kernel`. M up to 16
// runs in one CTA column, larger M walks grid.y in token groups. M = 1 stays on the CUDA-core GEMV:
// bench_fp8_mx32_dense measures it faster there on both cards (the MMA wastes seven of eight token
// columns and pays the epilogue reduction; at M = 1 the GEMV already streams at the memory floor).
#pragma once

#include "../common/device_caps.hpp"
#include "fp8_gemm_common.cuh"

namespace onecat::sm70::fp8_detail {

enum class Mx32DecodePath {
  kGemv,            // CUDA-core GEMV (fp8_gemm_decode.cu), M = 1
  kTensorCoreSm70,  // mma.m8n8k4
  kTensorCoreSm75,  // mma.m16n8k8
};

// The path for `m` tokens on `arch`.
Mx32DecodePath select_mx32_decode_path(KernelArch arch, int m);

// Preconditions of both kernels: k % 32 == 0 (descriptor check), 16-byte aligned codes and input.
OnecatStatus check_mx32_decode_args(const OnecatGemmFp8Desc* desc);

// Launches a tensor-core path (`path` != kGemv) after check_mx32_decode_args.
OnecatStatus launch_mx32_tc(const OnecatGemmFp8Desc* desc, Mx32DecodePath path,
                            cudaStream_t stream);

}  // namespace onecat::sm70::fp8_detail

namespace onecat::sm75 {

OnecatStatus launch_mx32_tc(const OnecatGemmFp8Desc* desc, cudaStream_t stream);

}  // namespace onecat::sm75
