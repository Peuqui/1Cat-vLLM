// SPDX-License-Identifier: Apache-2.0
// Tensor-core decode GEMM for FP16 weights stored row-major [N, K] (C = A @ W^T for a handful of
// rows A): the same design as the FP8 decode GEMM (fp8_dense_tc.h) without scales. The weight is
// the MMA operand A (rows = output columns), the activations the operand B (columns = tokens),
// so one warp instruction serves 8 tokens at the price of one and the time of M = 2 and M = 8 is
// the weight traffic; the FP32 accumulation is the MMA's, rounded once to FP16 (or kept, for FP32
// outputs such as router logits). Compared with cuBLAS the sum over K is taken in a different
// order (per quad pair / warp partial sums), not bit-identical.
//
//   Volta   (fp16_dense_tc.cu)       mma.m8n8k4, K in steps of 64
//   Turing  (fp16_dense_tc_sm75.cu)  mma.m16n8k8, K in steps of 32
//
// One selection point: `fp16_tc_decode_served`, one launch entry: `launch_fp16_tc_decode`; both
// called from try_launch_fp16_decode (fp16_hmma_decode.cu).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../common/device_caps.hpp"
#include "../common/sm70_common.cuh"
#include "onecat/ops_gemm.h"

namespace onecat::sm70::fp16_detail {

// CTA shape of a launch: warps splitting K, and the K steps a warp loads before it computes.
struct Fp16TcShape {
  int warps;
  int steps;
};

// Tokens a call may have: the 8 columns of one MMA (the n of mma.m8n8k4 / m16n8k8). Larger M
// keeps its paths: the prefix-cache contract (test_prefix_numerics) needs equal results for equal
// rows at chunk sizes of 16 and more.
inline constexpr int kTcMaxTokens = 8;
inline constexpr int kTcMinRows = 64;
inline constexpr int kTcShortRowsMaxK = 1024;

// Whether the tensor-core GEMM serves the call: 2 <= M <= kTcMaxTokens, K a multiple of the
// K step, 16-byte aligned operands, beta 0 and no bias (the epilogue is alpha times the
// product). M = 1 stays on the CUDA-core GEMV: one token wastes seven of the eight MMA columns.
// So do calls of fewer than kTcMinRows output rows with a long K (a handful of CTAs cannot cover
// the load latency of the weight stream; the GEMV splits K over more CTAs: measured 3.4 against
// 5.9 us at N = 32, K = 4096).
bool fp16_tc_decode_served(KernelArch arch, const OnecatGemmFp16Desc* desc);

// The CTA shape the library uses for the call (one rule for both architectures).
Fp16TcShape select_fp16_tc_shape(KernelArch arch, const OnecatGemmFp16Desc* desc, int sm_count);

// Launches the kernel for a call `fp16_tc_decode_served` accepted.
OnecatStatus launch_fp16_tc_decode(KernelArch arch, const OnecatGemmFp16Desc* desc, int sm_count,
                                   cudaStream_t stream);

}  // namespace onecat::sm70::fp16_detail

namespace onecat::sm75 {

OnecatStatus launch_fp16_tc(const OnecatGemmFp16Desc* desc,
                            const onecat::sm70::fp16_detail::Fp16TcShape& shape,
                            cudaStream_t stream);

}  // namespace onecat::sm75
