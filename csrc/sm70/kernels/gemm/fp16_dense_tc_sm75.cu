// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) launches of the FP16 tensor-core decode GEMM (kernel: fp16_dense_tc_kernels_sm75.cuh;
// design: fp16_dense_tc.h; selection of the calls: fp16_dense_tc.cu). STRICT HYGIENE: Zero Torch /
// Python / getenv. lmem == 0.

#include "fp16_dense_tc.h"
#include "fp16_dense_tc_kernels_sm75.cuh"

namespace onecat::sm70::fp16_detail {

namespace {

constexpr int kMidK = 512;    // K from which 8 warps split K
constexpr int kLongK = 1536;  // K from which 16 warps split K, two 64-K windows per load step

}  // namespace

// CTA shape by K alone: 4 warps with one window below K = 512, 8 warps with one window below
// K = 1536, else 16 warps with two windows. Measured on a Quadro RTX 8000 (72 SMs) over the calls
// fp16_tc_decode_served accepts (N = 64..65536, K = 128..16384, M = 2..8; six shapes per call:
// 4 / 8 / 16 warps x 1 / 2 windows): on average 1.4 percent above the best shape of the call,
// at most 10.3 percent (0.43 us). The narrow calls (fewer 16-row tiles than SMs) gain most: from
// K = 1536 the 16-warp shape is up to 28 percent faster than 4 warps.
OnecatStatus launch_fp16_tc_decode(const OnecatGemmFp16Desc* desc, cudaStream_t stream) {
  if (desc->k >= kLongK) return launch_fp16_tc_kernel_sm75<16, 2>(desc, stream);
  if (desc->k >= kMidK) return launch_fp16_tc_kernel_sm75<8, 1>(desc, stream);
  return launch_fp16_tc_kernel_sm75<4, 1>(desc, stream);
}

}  // namespace onecat::sm70::fp16_detail
