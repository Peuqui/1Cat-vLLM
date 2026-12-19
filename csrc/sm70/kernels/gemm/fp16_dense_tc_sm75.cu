// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) launches of the FP16 tensor-core decode GEMM on mma.sync.m16n8k8 (kernels:
// fp16_dense_tc_kernels.cuh; design: fp16_dense_tc.h; the Volta twin is fp16_dense_tc.cu).
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0. No HMMA.884.

#include "fp16_dense_tc.h"
#include "fp16_dense_tc_kernels.cuh"

namespace onecat::sm75 {

OnecatStatus launch_fp16_tc(const OnecatGemmFp16Desc* desc,
                            const onecat::sm70::fp16_detail::Fp16TcShape& shape,
                            cudaStream_t stream) {
  using onecat::sm70::fp16_detail::launch_fp16_tc_sm75;
  if (shape.warps == 16) return launch_fp16_tc_sm75<16, 2>(desc, stream);
  return shape.warps == 8 ? launch_fp16_tc_sm75<8, 2>(desc, stream)
                          : launch_fp16_tc_sm75<4, 2>(desc, stream);
}

}  // namespace onecat::sm75
