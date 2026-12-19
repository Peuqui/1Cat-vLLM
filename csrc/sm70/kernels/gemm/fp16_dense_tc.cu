// SPDX-License-Identifier: Apache-2.0
// Volta launches of the FP16 tensor-core decode GEMM (kernels: fp16_dense_tc_kernels.cuh) and the
// selection and architecture dispatch of the FP16 decode GEMM. See fp16_dense_tc.h for the design.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include <cstdint>

#include "fp16_dense_tc.h"
#include "fp16_dense_tc_kernels.cuh"

namespace onecat::sm70::fp16_detail {

bool fp16_tc_decode_served(KernelArch arch, const OnecatGemmFp16Desc* desc) {
  const int k_step = arch == KernelArch::kSm75 ? kTuringKStep : kVoltaWindow;
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(desc->a) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(desc->b) & 15u) == 0u);
  const bool few_rows_long_k = desc->n < kTcMinRows && desc->k > kTcShortRowsMaxK;
  return desc->m >= 2 && desc->m <= kTcMaxTokens && desc->k % k_step == 0 &&
         aligned16 && desc->beta == 0.0f && desc->bias == nullptr && !few_rows_long_k;
}

Fp16TcShape select_fp16_tc_shape(KernelArch arch, const OnecatGemmFp16Desc* desc, int sm_count) {
  const int rows_per_cta = arch == KernelArch::kSm75 ? kTuringRowsPerTile : 8;
  const int ctas = ceil_div(desc->n, rows_per_cta);
  return {ctas < sm_count ? 16 : (ctas < 2 * sm_count ? 8 : 4), 2};
}

OnecatStatus launch_fp16_tc_decode(KernelArch arch, const OnecatGemmFp16Desc* desc, int sm_count,
                                   cudaStream_t stream) {
  const Fp16TcShape shape = select_fp16_tc_shape(arch, desc, sm_count);
  if (arch == KernelArch::kSm75) return onecat::sm75::launch_fp16_tc(desc, shape, stream);
  if (shape.warps == 16) return launch_fp16_tc_sm70<16, 2>(desc, stream);
  return shape.warps == 8 ? launch_fp16_tc_sm70<8, 2>(desc, stream)
                          : launch_fp16_tc_sm70<4, 2>(desc, stream);
}

}  // namespace onecat::sm70::fp16_detail
