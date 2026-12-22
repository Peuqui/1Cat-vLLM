// SPDX-License-Identifier: Apache-2.0
// Selection and launches of the FP16 tensor-core decode GEMM (kernel: fp16_dense_tc_kernels.cuh;
// design: fp16_dense_tc.h). STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

// Which calls the tensor cores serve is decided here for both libraries; the CTA shapes and the
// launches are the architecture's: below for Volta, fp16_dense_tc_sm75.cu for Turing.

#include <atomic>
#include <cstdint>

#include "fp16_dense_tc.h"
#include "runtime/internal.hpp"
#if !defined(ONECAT_TARGET_SM75)
#include "fp16_dense_tc_kernels.cuh"
#endif

namespace onecat::sm70::fp16_detail {

bool fp16_tc_decode_served(const OnecatGemmFp16Desc* desc) {
  const bool aligned16 = ((reinterpret_cast<uintptr_t>(desc->a) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(desc->b) & 15u) == 0u);
  const bool admissible = desc->m >= 2 && desc->k % kTcKWindow == 0 && aligned16 &&
                          desc->beta == 0.0f && desc->bias == nullptr;
  if (!admissible) return false;
#if defined(ONECAT_TARGET_SM75)
  cudaError_t err = cudaSuccess;
  const int sm_count = fp16_tc_sm_count_of_current_device(&err);
  // A failed device query is the launch's to report (launch_fp16_tc_decode repeats it).
  if (err != cudaSuccess) return true;
  if (desc->m > kTcMaxTokens) {
    return tc_rows_beat_old_route_sm75(desc->n, desc->k, sm_count,
                                       static_cast<int>(onecat::detail::kFp16TinyNDoneElems),
                                       static_cast<int>(onecat::detail::kFp16TinyNPartialElems));
  }
  return tc_beats_old_route_sm75(desc->m, desc->n, desc->k, desc->out_fp32, sm_count);
#else
  return desc->m <= kTcMaxTokens &&
         tc_beats_old_route(desc->m, desc->n, desc->k, desc->out_fp32);
#endif
}

int fp16_tc_sm_count_of_current_device(cudaError_t* err) {
  constexpr int kMaxDevices = 64;
  static std::atomic<int> cache[kMaxDevices];
  int device = 0;
  *err = cudaGetDevice(&device);
  if (*err != cudaSuccess) return 0;
  std::atomic<int>& slot = cache[device % kMaxDevices];
  int count = slot.load(std::memory_order_relaxed);
  if (count == 0) {
    *err = cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device);
    if (*err != cudaSuccess) return 0;
    slot.store(count, std::memory_order_relaxed);
  }
  return count;
}

#if !defined(ONECAT_TARGET_SM75)

namespace {

constexpr int kLongK = 2048;  // K from which splitting K over 16 warps pays for a narrow call

}  // namespace

Fp16TcShape select_fp16_tc_shape(const OnecatGemmFp16Desc* desc, int sm_count) {
  const int ctas = ceil_div(desc->n, 8);
  const bool narrow = ctas < sm_count / 2;
  const int warps = (desc->k >= kLongK && narrow) ? 16 : 4;
  const bool two_windows = (desc->k > 256 && desc->k <= 768) || (desc->k >= 3072 && narrow);
  return {warps, two_windows ? 2 : 1};
}

OnecatStatus launch_fp16_tc_decode(OnecatSession, const OnecatGemmFp16Desc* desc,
                                   cudaStream_t stream) {
  cudaError_t err = cudaSuccess;
  const int sm_count = fp16_tc_sm_count_of_current_device(&err);
  if (err != cudaSuccess) {
    return onecat::detail::check_cuda(err, "fp16 tensor-core decode (device query)");
  }
  const Fp16TcShape shape = select_fp16_tc_shape(desc, sm_count);
  if (shape.warps == 16) {
    return shape.steps == 1 ? launch_fp16_tc_kernel<16, 1>(desc, stream)
                            : launch_fp16_tc_kernel<16, 2>(desc, stream);
  }
  return shape.steps == 1 ? launch_fp16_tc_kernel<4, 1>(desc, stream)
                          : launch_fp16_tc_kernel<4, 2>(desc, stream);
}

#endif  // !ONECAT_TARGET_SM75

}  // namespace onecat::sm70::fp16_detail
