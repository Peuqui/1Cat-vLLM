// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) tiled dense FP16 GEMM. The kernel is dense_tiled_sm75_kernel<Fp16Tag>
// (dense_tiled_sm75.cuh); a call sliced along K leaves its FP32 partial sums in the workspace for
// launch_dense_splitk_reduce.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "dense_fp16_tiled_sm75.h"

#include "dense_tiled_sm75.cuh"
#include "runtime/internal.hpp"

namespace onecat::sm75 {
namespace {

using Fp16Tag = onecat::sm70::wload::Fp16Tag;

template <int BM>
void launch_tile(const dim3& grid, const half* a_fp16, const MultiWeightPod& mw,
                 const MultiOutPod& mo, float* partials, int32_t m, int32_t k,
                 cudaStream_t cu_stream) {
  if (grid.z > 1u) {
    dense_tiled_sm75_kernel<Fp16Tag, BM, true><<<grid, kThreads, 0, cu_stream>>>(a_fp16, mw, mo, m,
                                                                                 k, partials);
  } else {
    dense_tiled_sm75_kernel<Fp16Tag, BM, false><<<grid, kThreads, 0, cu_stream>>>(a_fp16, mw, mo,
                                                                                  m, k);
  }
}

}  // namespace

OnecatStatus fp16_tiled_plan(int32_t m, int32_t n_out, int32_t k, const void* workspace,
                             size_t workspace_bytes, Fp16TiledPlan* plan) {
  // The public entry has made the stream's device current (ScopedDevice).
  int device = 0;
  const OnecatStatus dev_status =
      onecat::detail::check_cuda(cudaGetDevice(&device), "fp16_tiled_plan");
  if (dev_status != ONECAT_OK) return dev_status;
  int32_t sms = 0;
  const OnecatStatus sm_status = onecat::detail::device_sm_count(device, &sms);
  if (sm_status != ONECAT_OK) return sm_status;
  const bool usable =
      workspace != nullptr && (reinterpret_cast<uintptr_t>(workspace) & 15u) == 0u;
  *plan = fp16_tiled_plan_for(m, n_out, k, sms, usable ? workspace_bytes : 0);
  return ONECAT_OK;
}

OnecatStatus launch_fp16_tiled(const half* a_fp16, const MultiWeightPod& mw,
                               const MultiOutPod& mo, void* workspace, const Fp16TiledPlan& plan,
                               int32_t m, int32_t n_out, int32_t k, cudaStream_t cu_stream) {
  const dim3 grid(static_cast<unsigned>(onecat::sm70::ceil_div(n_out, 128)),
                  static_cast<unsigned>(onecat::sm70::ceil_div(m, plan.tokens)),
                  static_cast<unsigned>(plan.k_slices));
  auto* const partials = static_cast<float*>(workspace);
  if (plan.tokens == 32) {
    launch_tile<32>(grid, a_fp16, mw, mo, partials, m, k, cu_stream);
  } else {
    launch_tile<64>(grid, a_fp16, mw, mo, partials, m, k, cu_stream);
  }
  const OnecatStatus status =
      onecat::sm70::check_kernel_launch("dense_tiled_sm75_kernel<Fp16Tag>");
  if (status != ONECAT_OK || plan.k_slices == 1) return status;
  return onecat::sm70::dense_detail::launch_dense_splitk_reduce(
      partials, mo, nullptr, onecat::sm70::nvfp4_detail::DirectPushMailbox{}, 0, false,
      plan.k_slices, m, n_out, cu_stream);
}

}  // namespace onecat::sm75
