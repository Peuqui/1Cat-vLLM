// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) tiled dense INT8-QPN8 GEMM, M = 17..512 (the range the public launcher sends to
// dense_tiled_hmma_sm70_kernel<Int8Qpn8Tag>).
//
// The kernel is dense_tiled_sm75_kernel<Int8Qpn8Tag> (dense_tiled_sm75.cuh).
// CTAs hold 32 tokens where 64-token CTAs would give no SM a second CTA.
// int8_qpn8_tiled_tokens_for keeps the Volta kernel for the classes of grids in which some measured
// shape ran no faster on this kernel.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "dense_int8_qpn8_tiled_sm75.h"

#include "dense_tiled_sm75.cuh"
#include "runtime/internal.hpp"

namespace onecat::sm75 {
namespace {

using Int8Tag = onecat::sm70::wload::Int8Qpn8Tag;

}  // namespace

OnecatStatus int8_qpn8_tiled_tokens(int32_t m, int32_t total_n, int32_t* tokens) {
  // The public entry has made the stream's device current (ScopedDevice).
  int device = 0;
  const OnecatStatus dev_status =
      onecat::detail::check_cuda(cudaGetDevice(&device), "int8_qpn8_tiled_tokens");
  if (dev_status != ONECAT_OK) return dev_status;
  int32_t sms = 0;
  const OnecatStatus sm_status = onecat::detail::device_sm_count(device, &sms);
  if (sm_status != ONECAT_OK) return sm_status;
  *tokens = int8_qpn8_tiled_tokens_for(m, onecat::sm70::ceil_div(total_n, 128), sms);
  return ONECAT_OK;
}

OnecatStatus launch_int8_qpn8_tiled(const half* a_fp16, const void* codes,
                                    const void* scales_f16, const MultiOutPod& mo, int32_t m,
                                    int32_t total_n, int32_t k, float alpha, int32_t tokens,
                                    cudaStream_t cu_stream) {
  MultiWeightPod mw{};
  mw.codes[0] = codes;
  mw.scales[0] = scales_f16;
  mw.global_scales[0] = alpha;
  mw.w_n[0] = total_n;
  mw.w_end[0] = total_n;
  mw.num_weights = 1;
  mw.total_n = total_n;

  if (tokens != 32 && tokens != 64) {
    onecat::detail::set_last_error("launch_int8_qpn8_tiled: tokens per CTA %d is not 32 or 64",
                                   tokens);
    return ONECAT_ERR_INVALID_ARG;
  }
  const dim3 grid(static_cast<unsigned>(onecat::sm70::ceil_div(total_n, 128)),
                  static_cast<unsigned>(onecat::sm70::ceil_div(m, tokens)), 1u);
  if (tokens == 32) {
    dense_tiled_sm75_kernel<Int8Tag, 32, false><<<grid, kThreads, 0, cu_stream>>>(
        a_fp16, mw, mo, m, k);
  } else {
    dense_tiled_sm75_kernel<Int8Tag, 64, false><<<grid, kThreads, 0, cu_stream>>>(
        a_fp16, mw, mo, m, k);
  }
  return onecat::sm70::check_kernel_launch("dense_tiled_sm75_kernel<Int8Qpn8Tag>");
}

}  // namespace onecat::sm75
