// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) signed-INT8 QPN8 GEMM for K % 128 == 0: launcher.
// Same weight pre-pack, scales, output split and epilogue as the Volta kernels
// (fp8_qpn8_splitk.cu, fp8_qpn8_gemm.cu, fp8_qpn8_mbatch.cuh); implemented with
// mma.m16n8k8 instead of the emulated mma.m8n8k4.
#pragma once

#include "fp8_gemm_common.cuh"

namespace onecat::sm75 {

// One launch over m token rows: 1..8, with k 2048 or 2560 up to 64. `input` and `ba_weight` are 16-byte
// aligned. `ba_weight` null: no fused b/a projection.
struct QpnLaunch {
  const half* input;
  const uint8_t* codes;
  const half* group_scales;
  half* output;
  onecat::sm70::fp8_detail::SplitOutPod split_pod;
  const half* ba_weight;
  half* b_output;
  half* a_output;
  int32_t ba_n;
  int32_t total_n;
  int32_t m;
  int32_t k;
  float alpha;
  bool split_out;
  cudaStream_t stream;
};

OnecatStatus launch_int8_qpn8_gen_k(const QpnLaunch& launch);

}  // namespace onecat::sm75
