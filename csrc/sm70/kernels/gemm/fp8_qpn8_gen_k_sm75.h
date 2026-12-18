// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) signed-INT8 QPN8 GEMM for K % 128 == 0 and M <= 8: launcher.
// Same weight pre-pack, scales, output split and epilogue as the generic Volta
// kernel int8_qpn8_tile16_gen_k_kernel (fp8_qpn8_splitk.cu); implemented with
// mma.m16n8k8 instead of the emulated mma.m8n8k4.
#pragma once

#include "fp8_gemm_common.cuh"

namespace onecat::sm75 {

// Same arguments as the Volta launch of int8_qpn8_tile16_gen_k_kernel: `total_n / 16` CTAs, one
// warp group per 128-K block. `m` must be in 1..8 (ONECAT_ERR_INVALID_ARG otherwise).
OnecatStatus launch_int8_qpn8_gen_k(
    const half* input, const uint8_t* codes, const half* group_scales,
    half* output, const onecat::sm70::fp8_detail::SplitOutPod& split_pod,
    int32_t total_n, int32_t m, int32_t k, float alpha, bool split_out,
    cudaStream_t stream);

}  // namespace onecat::sm75
