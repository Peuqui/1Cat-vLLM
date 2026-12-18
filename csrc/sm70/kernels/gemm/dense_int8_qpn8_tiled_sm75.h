// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) tiled dense INT8-QPN8 GEMM for M = 17..512: launcher.
// Same weight staging, scales and output split as dense_tiled_hmma_sm70_kernel<Int8Qpn8Tag> with
// the epilogue of kEpiStandard / kEpiMultiOut; the products run on mma.m16n8k8 + ldmatrix.
#pragma once

#include "dense_tiled_hmma.cuh"

namespace onecat::sm75 {

// Same arguments as onecat::sm70::dense_detail::launch_int8_qpn8_tiled_hmma.
OnecatStatus launch_int8_qpn8_tiled(
    const half* a_fp16, const void* codes, const void* scales_f16,
    const onecat::sm70::dense_detail::MultiOutPod& mo, int32_t m,
    int32_t total_n, int32_t k, float alpha, cudaStream_t cu_stream);

}  // namespace onecat::sm75
