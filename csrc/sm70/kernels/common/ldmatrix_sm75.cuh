// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Further ldmatrix forms for the Turing (sm_75) kernels, beside ldmatrix_x4 in mma_sm75.cuh.
#pragma once

#include "mma_sm75.cuh"

namespace onecat::sm75 {

// Two matrices: lanes 0..15 supply the rows. Lanes 16..31 must hold valid addresses as well (sm_75).
__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2],
                                            const void* smem_row_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const uint32_t addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_row_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(addr));
#else
  // Host compilation pass only; a device pass below sm_75 stops at the #error.
  (void)r;
  (void)smem_row_ptr;
#endif
}

// As ldmatrix_x4, each 8x8 matrix transposed: lane l receives elements (row 2 * (l % 4), +1, column
// l / 4). A row-major [k][n] tile in shared memory thereby yields m16n8k8 B fragments
// (b0 = {B[2t][g], B[2t+1][g]}), and a [token][k] tile the A fragments of its transpose.
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4],
                                                  const void* smem_row_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  const uint32_t addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_row_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(addr));
#else
  // Host compilation pass only; a device pass below sm_75 stops at the #error.
  (void)r;
  (void)smem_row_ptr;
#endif
}

}  // namespace onecat::sm75
