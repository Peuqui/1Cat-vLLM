// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) tensor-core and shared-memory primitives shared by all
// `*_sm75.cu` kernels: mma.sync.m16n8k8 (FP16 inputs, FP32 accumulate) and
// ldmatrix. Fragment layouts follow the PTX ISA:
//   A (16x8, row):  a0 = {A[g][2t], A[g][2t+1]}, a1 = {A[g+8][2t], A[g+8][2t+1]}
//   B (8x8, col):   b0 = {B[2t][g], B[2t+1][g]}
//   C (16x8):       c0,c1 = C[g][2t..2t+1], c2,c3 = C[g+8][2t..2t+1]
// with g = lane >> 2 and t = lane & 3.
#pragma once

#include <cstdint>

namespace onecat::sm75 {

// D = A * B + C on one 16x8x8 tile, accumulating in place.
__device__ __forceinline__ void mma_m16n8k8_f16_f32(float (&c)[4], uint32_t a0,
                                                    uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ < 750
#error "mma_sm75.cuh: mma.m16n8k8 needs sm_75 or newer; compile *_sm75.cu for arch 75 only"
#endif
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(b0));
#else
  // Host compilation pass only; a device pass below sm_75 stops at the #error.
  (void)c;
  (void)a0;
  (void)a1;
  (void)b0;
#endif
}

// Transpose of an 8x8 b16 matrix that each lane holds as one fragment register
// (lane l: row l / 4, columns 2 * (l % 4), +1): lane l receives
// (row 2 * (l % 4), +1, column l / 4).
__device__ __forceinline__ uint32_t movmatrix_trans(uint32_t x) {
  uint32_t r = 0u;
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ < 750
#error "mma_sm75.cuh: movmatrix needs sm_75 or newer; compile *_sm75.cu for arch 75 only"
#endif
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n"
               : "=r"(r)
               : "r"(x));
#else
  // Host compilation pass only; a device pass below sm_75 stops at the #error.
  (void)x;
#endif
  return r;
}

// Loads four 8x8 b16 matrices from shared memory. Lane i supplies the 16-byte
// aligned row address of row (i & 7) of matrix (i >> 3); lane l receives
// element (row l / 4, columns 2 * (l % 4), +1) of every matrix.
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4],
                                            const void* smem_row_ptr) {
#if defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ < 750
#error "mma_sm75.cuh: ldmatrix needs sm_75 or newer; compile *_sm75.cu for arch 75 only"
#endif
  const uint32_t addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_row_ptr));
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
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

// Warp-wide max / sum over the four lanes that share g = lane >> 2 (lane bits 0..1), the lanes that
// together hold one row of a C fragment.
__device__ __forceinline__ float max_over_t(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
}

__device__ __forceinline__ float sum_over_t(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v + __shfl_xor_sync(0xFFFFFFFFu, v, 2);
}

}  // namespace onecat::sm75
