#pragma once

// Metadata helpers shared by the SM70 dense (_C) and MoE (_moe_C) Marlin
// dispatchers. Scales and biases arrive in logical column order (the loaders
// call sm70_marlin_logical_scales / sm70_marlin_logical_bias); only the packed
// zero points keep Marlin's order, which the zero-point adapters undo.
// Internal linkage: each extension compiles its own copy.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <torch/all.h>

namespace {

__device__ __forceinline__ int sm70_inverse_zp_interleave(int idx,
                                                          int num_bits) {
  if (num_bits == 4) {
    constexpr int inv[8] = {0, 4, 1, 5, 2, 6, 3, 7};
    return inv[idx];
  }
  constexpr int inv[4] = {0, 2, 1, 3};
  return inv[idx];
}

__device__ __forceinline__ int sm70_inverse_scale_perm(int idx, int perm_len) {
  if (perm_len == 64) {
    return (idx % 8) * 8 + idx / 8;
  }
  constexpr int inv[32] = {0,  1,  8,  9,  16, 17, 24, 25, 2,  3,  10,
                           11, 18, 19, 26, 27, 4,  5,  12, 13, 20, 21,
                           28, 29, 6,  7,  14, 15, 22, 23, 30, 31};
  return inv[idx];
}

}  // namespace
