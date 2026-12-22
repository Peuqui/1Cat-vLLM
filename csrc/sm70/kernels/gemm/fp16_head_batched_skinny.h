// SPDX-License-Identifier: Apache-2.0
// Skinny head-batched FP16 GEMM: out[t, h, :n] = x[t, h, :k] @ w[h] for a handful of rows t.
// With so few rows the product is bound by reading the per-head weight matrices once; the
// kernels read each weight element once for all rows and run the dot on tensor cores (FP32
// accumulation, one rounding to FP16 at the end, like the cuBLAS path they stand next to).
//
//   Volta  (fp16_head_batched_skinny.cu)      mma.m8n8k4, the rows are the 8 rows of A.
//   Turing (fp16_head_batched_skinny_sm75.cu) mma.m16n8k8, the rows are the 16 rows of A.
//
// Each library holds the kernel of its architecture behind `launch_skinny`. It takes
// x [m, heads, k] and w [heads, k, n] (n contiguous), both 16-byte aligned, and out [m, heads, n]
// for a product in `kSkinny`. One rule decides which calls it gets: `skinny_served` in
// fp16_head_batched.cu.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>
#include <utility>

#include "onecat/types.h"

namespace onecat::sm70::head_batched {

// The products the kernel takes. The kernel fixes three of the bounds: the rows of A of its mma
// (one mma covers all rows, so the weights are read once), the columns of one CTA and the k rows
// of one loop iteration of a warp. The other four are the edges of the region in which it was
// measured faster than cuBLAS for every row count, on the card of the architecture (Tesla V100,
// Quadro RTX 8000) over 4 to 128 heads, k 128 to 1024 and n 256 and 512; what lies outside stays
// on cuBLAS.
struct SkinnyRange {
  int32_t max_rows;     // rows of A of the mma (m8n8k4: 8, m16n8k8: 16)
  int32_t n_multiple;   // columns one CTA owns
  int32_t k_multiple;   // k rows one loop iteration of a warp reads
  int32_t min_rows;     // with one row cuBLAS is the faster one in part of the shapes
  int32_t min_k;        // smallest k measured
  int64_t min_ctas;     // smallest heads * n / n_multiple at which the kernel was the faster one
  int64_t max_weights;  // largest heads * k * n at which the kernel was the faster one
};

#if defined(ONECAT_TARGET_SM75)
inline constexpr SkinnyRange kSkinny{16, 64, 32, 2, 128, 16, int64_t{1} << 24};
#else
inline constexpr SkinnyRange kSkinny{8, 256, 8, 2, 128, 48, int64_t{1} << 25};
#endif

// m rows of `heads` heads with a [k, n] weight each, all positive.
inline bool skinny_in_range(int32_t m, int32_t heads, int32_t k, int32_t n) {
  if (m < kSkinny.min_rows || m > kSkinny.max_rows || n % kSkinny.n_multiple != 0 ||
      k % kSkinny.k_multiple != 0 || k < kSkinny.min_k) {
    return false;
  }
  const int64_t ctas = int64_t{heads} * (n / kSkinny.n_multiple);
  return ctas >= kSkinny.min_ctas && heads <= kSkinny.max_weights / (int64_t{k} * n);
}

// {w[r0][j], w[r1][j]} as one half2 register, for the 8-column loads a and b of weight rows r0
// and r1: register kColumn / 2 of a load holds two adjacent columns, the permute takes the low
// (even kColumn) or the high (odd kColumn) half of it from both rows.
template <int kColumn>
__device__ __forceinline__ uint32_t k_pair(const uint32_t (&a)[4], const uint32_t (&b)[4]) {
  return __byte_perm(a[kColumn >> 1], b[kColumn >> 1], (kColumn & 1) ? 0x7632 : 0x5410);
}

// f(std::integral_constant<int, c>) for c = 0 .. kCount - 1, unrolled at compile time: the
// per-column accumulator index stays a constant and the accumulators stay in registers.
template <typename F, int... kColumns>
__device__ __forceinline__ void for_each_column_impl(F&& f, std::integer_sequence<int, kColumns...>) {
  (f(std::integral_constant<int, kColumns>{}), ...);
}
template <int kCount, typename F>
__device__ __forceinline__ void for_each_column(F&& f) {
  for_each_column_impl(f, std::make_integer_sequence<int, kCount>{});
}

// The kernel of the library's architecture; the product is in `kSkinny`, x and w are 16-byte
// aligned.
OnecatStatus launch_skinny(const half* x, const half* w, half* out, int32_t m, int32_t heads,
                           int32_t k, int32_t n, cudaStream_t stream);

}  // namespace onecat::sm70::head_batched
