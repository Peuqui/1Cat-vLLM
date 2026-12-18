// SPDX-License-Identifier: Apache-2.0
// Skinny head-batched FP16 GEMM: out[t, h, :n] = x[t, h, :k] @ w[h] for a handful of rows t.
// With so few rows the product is bound by reading the per-head weight matrices once; the
// kernels read each weight element once for all rows and run the dot on tensor cores (FP32
// accumulation, one rounding to FP16 at the end, like the cuBLAS path they stand next to).
//
//   Volta  (fp16_head_batched_skinny.cu)      mma.m8n8k4, the rows are the 8 rows of A.
//   Turing (fp16_head_batched_skinny_sm75.cu) mma.m16n8k8, the rows are the 16 rows of A.
//
// Both take x [m, heads, k], w [heads, k, n] (n contiguous) and out [m, heads, n], all
// 16-byte aligned. A shape outside `SkinnyRange` is an error of the launcher, never a silent
// reroute: the caller picks the path with `skinny_in_range` (one rule, see
// fp16_head_batched.cu).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>
#include <utility>

#include "onecat/types.h"

namespace onecat::sm70::head_batched {

struct SkinnyRange {
  int32_t max_rows;     // more rows than this stay on cuBLAS (no longer weight-bound)
  int32_t n_multiple;   // n must be a multiple of the columns one CTA owns
  int32_t k_multiple;   // k must be a multiple of the k extent one CTA round covers
};

// Measured against cuBLAS on the GLM-5.3 projections (64 heads, 256 x 512 and 512 x 256),
// tests/test_gemm_head_batched_skinny.cu --bench, microseconds per call from DRAM (logs:
// v2-build/results/kvb-skinny-bench-{v100,rtx}.log), skinny / cuBLAS: V100 uk 23.3 / 24.5 (1 row)
// .. 27.0 / 34.7 (8 rows), uv 24.4 / 25.1 .. 27.3 / 30.7; RTX 8000 uk 30.4 / 30.9 (1 row) ..
// 35.4 / 43.2 (16 rows), uv 31.2 / 32.0 .. 33.8 / 38.9. The kernels never lose to cuBLAS, a
// single row included, up to their row limit (8 on Volta, 16 on Turing: the rows of A of
// mma.m8n8k4 and m16n8k8); beyond it the product leaves the skinny regime.
inline constexpr SkinnyRange kSkinnySm70{8, 256, 32};
inline constexpr SkinnyRange kSkinnySm75{16, 64, 128};

inline bool skinny_in_range(const SkinnyRange& r, int32_t m, int32_t k, int32_t n) {
  return m >= 1 && m <= r.max_rows && n > 0 && n % r.n_multiple == 0 && k > 0 &&
         k % r.k_multiple == 0;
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

OnecatStatus launch_skinny_sm70(const half* x, const half* w, half* out, int32_t m,
                                int32_t heads, int32_t k, int32_t n, cudaStream_t stream);

}  // namespace onecat::sm70::head_batched

namespace onecat::sm75 {

OnecatStatus head_batched_skinny(const half* x, const half* w, half* out, int32_t m,
                                 int32_t heads, int32_t k, int32_t n, cudaStream_t stream);

}  // namespace onecat::sm75
