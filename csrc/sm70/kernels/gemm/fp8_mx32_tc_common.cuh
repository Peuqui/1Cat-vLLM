// SPDX-License-Identifier: Apache-2.0
// Device and launch helpers shared by the Volta and Turing MXFP8 tensor-core decode kernels.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

#include "fp8_mx32_tc.h"

namespace onecat::sm70::fp8_detail {

// Tokens one MMA column group serves, and the token groups of one CTA (M <= 16 in one CTA column).
inline constexpr int kMx32TokenGroup = 8;

// E8M0 byte -> FP32 factor of one 32-K block. The FP8 -> FP16 conversion of the kernels
// (`fp8x4_linear_to_half2x2_unscaled`) yields the weight divided by 256 (exact: only the
// exponent bias differs), so the block factor carries the 256. Overflows to inf only for
// e >= 247, as the FP32 GEMV does.
__device__ __forceinline__ float mx32_block_factor(uint32_t e8m0) {
  return onecat::sm70::e8m0_to_f32(static_cast<uint8_t>(e8m0)) * 256.0f;
}

// Byte `index` (0..3) of a word of four scale bytes.
__device__ __forceinline__ uint32_t mx32_byte_of(uint32_t word, int index) {
  return (word >> (8 * index)) & 0xFFu;
}

// Scale bytes of `count` (1..4) consecutive blocks starting at `scales_row[kb]`, as one word.
// kWords: the row start is 4-byte aligned and the row holds a multiple of four blocks, so one
// load serves; otherwise the bytes are gathered (K % 128 != 0 or an unaligned scale base).
template <bool kWords>
__device__ __forceinline__ uint32_t mx32_load_scale_word(
    const uint8_t* __restrict__ scales_row, int kb, int count) {
  if constexpr (kWords) {
    return __ldg(reinterpret_cast<const uint32_t*>(scales_row + kb));
  } else {
    uint32_t word = 0;
    for (int i = 0; i < count; ++i) {
      word |= static_cast<uint32_t>(__ldg(scales_row + kb + i)) << (8 * i);
    }
    return word;
  }
}

// Word loads need four blocks per group in every row and a 4-byte aligned scale base.
inline bool mx32_scale_words_ok(const OnecatGemmFp8Desc* desc) {
  return ((desc->k >> 5) % 4 == 0) &&
         ((reinterpret_cast<uintptr_t>(desc->weight_scales) & 3u) == 0u);
}

// Token groups (of 8) one CTA column of the kernels serves: 2 for M > 8, else 1.
inline int mx32_token_groups_per_cta(int m) { return m > kMx32TokenGroup ? 2 : 1; }

}  // namespace onecat::sm70::fp8_detail
