// SPDX-License-Identifier: Apache-2.0
// Device and launch helpers shared by the Volta and Turing FP8 tensor-core
// decode kernels (MXFP8 E8M0 byte scales and block-scaled FP32 scales). STRICT
// HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
#pragma once

#include "fp8_dense_tc.h"

namespace onecat::sm70::fp8_detail {

// Tokens one MMA column group serves, and the token groups of one CTA (M <= 16
// in one CTA column).
inline constexpr int kFp8TokenGroup = 8;

// Byte `index` (0..3) of a word of four scale bytes.
__device__ __forceinline__ uint32_t mx32_byte_of(uint32_t word, int index) {
  return (word >> (8 * index)) & 0xFFu;
}

// Scale bytes of `count` (1..4) consecutive blocks starting at
// `scales_row[kb]`, as one word. kWords: the row start is 4-byte aligned and
// the row holds a multiple of four blocks, so one load serves; otherwise the
// bytes are gathered (K % 128 != 0 or an unaligned scale base).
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

// Word loads need four blocks per group in every row and a 4-byte aligned scale
// base.
inline bool mx32_scale_words_ok(const OnecatGemmFp8Desc* desc) {
  return ((desc->k >> 5) % 4 == 0) &&
         ((reinterpret_cast<uintptr_t>(desc->weight_scales) & 3u) == 0u);
}

// FP32 block factor of a block-scaled weight (scale grid [ceil(n / block_n),
// ceil(k / block_k)]).
__device__ __forceinline__ float fp32_block_factor(float scale) {
  return scale * onecat::sm70::kFp8UnscaledGain;
}

// The scale loads of N consecutive 32-K blocks kb + first + stride * u of one
// weight row, before they become factors, so a kernel can issue them a step
// ahead of the MMAs that need them. `row` is the row's scale row:
//   kFloat == false  E8M0 bytes, one per 32 K; read as one word (kFull) or
//   gathered; kFloat == true   FP32 scales, one per block_k = 32 << kb_shift K.
// Blocks beyond K clamp to the last block (the caller masks them).
template <int N>
struct RawScales {
  float value[N];  // FP32 scales
  uint32_t word;   // four E8M0 bytes
};

template <bool kFloat, bool kFull, int N>
__device__ __forceinline__ RawScales<N> load_raw_scales(
    const uint8_t* __restrict__ row, int kb, int blocks_k, int kb_shift,
    int first, int stride) {
  RawScales<N> raw{};
  if constexpr (kFloat) {
    const float* scales = reinterpret_cast<const float*>(row);
#pragma unroll
    for (int u = 0; u < N; ++u) {
      const int block = min(kb + first + stride * u, blocks_k - 1);
      raw.value[u] = __ldg(scales + (block >> kb_shift));
    }
  } else {
    raw.word = mx32_load_scale_word<kFull>(row, kb, min(4, blocks_k - kb));
  }
  return raw;
}

// The factors (scale times the unscaled-conversion gain) of loaded scales.
template <bool kFloat, int N>
__device__ __forceinline__ void block_factors(const RawScales<N>& raw,
                                              int first, int stride,
                                              float (&factor)[N]) {
#pragma unroll
  for (int u = 0; u < N; ++u) {
    if constexpr (kFloat) {
      factor[u] = fp32_block_factor(raw.value[u]);
    } else {
      factor[u] = onecat::sm70::e8m0_block_factor(
          static_cast<uint8_t>(mx32_byte_of(raw.word, first + stride * u)));
    }
  }
}

template <bool kFloat, bool kFull, int N>
__device__ __forceinline__ void load_block_factors(
    const uint8_t* __restrict__ row, int kb, int blocks_k, int kb_shift,
    int first, int stride, float (&factor)[N]) {
  block_factors<kFloat, N>(load_raw_scales<kFloat, kFull, N>(
                               row, kb, blocks_k, kb_shift, first, stride),
                           first, stride, factor);
}

// Where the scale row of weight row r starts and how the K blocks index it.
struct ScaleGeometry {
  bool is_float;         // FP32 block scales (else E8M0 bytes)
  int row_div;           // weight rows per scale row (block_n; 1 for E8M0)
  int row_stride_bytes;  // bytes between scale rows
  int kb_shift;          // log2(block_k / 32), FP32 scales only
};

inline bool is_power_of_two(int v) { return v > 0 && (v & (v - 1)) == 0; }

// Block-scaled weights the kernels read: block_k a power of two and a multiple
// of 32.
inline bool fp32_block_scales_ok(const OnecatGemmFp8Desc* desc) {
  const int block_k = fp8_block_k(desc);
  return desc->layout == ONECAT_LAYOUT_FP8_BLOCK32 && block_k >= 32 &&
         is_power_of_two(block_k);
}

inline ScaleGeometry scale_geometry(const OnecatGemmFp8Desc* desc) {
  if (desc->layout == ONECAT_LAYOUT_FP8_MX32)
    return {false, 1, desc->k >> 5, 0};
  const int block_k = fp8_block_k(desc);
  int shift = 0;
  while ((32 << shift) < block_k) ++shift;
  const int blocks = (desc->k + block_k - 1) / block_k;
  return {true, fp8_block_n(desc), blocks * static_cast<int>(sizeof(float)),
          shift};
}

// No K tail in the 128-K step and (E8M0) word loads of the scales possible.
inline bool fp8_tc_full_steps(const OnecatGemmFp8Desc* desc) {
  if (desc->layout == ONECAT_LAYOUT_FP8_MX32) return mx32_scale_words_ok(desc);
  return desc->k % 128 == 0;
}

// Token groups (of 8) one CTA column of the kernels serves: 2 for M > 8,
// else 1.
inline int fp8_token_groups_per_cta(int m) {
  return m > kFp8TokenGroup ? 2 : 1;
}

}  // namespace onecat::sm70::fp8_detail
