// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The calls the `row_invariant` field of the FP8 GEMM, dense linear and NVFP4
// MoE descriptors serves (ops_gemm.h, ops_moe.h). The Volta and Turing
// libraries check a call against this one list; the others refuse the field.
#pragma once

#include <cstdint>

#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"
#include "runtime/internal.hpp"

namespace onecat::detail {

inline constexpr int32_t kRowInvariantMaxRows = 8;
// The Turing MoE kernels of this route give every slot of a token one warp and
// walk K in chunks of 256.
inline constexpr int32_t kRowInvariantMaxTopK = 8;
inline constexpr int32_t kRowInvariantMoeStep = 256;

constexpr bool moe_row_invariant_shape(int32_t tokens, int32_t top_k,
                                       int32_t hidden, int32_t inter) {
  return tokens >= 1 && tokens <= kRowInvariantMaxRows && top_k >= 1 &&
         top_k <= kRowInvariantMaxTopK && hidden > 0 && inter > 0 &&
         hidden % kRowInvariantMoeStep == 0 &&
         inter % kRowInvariantMoeStep == 0;
}

// `block_n`, `block_k`: the effective block sizes (the descriptor's 0 is 128).
constexpr bool fp8_row_invariant_shape(int32_t m, int32_t n, int32_t k,
                                       int32_t block_n, int32_t block_k) {
  return m >= 1 && m <= kRowInvariantMaxRows && n > 0 && k > 0 &&
         n % 32 == 0 && k % 64 == 0 && block_n > 0 && block_n % 32 == 0 &&
         (block_k == 16 || block_k == 32 || block_k == 64 || block_k == 128);
}

inline bool row_invariant_aligned(const void* p, uintptr_t bytes) {
  return (reinterpret_cast<uintptr_t>(p) & (bytes - 1)) == 0;
}

// For the backends without a row_invariant route.
inline OnecatStatus row_invariant_unserved(const char* entry) {
  set_last_error("%s: row_invariant is served on Volta and Turing only", entry);
  return ONECAT_ERR_UNSUPPORTED;
}

// One FP8 GEMM: onecat_gemm_fp8, or one group of the grouped2 entry.
inline OnecatStatus check_row_invariant_fp8(const char* entry,
                                            OnecatQuantLayout layout,
                                            const void* input,
                                            const void* codes,
                                            const void* bias, int32_t m,
                                            int32_t n, int32_t k,
                                            int32_t block_n, int32_t block_k) {
  const int32_t bn = block_n > 0 ? block_n : 128;
  const int32_t bk = block_k > 0 ? block_k : 128;
  if (layout != ONECAT_LAYOUT_FP8_QPN8 || bias != nullptr ||
      !fp8_row_invariant_shape(m, n, k, bn, bk)) {
    set_last_error(
        "%s: row_invariant serves FP8_QPN8 calls of 1 to 8 rows with n a "
        "multiple of 32, k of 64, block_n of 32, block_k 16 to 128 and no bias",
        entry);
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (!row_invariant_aligned(input, 16) || !row_invariant_aligned(codes, 16)) {
    set_last_error("%s: row_invariant needs input and codes on 16 bytes",
                   entry);
    return ONECAT_ERR_INVALID_ARG;
  }
  return ONECAT_OK;
}

// Whether a onecat_dense_linear_ex call pushes its output to the peers.
inline bool dense_pushes(const OnecatDenseLinearExDesc& d) {
  return (d.push_world_size == 2 || d.push_world_size == 4) &&
         d.slot0_peer0 != nullptr && d.push_gen != nullptr;
}

inline OnecatStatus row_invariant_rmsnorm_unserved() {
  set_last_error("onecat_dense_linear_ex_rmsnorm: row_invariant is not served");
  return ONECAT_ERR_UNSUPPORTED;
}

// A row_invariant call of onecat_dense_linear_ex: one FP8 weight into one
// output, with the fused SiLU-Mul or DirectPush or neither.
inline OnecatStatus check_row_invariant_dense(
    const char* entry, const OnecatDenseLinearExDesc& d) {
  if (d.weight_dtype != ONECAT_DTYPE_FP8_E4M3 || d.num_weights != 1 ||
      d.num_outs != 1 || d.n_ba != 0 || (d.fuse_silu_mul && dense_pushes(d))) {
    set_last_error(
        "%s: row_invariant serves one FP8 weight into one output without an "
        "FP16 tail, and SiLU-Mul or DirectPush but not both",
        entry);
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (d.a_fp16 == nullptr || d.w_codes[0] == nullptr || d.w_scales == nullptr ||
      d.w_scales[0] == nullptr || d.outputs[0] == nullptr) {
    set_last_error("%s: null a_fp16, weight, scales or output", entry);
    return ONECAT_ERR_INVALID_ARG;
  }
  if (d.fuse_silu_mul && (d.w_n_list[0] & 1) != 0) {
    set_last_error("%s: SiLU-Mul requires an even weight n", entry);
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t out_n = d.fuse_silu_mul ? d.w_n_list[0] / 2 : d.w_n_list[0];
  const int32_t bn = d.block_n > 0 ? d.block_n : 128;
  // The fused kernels walk K in steps of 128, and the Turing one reads the up
  // half's scale rows from out_n on.
  if (d.fuse_silu_mul && (d.k % 128 != 0 || out_n % bn != 0)) {
    set_last_error(
        "%s: row_invariant with SiLU-Mul needs k a multiple of 128 and the "
        "output n of block_n",
        entry);
    return ONECAT_ERR_UNSUPPORTED;
  }
  return check_row_invariant_fp8(entry, d.layout, d.a_fp16, d.w_codes[0],
                                 nullptr, d.m, out_n, d.k, d.block_n,
                                 d.block_k);
}

inline OnecatStatus check_row_invariant_moe(
    const char* entry, const OnecatMoeNvfp4GroupedDesc& d) {
  if (d.layout != ONECAT_LAYOUT_NVFP4_QPN2 ||
      !moe_row_invariant_shape(d.num_tokens, d.top_k, d.hidden_size,
                               d.intermediate_size)) {
    set_last_error(
        "%s: row_invariant serves NVFP4_QPN2 calls of 1 to 8 tokens with "
        "top_k up to 8, hidden_size and intermediate_size multiples of 256",
        entry);
    return ONECAT_ERR_UNSUPPORTED;
  }
  const uintptr_t scales =
      d.scale_format == ONECAT_NVFP4_SCALES_S6_PLANES ? 16 : 4;
  if (!row_invariant_aligned(d.hidden_states, 16) ||
      !row_invariant_aligned(d.w13_codes, 16) ||
      !row_invariant_aligned(d.w2_codes, 16) ||
      !row_invariant_aligned(d.w13_scales, scales) ||
      !row_invariant_aligned(d.w2_scales, scales) ||
      !row_invariant_aligned(d.shared_out, 16) ||
      !row_invariant_aligned(d.output, 16) ||
      !row_invariant_aligned(d.workspace, 16)) {
    set_last_error(
        "%s: row_invariant needs hidden_states, codes, shared_out, output and "
        "workspace on 16 bytes, scale planes on 16 and the FP8 raster on 4",
        entry);
    return ONECAT_ERR_INVALID_ARG;
  }
  return ONECAT_OK;
}

}  // namespace onecat::detail
