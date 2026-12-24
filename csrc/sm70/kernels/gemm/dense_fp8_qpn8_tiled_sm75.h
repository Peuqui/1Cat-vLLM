// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) tiled dense FP8-QPN8 GEMM: tile choice and launcher. Same weight staging, scales,
// output split and epilogues as dense_tiled_hmma_sm70_kernel<Fp8Qpn8Tag>; the products run on
// mma.m16n8k8 + ldmatrix.
#pragma once

#include <cstdint>

#include "dense_tiled_hmma.cuh"

namespace onecat::sm70::dense_detail {

// The Volta kernels of launch_fp8_qpn8_dense's GEMM, whatever that picks on sm_75 (there they are the
// route of everything the Turing tile does not take, and the other arm of its test and benchmark).
OnecatStatus launch_fp8_qpn8_dense_sm70(
    const half* a_fp16, const half* a_k16, const MultiWeightPod& mw,
    const MultiOutPod& mo, half* out_k16, const half* ba_fp16_weight,
    half* out_ba, int32_t n_ba, void* workspace, size_t workspace_bytes,
    onecat::sm70::nvfp4_detail::DirectPushMailbox mb, int32_t push_world, bool fuse_silu_mul,
    int32_t m, int32_t n_out, int32_t k, bool* ba_handled, cudaStream_t cu_stream);

}  // namespace onecat::sm70::dense_detail

namespace onecat::sm75 {

// CTAs per SM of the Turing kernel (its __launch_bounds__); the Volta kernel's 64- and 80-token
// CTAs also run two per SM.
constexpr int32_t kFp8TileCtasPerSm = 2;

// Tokens per CTA of the Turing kernel.
constexpr int32_t kFp8TileTokens = 64;

// M up to which FP8 stays on the Volta decode kernels, which apply the block scales in FP32.
constexpr int32_t kFp8ExactMaxTokens = 8;

// Column CTAs of the FP8 tile: 128 output columns each; a fused gate+up CTA covers 64 (gate and up).
inline int32_t fp8_qpn8_column_ctas(int32_t n_out, bool fuse_silu_mul) {
  return onecat::sm70::ceil_div(n_out, fuse_silu_mul ? 64 : 128);
}

// Range in which the FP8 tile was measured against the Volta kernels and can be picked: M from the
// first token count that reaches into a second 16-token block up to the dense kernels' largest M, and
// K from 1024.
constexpr int32_t kFp8TileFirstTokens = 17;
constexpr int32_t kFp8TileLastTokens = 512;
constexpr int32_t kFp8TileFirstK = 1024;

// Whether the Turing tile (64-token CTAs) takes an FP8-QPN8 GEMM of M tokens over `column_ctas` column
// CTAs on `sms` SMs, given the workspace of its split-K (fp8_qpn8_tile_takes). The limits follow the
// occupancy of the SMs; they were measured on a Quadro RTX 8000 (72 SMs). The Volta kernels keep
//   M 65..80, where their 80-token CTAs need one CTA less per column;
//   M 129..160, the other such band (two of their CTAs per column against three), unless their two
//   already start a second CTA per SM (2c > s) and the tile's three still fit there (3c <= 2s);
//   M 17..64 with few column CTAs (8c < s) or little work per SM (up to four 64-wide steps of K).
inline bool fp8_qpn8_tile_for(int32_t m, int32_t column_ctas, int32_t k, int32_t sms) {
  if (m < kFp8TileFirstTokens || m > kFp8TileLastTokens || k < kFp8TileFirstK) return false;
  if (onecat::sm70::dense_detail::select_tiled_bm(m) == 80) {
    return m > 128 && 2 * column_ctas > sms && 3 * column_ctas <= kFp8TileCtasPerSm * sms;
  }
  if (m > kFp8TileTokens) return true;
  return 8 * column_ctas >= sms && column_ctas * (k >> 6) > 4 * sms;
}

// Split-K slices the reduce kernel is built for.
constexpr int32_t kFp8TileSplits[] = {1, 2, 3, 4, 5, 6, 8, 12, 16};

// Split-K slices of the Turing tile: the count with the least estimated time. The unit is one 64-wide
// step of K with two CTAs on every SM, and the estimate is
//   waves x (steps per slice + 1) + (split > 1 ? 4 x partial tokens / tokens of one full wave : 0).
// A wave is two CTAs per SM; the step added to each slice stands for a CTA's start and epilogue, the
// last term for writing and reducing the partials. A last wave of at most one CTA per SM takes 0.65 of
// a wave (a fused gate+up 0.75), because a CTA alone on its SM runs faster. CTAs of at most 32 tokens
// leave half their warps idle and gain nothing from being alone. The constants are fitted to a sweep of
// these splits on a Quadro RTX 8000; it covered slices of at least two steps and grids of up to three
// waves, and only such splits are taken. A fused gate+up whose single slice would leave every CTA alone
// on its SM takes at least two slices: there the estimate is too low for the single one.
inline int32_t fp8_qpn8_tile_split(int32_t m, int32_t column_ctas, bool fuse_silu_mul, int32_t k,
                                   int32_t sms) {
  constexpr int64_t kWave = 20;  // cost of a full wave per step, so that the shares below are whole
  const int64_t half_wave = m <= kFp8TileTokens / 2 ? kWave : (fuse_silu_mul ? 15 : 13);
  const int64_t slots = int64_t{kFp8TileCtasPerSm} * sms;
  const int64_t rows = onecat::sm70::ceil_div(m, kFp8TileTokens);
  const int32_t num_k64 = k >> 6;
  int32_t best_split = 1;
  int64_t best_cost = INT64_MAX;
  for (const int32_t split : kFp8TileSplits) {
    const int64_t ctas = column_ctas * rows * split;
    if (split > 1 && (2 * split > num_k64 || ctas > 3 * slots)) break;
    if (split == 1 && fuse_silu_mul && ctas <= sms) continue;
    const int64_t rest = ctas % slots;
    const int64_t waves = ctas / slots * kWave + (rest == 0 ? 0 : (rest <= sms ? half_wave : kWave));
    const int64_t steps = onecat::sm70::ceil_div(num_k64, split) + 1;
    const int64_t partial_tokens = split > 1 ? int64_t{column_ctas} * split * m : 0;
    const int64_t cost =
        waves * steps * slots * kFp8TileTokens + 4 * kWave * partial_tokens;
    if (cost < best_cost) {
      best_cost = cost;
      best_split = split;
    }
  }
  return best_split;
}

// Whether the workspace holds the FP32 partials of `split` slices (one slice needs none).
inline bool fp8_qpn8_partials_fit(int32_t split, int32_t m, int32_t n_out, bool fuse_silu_mul,
                                  const void* workspace, size_t workspace_bytes) {
  if (split == 1) return true;
  const size_t columns = static_cast<size_t>(n_out) * (fuse_silu_mul ? 2 : 1);
  return workspace != nullptr && (reinterpret_cast<uintptr_t>(workspace) & 15u) == 0u &&
         static_cast<size_t>(split) * m * columns * sizeof(float) <= workspace_bytes;
}

// Whether the Turing tile runs an FP8-QPN8 GEMM on `sms` SMs: fp8_qpn8_tile_for, and a workspace that
// holds its split-K partials. Without that workspace the Volta kernels stay.
inline bool fp8_qpn8_tile_takes(int32_t m, int32_t n_out, bool fuse_silu_mul, int32_t k,
                                const void* workspace, size_t workspace_bytes, int32_t sms) {
  const int32_t column_ctas = fp8_qpn8_column_ctas(n_out, fuse_silu_mul);
  return fp8_qpn8_tile_for(m, column_ctas, k, sms) &&
         fp8_qpn8_partials_fit(fp8_qpn8_tile_split(m, column_ctas, fuse_silu_mul, k, sms), m, n_out,
                               fuse_silu_mul, workspace, workspace_bytes);
}

// Whether the FP8 tile can run a GEMM at all: M above the exact decode range, 16-byte aligned
// activations (null: the K16-only layout of the Volta decode kernels), whole 64-K steps and a
// power-of-two block_k.
inline bool fp8_qpn8_tile_eligible(const void* a_fp16, int32_t m, int32_t k, int32_t block_k) {
  const int32_t bk = (block_k > 0) ? block_k : 128;
  return m > kFp8ExactMaxTokens && a_fp16 != nullptr &&
         (reinterpret_cast<uintptr_t>(a_fp16) & 15u) == 0u && (bk & (bk - 1)) == 0 && (k % 64) == 0;
}

// fp8_qpn8_tile_takes on the current device.
OnecatStatus fp8_qpn8_tile_choice(int32_t m, int32_t n_out, bool fuse_silu_mul, int32_t k,
                                  const void* workspace, size_t workspace_bytes, bool* use_tile);

// FP8-QPN8 (block-scaled E4M3 codes) with all epilogues of the Volta tile (single/multi output,
// fused gate+up SiLU-Mul with the optional K16 twin, DirectPush TP2/TP4, split-K partials with the
// shared reduce kernel; one slice if the workspace does not hold the partials). Same arguments as
// onecat::sm70::dense_detail::launch_dense_tiled_hmma_typed<Fp8Qpn8Tag>. Requires M above
// kFp8ExactMaxTokens, a 16-byte aligned `a_fp16`, k % 64 == 0 and a power-of-two block_k; otherwise
// ONECAT_ERR_UNSUPPORTED (nothing launched).
OnecatStatus launch_fp8_qpn8_tile(const half* a_fp16,
                                  const onecat::sm70::dense_detail::MultiWeightPod& mw,
                                  const onecat::sm70::dense_detail::MultiOutPod& mo, half* out_k16,
                                  void* workspace, size_t workspace_bytes,
                                  onecat::sm70::nvfp4_detail::DirectPushMailbox mb,
                                  int32_t push_world, bool fuse_silu_mul, int32_t m, int32_t n_out,
                                  int32_t k, cudaStream_t cu_stream);

}  // namespace onecat::sm75
