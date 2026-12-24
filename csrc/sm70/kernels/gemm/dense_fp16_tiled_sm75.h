// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) tiled dense FP16 GEMM for M = 9..512 with one to four outputs: tile and slice
// choice, launcher. Same weight layout and output split as dense_tiled_hmma_sm70_kernel<Fp16Tag>
// with the epilogue of kEpiMultiOut; the products run on mma.m16n8k8 + ldmatrix.
#pragma once

#include "dense_int8_qpn8_tiled_sm75.h"  // kCtasPerSm

namespace onecat::sm75 {

// Tokens per CTA (32 or 64; 0: dense_tiled_hmma_sm70_kernel<Fp16Tag> stays) and slices along K.
struct Fp16TiledPlan {
  int32_t tokens = 0;
  int32_t k_slices = 1;
};

// Estimated time of one call in hundredths of the time an SM needs for one 64-k step of two
// 64-token CTAs. The grid runs in waves of kCtasPerSm CTAs per SM. A last wave of at most one CTA
// per SM is faster per step; between one and two its step time grows with the share of SMs that
// hold two. A wave also pays for its start and epilogue, a sliced call for writing and adding the
// partial sums. The constants are a fit to 2430 shapes with every plan measured (Quadro RTX 8000,
// 72 SMs; M 9 to 512, 128 to 10240 columns, K 1024 to 6144): the plan of least estimated time was
// at the median the fastest one, in nine of ten shapes within 5 % of it.
inline int64_t fp16_tiled_time(const Fp16TiledPlan& plan, int32_t m, int32_t n_out, int32_t k,
                               int32_t sms) {
  static_assert(kCtasPerSm == 2, "the constants hold for two CTAs per SM");
  const bool tall = plan.tokens == 64;
  const int64_t paired_step = tall ? 100 : 77;
  const int64_t single_step = tall ? 54 : 37;
  const int64_t wave_overhead = tall ? 900 : 869;
  constexpr int64_t kSparsePairPercent = 91;  // of paired_step, where hardly an SM holds two
  const int64_t ctas = int64_t{onecat::sm70::ceil_div(n_out, 128)} *
                       onecat::sm70::ceil_div(m, plan.tokens) * plan.k_slices;
  const int64_t steps = onecat::sm70::ceil_div(k / 64, plan.k_slices);
  const int64_t wave = int64_t{kCtasPerSm} * sms;
  const int64_t tail = ctas % wave;
  int64_t time = (ctas / wave) * (paired_step * steps + wave_overhead);
  if (tail > sms) {
    const int64_t percent_sms = kSparsePairPercent * (wave - tail) + 100 * (tail - sms);
    time += paired_step * percent_sms / (100 * sms) * steps + wave_overhead;
  } else if (tail > 0) {
    time += single_step * steps + wave_overhead;
    // Behind at least one full wave, a tail of 64-token CTAs on more than half of the SMs ran
    // longer than one CTA.
    if (tall && ctas > wave && 2 * tail > sms) time += 8 * steps + 600;
  }
  if (plan.k_slices > 1) time += int64_t{21} * plan.k_slices * m * n_out / 100000;
  return time;
}

// Whether dense_tiled_hmma_sm70_kernel<Fp16Tag> stays: the classes of grids in which some measured
// shape ran no faster on the Turing kernel. Where the Volta kernel takes 80-token CTAs (M 65..80
// and 129..160) the Turing kernel needs one CTA more per column, which loads the weights once more.
inline bool fp16_tiled_keeps_volta(int32_t m, int32_t column_ctas, int32_t k, int32_t sms) {
  // Few steps along K: the start of the kernel weighs most, the more so the wider the grid.
  if (k < 1024) return true;
  if (k < 2048 && 9 * column_ctas >= 4 * sms) return true;
  if (k <= 2048 && 9 * column_ctas >= 8 * sms) return true;
  // The Volta grid fills the SMs without a remainder.
  if (m > 64 && 2 * column_ctas == sms) return true;
  if (m >= 129 && m <= 160 && 8 * column_ctas == sms) return true;
  if (m >= 65 && m <= 80) return column_ctas >= 7;
  if (m >= 129 && m <= 160) return column_ctas < 6 || column_ctas > 16;
  // Three CTAs per column: a last wave of a third to one CTA per SM.
  if (m >= 161 && m <= 192) {
    const int32_t tail = 3 * column_ctas - kCtasPerSm * sms;
    return 3 * tail >= sms && tail <= sms;
  }
  // Eight CTAs per column on a long K: a third wave of about one CTA per SM.
  if (m > 448 && k > 4096) {
    const int32_t tail = 8 * column_ctas - 2 * kCtasPerSm * sms;
    return 9 * tail >= 8 * sms && tail <= sms;
  }
  return false;
}

inline size_t fp16_tiled_partials_bytes(int32_t k_slices, int32_t m, int32_t n_out) {
  return static_cast<size_t>(k_slices) * static_cast<size_t>(m) * static_cast<size_t>(n_out) *
         sizeof(float);
}

// The plan for M tokens, n_out columns and K on `sms` SMs, with room for `partials_room` bytes of
// partial sums.
inline Fp16TiledPlan fp16_tiled_plan_for(int32_t m, int32_t n_out, int32_t k, int32_t sms,
                                         size_t partials_room) {
  Fp16TiledPlan best;
  if (fp16_tiled_keeps_volta(m, onecat::sm70::ceil_div(n_out, 128), k, sms)) return best;
  int64_t best_time = 0;
  for (const int32_t tokens : {64, 32}) {
    for (const int32_t k_slices : {1, 2, 3, 4, 6, 8, 9}) {
      if (k_slices > 1 && (k < 64 * k_slices ||
                           fp16_tiled_partials_bytes(k_slices, m, n_out) > partials_room)) {
        continue;
      }
      Fp16TiledPlan plan;
      plan.tokens = tokens;
      plan.k_slices = k_slices;
      const int64_t time = fp16_tiled_time(plan, m, n_out, k, sms);
      if (best.tokens == 0 || time < best_time) {
        best = plan;
        best_time = time;
      }
    }
  }
  // An unsliced plan on a half-filled last column, one full wave of 64-token CTAs plus more than
  // half of the SMs: some measured shapes ran slower than on the Volta kernel, the class as a
  // whole no faster.
  const int32_t ctas = onecat::sm70::ceil_div(n_out, 128) * onecat::sm70::ceil_div(m, 64);
  const int32_t tail = ctas - kCtasPerSm * sms;
  if (best.k_slices == 1 && n_out % 128 != 0 && 2 * tail > sms && tail <= sms) {
    return Fp16TiledPlan{};
  }
  return best;
}

// fp16_tiled_plan_for on the current device (no slices if the workspace is null or not aligned to
// 16 bytes).
OnecatStatus fp16_tiled_plan(int32_t m, int32_t n_out, int32_t k, const void* workspace,
                             size_t workspace_bytes, Fp16TiledPlan* plan);

// Same arguments as onecat::sm70::dense_detail::launch_dense_tiled_hmma_typed<Fp16Tag> without its
// fused epilogues, plus the plan of fp16_tiled_plan.
OnecatStatus launch_fp16_tiled(const half* a_fp16,
                               const onecat::sm70::dense_detail::MultiWeightPod& mw,
                               const onecat::sm70::dense_detail::MultiOutPod& mo, void* workspace,
                               const Fp16TiledPlan& plan, int32_t m, int32_t n_out, int32_t k,
                               cudaStream_t cu_stream);

}  // namespace onecat::sm75
