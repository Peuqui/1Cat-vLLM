// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) tiled dense INT8-QPN8 GEMM for M = 17..512: tile choice and launcher.
// Same weight staging, scales and output split as dense_tiled_hmma_sm70_kernel<Int8Qpn8Tag> with
// the epilogue of kEpiStandard / kEpiMultiOut; the products run on mma.m16n8k8 + ldmatrix.
#pragma once

#include "dense_tiled_hmma.cuh"

namespace onecat::sm75 {

// CTAs per SM of the Turing kernel (its __launch_bounds__); the Volta kernel's 64- and 80-token
// CTAs also run two per SM.
constexpr int32_t kCtasPerSm = 2;
// Largest M of a single 64-token row for which this kernel still wins in the tail band below, in
// every measured shape (Quadro RTX 8000: M = 32 at most 0.79 of the Volta kernel's time, M = 33
// up to 1.05).
constexpr int32_t kTailBandMaxSingleRowM = 32;

// Tokens per CTA (32 or 64) of the Turing kernel for M tokens over `column_ctas` 128-column CTAs on
// `sms` SMs, or 0 where dense_tiled_hmma_sm70_kernel<Int8Qpn8Tag> stays. The two Volta conditions
// cover the classes of grids in which some measured shape ran no faster on this kernel (Quadro
// RTX 8000, 72 SMs, K 384 to 17408, M 17 to 512); they also keep shapes this kernel would win.
inline int32_t int8_qpn8_tiled_tokens_for(int32_t m, int32_t column_ctas, int32_t sms) {
  const int32_t grid64 = column_ctas * ((m + 63) / 64);
  const int32_t wave = kCtasPerSm * sms;
  const int32_t volta_bm = onecat::sm70::dense_detail::select_tiled_bm(m);
  const int32_t volta_grid = column_ctas * ((m + volta_bm - 1) / volta_bm);
  // Where the Volta kernel takes 80-token CTAs (M 65..80 and 129..160) this kernel needs one CTA
  // more per column, which dequantises the weights once more. M 65..80 beyond one wave of this
  // kernel: the Volta kernel stays once its grid reaches two thirds of a wave. M 129..160 while the
  // Volta grid fits one wave and this kernel's does not: it stays for M above 144 and for Volta
  // grids above four fifths of a wave.
  if (volta_bm == 80 && grid64 > wave && (m <= 80 || volta_grid <= wave)) {
    const bool short_volta_grid =
        m <= 80 ? 3 * volta_grid < 2 * wave : m <= 144 && 5 * volta_grid <= 4 * wave;
    if (!short_volta_grid) return 0;
  }
  // A Volta grid of one full wave (two CTAs per SM) plus two thirds to one CTA per SM: those single
  // CTAs finish about twice as fast as paired ones, this kernel's do not (one loader stage, latency
  // bound), so the Volta kernel stays unless this kernel's grid ends on a full wave. With three
  // Volta CTAs per column (M 161..192) this starts at a tail of two fifths of a CTA per SM (72 SMs,
  // M 161..176: 57 column CTAs 0.93 of the Volta kernel's time, 58/60/62/63 up to 1.09). With more
  // than three CTAs per column (M above 192) and a last wave of at most eight ninths of a CTA per
  // SM this kernel was faster in every measured shape.
  const int32_t volta_tail = volta_grid - wave;
  const bool long_columns_short_tail = m > 192 && 9 * volta_tail <= 8 * sms;
  const bool in_tail_band = volta_grid == 3 * column_ctas ? 5 * volta_tail >= 2 * sms
                                                          : 3 * volta_tail >= 2 * sms;
  if (m > kTailBandMaxSingleRowM && in_tail_band && volta_tail <= sms &&
      grid64 % wave != 0 && !long_columns_short_tail) {
    return 0;
  }
  // 32-token CTAs where 64-token CTAs would give no SM a second CTA.
  return grid64 <= sms ? 32 : 64;
}

// int8_qpn8_tiled_tokens_for on the current device.
OnecatStatus int8_qpn8_tiled_tokens(int32_t m, int32_t total_n, int32_t* tokens);

// Same arguments as onecat::sm70::dense_detail::launch_int8_qpn8_tiled_hmma, plus the tokens per
// CTA from int8_qpn8_tiled_tokens.
OnecatStatus launch_int8_qpn8_tiled(const half* a_fp16, const void* codes,
                                    const void* scales_f16,
                                    const onecat::sm70::dense_detail::MultiOutPod& mo, int32_t m,
                                    int32_t total_n, int32_t k, float alpha, int32_t tokens,
                                    cudaStream_t cu_stream);

}  // namespace onecat::sm75
