// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// CTest of the tile choice of the Turing tiled dense FP8-QPN8 GEMM. It needs no GPU: the choice is a
// host function of the GEMM's sizes, its workspace and the SM count, so both library builds run it.

#include "kernels/gemm/dense_fp8_qpn8_tiled_sm75.h"

#include <cstdint>
#include <cstdio>

namespace {

int g_failures = 0;

// FP8-QPN8 tile choice at both ends of the M range, of K and of the two 80-token bands of the Volta
// kernel, and on both sides of each occupancy limit, on 72 SMs (RTX 8000) and on 48 and 40 SMs, where
// the limits move with the count.
void test_fp8_qpn8_tile_choice() {
  struct Case {
    int32_t m, column_ctas, k, sms;
    bool tile;
  };
  const Case cases[] = {
      // The ranges of M and K.
      {16, 40, 4096, 72, false},   {17, 40, 4096, 72, true},    {512, 40, 4096, 72, true},
      {513, 40, 4096, 72, false},  {256, 40, 1024, 72, true},   {256, 40, 960, 72, false},
      // M 17..64: an eighth of the SM count (9 of 72) and more than four steps of K per SM.
      {17, 9, 4096, 72, true},     {17, 8, 8192, 72, false},    {64, 9, 4096, 72, true},
      {64, 8, 8192, 72, false},    {17, 18, 1024, 72, false},   {17, 19, 1024, 72, true},
      {64, 9, 2048, 72, false},    {64, 9, 2112, 72, true},
      // M 65..80 stays; from 81 any width.
      {65, 40, 4096, 72, false},   {80, 40, 4096, 72, false},   {81, 1, 1024, 72, true},
      {128, 1, 1024, 72, true},    {161, 1, 1024, 72, true},    {512, 1, 1024, 72, true},
      // M 129..160: 37 to 48 column CTAs.
      {129, 37, 4096, 72, true},   {129, 36, 4096, 72, false},  {160, 48, 4096, 72, true},
      {160, 49, 4096, 72, false},  {160, 100, 4096, 72, false}, {65, 48, 4096, 72, false},
      // 48 and 40 SMs.
      {32, 6, 4096, 48, true},     {32, 5, 4096, 48, false},    {144, 25, 4096, 48, true},
      {144, 24, 4096, 48, false},  {144, 32, 4096, 48, true},   {144, 33, 4096, 48, false},
      {32, 5, 4096, 40, true},     {32, 4, 4096, 40, false},    {144, 21, 4096, 40, true},
      {144, 20, 4096, 40, false},  {144, 26, 4096, 40, true},   {144, 27, 4096, 40, false},
  };
  for (const Case& c : cases) {
    const bool got = onecat::sm75::fp8_qpn8_tile_for(c.m, c.column_ctas, c.k, c.sms);
    if (got != c.tile) {
      std::fprintf(stderr, "[FAIL] fp8_qpn8_tile m=%d ctas=%d k=%d sms=%d: %d, expected %d\n",
                   static_cast<int>(c.m), static_cast<int>(c.column_ctas), static_cast<int>(c.k),
                   static_cast<int>(c.sms), static_cast<int>(got), static_cast<int>(c.tile));
      ++g_failures;
      return;
    }
  }
  std::printf("[PASS] fp8_qpn8_tile choice at its boundaries (%zu cases)\n",
              sizeof(cases) / sizeof(cases[0]));
}

// The split-K count, on grids where a change of any one constant or bound of the rule, or a missing
// count, gives another one.
void test_fp8_qpn8_tile_split() {
  struct Case {
    int32_t m, column_ctas;
    bool fused;
    int32_t k, sms, split;
  };
  const Case cases[] = {
      {33, 72, true, 2048, 48, 2},   {17, 1, false, 1024, 72, 8},   {32, 100, false, 2048, 72, 4},
      {33, 8, true, 3072, 72, 16},   {33, 12, false, 3072, 72, 6},  {64, 12, false, 8192, 72, 12},
      {144, 37, false, 8192, 72, 3}, {17, 28, false, 2048, 72, 5},  {64, 144, false, 4096, 72, 1},
      {512, 200, false, 4096, 72, 1},
      // One CTA per SM: a single slice, but not for a fused gate+up.
      {64, 72, false, 1024, 72, 1},  {64, 72, true, 1024, 72, 2},   {64, 73, true, 1024, 72, 1},
  };
  for (const Case& c : cases) {
    const int32_t got =
        onecat::sm75::fp8_qpn8_tile_split(c.m, c.column_ctas, c.fused, c.k, c.sms);
    if (got != c.split) {
      std::fprintf(stderr, "[FAIL] fp8_qpn8_tile_split m=%d ctas=%d fused=%d k=%d sms=%d: %d, not %d\n",
                   static_cast<int>(c.m), static_cast<int>(c.column_ctas), static_cast<int>(c.fused),
                   static_cast<int>(c.k), static_cast<int>(c.sms), static_cast<int>(got),
                   static_cast<int>(c.split));
      ++g_failures;
      return;
    }
  }
  std::printf("[PASS] fp8_qpn8_tile split-K (%zu cases)\n", sizeof(cases) / sizeof(cases[0]));
}

// The tile is taken only with a workspace that holds its split-K partials. The addresses stand for
// workspaces and are never read.
void test_fp8_qpn8_tile_workspace() {
  void* const aligned = reinterpret_cast<void*>(uintptr_t{64});
  void* const misaligned = reinterpret_cast<void*>(uintptr_t{72});
  constexpr int32_t kM = 17, kK = 4096, kSms = 72;
  // Bytes of the 12 slices of partials that 12 column CTAs take: kM x 1536 columns each.
  constexpr size_t kBytes = size_t{12} * kM * 1536 * sizeof(float);
  struct Case {
    int32_t m, n_out;
    bool fused;
    void* workspace;
    size_t workspace_bytes;
    bool tile;
  };
  const Case cases[] = {
      {kM, 1536, false, aligned, kBytes, true},
      {kM, 1536, false, aligned, kBytes - 1, false},
      {kM, 1536, false, misaligned, kBytes, false},
      {kM, 1536, false, nullptr, kBytes, false},
      // Fused gate+up: partials of both.
      {kM, 768, true, aligned, kBytes, true},
      {kM, 768, true, aligned, kBytes - 1, false},
      // 144 full column CTAs take one slice, so no workspace is needed.
      {64, 18432, false, nullptr, 0, true},
      // A workspace does not widen the range.
      {16, 1536, false, aligned, size_t{1} << 30, false},
  };
  for (const Case& c : cases) {
    const bool got = onecat::sm75::fp8_qpn8_tile_takes(c.m, c.n_out, c.fused, kK, c.workspace,
                                                       c.workspace_bytes, kSms);
    if (got != c.tile) {
      std::fprintf(stderr, "[FAIL] fp8_qpn8_tile_takes m=%d n_out=%d fused=%d bytes=%zu: %d\n",
                   static_cast<int>(c.m), static_cast<int>(c.n_out), static_cast<int>(c.fused),
                   c.workspace_bytes, static_cast<int>(got));
      ++g_failures;
      return;
    }
  }
  std::printf("[PASS] fp8_qpn8_tile choice with its workspace (%zu cases)\n",
              sizeof(cases) / sizeof(cases[0]));
}

// The column CTAs the choice counts, and the GEMMs the FP8 tile can run at all.
void test_fp8_qpn8_tile_columns_and_eligibility() {
  using onecat::sm75::fp8_qpn8_column_ctas;
  using onecat::sm75::fp8_qpn8_tile_eligible;
  alignas(16) static const char activations[32] = {};
  const bool columns = fp8_qpn8_column_ctas(1024, false) == 8 &&
                       fp8_qpn8_column_ctas(1025, false) == 9 &&
                       fp8_qpn8_column_ctas(1024, true) == 16;
  const bool served = fp8_qpn8_tile_eligible(activations, 9, 128, 128) &&
                      fp8_qpn8_tile_eligible(activations, 512, 4096, 0);
  const bool refused = !fp8_qpn8_tile_eligible(activations, 8, 4096, 128) &&
                       !fp8_qpn8_tile_eligible(nullptr, 64, 4096, 128) &&
                       !fp8_qpn8_tile_eligible(activations + 8, 64, 4096, 128) &&
                       !fp8_qpn8_tile_eligible(activations, 64, 4096 + 32, 128) &&
                       !fp8_qpn8_tile_eligible(activations, 64, 4096, 96);
  if (!columns || !served || !refused) {
    std::fprintf(stderr, "[FAIL] fp8_qpn8_tile columns=%d served=%d refused=%d\n",
                 static_cast<int>(columns), static_cast<int>(served), static_cast<int>(refused));
    ++g_failures;
    return;
  }
  std::printf("[PASS] fp8_qpn8_tile column CTAs and eligibility\n");
}

#if defined(ONECAT_TARGET_SM75)
// The FP8 launcher refuses a GEMM it cannot run (here: no activations) before it launches anything.
void test_fp8_qpn8_tile_refuses_ineligible() {
  const onecat::sm70::dense_detail::MultiWeightPod mw{};
  const onecat::sm70::dense_detail::MultiOutPod mo{};
  const OnecatStatus st = onecat::sm75::launch_fp8_qpn8_tile(
      nullptr, mw, mo, nullptr, nullptr, 0, {}, 1, false, 64, 1024, 4096, nullptr);
  if (st != ONECAT_ERR_UNSUPPORTED) {
    std::fprintf(stderr, "[FAIL] fp8_qpn8_tile without activations: status %d, expected UNSUPPORTED\n",
                 static_cast<int>(st));
    ++g_failures;
    return;
  }
  std::printf("[PASS] fp8_qpn8_tile refuses a GEMM it cannot run\n");
}
#endif

}  // namespace

int main() {
  test_fp8_qpn8_tile_choice();
  test_fp8_qpn8_tile_split();
  test_fp8_qpn8_tile_workspace();
  test_fp8_qpn8_tile_columns_and_eligibility();
#if defined(ONECAT_TARGET_SM75)
  test_fp8_qpn8_tile_refuses_ineligible();
#endif
  std::printf("%s\n", g_failures == 0 ? "OK" : "FAIL");
  return g_failures == 0 ? 0 : 1;
}
