// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// CTest of the tile choice of the Turing tiled dense GEMM. It needs no GPU: the choice is a host
// function of the token count, the column CTAs and the SM count, so both library builds run it.

#include "kernels/gemm/dense_fp16_tiled_sm75.h"
#include "kernels/gemm/dense_int8_qpn8_tiled_sm75.h"

#include <cstdint>
#include <cstdio>

namespace {

int g_failures = 0;

// INT8-QPN8 tile choice at its boundaries (72 SMs, as on the RTX 8000): the Volta kernel for
// M 65..80 beyond one wave from two thirds of a wave of its own grid, for M 129..160 (own grid
// within one wave) above M 144 or four fifths of a wave, and for Volta grids of 192..216 CTAs
// (174..216 with three Volta CTAs per column, M 161..192) unless this kernel's grid ends on a full
// wave, M <= 32, or M > 192 with at most 208 CTAs; 32-token CTAs while 64-token CTAs would give no
// SM a second CTA.
void test_int8_qpn8_tiled_tokens() {
  struct Case {
    int32_t m, column_ctas, tokens;
  };
  constexpr int32_t kSms = 72;
  const Case cases[] = {
      {64, 72, 32},   {64, 73, 64},   {65, 72, 64},   {65, 73, 64},   {80, 95, 64},
      {80, 96, 0},    {81, 73, 64},   {80, 71, 64},   {80, 160, 0},   {144, 160, 64},
      {128, 73, 64},  {129, 48, 64},  {129, 49, 64},  {144, 57, 64},  {144, 58, 0},
      {145, 49, 0},   {152, 48, 64},  {160, 72, 0},   {160, 73, 64},  {136, 96, 64},
      {136, 108, 0},  {136, 109, 64}, {161, 57, 64},  {161, 58, 0},   {161, 63, 0},
      {161, 64, 0},   {192, 58, 0},   {192, 64, 0},   {128, 87, 64},  {160, 87, 64},
      {193, 48, 64},  {256, 52, 64},  {256, 53, 0},   {256, 54, 0},   {256, 55, 64},
      {32, 216, 64},  {33, 216, 0},   {17, 32, 32},   {128, 36, 32},  {128, 37, 64},
      {512, 9, 32},   {512, 10, 64},  {160, 24, 32},  {160, 25, 64},
      {33, 191, 64},  {33, 192, 0},   {100, 95, 64},  {100, 96, 0},   {40, 217, 64},
  };
  for (const Case& c : cases) {
    const int32_t got = onecat::sm75::int8_qpn8_tiled_tokens_for(c.m, c.column_ctas, kSms);
    if (got != c.tokens) {
      std::fprintf(stderr, "[FAIL] int8_qpn8_tiled tokens m=%d ctas=%d: %d, expected %d\n",
                   static_cast<int>(c.m), static_cast<int>(c.column_ctas), static_cast<int>(got),
                   static_cast<int>(c.tokens));
      ++g_failures;
      return;
    }
  }
  std::printf("[PASS] int8_qpn8_tiled tile choice at its boundaries (%zu cases)\n",
              sizeof(cases) / sizeof(cases[0]));
}

// FP16 plan with room for exactly `slices` slices and with one byte less: it never takes more
// slices than fit, takes a given count somewhere in the grid as soon as it fits, and the room never
// decides whether the Volta kernel stays.
void test_fp16_tiled_plan_room() {
  constexpr int32_t kSms = 72;
  bool taken[10] = {};
  int64_t checked = 0;
  for (int32_t m = 9; m <= 512; ++m) {
    for (const int32_t n_out : {128, 768, 1024, 1088, 2048, 8192}) {
      for (const int32_t k : {64, 576, 1984, 4096, 6144}) {
        const bool native = onecat::sm75::fp16_tiled_plan_for(m, n_out, k, kSms, 0).tokens != 0;
        for (const int32_t slices : {1, 2, 3, 4, 6, 8, 9}) {
          const size_t exact = onecat::sm75::fp16_tiled_partials_bytes(slices, m, n_out);
          for (const size_t room : {exact, exact - 1}) {
            const onecat::sm75::Fp16TiledPlan plan =
                onecat::sm75::fp16_tiled_plan_for(m, n_out, k, kSms, room);
            const bool fits =
                plan.k_slices == 1 ||
                (onecat::sm75::fp16_tiled_partials_bytes(plan.k_slices, m, n_out) <= room &&
                 64 * plan.k_slices <= k);
            if (!fits || (plan.tokens != 0) != native) {
              std::fprintf(stderr, "[FAIL] fp16_tiled plan m=%d n=%d k=%d room=%zu: %d slices\n",
                           static_cast<int>(m), static_cast<int>(n_out), static_cast<int>(k), room,
                           static_cast<int>(plan.k_slices));
              ++g_failures;
              return;
            }
            if (room == exact && plan.k_slices == slices) taken[slices] = true;
            ++checked;
          }
        }
      }
    }
  }
  for (const int32_t slices : {1, 2, 3, 4, 6, 8, 9}) {
    if (!taken[slices]) {
      std::fprintf(stderr, "[FAIL] fp16_tiled plan: %d slices never taken\n",
                   static_cast<int>(slices));
      ++g_failures;
      return;
    }
  }
  std::printf("[PASS] fp16_tiled plan at the workspace limits (%lld cases)\n",
              static_cast<long long>(checked));
}

// Boundaries of the grids that stay on the Volta kernel (72 SMs); eight column CTAs at K = 4096 are
// native for every M above 80.
void test_fp16_tiled_kernel_choice() {
  struct Case {
    int32_t m, column_ctas, k;
    bool volta;
  };
  constexpr int32_t kSms = 72;
  const Case cases[] = {
      {256, 8, 960, true},    {256, 8, 1024, false},  {256, 31, 1984, false}, {256, 32, 1984, true},
      {256, 32, 2048, false}, {256, 63, 2048, false}, {256, 64, 2048, true}, {256, 64, 2112, false},
      {64, 36, 4096, false},  {81, 35, 4096, false},  {81, 36, 4096, true},   {81, 37, 4096, false},
      {64, 7, 4096, false},   {65, 6, 4096, false},   {65, 7, 4096, true},    {80, 7, 4096, true},
      {81, 7, 4096, false},   {128, 5, 4096, false},  {129, 5, 4096, true},   {129, 6, 4096, false},
      {160, 8, 4096, false},  {128, 9, 4096, false},  {129, 9, 4096, true},   {160, 9, 4096, true},
      {161, 9, 4096, false}, {160, 16, 4096, false}, {160, 17, 4096, true}, {161, 17, 4096, false},
      {161, 55, 4096, false}, {161, 56, 4096, true}, {192, 72, 4096, true}, {192, 73, 4096, false},
      {193, 56, 4096, false}, {512, 43, 6144, false}, {512, 44, 6144, true},  {512, 45, 6144, true},
      {512, 46, 6144, false}, {448, 44, 6144, false}, {449, 44, 6144, true}, {512, 44, 4096, false},
  };
  for (const Case& c : cases) {
    if (onecat::sm75::fp16_tiled_keeps_volta(c.m, c.column_ctas, c.k, kSms) != c.volta) {
      std::fprintf(stderr, "[FAIL] fp16_tiled kernel choice m=%d ctas=%d k=%d\n",
                   static_cast<int>(c.m), static_cast<int>(c.column_ctas), static_cast<int>(c.k));
      ++g_failures;
      return;
    }
  }
  for (int32_t m = 81; m <= 512; ++m) {
    if (onecat::sm75::fp16_tiled_plan_for(m, 1024, 4096, kSms, 0).tokens == 0) {
      std::fprintf(stderr, "[FAIL] fp16_tiled m=%d n=1024 k=4096 not native\n",
                   static_cast<int>(m));
      ++g_failures;
      return;
    }
  }
  std::printf("[PASS] fp16_tiled kernel choice at its boundaries (%zu + 432 cases)\n",
              sizeof(cases) / sizeof(cases[0]));
}

// Plans of the time estimate with room for any slices: eight column CTAs at K = 4096, then shapes
// at which a few percent on one of its constants give another plan.
void test_fp16_tiled_plans() {
  struct Case {
    int32_t m, n_out, k, tokens, k_slices;
  };
  constexpr int32_t kSms = 72;
  const Case cases[] = {
      {17, 1024, 4096, 32, 8},     {64, 1024, 4096, 64, 8},     {96, 1024, 4096, 32, 3},
      {128, 1024, 4096, 64, 4},    {129, 1024, 4096, 64, 6},    {160, 1024, 4096, 64, 3},
      {161, 1024, 4096, 64, 3},    {192, 1024, 4096, 64, 3},    {193, 1024, 4096, 64, 4},
      {256, 1024, 4096, 64, 4},    {257, 1024, 4096, 64, 3},    {320, 1024, 4096, 64, 3},
      {384, 1024, 4096, 64, 3},    {385, 1024, 4096, 64, 2},    {512, 1024, 4096, 64, 2},
      {128, 1536, 6144, 64, 6},    {128, 2048, 3072, 64, 4},    {17, 2048, 8192, 32, 4},
      {17, 4096, 4096, 32, 2},     {193, 512, 1024, 64, 4},     {193, 512, 3072, 64, 4},
      {81, 3072, 5120, 64, 3},     {81, 3072, 6144, 64, 3},     {81, 3072, 3072, 32, 1},
      {81, 3072, 4096, 32, 1},     {257, 768, 2048, 64, 4},     {257, 1536, 2048, 64, 2},
      {128, 3072, 1024, 64, 3},    {128, 4096, 3072, 64, 2},    {193, 768, 1024, 64, 3},
      {193, 1024, 1024, 64, 2},
      // The longer 64-token tail: behind a full wave and on more than half of the SMs only.
      {448, 3072, 4096, 64, 1},    {448, 3456, 4096, 64, 2},    {384, 3456, 4096, 64, 2},
      {512, 3072, 4096, 64, 1},    {17, 6656, 8192, 32, 4},
      // Half-filled last column behind one wave: the Volta kernel (0 tokens) from more than half
      // of the SMs up to one CTA per SM; its neighbours, full columns and two waves stay.
      {235, 6848, 3968, 0, 1},     {235, 6912, 3968, 64, 1},    {196, 6848, 3968, 0, 1},
      {227, 6592, 2752, 0, 1},     {498, 2880, 3904, 0, 1},
      {384, 3776, 4096, 64, 1},    {512, 3520, 4096, 64, 1},    {512, 2880, 4096, 64, 2},
  };
  for (const Case& c : cases) {
    const onecat::sm75::Fp16TiledPlan plan =
        onecat::sm75::fp16_tiled_plan_for(c.m, c.n_out, c.k, kSms, SIZE_MAX);
    if (plan.tokens != c.tokens || plan.k_slices != c.k_slices) {
      std::fprintf(stderr, "[FAIL] fp16_tiled plan m=%d n=%d k=%d: %d tokens, %d slices\n",
                   static_cast<int>(c.m), static_cast<int>(c.n_out), static_cast<int>(c.k),
                   static_cast<int>(plan.tokens), static_cast<int>(plan.k_slices));
      ++g_failures;
      return;
    }
  }
  std::printf("[PASS] fp16_tiled plans (%zu cases)\n", sizeof(cases) / sizeof(cases[0]));
}

#if defined(ONECAT_TARGET_SM75)
// The launcher takes 32 or 64 tokens per CTA and refuses the rest before it launches anything.
void test_int8_qpn8_tiled_refuses_tokens() {
  const onecat::sm70::dense_detail::MultiOutPod mo{};
  for (const int32_t tokens : {0, 48}) {
    const OnecatStatus st = onecat::sm75::launch_int8_qpn8_tiled(
        nullptr, nullptr, nullptr, mo, 64, 4096, 1024, 1.0f, tokens, nullptr);
    if (st != ONECAT_ERR_INVALID_ARG) {
      std::fprintf(stderr, "[FAIL] int8_qpn8_tiled tokens=%d: status %d, expected INVALID_ARG\n",
                   static_cast<int>(tokens), static_cast<int>(st));
      ++g_failures;
      return;
    }
  }
  std::printf("[PASS] int8_qpn8_tiled refuses other token counts\n");
}
#endif

}  // namespace

int main() {
  test_int8_qpn8_tiled_tokens();
  test_fp16_tiled_plan_room();
  test_fp16_tiled_kernel_choice();
  test_fp16_tiled_plans();
#if defined(ONECAT_TARGET_SM75)
  test_int8_qpn8_tiled_refuses_tokens();
#endif
  std::printf("%s\n", g_failures == 0 ? "OK" : "FAIL");
  return g_failures == 0 ? 0 : 1;
}
