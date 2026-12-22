// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// CTest of the tile choice of the Turing tiled dense GEMM. It needs no GPU: the choice is a host
// function of the token count, the column CTAs and the SM count, so both library builds run it.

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
#if defined(ONECAT_TARGET_SM75)
  test_int8_qpn8_tiled_refuses_tokens();
#endif
  std::printf("%s\n", g_failures == 0 ? "OK" : "FAIL");
  return g_failures == 0 ? 0 : 1;
}
