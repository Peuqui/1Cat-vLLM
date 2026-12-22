// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Host decoders of the two byte formats of an MXFP8 weight, for the references
// of card tests and benches: OCP E4M3 (FN: no infinity, NaN as 0x7F / 0xFF)
// and OCP E8M0 (2^(b - 127), 255 is NaN).
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

namespace host_fp8 {

// Exact value of an E4M3FN byte; NaN for 0x7F and 0xFF.
inline double e4m3_to_f64(uint8_t b) {
  if ((b & 0x7F) == 0x7F) return std::numeric_limits<double>::quiet_NaN();
  const double sign = (b & 0x80) ? -1.0 : 1.0;
  const int exp = (b >> 3) & 0xF;
  const int man = b & 7;
  return sign * (exp == 0 ? man / 8.0 * std::ldexp(1.0, -6)
                          : (1.0 + man / 8.0) * std::ldexp(1.0, exp - 7));
}

// Exact value of an E8M0 byte: 2^(b - 127) (0 is the subnormal 2^-127); NaN
// for 255.
inline double e8m0_to_f64(uint8_t b) {
  if (b == 255) return std::numeric_limits<double>::quiet_NaN();
  return std::ldexp(1.0, static_cast<int>(b) - 127);
}

}  // namespace host_fp8
