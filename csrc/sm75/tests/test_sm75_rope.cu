// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Card test of the DeepSeek-V4.1 rotary position entry points through the C ABI,
// against a host reference. RoPE acts on the last 64 elements of a vector, on
// interleaved pairs; a table row holds cos[0..31], then sin[0..31].
// Usage: test_sm75_rope [group]
#include "onecat/ops.h"
#include "onecat/ops_attention_mla.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define MUST(e)                                                             \
  do {                                                                      \
    if ((e) != 0) {                                                         \
      std::fprintf(stderr, "FAIL %d %s: %s\n", __LINE__, #e,                \
                   onecat_last_error());                                    \
      std::exit(1);                                                         \
    }                                                                       \
  } while (0)

namespace {

template <typename T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  explicit Dev(const std::vector<T>& h) : n(h.size()) {
    MUST(cudaMalloc(&p, std::max<size_t>(n * sizeof(T), 16)));
    if (n != 0) MUST(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    // A synchronous upload may return before its DMA ended; the kernels run on
    // another stream.
    MUST(cudaDeviceSynchronize());
  }
  ~Dev() { cudaFree(p); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  std::vector<T> read() const {
    std::vector<T> h(n);
    MUST(cudaStreamSynchronize(nullptr));
    MUST(cudaDeviceSynchronize());
    if (n != 0) MUST(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
};

OnecatSession g_sess = nullptr;
OnecatStream g_stream = nullptr;
int g_cases = 0;
int g_failed = 0;

void report(const std::string& name, const std::string& error) {
  ++g_cases;
  if (error.empty()) {
    std::printf("[ok] %s\n", name.c_str());
  } else {
    ++g_failed;
    std::printf("[FAIL] %s: %s\n", name.c_str(), error.c_str());
  }
  std::fflush(stdout);
}

// Frequencies of the two tables: window keys use base 10000, compressed keys
// base 160000 with the YaRN ramp (frequency / 16 below the ramp).
double rope_freq(int i, bool compressed) {
  const double base = compressed ? 160000.0 : 10000.0;
  double freq = std::pow(base, -2.0 * i / 64.0);
  if (compressed) {
    const double pi = std::acos(-1.0);
    const double two_log = 2.0 * std::log(base);
    const double low = std::max(std::floor(64.0 * std::log(65536.0 / (64.0 * pi)) / two_log), 0.0);
    const double high = std::min(std::ceil(64.0 * std::log(65536.0 / (2.0 * pi)) / two_log), 63.0);
    const double ramp = std::min(std::max((i - low) / std::max(high - low, 1e-3), 0.0), 1.0);
    freq = (freq / 16.0) * ramp + freq * (1.0 - ramp);
  }
  return freq;
}

std::vector<float> host_table(int max_pos, bool compressed) {
  std::vector<float> t(static_cast<size_t>(max_pos) * 64);
  for (int i = 0; i < 32; ++i) {
    const double f = rope_freq(i, compressed);
    for (int p = 0; p < max_pos; ++p) {
      t[static_cast<size_t>(p) * 64 + i] = static_cast<float>(std::cos(p * f));
      t[static_cast<size_t>(p) * 64 + 32 + i] = static_cast<float>(std::sin(p * f));
    }
  }
  return t;
}

void test_init() {
  for (int compressed = 0; compressed < 2; ++compressed) {
    for (int max_pos : {1, 4099, 200000}) {
      std::vector<float> fill(static_cast<size_t>(max_pos + 2) * 64, 7.0f);
      Dev<float> d(fill);
      MUST(onecat_rope_init_cache(d.p, max_pos, compressed != 0, g_stream));
      const auto got = d.read();
      const auto want = host_table(max_pos, compressed != 0);
      std::string error;
      double worst = 0.0;
      size_t at = 0;
      for (size_t i = 0; i < want.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(got[i]) - want[i]);
        if (!(diff <= worst)) { worst = diff; at = i; }
      }
      if (!(worst <= 1e-6)) {
        error = "off by " + std::to_string(worst) + " at position " + std::to_string(at / 64) +
                " column " + std::to_string(at % 64);
      }
      for (size_t i = want.size(); i < got.size(); ++i) {
        if (got[i] != 7.0f) error = "wrote past max_position";
      }
      report("init compressed=" + std::to_string(compressed) + " max_position=" + std::to_string(max_pos), error);
    }
  }
}

std::vector<__half> random_half(std::mt19937& rng, size_t n, float sigma) {
  std::normal_distribution<float> gauss(0.0f, sigma);
  std::vector<__half> v(n);
  for (auto& x : v) x = __float2half(gauss(rng));
  return v;
}

double val(__half h) { return static_cast<double>(__half2float(h)); }
bool same_bits(__half a, __half b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }

// (x, y) rotated by the angle of pair k at position row; sign -1 is the inverse.
// `scale` is the size of the terms, for the tolerance.
struct Rot {
  double a, b, scale;
};
Rot rotate(const std::vector<float>& t, int row, int k, double x, double y, double sign) {
  const double c = t[static_cast<size_t>(row) * 64 + k];
  const double s = sign * t[static_cast<size_t>(row) * 64 + 32 + k];
  return {x * c - y * s, x * s + y * c, std::fabs(x) + std::fabs(y)};
}

int clamp_pos(int p, int max_pos) { return std::min(std::max(p, 0), max_pos - 1); }

bool close(__half got, double want, double scale) {
  return std::fabs(val(got) - want) <= scale / 512.0 + 1e-6;
}

void test_tail64() {
  std::mt19937 rng(11);
  const int max_pos = 300, tokens = 37;
  const auto table = host_table(max_pos, true);
  Dev<float> d_table(table);
  std::vector<int32_t> pos(tokens);
  for (int t = 0; t < tokens; ++t) pos[t] = t * 7 + 1;
  pos[2] = -5;
  pos[3] = max_pos + 10;
  Dev<int32_t> d_pos(pos);
  for (int head_dim : {64, 128, 512}) {
    for (int heads : {1, 8, 17}) {
      for (int offset : {0, 3}) {
        for (int inverse = 0; inverse < 2; ++inverse) {
          const auto x = random_half(rng, static_cast<size_t>(tokens) * heads * head_dim, 1.0f);
          Dev<__half> d_x(x);
          OnecatRopeTailDesc desc{};
          desc.x_inout = d_x.p;
          desc.cos_sin_cache = d_table.p;
          desc.positions = d_pos.p;
          desc.num_tokens = tokens;
          desc.num_heads = heads;
          desc.head_dim = head_dim;
          desc.max_position = max_pos;
          desc.pos_offset = offset;
          desc.inverse = inverse != 0;
          MUST(onecat_rope_apply_tail64_fp16(&desc, g_stream));
          const auto got = d_x.read();
          int bad = 0;
          for (int t = 0; t < tokens; ++t) {
            const int row = clamp_pos(pos[t] + offset, max_pos);
            for (int h = 0; h < heads; ++h) {
              const size_t base = (static_cast<size_t>(t) * heads + h) * head_dim;
              for (int d = 0; d < head_dim - 64; ++d) bad += !same_bits(got[base + d], x[base + d]);
              for (int k = 0; k < 32; ++k) {
                const size_t i = base + head_dim - 64 + 2 * k;
                const Rot r = rotate(table, row, k, val(x[i]), val(x[i + 1]), inverse ? -1.0 : 1.0);
                bad += !close(got[i], r.a, r.scale) + !close(got[i + 1], r.b, r.scale);
              }
            }
          }
          report("tail64 head_dim=" + std::to_string(head_dim) + " heads=" + std::to_string(heads) +
                     " offset=" + std::to_string(offset) + " inverse=" + std::to_string(inverse),
                 bad ? std::to_string(bad) + " wrong elements" : "");
        }
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  MUST(onecat_session_create(0, &g_sess));
  g_stream = onecat_session_compute_stream(g_sess);
  const std::string only = argc > 1 ? argv[1] : "";
  const auto run = [&](const char* name, void (*fn)()) {
    if (only.empty() || only == name) fn();
  };
  run("init", test_init);
  run("tail64", test_tail64);
  std::printf("%d of %d cases passed\n", g_cases - g_failed, g_cases);
  return g_failed == 0 && g_cases > 0 ? 0 : 1;
}
