// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — MXFP8 byte-scale GEMM tests (SM70/SM75 real silicon).
//
// `ONECAT_LAYOUT_FP8_MX32` keeps the E8M0 scale of every 1 x 32 block as one
// exponent byte (scale = 2^(e - 127)); `ONECAT_LAYOUT_FP8_BLOCK32` with block 1
// x 32 reads the same scales as FP32. Both go through `onecat_gemm_fp8`. M = 1
// runs the CUDA-core GEMV and M = 2..16 (and M > 16 without workspace) the
// tensor-core kernel of fp8_dense_tc*.cu, which sums in another order, so:
//
//   - M = 1 and M > 16 with workspace (dequant + cuBLAS) must be byte-identical
//     to the FP32-scale layout;
//   - every other case is checked against an f64 reference of the same
//     quantised weights: relative L2 error <= kMaxRelL2 and every sampled output
//     within kMaxElementRel. The bound is the FP16 rounding of the output (at
//     most 2^-11 = 4.9e-4 relative per element, rms 2.8e-4 for uniform
//     mantissas, measured 2.0e-4 without bias and up to 4.9e-4 on bias-dominated
//     outputs); the FP32 accumulation of both architectures (Volta m8n8k4,
//     Turing m16n8k8 take exact FP16 operands) adds below 1e-6 at K = 16384, so
//     one limit serves both. A wrong kernel misses it by orders of magnitude.
//
//   T1  every E8M0 value 0..255 (2^-127 subnormal, 2^127, NaN) at M = 1, 7, 64
//   T2  the GLM-5.3-Flash MXFP8 shapes (lm_head, KDA qkv / o, dense MLP) at
//       decode, verify and prefill row counts, with and without bias, direct
//       and dequant + cuBLAS paths
//   T3  argument checks (block shape, k % 32, misaligned codes at M >= 2)
//   T4  shapes off the tile grid (n not a multiple of 8 / 16, k % 128 != 0,
//       k = 32) at M = 2 .. 24
//   T5  the path selection (M = 1 GEMV, M >= 2 tensor cores per architecture)
//   T6  block-scaled FP8 (layout FP8_BLOCK32, FP32 scales: the GLM shared experts and DSA
//       projections 128 x 128, plus other block shapes), same limits
//
// `test_fp8_mx32 --bench` prints the per-call microbenchmark FP32 scales
// against byte scales (CUDA graph, 10 rounds = 5 pairs alternating forward /
// backward, median of 20 launches). STRICT HYGIENE: Zero Torch / ATen / c10 /
// Python. Zero env lookups.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "host_fp8.hpp"
#include "../kernels/gemm/fp8_dense_tc.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT(cond, ...)                                         \
  do {                                                            \
    if (!(cond)) {                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                          \
      std::fprintf(stderr, "\n");                                 \
      ++g_failures;                                               \
    }                                                             \
  } while (0)

#define MUST_OK(expr)                                                  \
  do {                                                                 \
    const OnecatStatus _st = (expr);                                   \
    if (_st != ONECAT_OK) {                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n", \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),   \
                   onecat_last_error());                               \
      std::exit(1);                                                    \
    }                                                                  \
  } while (0)

constexpr int kBlockK = 32;
constexpr double kMaxRelL2 = 6.0e-4;
constexpr double kMaxElementRel = 3.0e-3;

struct Ctx {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
};

struct DevBuf {
  OnecatSession sess = nullptr;
  void* ptr = nullptr;
  size_t bytes = 0;
  DevBuf() = default;
  DevBuf(OnecatSession s, size_t nbytes) : sess(s), bytes(nbytes) {
    if (onecat_vram_alloc(sess, nbytes, &ptr) != ONECAT_OK) {
      std::fprintf(stderr, "vram_alloc(%zu) failed: %s\n", nbytes,
                   onecat_last_error());
      std::exit(2);
    }
  }
  ~DevBuf() {
    if (ptr != nullptr) onecat_vram_free(sess, ptr);
  }
  DevBuf(DevBuf&& o) noexcept : sess(o.sess), ptr(o.ptr), bytes(o.bytes) {
    o.ptr = nullptr;
  }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) {
      if (ptr != nullptr) onecat_vram_free(sess, ptr);
      sess = o.sess;
      ptr = o.ptr;
      bytes = o.bytes;
      o.ptr = nullptr;
    }
    return *this;
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

template <typename T>
void upload(const Ctx& c, DevBuf& dst, const std::vector<T>& src) {
  MUST_OK(onecat_memcpy_h2d_async(dst.ptr, src.data(), src.size() * sizeof(T),
                                  c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
}

template <typename T>
std::vector<T> download(const Ctx& c, const DevBuf& src, size_t count) {
  std::vector<T> out(count);
  MUST_OK(onecat_memcpy_d2h_async(out.data(), src.ptr, count * sizeof(T),
                                  c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
  return out;
}

template <typename T>
DevBuf make_dev(const Ctx& c, const std::vector<T>& v) {
  DevBuf b(c.sess, v.size() * sizeof(T));
  upload(c, b, v);
  return b;
}

// ---------------------------------------------------------------------------
// Host references
// ---------------------------------------------------------------------------

struct Rng {
  uint64_t s;
  uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  float uniform() {
    return static_cast<float>(next() >> 40) / 8388608.0f - 1.0f;
  }
};

using host_fp8::e4m3_to_f64;
using host_fp8::e8m0_to_f32;

// E4M3FN codes without the NaN encodings 0x7F / 0xFF.
void fill_codes(std::vector<uint8_t>& codes, uint64_t seed) {
  Rng rng{seed};
  size_t i = 0;
  for (; i + 8 <= codes.size(); i += 8) {
    const uint64_t r = rng.next();
    std::memcpy(&codes[i], &r, 8);
  }
  for (; i < codes.size(); ++i) codes[i] = static_cast<uint8_t>(rng.next());
  for (auto& b : codes) {
    if ((b & 0x7F) == 0x7F) b ^= 0x01;
  }
}

// Realistic window around 2^-15 .. 2^-7 plus the edge exponents at fixed
// positions.
void fill_scales(std::vector<uint8_t>& scales, uint64_t seed) {
  Rng rng{seed};
  for (auto& e : scales) e = static_cast<uint8_t>(112 + rng.next() % 9);
  constexpr uint8_t kEdges[] = {0, 1, 2, 127, 253, 254, 255};
  for (size_t i = 0; i < std::size(kEdges) && i * 97 + 5 < scales.size(); ++i) {
    scales[i * 97 + 5] = kEdges[i];
  }
}

// ---------------------------------------------------------------------------
// One GEMM through both scale layouts
// ---------------------------------------------------------------------------

struct Weight {
  int n = 0, k = 0;
  std::vector<uint8_t> codes, e8m0;
  std::vector<float> fp32;
  DevBuf d_codes, d_e8m0, d_fp32;
  // Block-scaled weight (layout FP8_BLOCK32, FP32 scales on a [ceil(n / block_n), ceil(k /
  // block_k)] grid); block_n == 0 for the MXFP8 weights above.
  int block_n = 0, block_k = 0;
  std::vector<float> block_scales;
  DevBuf d_block_scales;
};

// The exact scale of weight element (row, p), as the f64 reference applies it.
double reference_scale(const Weight& w, int row, int p) {
  if (w.block_n != 0) {
    const int blocks_k = (w.k + w.block_k - 1) / w.block_k;
    return static_cast<double>(
        w.block_scales[static_cast<size_t>(row / w.block_n) * blocks_k + p / w.block_k]);
  }
  const double e = w.e8m0[static_cast<size_t>(row) * (w.k / kBlockK) + p / kBlockK];
  return (e == 255) ? NAN : std::ldexp(1.0, static_cast<int>(e) - 127);
}

Weight make_block_weight(const Ctx& c, int n, int k, int block_n, int block_k, uint64_t seed) {
  Weight w;
  w.n = n;
  w.k = k;
  w.block_n = block_n;
  w.block_k = block_k;
  w.codes.resize(static_cast<size_t>(n) * k);
  fill_codes(w.codes, seed);
  Rng rng{seed + 1};
  w.block_scales.resize(static_cast<size_t>((n + block_n - 1) / block_n) *
                        ((k + block_k - 1) / block_k));
  for (auto& f : w.block_scales) f = std::ldexp(1.0f, -12 + static_cast<int>(rng.next() % 5));
  std::vector<uint8_t> padded(w.codes.size() + 16, 0);
  std::copy(w.codes.begin(), w.codes.end(), padded.begin());
  w.d_codes = make_dev(c, padded);
  w.d_block_scales = make_dev(c, w.block_scales);
  return w;
}

Weight make_weight(const Ctx& c, int n, int k, uint64_t seed,
                   size_t code_pad = 0) {
  Weight w;
  w.n = n;
  w.k = k;
  w.codes.resize(static_cast<size_t>(n) * k);
  w.e8m0.resize(static_cast<size_t>(n) * (k / kBlockK));
  fill_codes(w.codes, seed);
  fill_scales(w.e8m0, seed + 1);
  w.fp32.resize(w.e8m0.size());
  for (size_t i = 0; i < w.e8m0.size(); ++i)
    w.fp32[i] = e8m0_to_f32(w.e8m0[i]);
  // `code_pad` shifts the codes inside the allocation to misalign the pointer
  // on purpose.
  std::vector<uint8_t> padded(code_pad + w.codes.size() + 16, 0);
  std::copy(w.codes.begin(), w.codes.end(), padded.begin() + code_pad);
  w.d_codes = make_dev(c, padded);
  w.d_e8m0 = make_dev(c, w.e8m0);
  w.d_fp32 = make_dev(c, w.fp32);
  return w;
}

struct GemmArgs {
  int m = 1;
  const DevBuf* input = nullptr;
  const DevBuf* bias = nullptr;
  DevBuf* workspace =
      nullptr;  // nullptr: no prefill workspace (direct kernel only)
  size_t code_pad = 0;
};

OnecatStatus run_gemm(const Ctx& c, const Weight& w, bool byte_scales,
                      const GemmArgs& a, DevBuf& out) {
  OnecatGemmFp8Desc d{};
  d.input = a.input->ptr;
  d.weight_codes = static_cast<const uint8_t*>(w.d_codes.ptr) + a.code_pad;
  d.weight_scales = w.block_n != 0 ? w.d_block_scales.ptr
                                   : (byte_scales ? w.d_e8m0.ptr : w.d_fp32.ptr);
  d.bias = (a.bias != nullptr) ? a.bias->ptr : nullptr;
  d.output = out.ptr;
  d.workspace = (a.workspace != nullptr) ? a.workspace->ptr : nullptr;
  d.workspace_bytes = (a.workspace != nullptr) ? a.workspace->bytes : 0;
  d.m = a.m;
  d.n = w.n;
  d.k = w.k;
  d.block_n = w.block_n != 0 ? w.block_n : 1;
  d.block_k = w.block_n != 0 ? w.block_k : kBlockK;
  d.layout = (byte_scales && w.block_n == 0) ? ONECAT_LAYOUT_FP8_MX32 : ONECAT_LAYOUT_FP8_BLOCK32;
  return onecat_gemm_fp8(c.sess, &d, c.stream);
}

std::vector<__half> random_half(size_t count, uint64_t seed) {
  Rng rng{seed};
  std::vector<__half> v(count);
  for (auto& h : v) h = __float2half_rn(rng.uniform());
  return v;
}

// Sampled columns of `out` against an f64 reference of the same quantised
// weights: relative L2 error and per-element bound. Outputs whose reference is
// not finite or leaves the FP16 range are not comparable (edge scales).
void check_reference(const Weight& w, int m, const std::vector<__half>& input,
                     const std::vector<__half>* bias,
                     const std::vector<__half>& out, const char* label) {
  std::vector<int> cols;
  for (int j = 0; j < std::min(w.n, 48); ++j) cols.push_back(j);
  for (int j = std::max(0, w.n - 48); j < w.n; ++j) cols.push_back(j);
  Rng rng{99};
  for (int i = 0; i < 96; ++i)
    cols.push_back(static_cast<int>(rng.next() % w.n));
  double mean_abs = 0.0;
  std::vector<double> ref(static_cast<size_t>(m) * cols.size());
  for (int r = 0; r < m; ++r) {
    for (size_t ci = 0; ci < cols.size(); ++ci) {
      const int j = cols[ci];
      double acc = 0.0;
      for (int p = 0; p < w.k; ++p) {
        const double scale = reference_scale(w, j, p);
        acc += static_cast<double>(
                   __half2float(input[static_cast<size_t>(r) * w.k + p])) *
               e4m3_to_f64(w.codes[static_cast<size_t>(j) * w.k + p]) * scale;
      }
      if (bias != nullptr) acc += static_cast<double>(__half2float((*bias)[j]));
      ref[static_cast<size_t>(r) * cols.size() + ci] = acc;
      if (std::isfinite(acc)) mean_abs += std::fabs(acc);
    }
  }
  mean_abs /= static_cast<double>(ref.size());
  size_t bad = 0, skipped = 0;
  double err2 = 0.0, ref2 = 0.0;
  for (int r = 0; r < m; ++r) {
    for (size_t ci = 0; ci < cols.size(); ++ci) {
      const double want = ref[static_cast<size_t>(r) * cols.size() + ci];
      const double got = static_cast<double>(
          __half2float(out[static_cast<size_t>(r) * w.n + cols[ci]]));
      if (!std::isfinite(want) || std::fabs(want) > 6.0e4) {
        ++skipped;
        continue;
      }
      err2 += (got - want) * (got - want);
      ref2 += want * want;
      if (!(std::fabs(got - want) <=
            kMaxElementRel * std::max(std::fabs(want), mean_abs)))
        ++bad;
    }
  }
  const double rel_l2 = ref2 > 0.0 ? std::sqrt(err2 / ref2) : 0.0;
  EXPECT(bad == 0, "%s: %zu sampled outputs off the f64 reference", label, bad);
  EXPECT(rel_l2 <= kMaxRelL2, "%s: relative L2 %.3e above %.1e", label, rel_l2,
         kMaxRelL2);
  std::printf("[%s] %-46s relL2 %.2e, %zu sampled vs f64 (%zu edge skipped)\n",
              (bad == 0 && rel_l2 <= kMaxRelL2) ? " OK " : "FAIL", label,
              rel_l2, ref.size() - skipped, skipped);
}

// The MX32 call against the f64 reference; where the path is the one the
// FP32-scale layout also takes (GEMV at M = 1, dequant + cuBLAS with a
// workspace above 16), the bytes must equal the FP32-scale output.
std::vector<__half> check_gemm(const Ctx& c, const Weight& w, const GemmArgs& a,
                               const std::vector<__half>& input,
                               const std::vector<__half>* bias, const char* label,
                               bool vs_reference = true) {
  const size_t count = static_cast<size_t>(a.m) * w.n;
  DevBuf out_byte(c.sess, count * sizeof(__half));
  MUST_OK(run_gemm(c, w, true, a, out_byte));
  MUST_OK(onecat_stream_sync(c.stream));
  const auto byte = download<__half>(c, out_byte, count);
  if (w.block_n == 0 && (a.m == 1 || (a.m > 16 && a.workspace != nullptr))) {
    DevBuf out_fp32(c.sess, count * sizeof(__half));
    MUST_OK(run_gemm(c, w, false, a, out_fp32));
    MUST_OK(onecat_stream_sync(c.stream));
    const auto fp32 = download<__half>(c, out_fp32, count);
    size_t diff = 0;
    for (size_t i = 0; i < count; ++i) {
      uint16_t x, y;
      std::memcpy(&x, &fp32[i], 2);
      std::memcpy(&y, &byte[i], 2);
      diff += (x != y);
    }
    EXPECT(diff == 0, "%s: %zu of %zu outputs differ between FP32 and bytes",
           label, diff, count);
  }
  if (vs_reference) check_reference(w, a.m, input, bias, byte, label);
  return byte;
}

// ---------------------------------------------------------------------------
// T1: every E8M0 value
// ---------------------------------------------------------------------------

void test_all_exponents(const Ctx& c) {
  constexpr int kN = 256, kK = 64;
  Weight w;
  w.n = kN;
  w.k = kK;
  w.codes.resize(static_cast<size_t>(kN) * kK);
  fill_codes(w.codes, 5);
  w.e8m0.resize(static_cast<size_t>(kN) * (kK / kBlockK));
  for (int j = 0; j < kN; ++j) {
    w.e8m0[static_cast<size_t>(j) * 2] = static_cast<uint8_t>(j);
    w.e8m0[static_cast<size_t>(j) * 2 + 1] = static_cast<uint8_t>(255 - j);
  }
  w.fp32.resize(w.e8m0.size());
  for (size_t i = 0; i < w.e8m0.size(); ++i)
    w.fp32[i] = e8m0_to_f32(w.e8m0[i]);
  w.d_codes = make_dev(c, w.codes);
  w.d_e8m0 = make_dev(c, w.e8m0);
  w.d_fp32 = make_dev(c, w.fp32);
  DevBuf ws(c.sess, 8u << 20);
  for (int m : {1, 7, 64}) {
    const auto input = random_half(static_cast<size_t>(m) * kK, 17 + m);
    DevBuf d_in = make_dev(c, input);
    GemmArgs a;
    a.m = m;
    a.input = &d_in;
    a.workspace = (m > 16) ? &ws : nullptr;
    const std::string label = "all 256 exponents M=" + std::to_string(m);
    // The dequant + cuBLAS path (M = 64) rounds weights to FP16, which leaves
    // the range for the edge exponents: it keeps the byte equality only.
    const auto out =
        check_gemm(c, w, a, input, nullptr, label.c_str(), /*vs_reference=*/m != 64);
    // Columns 0 and 255 carry the NaN exponent (255) in one of their two blocks.
    for (int r = 0; r < m; ++r) {
      for (int j : {0, 255}) {
        EXPECT(std::isnan(__half2float(out[static_cast<size_t>(r) * kN + j])),
               "%s: row %d column %d (E8M0 = 255) is not NaN", label.c_str(), r,
               j);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// T2: GLM-5.3-Flash shapes
// ---------------------------------------------------------------------------

struct Shape {
  const char* name;
  int n, k;
};

void test_glm_shapes(const Ctx& c) {
  // lm_head [154880, 4096]; KDA in_proj_qkv [3 * 8192, 4096], o_proj [4096,
  // 8192]; dense MLP gate_up [2 * 12288, 4096], down [4096, 12288].
  const Shape shapes[] = {{"lm_head", 154880, 4096},
                          {"kda_qkv", 3 * 8192, 4096},
                          {"kda_o", 4096, 8192},
                          {"mlp_gate_up", 24576, 4096},
                          {"mlp_down", 4096, 12288}};
  DevBuf ws(c.sess, 64u << 20);
  uint64_t seed = 1000;
  for (const Shape& s : shapes) {
    const Weight w = make_weight(c, s.n, s.k, seed += 7);
    const auto bias = random_half(s.n, seed + 3);
    DevBuf d_bias = make_dev(c, bias);
    for (int m : {1, 6, 7, 8, 9, 16, 17, 64, 256}) {
      const auto input =
          random_half(static_cast<size_t>(m) * s.k, seed + 11 + m);
      DevBuf d_in = make_dev(c, input);
      for (int with_ws = 0; with_ws < 2; ++with_ws) {
        if (m > 16 && !with_ws && s.n > 30000)
          continue;  // direct M>16 is slow, one shape suffices
        for (int with_bias = 0; with_bias < 2; ++with_bias) {
          GemmArgs a;
          a.m = m;
          a.input = &d_in;
          a.bias = with_bias ? &d_bias : nullptr;
          a.workspace = with_ws ? &ws : nullptr;
          const std::string label =
              std::string(s.name) + " M=" + std::to_string(m) +
              (with_ws ? " ws" : " direct") + (with_bias ? " bias" : "");
          if (m > 64 && !(with_ws == 1 && with_bias == 0)) continue;
          check_gemm(c, w, a, input, with_bias ? &bias : nullptr,
                     label.c_str());
        }
      }
    }
  }
  // Misaligned weight pointer: M = 1 (GEMV) and the dequant path still serve
  // it; the tensor-core kernels need 16-byte aligned codes and refuse.
  const Weight w = make_weight(c, 4096, 4096, 77, /*code_pad=*/1);
  for (int m : {1, 7, 64}) {
    const auto input = random_half(static_cast<size_t>(m) * w.k, 31 + m);
    DevBuf d_in = make_dev(c, input);
    GemmArgs a;
    a.m = m;
    a.input = &d_in;
    a.code_pad = 1;
    a.workspace = (m > 16) ? &ws : nullptr;
    const std::string label = "misaligned codes M=" + std::to_string(m);
    if (m == 7) {
      DevBuf out(c.sess, static_cast<size_t>(m) * w.n * sizeof(__half));
      EXPECT(run_gemm(c, w, true, a, out) == ONECAT_ERR_INVALID_ARG,
             "%s: misaligned codes accepted by the tensor-core path",
             label.c_str());
      continue;
    }
    check_gemm(c, w, a, input, nullptr, label.c_str());
  }
}

// ---------------------------------------------------------------------------
// T3: argument checks
// ---------------------------------------------------------------------------

void test_arguments(const Ctx& c) {
  const Weight w = make_weight(c, 64, 64, 3);
  const auto input = random_half(64, 4);
  DevBuf d_in = make_dev(c, input);
  DevBuf out(c.sess, 64 * sizeof(__half));
  OnecatGemmFp8Desc d{};
  d.input = d_in.ptr;
  d.weight_codes = w.d_codes.ptr;
  d.weight_scales = w.d_e8m0.ptr;
  d.output = out.ptr;
  d.m = 1;
  d.n = 64;
  d.k = 64;
  d.block_n = 1;
  d.block_k = kBlockK;
  d.layout = ONECAT_LAYOUT_FP8_MX32;
  EXPECT(onecat_gemm_fp8(c.sess, &d, c.stream) == ONECAT_OK,
         "valid MX32 call rejected");
  onecat_stream_sync(c.stream);
  for (int variant = 0; variant < 3; ++variant) {
    OnecatGemmFp8Desc bad = d;
    if (variant == 0) bad.block_n = 32;
    if (variant == 1) bad.block_k = 128;
    if (variant == 2) bad.k = 48;
    EXPECT(onecat_gemm_fp8(c.sess, &bad, c.stream) == ONECAT_ERR_INVALID_ARG,
           "invalid MX32 call %d accepted", variant);
  }
  std::printf("[ OK ] argument checks\n");
}

// ---------------------------------------------------------------------------
// T4: shapes off the tile grid
// ---------------------------------------------------------------------------

void test_off_grid_shapes(const Ctx& c) {
  // n: not a multiple of the 8- / 16-row CTA tiles; k: not a multiple of the
  // 128-K step (tail blocks read as bytes) and the smallest legal k = 32.
  const Shape shapes[] = {{"n=1000 k=4096", 1000, 4096},
                          {"n=37 k=96", 37, 96},
                          {"n=513 k=160", 513, 160},
                          {"n=9 k=32", 9, 32},
                          {"n=129 k=4128", 129, 4128},
                          {"n=20000 k=1536", 20000, 1536}};
  uint64_t seed = 5000;
  for (const Shape& s : shapes) {
    const Weight w = make_weight(c, s.n, s.k, seed += 13);
    const auto bias = random_half(s.n, seed + 1);
    DevBuf d_bias = make_dev(c, bias);
    for (int m : {2, 3, 5, 7, 8, 9, 12, 16, 24}) {
      const auto input = random_half(static_cast<size_t>(m) * s.k, seed + m);
      DevBuf d_in = make_dev(c, input);
      GemmArgs a;
      a.m = m;
      a.input = &d_in;
      a.bias = (m & 1) ? &d_bias : nullptr;
      const std::string label =
          std::string(s.name) + " M=" + std::to_string(m);
      check_gemm(c, w, a, input, (m & 1) ? &bias : nullptr, label.c_str());
    }
  }
}

// ---------------------------------------------------------------------------
// T6: block-scaled FP8 (FP32 scales): the GLM shared experts and DSA projections, and shapes off
// the block grid
// ---------------------------------------------------------------------------

void test_block_scaled(const Ctx& c) {
  struct BlockShape {
    const char* name;
    int n, k, block_n, block_k;
  };
  const BlockShape shapes[] = {{"shared_gate_up 128x128", 4096, 4096, 128, 128},
                               {"shared_down 128x128", 4096, 2048, 128, 128},
                               {"dsa_o 128x128", 4096, 16384, 128, 128},
                               {"dsa_q_b 128x128", 16384, 1536, 128, 128},
                               {"dsa_q_a 128x128", 1536, 4096, 128, 128},
                               {"dsa_kv_a 128x128", 512, 4096, 128, 128},
                               {"n=1000 k=4096 128x128", 1000, 4096, 128, 128},
                               {"n=37 k=96 32x32", 37, 96, 32, 32},
                               {"n=130 k=160 64x64", 130, 160, 64, 64},
                               {"n=129 k=4128 128x256", 129, 4128, 128, 256},
                               {"n=20000 k=1536 1x32", 20000, 1536, 1, 32}};
  uint64_t seed = 9000;
  for (const BlockShape& s : shapes) {
    const Weight w = make_block_weight(c, s.n, s.k, s.block_n, s.block_k, seed += 11);
    const auto bias = random_half(s.n, seed + 1);
    DevBuf d_bias = make_dev(c, bias);
    for (int m : {2, 3, 5, 7, 8, 9, 16, 24}) {
      const auto input = random_half(static_cast<size_t>(m) * s.k, seed + m);
      DevBuf d_in = make_dev(c, input);
      GemmArgs a;
      a.m = m;
      a.input = &d_in;
      a.bias = (m & 1) ? &d_bias : nullptr;
      const std::string label = std::string(s.name) + " M=" + std::to_string(m);
      check_gemm(c, w, a, input, (m & 1) ? &bias : nullptr, label.c_str());
    }
  }
  // Misaligned codes stay readable: the block-scaled layout falls back to the GEMV.
  Weight w = make_block_weight(c, 4096, 4096, 128, 128, 77);
  const auto input = random_half(static_cast<size_t>(7) * w.k, 31);
  DevBuf d_in = make_dev(c, input);
  GemmArgs a;
  a.m = 7;
  a.input = &d_in;
  a.code_pad = 1;
  // Shift the reference's codes by one byte to match the pointer given to the kernel.
  w.codes.erase(w.codes.begin());
  w.codes.push_back(0);
  check_gemm(c, w, a, input, nullptr, "block misaligned codes M=7 (GEMV)");
}

// ---------------------------------------------------------------------------
// T5: path selection (the single selection point of the MXFP8 decode)
// ---------------------------------------------------------------------------

void test_path_selection() {
  using onecat::sm70::KernelArch;
  using onecat::sm70::fp8_detail::Fp8DecodePath;
  using onecat::sm70::fp8_detail::select_fp8_decode_path;
  // Only addresses are inspected; nothing is dereferenced.
  alignas(16) static const uint8_t aligned_bytes[64] = {};
  const void* aligned = aligned_bytes;
  const void* misaligned = aligned_bytes + 1;
  const struct {
    OnecatQuantLayout layout;
    int block_n, block_k;
    const char* name;
  } layouts[] = {{ONECAT_LAYOUT_FP8_MX32, 1, 32, "MX32"},
                 {ONECAT_LAYOUT_FP8_BLOCK32, 128, 128, "BLOCK 128x128"},
                 {ONECAT_LAYOUT_FP8_BLOCK32, 32, 32, "BLOCK 32x32"}};
  for (const auto& l : layouts) {
    OnecatGemmFp8Desc d{};
    d.layout = l.layout;
    d.block_n = l.block_n;
    d.block_k = l.block_k;
    d.n = 4096;
    d.k = 4096;
    d.weight_codes = aligned;
    d.input = aligned;
    for (KernelArch arch : {KernelArch::kSm70, KernelArch::kSm75}) {
      const Fp8DecodePath tensor_cores = arch == KernelArch::kSm75
                                             ? Fp8DecodePath::kTensorCoreSm75
                                             : Fp8DecodePath::kTensorCoreSm70;
      d.m = 1;
      EXPECT(select_fp8_decode_path(arch, &d) == Fp8DecodePath::kGemv, "%s: M = 1 is not on the GEMV",
             l.name);
      for (int m : {2, 7, 8, 16, 17, 256}) {
        d.m = m;
        EXPECT(select_fp8_decode_path(arch, &d) == tensor_cores,
               "%s: M = %d is not on the tensor-core path of the architecture", l.name, m);
      }
    }
  }
  // Block-scaled weights the kernels cannot read stay on the GEMV (MXFP8 is rejected by the launch).
  OnecatGemmFp8Desc d{};
  d.layout = ONECAT_LAYOUT_FP8_BLOCK32;
  d.m = 7;
  d.n = 4096;
  d.k = 4096;
  d.block_n = 128;
  d.block_k = 128;
  d.weight_codes = aligned;
  d.input = aligned;
  const KernelArch arch = KernelArch::kSm70;
  d.weight_codes = misaligned;
  EXPECT(select_fp8_decode_path(arch, &d) == Fp8DecodePath::kGemv, "misaligned codes not on the GEMV");
  d.weight_codes = aligned;
  d.k = 4112;
  EXPECT(select_fp8_decode_path(arch, &d) == Fp8DecodePath::kGemv, "k %% 32 != 0 not on the GEMV");
  d.k = 4096;
  d.block_k = 48;
  EXPECT(select_fp8_decode_path(arch, &d) == Fp8DecodePath::kGemv, "block_k = 48 not on the GEMV");
  std::printf("[ OK ] path selection\n");
}

// ---------------------------------------------------------------------------
// Microbenchmark
// ---------------------------------------------------------------------------

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct Variant {
  const char* name;
  bool byte_scales;
  OnecatGraphCache cache = nullptr;
  std::vector<double> round_us;
};

void bench_shape(const Ctx& c, const Shape& s, int m) {
  constexpr int kPairs = 5, kIters = 20;
  const Weight w = make_weight(c, s.n, s.k, 4242);
  const auto input = random_half(static_cast<size_t>(m) * s.k, 5);
  DevBuf d_in = make_dev(c, input);
  DevBuf out(c.sess, static_cast<size_t>(m) * s.n * sizeof(__half));
  DevBuf ws(c.sess, 64u << 20);
  GemmArgs a;
  a.m = m;
  a.input = &d_in;
  a.workspace = (m > 16) ? &ws : nullptr;
  Variant vars[2] = {{"FP32 scales", false}, {"E8M0 bytes", true}};
  for (auto& v : vars) {
    MUST_OK(run_gemm(c, w, v.byte_scales, a, out));
    MUST_OK(onecat_stream_sync(c.stream));
    MUST_OK(onecat_graph_cache_create(c.sess, &v.cache));
    MUST_OK(onecat_graph_begin_capture(v.cache, c.stream));
    MUST_OK(run_gemm(c, w, v.byte_scales, a, out));
    MUST_OK(onecat_graph_end_capture(v.cache, 1, c.stream));
    for (int i = 0; i < 5; ++i)
      MUST_OK(onecat_graph_launch(v.cache, 1, c.stream));
  }
  MUST_OK(onecat_stream_sync(c.stream));
  OnecatEvent ea = nullptr, eb = nullptr;
  MUST_OK(onecat_event_create(c.sess, true, &ea));
  MUST_OK(onecat_event_create(c.sess, true, &eb));
  for (int round = 0; round < 2 * kPairs; ++round) {
    for (int vi = 0; vi < 2; ++vi) {
      Variant& v = vars[(round & 1) ? 1 - vi : vi];
      std::vector<double> us;
      for (int it = 0; it < kIters; ++it) {
        MUST_OK(onecat_event_record(ea, c.stream));
        MUST_OK(onecat_graph_launch(v.cache, 1, c.stream));
        MUST_OK(onecat_event_record(eb, c.stream));
        MUST_OK(onecat_event_sync(eb));
        float t = 0.0f;
        MUST_OK(onecat_event_elapsed_us(ea, eb, &t));
        us.push_back(t);
      }
      v.round_us.push_back(median(us));
    }
  }
  const double fp32_bytes =
      static_cast<double>(w.codes.size()) + 4.0 * w.fp32.size();
  const double byte_bytes = static_cast<double>(w.codes.size()) + w.e8m0.size();
  const double t0 = median(vars[0].round_us), t1 = median(vars[1].round_us);
  std::printf(
      "[BENCH] %-12s M=%-3d | FP32 scales %9.1f us (%9.1f .. %9.1f) | E8M0 "
      "bytes %9.1f us "
      "(%9.1f .. %9.1f) | %+6.2f %% | read %7.1f -> %7.1f MB\n",
      s.name, m, t0,
      *std::min_element(vars[0].round_us.begin(), vars[0].round_us.end()),
      *std::max_element(vars[0].round_us.begin(), vars[0].round_us.end()), t1,
      *std::min_element(vars[1].round_us.begin(), vars[1].round_us.end()),
      *std::max_element(vars[1].round_us.begin(), vars[1].round_us.end()),
      100.0 * (t1 - t0) / t0, fp32_bytes / 1e6, byte_bytes / 1e6);
  for (auto& v : vars) onecat_graph_cache_destroy(v.cache);
  onecat_event_destroy(ea);
  onecat_event_destroy(eb);
}

}  // namespace

int main(int argc, char** argv) {
  const bool bench = (argc > 1 && std::strcmp(argv[1], "--bench") == 0);
  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) != ONECAT_OK) {
    std::fprintf(stderr, "no CUDA device: %s\n", onecat_last_error());
    return 1;
  }
  std::printf("Device 0: %s (SM%d%d)\n", info.name, info.sm_major,
              info.sm_minor);
  Ctx c;
  if (onecat_session_create(0, &c.sess) != ONECAT_OK) {
    std::fprintf(stderr, "session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  c.stream = onecat_session_compute_stream(c.sess);

  if (bench) {
    const Shape heads[] = {{"lm_head", 154880, 4096},
                           {"kda_qkv", 3 * 8192, 4096},
                           {"mlp_gate_up", 24576, 4096},
                           {"mlp_down", 4096, 12288}};
    for (const Shape& s : heads) {
      for (int m : {1, 6, 7}) bench_shape(c, s, m);
    }
    bench_shape(c, heads[0], 256);
    bench_shape(c, heads[1], 256);
  } else {
    test_all_exponents(c);
    test_glm_shapes(c);
    test_arguments(c);
    test_off_grid_shapes(c);
    test_block_scaled(c);
    test_path_selection();
  }
  onecat_session_sync(c.sess);
  onecat_session_destroy(c.sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "test_fp8_mx32: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_fp8_mx32: all passed\n");
  return 0;
}
