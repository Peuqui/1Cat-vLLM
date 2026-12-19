// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — block-scaled FP8 decode GEMM tests (SM70/SM75 real
// silicon).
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
//     quantised weights: relative L2 error <= kMaxRelL2 and every sampled
//     output within kMaxElementRel. The bound is the FP16 rounding of the
//     output (at most 2^-11 = 4.9e-4 relative per element, rms 2.8e-4 for
//     uniform mantissas, measured 2.0e-4 without bias and up to 4.9e-4 on
//     bias-dominated outputs); the FP32 accumulation of both architectures
//     (Volta m8n8k4, Turing m16n8k8 take exact FP16 operands) adds below 1e-6
//     at K = 16384, so one limit serves both. A wrong kernel misses it by
//     orders of magnitude.
//
//   T1  every E8M0 value 0..255 alone in one K block (all other blocks 127), at
//       K = 64 and 256, every block position, M = 1, 7, 64: subnormal scale,
//       FP16 underflow and overflow, the infinite factors of 247..254 (+-inf,
//       sign of the result) and NaN (255)
//   T2  the GLM-5.3-Flash MXFP8 shapes (lm_head, KDA qkv / o, dense MLP) at
//       decode, verify and prefill row counts, with and without bias, direct
//       and dequant + cuBLAS paths
//   T3  argument checks (block shape, k % 32, misaligned codes at every M)
//   T4  shapes off the tile grid (n not a multiple of 8 / 16, k % 128 != 0,
//       k = 32) at M = 2 .. 24
//   T5  the path selection (M = 1 GEMV, M >= 2 tensor cores per architecture)
//   T6  block-scaled FP8 (layout FP8_BLOCK32, FP32 scales: the GLM shared
//       experts and DSA projections 128 x 128, plus other block shapes), same
//       limits
//   T7  edge cases of the tensor-core kernels: large n with k % 128 != 0 (the
//       guarded K loops), FP32 scales that are not powers of two, activation
//       outliers up to 1e3, a misaligned input of the block-scaled layout, and
//       outputs in the FP16 subnormal range against the tight bound of half an
//       FP16 spacing
//
// The per-call microbenchmark is bench_fp8_dense_decode. STRICT HYGIENE: Zero
// Torch / ATen / c10 / Python. Zero env lookups.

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
// Half the spacing above FP16 max (65504): a value from here on rounds to
// infinity.
constexpr double kFp16Overflow = 65520.0;
constexpr double kMaxElementRel = 3.0e-3;
// Scale exponent of the subnormal-output test (uniform random codes reach
// about 2^11 in rms over K = 4096, so the outputs land near 2^-16).
constexpr int kTinyExponent = -28;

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

// E8M0 exponents base .. base + span - 1 (default: the realistic window around
// 2^-15 .. 2^-7), plus the edge exponents at fixed positions unless the
// window is a special one.
void fill_scales(std::vector<uint8_t>& scales, uint64_t seed, int base = 112,
                 int span = 9) {
  Rng rng{seed};
  for (auto& e : scales) e = static_cast<uint8_t>(base + rng.next() % span);
  if (span != 9) return;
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
  // Block-scaled weight (layout FP8_BLOCK32, FP32 scales on a [ceil(n /
  // block_n), ceil(k / block_k)] grid); block_n == 0 for the MXFP8 weights
  // above.
  int block_n = 0, block_k = 0;
  std::vector<float> block_scales;
  DevBuf d_block_scales;
};

// The exact scale of weight element (row, p), as the f64 reference applies it.
double reference_scale(const Weight& w, int row, int p) {
  if (w.block_n != 0) {
    const int blocks_k = (w.k + w.block_k - 1) / w.block_k;
    return static_cast<double>(
        w.block_scales[static_cast<size_t>(row / w.block_n) * blocks_k +
                       p / w.block_k]);
  }
  const double e =
      w.e8m0[static_cast<size_t>(row) * (w.k / kBlockK) + p / kBlockK];
  return (e == 255) ? NAN : std::ldexp(1.0, static_cast<int>(e) - 127);
}

// How the FP32 block scales are drawn: powers of two (exactly representable
// factors), arbitrary mantissas, or tiny ones that put the outputs into the
// FP16 subnormal range.
enum class ScaleKind { kPowersOfTwo, kArbitrary, kTiny };

Weight make_block_weight(const Ctx& c, int n, int k, int block_n, int block_k,
                         uint64_t seed,
                         ScaleKind kind = ScaleKind::kPowersOfTwo) {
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
  for (auto& f : w.block_scales) {
    if (kind == ScaleKind::kArbitrary) {
      f = std::ldexp(1.0f + 0.5f * (rng.uniform() + 1.0f),
                     -12 + static_cast<int>(rng.next() % 5));
    } else if (kind == ScaleKind::kTiny) {
      f = std::ldexp(1.0f, kTinyExponent + static_cast<int>(rng.next() % 3));
    } else {
      f = std::ldexp(1.0f, -12 + static_cast<int>(rng.next() % 5));
    }
  }
  std::vector<uint8_t> padded(w.codes.size() + 16, 0);
  std::copy(w.codes.begin(), w.codes.end(), padded.begin());
  w.d_codes = make_dev(c, padded);
  w.d_block_scales = make_dev(c, w.block_scales);
  return w;
}

Weight make_weight(const Ctx& c, int n, int k, uint64_t seed,
                   size_t code_pad = 0, int exponent_base = 112,
                   int exponent_span = 9) {
  Weight w;
  w.n = n;
  w.k = k;
  w.codes.resize(static_cast<size_t>(n) * k);
  w.e8m0.resize(static_cast<size_t>(n) * (k / kBlockK));
  fill_codes(w.codes, seed);
  fill_scales(w.e8m0, seed + 1, exponent_base, exponent_span);
  w.fp32.resize(w.e8m0.size());
  for (size_t i = 0; i < w.e8m0.size(); ++i) w.fp32[i] = e8m0_to_f32(w.e8m0[i]);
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
  size_t input_pad = 0;  // bytes the input pointer is moved into its buffer
};

OnecatStatus run_gemm(const Ctx& c, const Weight& w, bool byte_scales,
                      const GemmArgs& a, DevBuf& out) {
  OnecatGemmFp8Desc d{};
  d.input = static_cast<const uint8_t*>(a.input->ptr) + a.input_pad;
  d.weight_codes = static_cast<const uint8_t*>(w.d_codes.ptr) + a.code_pad;
  d.weight_scales = w.block_n != 0
                        ? w.d_block_scales.ptr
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
  d.layout = (byte_scales && w.block_n == 0) ? ONECAT_LAYOUT_FP8_MX32
                                             : ONECAT_LAYOUT_FP8_BLOCK32;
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
      if (std::isnan(want)) {  // E8M0 = 255
        EXPECT(std::isnan(got), "%s: row %d column %d (E8M0 = 255) is not NaN",
               label, r, cols[ci]);
        ++skipped;
        continue;
      }
      if (std::fabs(want) >=
          kFp16Overflow) {  // beyond FP16: +-inf, or NaN for inf - inf
        EXPECT(
            !std::isfinite(got) &&
                (std::isnan(got) || std::signbit(got) == std::signbit(want)),
            "%s: row %d column %d: %.4g is not an overflow to the sign of %.4g",
            label, r, cols[ci], got, want);
        ++skipped;
        continue;
      }
      if (std::fabs(want) >
          6.0e4) {  // rounding to FP16 may or may not overflow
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
                               const std::vector<__half>* bias,
                               const char* label, bool vs_reference = true) {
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

// A weight with one tested exponent per column: column j carries E8M0 = j in
// the K block `block_of(j)` and 127 (scale 1) in every other block, so each
// exponent is measured alone and at every block position. Columns 0 and 255
// reach the subnormal scale 2^-127 and NaN; 247..254 the infinite factor
// (`e8m0_block_factor` overflows from 247); 144..246 leave FP16 for the
// results.
template <typename BlockOf>
void test_exponents_at(const Ctx& c, int k, BlockOf block_of,
                       const char* what) {
  constexpr int kN = 256;
  const int blocks = k / kBlockK;
  Weight w;
  w.n = kN;
  w.k = k;
  w.codes.resize(static_cast<size_t>(kN) * k);
  fill_codes(w.codes, 5 + k);
  w.e8m0.assign(static_cast<size_t>(kN) * blocks, 127);
  for (int j = 0; j < kN; ++j) {
    w.e8m0[static_cast<size_t>(j) * blocks + block_of(j) % blocks] =
        static_cast<uint8_t>(j);
  }
  w.fp32.resize(w.e8m0.size());
  for (size_t i = 0; i < w.e8m0.size(); ++i) w.fp32[i] = e8m0_to_f32(w.e8m0[i]);
  w.d_codes = make_dev(c, w.codes);
  w.d_e8m0 = make_dev(c, w.e8m0);
  w.d_fp32 = make_dev(c, w.fp32);
  DevBuf ws(c.sess, 8u << 20);
  for (int m : {1, 7, 64}) {
    const auto input = random_half(static_cast<size_t>(m) * k, 17 + m);
    DevBuf d_in = make_dev(c, input);
    GemmArgs a;
    a.m = m;
    a.input = &d_in;
    a.workspace = (m > 16) ? &ws : nullptr;
    const std::string label =
        std::string("all 256 exponents ") + what + " M=" + std::to_string(m);
    // The dequant + cuBLAS path (M = 64) rounds weights to FP16, which leaves
    // the range for the edge exponents: it keeps the byte equality only.
    check_gemm(c, w, a, input, nullptr, label.c_str(),
               /*vs_reference=*/m != 64);
  }
}

void test_all_exponents(const Ctx& c) {
  test_exponents_at(c, 64, [](int) { return 0; }, "K=64 block 0");
  test_exponents_at(c, 64, [](int) { return 1; }, "K=64 block 1");
  // K = 256 reads whole 128-K steps with word loads of the scales; the block
  // position rotates with the exponent and shifts between the two cases.
  test_exponents_at(c, 256, [](int j) { return j % 8; }, "K=256 j%8");
  test_exponents_at(
      c, 256, [](int j) { return (j + 4 + j / 8) % 8; }, "K=256 (j+4+j/8)%8");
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
  // Misaligned codes are refused at every M: every path reads 16-byte vectors.
  const Weight w = make_weight(c, 4096, 4096, 77, /*code_pad=*/1);
  for (int m : {1, 7, 64}) {
    const auto input = random_half(static_cast<size_t>(m) * w.k, 31 + m);
    DevBuf d_in = make_dev(c, input);
    GemmArgs a;
    a.m = m;
    a.input = &d_in;
    a.code_pad = 1;
    a.workspace = (m > 16) ? &ws : nullptr;
    DevBuf out(c.sess, static_cast<size_t>(m) * w.n * sizeof(__half));
    EXPECT(run_gemm(c, w, true, a, out) == ONECAT_ERR_INVALID_ARG,
           "misaligned codes M=%d accepted", m);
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
  for (int variant = 0; variant < 5; ++variant) {
    OnecatGemmFp8Desc bad = d;
    if (variant == 0) bad.block_n = 32;
    if (variant == 1) bad.block_k = 128;
    if (variant == 2) bad.k = 48;
    if (variant == 3) bad.input = static_cast<const uint8_t*>(d_in.ptr) + 2;
    if (variant == 4)
      bad.weight_codes = static_cast<const uint8_t*>(w.d_codes.ptr) + 8;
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
  const Shape shapes[] = {
      {"n=1000 k=4096", 1000, 4096}, {"n=37 k=96", 37, 96},
      {"n=513 k=160", 513, 160},     {"n=9 k=32", 9, 32},
      {"n=129 k=4128", 129, 4128},   {"n=20000 k=1536", 20000, 1536}};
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
      const std::string label = std::string(s.name) + " M=" + std::to_string(m);
      check_gemm(c, w, a, input, (m & 1) ? &bias : nullptr, label.c_str());
    }
  }
}

// ---------------------------------------------------------------------------
// T6: block-scaled FP8 (FP32 scales): the GLM shared experts and DSA
// projections, and shapes off the block grid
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
    const Weight w =
        make_block_weight(c, s.n, s.k, s.block_n, s.block_k, seed += 11);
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
  // Misaligned codes stay readable: the block-scaled layout falls back to the
  // GEMV.
  Weight w = make_block_weight(c, 4096, 4096, 128, 128, 77);
  const auto input = random_half(static_cast<size_t>(7) * w.k, 31);
  DevBuf d_in = make_dev(c, input);
  GemmArgs a;
  a.m = 7;
  a.input = &d_in;
  a.code_pad = 1;
  // Shift the reference's codes by one byte to match the pointer given to the
  // kernel.
  w.codes.erase(w.codes.begin());
  w.codes.push_back(0);
  check_gemm(c, w, a, input, nullptr, "block misaligned codes M=7 (GEMV)");
}

// ---------------------------------------------------------------------------
// T7: edge cases of the tensor-core kernels (large n without the unguarded
// K loop, arbitrary FP32 scales, activation outliers, misaligned input,
// subnormal outputs)
// ---------------------------------------------------------------------------

constexpr int kEdgeRows[] = {2, 7, 8, 9, 16};

// Large n (one CTA tile per few rows: two Volta row tiles, eight warps) with
// k % 128 != 0 and k % 64 != 0, so the guarded K loop of every kernel runs.
void test_large_n_k_tails(const Ctx& c) {
  struct Case {
    int n, k;
  };
  const Case cases[] = {{24576, 4128}, {49152, 4128}, {49152, 2080}};
  uint64_t seed = 12000;
  for (const Case& s : cases) {
    const Weight mx = make_weight(c, s.n, s.k, seed += 7);
    const Weight block = make_block_weight(c, s.n, s.k, 128, 128, seed += 7);
    for (int m : kEdgeRows) {
      const auto input = random_half(static_cast<size_t>(m) * s.k, seed + m);
      DevBuf d_in = make_dev(c, input);
      GemmArgs a;
      a.m = m;
      a.input = &d_in;
      const std::string tail = " n=" + std::to_string(s.n) +
                               " k=" + std::to_string(s.k) +
                               " M=" + std::to_string(m);
      check_gemm(c, mx, a, input, nullptr, ("E8M0 tail" + tail).c_str());
      check_gemm(c, block, a, input, nullptr, ("FP32 tail" + tail).c_str());
    }
  }
}

// FP32 scales that are not powers of two, on the GLM block shapes.
void test_arbitrary_scales(const Ctx& c) {
  const Shape shapes[] = {{"shared_gate_up", 4096, 4096},
                          {"dsa_o", 4096, 16384},
                          {"dsa_q_b", 16384, 1536},
                          {"n=129 k=4128", 129, 4128}};
  uint64_t seed = 13000;
  for (const Shape& s : shapes) {
    const Weight w = make_block_weight(c, s.n, s.k, 128, 128, seed += 5,
                                       ScaleKind::kArbitrary);
    for (int m : kEdgeRows) {
      const auto input = random_half(static_cast<size_t>(m) * s.k, seed + m);
      DevBuf d_in = make_dev(c, input);
      GemmArgs a;
      a.m = m;
      a.input = &d_in;
      const std::string label =
          std::string("arbitrary scales ") + s.name + " M=" + std::to_string(m);
      check_gemm(c, w, a, input, nullptr, label.c_str());
    }
  }
}

// Activations with outliers up to 1e3 among values below 1 (one in 64).
std::vector<__half> outlier_input(size_t count, uint64_t seed) {
  Rng rng{seed};
  std::vector<__half> v(count);
  for (auto& h : v) {
    const float base = rng.uniform();
    h = __float2half_rn((rng.next() % 64 == 0) ? 1000.0f * base : base);
  }
  return v;
}

void test_activation_outliers(const Ctx& c) {
  const Shape shapes[] = {{"shared_gate_up", 4096, 4096},
                          {"n=1000 k=4128", 1000, 4128}};
  uint64_t seed = 14000;
  for (const Shape& s : shapes) {
    const Weight mx = make_weight(c, s.n, s.k, seed += 3);
    const Weight block = make_block_weight(c, s.n, s.k, 128, 128, seed += 3,
                                           ScaleKind::kArbitrary);
    for (int m : kEdgeRows) {
      const auto input = outlier_input(static_cast<size_t>(m) * s.k, seed + m);
      DevBuf d_in = make_dev(c, input);
      GemmArgs a;
      a.m = m;
      a.input = &d_in;
      const std::string tail =
          std::string(" ") + s.name + " M=" + std::to_string(m);
      check_gemm(c, mx, a, input, nullptr, ("E8M0 outliers" + tail).c_str());
      check_gemm(c, block, a, input, nullptr, ("FP32 outliers" + tail).c_str());
    }
  }
}

// The block-scaled layout reads the input in 16-byte vectors; a misaligned
// input pointer has to take the GEMV, not a faulting vector load.
void test_misaligned_input(const Ctx& c) {
  const Weight w = make_block_weight(c, 4096, 4096, 128, 128, 4242);
  for (int m : {2, 7, 16}) {
    const auto input = random_half(static_cast<size_t>(m) * w.k, 17 + m);
    std::vector<__half> padded(input.size() + 1, __float2half(0.0f));
    std::copy(input.begin(), input.end(), padded.begin() + 1);
    DevBuf d_in = make_dev(c, padded);
    GemmArgs a;
    a.m = m;
    a.input = &d_in;
    a.input_pad = sizeof(__half);
    const std::string label = "block misaligned input M=" + std::to_string(m);
    check_gemm(c, w, a, input, nullptr, label.c_str());
  }
}

// Outputs in and just above the FP16 subnormal range (spacing 2^-24, doubling
// from 2^-14 on): the error is the rounding of the output, at most half the
// spacing at the reference value (plus the FP32 accumulation, 1e-5 relative),
// far tighter than the relative bound of the other tests.
void check_subnormal_outputs(const Weight& w, int m,
                             const std::vector<__half>& input,
                             const std::vector<__half>& out,
                             const char* label) {
  constexpr double kSubnormalEnd = 6.103515625e-5;  // 2^-14
  size_t checked = 0, subnormal = 0, bad = 0;
  double worst = 0.0;
  Rng rng{7};
  for (int i = 0; i < 128; ++i) {
    const int col = static_cast<int>(rng.next() % w.n);
    for (int r = 0; r < m; ++r) {
      double want = 0.0;
      for (int p = 0; p < w.k; ++p) {
        want += static_cast<double>(
                    __half2float(input[static_cast<size_t>(r) * w.k + p])) *
                e4m3_to_f64(w.codes[static_cast<size_t>(col) * w.k + p]) *
                reference_scale(w, col, p);
      }
      const double got = __half2float(out[static_cast<size_t>(r) * w.n + col]);
      const double error = std::fabs(got - want);
      ++checked;
      if (std::fabs(want) < kSubnormalEnd) ++subnormal;
      worst = std::max(worst, error);
      // FP16 spacing: 2^-24 below 2^-14, else 2^(exponent - 10).
      const double spacing =
          std::ldexp(1.0, std::max(-24, std::ilogb(std::fabs(want)) - 10));
      // Plus the FP32 accumulation of the kernel (below 1e-6 relative).
      if (!(error <= 0.5 * spacing + 1.0e-5 * std::fabs(want))) ++bad;
    }
  }
  EXPECT(subnormal * 2 >= checked,
         "%s: only %zu of %zu references are subnormal; the test does not "
         "reach the range",
         label, subnormal, checked);
  EXPECT(bad == 0,
         "%s: %zu outputs off by more than half an FP16 spacing (worst %.3e)",
         label, bad, worst);
  std::printf(
      "[%s] %-46s %zu of %zu subnormal, worst error %.2e (<= half spacing)\n",
      bad == 0 ? " OK " : "FAIL", label, subnormal, checked, worst);
}

void test_subnormal_outputs(const Ctx& c) {
  const Weight block =
      make_block_weight(c, 4096, 4096, 128, 128, 777, ScaleKind::kTiny);
  const Weight mx = make_weight(c, 4096, 4096, 888, 0, 127 + kTinyExponent, 3);
  for (int m : {1, 2, 7, 8, 9, 16}) {
    const auto input = random_half(static_cast<size_t>(m) * 4096, 21 + m);
    DevBuf d_in = make_dev(c, input);
    GemmArgs a;
    a.m = m;
    a.input = &d_in;
    for (const Weight* w : {&block, &mx}) {
      const size_t count = static_cast<size_t>(m) * w->n;
      DevBuf out(c.sess, count * sizeof(__half));
      MUST_OK(run_gemm(c, *w, true, a, out));
      MUST_OK(onecat_stream_sync(c.stream));
      const std::string label = std::string(w == &block ? "FP32" : "E8M0") +
                                " subnormal outputs M=" + std::to_string(m);
      check_subnormal_outputs(*w, m, input, download<__half>(c, out, count),
                              label.c_str());
    }
  }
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
      EXPECT(select_fp8_decode_path(arch, &d) == Fp8DecodePath::kGemv,
             "%s: M = 1 is not on the GEMV", l.name);
      for (int m : {2, 7, 8, 16, 17, 256}) {
        d.m = m;
        EXPECT(select_fp8_decode_path(arch, &d) == tensor_cores,
               "%s: M = %d is not on the tensor-core path of the architecture",
               l.name, m);
      }
    }
  }
  // Block-scaled weights the kernels cannot read stay on the GEMV (MXFP8 is
  // rejected by the launch).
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
  EXPECT(select_fp8_decode_path(arch, &d) == Fp8DecodePath::kGemv,
         "misaligned codes not on the GEMV");
  d.weight_codes = aligned;
  d.k = 4112;
  EXPECT(select_fp8_decode_path(arch, &d) == Fp8DecodePath::kGemv,
         "k %% 32 != 0 not on the GEMV");
  d.input = misaligned;
  EXPECT(select_fp8_decode_path(arch, &d) == Fp8DecodePath::kGemv,
         "misaligned input not on the GEMV");
  d.input = aligned;
  d.k = 4096;
  d.block_k = 48;
  EXPECT(select_fp8_decode_path(arch, &d) == Fp8DecodePath::kGemv,
         "block_k = 48 not on the GEMV");
  std::printf("[ OK ] path selection\n");
}

// The CTA shape rule on the sizes it was measured on (bench_fp8_dense_decode
// sweep): the SM counts of the V100 (80) and the RTX 8000 (72).
void test_shape_selection() {
  using onecat::sm70::KernelArch;
  using onecat::sm70::fp8_detail::Fp8TcShape;
  using onecat::sm70::fp8_detail::select_fp8_tc_shape;
  constexpr OnecatQuantLayout MX = ONECAT_LAYOUT_FP8_MX32;
  constexpr OnecatQuantLayout BLK = ONECAT_LAYOUT_FP8_BLOCK32;
  const struct {
    KernelArch arch;
    int sm_count, m, n;
    Fp8TcShape want;
    const char* what;
    OnecatQuantLayout layout;
    int k = 4096;
  } cases[] = {
      // E8M0 scales (MX32). Volta: two row tiles when the halved grid fills
      // whole waves of 4-warp CTAs (4 per SM)
      {KernelArch::kSm70, 80, 8, 512, {8, 1}, "V100 small grid: 8 warps", MX},
      {KernelArch::kSm70, 80, 8, 4096, {4, 1}, "V100 GLM shape: 4 warps", MX},
      {KernelArch::kSm70, 80, 16, 4096, {4, 2}, "V100 two token groups", MX},
      {KernelArch::kSm70, 80, 8, 3072, {4, 1}, "V100 0.6 wave: 1 tile", MX},
      {KernelArch::kSm70, 80, 8, 4864, {4, 2}, "V100 0.95 wave: 2 tiles", MX},
      {KernelArch::kSm70, 80, 2, 5120, {4, 2}, "V100 27B n=5120: 2 tiles", MX},
      {KernelArch::kSm70, 80, 8, 5248, {4, 2}, "V100 1.025 waves: 2 tiles", MX},
      {KernelArch::kSm70, 80, 8, 7680, {4, 1}, "V100 1.5 waves: 1 tile", MX},
      {KernelArch::kSm70, 80, 8, 8704, {4, 1}, "V100 27B n=8704: 1 tile", MX},
      {KernelArch::kSm70, 80, 8, 10240, {4, 2}, "V100 2 waves: 2 tiles", MX},
      {KernelArch::kSm70, 80, 8, 17408, {4, 1}, "V100 27B n=17408: 1 tile", MX},
      {KernelArch::kSm70, 80, 8, 32768, {4, 1}, "V100 large grid: 1 tile", MX},
      {KernelArch::kSm70,
       80,
       8,
       65536,
       {4, 2, false},
       "V100 very large grid",
       MX},
      // E8M0 on Turing: 4 warps from one CTA per SM to one wave of 4-warp CTAs
      {KernelArch::kSm75, 72, 8, 512, {8, 1}, "RTX small grid: 8 warps", MX},
      {KernelArch::kSm75, 72, 8, 1536, {4, 1}, "RTX 1536: 4 warps", MX},
      {KernelArch::kSm75, 72, 8, 2048, {4, 1}, "RTX Qwen4 shape: 4 warps", MX},
      {KernelArch::kSm75, 72, 8, 4096, {4, 1}, "RTX GLM shape: 4 warps", MX},
      {KernelArch::kSm75, 72, 2, 4608, {4, 1}, "RTX exactly one wave", MX},
      {KernelArch::kSm75, 72, 2, 5120, {8, 1}, "RTX 27B n=5120: 8 warps", MX},
      {KernelArch::kSm75, 72, 8, 8704, {8, 1}, "RTX 27B n=8704: 8 warps", MX},
      {KernelArch::kSm75, 72, 4, 17408, {8, 1}, "RTX 27B n=17408: 8", MX},
      {KernelArch::kSm75,
       72,
       8,
       65536,
       {4, 1},
       "RTX k=2048: 4 warps",
       MX,
       2048},
      {KernelArch::kSm75,
       72,
       8,
       65536,
       {4, 1},
       "RTX k=1536: 4 warps",
       MX,
       1536},
      {KernelArch::kSm75,
       72,
       8,
       65536,
       {8, 1},
       "RTX k=3072: 8 warps",
       MX,
       3072},
      {KernelArch::kSm75, 72, 16, 65536, {4, 1}, "RTX two groups, k=4096", MX},
      {KernelArch::kSm75,
       72,
       16,
       65536,
       {8, 1, false},
       "RTX two groups, k=5120",
       MX,
       5120},
      {KernelArch::kSm75, 72, 8, 65536, {8, 1}, "RTX large grid: 8 warps", MX},
      // FP32 block scales: no very-large switch on Volta; on Turing from
      // n = 55296 eight warps with the narrow loads
      {KernelArch::kSm70, 80, 8, 65536, {4, 1}, "V100 block, 65536", BLK},
      {KernelArch::kSm70, 80, 8, 154880, {4, 1}, "V100 block, LM head", BLK},
      {KernelArch::kSm70, 80, 16, 4096, {4, 2}, "V100 block, two groups", BLK},
      {KernelArch::kSm75, 72, 8, 1536, {4, 1}, "RTX block, 1536: 4 warps", BLK},
      {KernelArch::kSm75, 72, 8, 49152, {4, 1}, "RTX block, 49152", BLK},
      {KernelArch::kSm75, 72, 8, 65536, {8, 1, false}, "RTX block, 65536", BLK},
      {KernelArch::kSm75,
       72,
       8,
       154880,
       {8, 1, false},
       "RTX block, LM head",
       BLK},
      {KernelArch::kSm75, 72, 16, 154880, {4, 1}, "RTX block, two groups", BLK},
      {KernelArch::kSm75, 72, 8, 512, {8, 1}, "RTX block, small grid", BLK},
      {KernelArch::kSm75,
       72,
       16,
       512,
       {8, 1, false},
       "RTX block, small grid, two groups",
       BLK},
      {KernelArch::kSm75,
       72,
       16,
       4096,
       {4, 1},
       "RTX block, 4 warps, wide",
       BLK}};
  for (const auto& c : cases) {
    OnecatGemmFp8Desc d{};
    d.m = c.m;
    d.n = c.n;
    d.k = c.k;
    d.layout = c.layout;
    const Fp8TcShape got = select_fp8_tc_shape(c.arch, &d, c.sm_count);
    EXPECT(got.warps == c.want.warps && got.row_tiles == c.want.row_tiles &&
               got.wide_loads == c.want.wide_loads,
           "%s: got %d warps x %d tiles (wide %d), want %d x %d (wide %d)",
           c.what, got.warps, got.row_tiles, got.wide_loads, c.want.warps,
           c.want.row_tiles, c.want.wide_loads);
  }
  std::printf("[ OK ] shape selection\n");
}

}  // namespace

int main() {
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

  test_all_exponents(c);
  test_glm_shapes(c);
  test_arguments(c);
  test_off_grid_shapes(c);
  test_block_scaled(c);
  test_large_n_k_tails(c);
  test_arbitrary_scales(c);
  test_activation_outliers(c);
  test_misaligned_input(c);
  test_subnormal_outputs(c);
  test_path_selection();
  test_shape_selection();
  onecat_session_sync(c.sess);
  onecat_session_destroy(c.sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "test_fp8_dense_decode: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_fp8_dense_decode: all passed\n");
  return 0;
}
