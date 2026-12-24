// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — MXFP8 byte-scale GEMM tests (SM70/SM75 real silicon).
//
// `ONECAT_LAYOUT_FP8_MX32` keeps the E8M0 scale of every 1 x 32 block as one
// exponent byte (scale = 2^(e - 127)); `ONECAT_LAYOUT_FP8_BLOCK32` with block 1
// x 32 reads the same scales as FP32. Both layouts go through `onecat_gemm_fp8`
// and must give identical FP16 output bytes: they run the same kernels, whose
// scale type is a template parameter (the CUDA-core GEMV, the tensor-core GEMM
// of fp8_dense_tc.h, the dequantisation in front of cuBLAS).
//
//   T1  every E8M0 value 0..255 (2^-127 subnormal, 2^127, NaN) at one row, at
//       verify rows and at M = 64
//   T2  MXFP8 shapes of a 4096-wide model (lm_head, fused q/k/v and o
//       projections, dense MLP) at decode, verify and prefill row counts, with
//       and without bias, on the direct and the dequant + cuBLAS path, plus a
//       misaligned weight pointer (scalar kernels); sampled columns against an
//       f64 reference within the rounding bound of the output
//   T3  edges of the tensor-core GEMM: N off its 8- and 16-row tiles, K off its
//       128-K step, one block of K, scales off their word or vector boundary; nothing
//       written behind the output, nothing used from behind the scales, and an
//       input off a 16-byte boundary
//   T4  a row has the same bytes at every M from 2 on (2 to 16, 17 and 35);
//       the weights the tensor-core GEMM serves take it: their output differs
//       somewhere from that of the CUDA-core GEMV, which sums in its own order
//   T5  argument checks (block shape, k % 32)
//
// `test_fp8_mx32 --bench` prints the per-call microbenchmark FP32 scales
// against byte scales (CUDA graph, 10 rounds = 5 pairs alternating forward /
// backward, median of 20 launches). STRICT HYGIENE: Zero Torch / ATen / c10 /
// Python. Zero env lookups.

#include "kernels/gemm/fp8_dense_tc.h"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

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

using onecat::sm70::fp8_detail::fp8_tc_sizes_served;
using onecat::sm70::fp8_detail::fp8_tc_weight_served;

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

struct Ctx {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  int sm_count = 0;  // of the device of the session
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

// Exact E8M0 -> FP32 as the packer wrote it before the byte format:
// 2^(e - 127), the subnormal 2^-127 for e == 0, NaN for e == 255.
float e8m0_to_f32_host(uint8_t e) {
  const uint32_t bits =
      (e == 255) ? 0x7FC00000u
                 : (e == 0 ? (1u << 22) : (static_cast<uint32_t>(e) << 23));
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

double e4m3_to_f64(uint8_t b) {
  const double sign = (b & 0x80) ? -1.0 : 1.0;
  const int exp = (b >> 3) & 0xF;
  const int man = b & 7;
  return sign * (exp == 0 ? man / 8.0 * std::ldexp(1.0, -6)
                          : (1.0 + man / 8.0) * std::ldexp(1.0, exp - 7));
}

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
};

// Bytes behind the scales of a weight, all of them a NaN as a byte scale
// (exponent 255) and as an FP32 scale: a kernel that used a scale from behind
// its grid would turn the output into NaN.
constexpr size_t kScaleGuardBytes = 4096;

// `scale_pad` shifts the scales inside their allocation by that many of them,
// to misalign the pointer on purpose: bytes of the byte scales, floats of the
// FP32 scales.
void upload_scales(const Ctx& c, Weight& w, size_t scale_pad) {
  std::vector<uint8_t> bytes(scale_pad + w.e8m0.size() + kScaleGuardBytes, 255);
  std::copy(w.e8m0.begin(), w.e8m0.end(), bytes.begin() + scale_pad);
  w.d_e8m0 = make_dev(c, bytes);
  std::vector<float> floats(scale_pad + w.fp32.size() +
                                kScaleGuardBytes / sizeof(float),
                            e8m0_to_f32_host(255));
  std::copy(w.fp32.begin(), w.fp32.end(), floats.begin() + scale_pad);
  w.d_fp32 = make_dev(c, floats);
}

Weight make_weight(const Ctx& c, int n, int k, uint64_t seed,
                   size_t code_pad = 0, size_t scale_pad = 0) {
  Weight w;
  w.n = n;
  w.k = k;
  w.codes.resize(static_cast<size_t>(n) * k);
  w.e8m0.resize(static_cast<size_t>(n) * (k / kBlockK));
  fill_codes(w.codes, seed);
  fill_scales(w.e8m0, seed + 1);
  w.fp32.resize(w.e8m0.size());
  for (size_t i = 0; i < w.e8m0.size(); ++i)
    w.fp32[i] = e8m0_to_f32_host(w.e8m0[i]);
  // `code_pad` shifts the codes inside the allocation to misalign the pointer
  // on purpose.
  std::vector<uint8_t> padded(code_pad + w.codes.size() + 16, 0);
  std::copy(w.codes.begin(), w.codes.end(), padded.begin() + code_pad);
  w.d_codes = make_dev(c, padded);
  upload_scales(c, w, scale_pad);
  return w;
}

struct GemmArgs {
  int m = 1;
  const DevBuf* input = nullptr;
  const DevBuf* bias = nullptr;
  DevBuf* workspace =
      nullptr;  // nullptr: no prefill workspace (direct kernel only)
  size_t code_pad = 0;
  size_t scale_pad = 0;
  size_t input_pad = 0;  // FP16 elements the input starts into its buffer
};

OnecatStatus run_gemm(const Ctx& c, const Weight& w, bool byte_scales,
                      const GemmArgs& a, DevBuf& out) {
  OnecatGemmFp8Desc d{};
  d.input = static_cast<const __half*>(a.input->ptr) + a.input_pad;
  d.weight_codes = static_cast<const uint8_t*>(w.d_codes.ptr) + a.code_pad;
  d.weight_scales =
      byte_scales ? static_cast<const uint8_t*>(w.d_e8m0.ptr) + a.scale_pad
                  : static_cast<const void*>(
                        static_cast<const float*>(w.d_fp32.ptr) + a.scale_pad);
  d.bias = (a.bias != nullptr) ? a.bias->ptr : nullptr;
  d.output = out.ptr;
  d.workspace = (a.workspace != nullptr) ? a.workspace->ptr : nullptr;
  d.workspace_bytes = (a.workspace != nullptr) ? a.workspace->bytes : 0;
  d.m = a.m;
  d.n = w.n;
  d.k = w.k;
  d.block_n = 1;
  d.block_k = kBlockK;
  d.layout = byte_scales ? ONECAT_LAYOUT_FP8_MX32 : ONECAT_LAYOUT_FP8_BLOCK32;
  return onecat_gemm_fp8(c.sess, &d, c.stream);
}

std::vector<__half> random_half(size_t count, uint64_t seed) {
  Rng rng{seed};
  std::vector<__half> v(count);
  for (auto& h : v) h = __float2half_rn(rng.uniform());
  return v;
}

// FP16 values behind an output that a call must leave alone.
constexpr size_t kGuard = 64;
constexpr uint16_t kGuardBits = 0x5A5A;

// Runs one layout and returns its M x N output after checking the guard.
std::vector<__half> run_guarded(const Ctx& c, const Weight& w, bool byte_scales,
                                const GemmArgs& a, const char* label) {
  const size_t count = static_cast<size_t>(a.m) * w.n;
  DevBuf d_out = make_dev(c, std::vector<uint16_t>(count + kGuard, kGuardBits));
  MUST_OK(run_gemm(c, w, byte_scales, a, d_out));
  MUST_OK(onecat_stream_sync(c.stream));
  auto out = download<__half>(c, d_out, count + kGuard);
  const std::vector<uint16_t> guard(kGuard, kGuardBits);
  EXPECT(std::memcmp(&out[count], guard.data(), kGuard * sizeof(__half)) == 0,
         "%s: %s scales write behind the output", label,
         byte_scales ? "byte" : "FP32");
  out.resize(count);
  return out;
}

// Byte-for-byte equality of the two layouts; returns the byte-scale output.
std::vector<__half> check_equal(const Ctx& c, const Weight& w,
                                const GemmArgs& a, const char* label) {
  const size_t count = static_cast<size_t>(a.m) * w.n;
  const auto fp32 = run_guarded(c, w, false, a, label);
  const auto byte = run_guarded(c, w, true, a, label);
  size_t diff = 0;
  for (size_t i = 0; i < count; ++i) {
    uint16_t x, y;
    std::memcpy(&x, &fp32[i], 2);
    std::memcpy(&y, &byte[i], 2);
    diff += (x != y);
  }
  EXPECT(diff == 0,
         "%s: %zu of %zu outputs differ between FP32 and byte scales", label,
         diff, count);
  std::printf("[%s] %-46s %zu outputs byte-identical\n",
              diff == 0 ? " OK " : "FAIL", label, count);
  return byte;
}

// Both paths accumulate in FP32 and round to FP16 at the end: the decode
// kernels multiply the E4M3 code, its power-of-two scale and the FP16 input in
// FP32, the prefill path dequantises the weight to FP16 (exact for a scale of
// 2^-15 or more) and calls cuBLAS with FP32 compute type. So an output may
// differ from the f64 reference by half an FP16 ulp of the result (2^-11 =
// 4.9e-4 relative) plus the FP32 accumulation error, which is what remains of
// a sum that cancels and is small against the rms of the outputs (about
// sqrt(K) * 2^-24 of it, 7e-6 for K = 12288; the floor is 1e-5). The factor 2
// is the margin for the accumulation order and for the second rounding when a
// bias is added, as in test_fp16_gemm_accuracy.
constexpr double kAccumulationMargin = 2.0;
constexpr double kHalfUlpFp16 = 4.9e-4;
constexpr double kAccumulationFloor = 1e-5;

// Sampled columns of the byte-scale output against an f64 reference.
void check_reference(const Weight& w, int m, const std::vector<__half>& input,
                     const std::vector<__half>* bias,
                     const std::vector<__half>& out, const char* label) {
  std::vector<int> cols;
  for (int j = 0; j < std::min(w.n, 48); ++j) cols.push_back(j);
  for (int j = std::max(0, w.n - 48); j < w.n; ++j) cols.push_back(j);
  Rng rng{99};
  for (int i = 0; i < 96; ++i)
    cols.push_back(static_cast<int>(rng.next() % w.n));
  // Results at an edge scale (NaN, 2^127) are not comparable in FP16; they are
  // covered by the byte comparisons.
  const auto comparable = [](double v) {
    return std::isfinite(v) && std::fabs(v) <= 6.0e4;
  };
  double sum_squares = 0.0;
  size_t compared = 0;
  std::vector<double> ref(static_cast<size_t>(m) * cols.size());
  for (int r = 0; r < m; ++r) {
    for (size_t ci = 0; ci < cols.size(); ++ci) {
      const int j = cols[ci];
      double acc = 0.0;
      for (int p = 0; p < w.k; ++p) {
        const double e =
            w.e8m0[static_cast<size_t>(j) * (w.k / kBlockK) + p / kBlockK];
        const double scale =
            (e == 255) ? NAN : std::ldexp(1.0, static_cast<int>(e) - 127);
        acc += static_cast<double>(
                   __half2float(input[static_cast<size_t>(r) * w.k + p])) *
               e4m3_to_f64(w.codes[static_cast<size_t>(j) * w.k + p]) * scale;
      }
      if (bias != nullptr) acc += static_cast<double>(__half2float((*bias)[j]));
      ref[static_cast<size_t>(r) * cols.size() + ci] = acc;
      if (comparable(acc)) {
        sum_squares += acc * acc;
        ++compared;
      }
    }
  }
  const double rms =
      compared == 0 ? 0.0
                    : std::sqrt(sum_squares / static_cast<double>(compared));
  size_t bad = 0;
  double worst = 0.0;
  for (int r = 0; r < m; ++r) {
    for (size_t ci = 0; ci < cols.size(); ++ci) {
      const double want = ref[static_cast<size_t>(r) * cols.size() + ci];
      if (!comparable(want)) continue;
      const double got = static_cast<double>(
          __half2float(out[static_cast<size_t>(r) * w.n + cols[ci]]));
      const double bound =
          kAccumulationMargin *
          (kHalfUlpFp16 * std::fabs(want) + kAccumulationFloor * rms);
      const double error = std::fabs(got - want);
      // A NaN where the reference is finite counts as an unbounded error.
      const double ratio = std::isnan(error) ? HUGE_VAL : error / bound;
      worst = std::max(worst, ratio);
      if (!(ratio <= 1.0)) ++bad;
    }
  }
  EXPECT(compared > 0, "%s: no comparable output sampled", label);
  EXPECT(bad == 0,
         "%s: %zu sampled outputs off the f64 reference (worst %.2f of the "
         "bound, rms %.3e)",
         label, bad, worst, rms);
  std::printf(
      "[%s] %-46s %zu outputs vs f64, worst %.2f of the bound (%zu at an edge "
      "scale skipped)\n",
      bad == 0 ? " OK " : "FAIL", label, compared, worst,
      ref.size() - compared);
}

// ---------------------------------------------------------------------------
// T1: every E8M0 value
// ---------------------------------------------------------------------------

void test_all_exponents(const Ctx& c) {
  // 256 16-row tiles: a weight the tensor-core GEMM serves on Turing too, so
  // each value meets all 16 rows of a tile.
  constexpr int kN = 4096, kK = 64;
  Weight w;
  w.n = kN;
  w.k = kK;
  w.codes.resize(static_cast<size_t>(kN) * kK);
  fill_codes(w.codes, 5);
  w.e8m0.resize(static_cast<size_t>(kN) * (kK / kBlockK));
  for (int j = 0; j < kN; ++j) {
    const int e = (j + j / 256) % 256;
    w.e8m0[static_cast<size_t>(j) * 2] = static_cast<uint8_t>(e);
    w.e8m0[static_cast<size_t>(j) * 2 + 1] = static_cast<uint8_t>(255 - e);
  }
  w.fp32.resize(w.e8m0.size());
  for (size_t i = 0; i < w.e8m0.size(); ++i)
    w.fp32[i] = e8m0_to_f32_host(w.e8m0[i]);
  w.d_codes = make_dev(c, w.codes);
  upload_scales(c, w, 0);
  DevBuf ws(c.sess, 8u << 20);
  for (int m : {1, 2, 8, 16, 64}) {
    const auto input = random_half(static_cast<size_t>(m) * kK, 17 + m);
    DevBuf d_in = make_dev(c, input);
    GemmArgs a;
    a.m = m;
    a.input = &d_in;
    a.workspace = (m > 16) ? &ws : nullptr;
    const std::string label = "all 256 exponents M=" + std::to_string(m);
    check_equal(c, w, a, label.c_str());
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
  // 8192]; dense MLP gate_up [2 * 12288, 4096], down [4096, 12288]; the halves
  // of the KDA pair under two-way tensor parallelism.
  const Shape shapes[] = {
      {"lm_head", 154880, 4096},        {"kda_qkv", 3 * 8192, 4096},
      {"kda_qkv half", 3 * 4096, 4096}, {"kda_o", 4096, 8192},
      {"kda_o half", 4096, 4096},       {"mlp_gate_up", 24576, 4096},
      {"mlp_down", 4096, 12288}};
  DevBuf ws(c.sess, 64u << 20);
  uint64_t seed = 1000;
  for (const Shape& s : shapes) {
    const Weight w = make_weight(c, s.n, s.k, seed += 7);
    const auto bias = random_half(s.n, seed + 3);
    DevBuf d_bias = make_dev(c, bias);
    for (int m : {1, 2, 6, 7, 8, 9, 16, 17, 64, 256}) {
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
          const auto out = check_equal(c, w, a, label.c_str());
          if (with_ws == 0 && with_bias == 1 &&
              (m == 1 || m == 2 || m == 7 || m == 16)) {
            check_reference(w, m, input, &bias, out, label.c_str());
          }
          if (with_ws == 1 && with_bias == 0 && (m == 17 || m == 64)) {
            check_reference(w, m, input, nullptr, out, label.c_str());
          }
        }
      }
    }
  }
  // Misaligned weight pointer: the scalar GEMV and scalar dequant kernels.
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
    const auto out = check_equal(c, w, a, label.c_str());
    check_reference(w, m, input, nullptr, out, label.c_str());
  }
}

// ---------------------------------------------------------------------------
// T3: edges of the tensor-core GEMM
// ---------------------------------------------------------------------------

void test_edges(const Ctx& c) {
  // On Turing the GEMM serves N from 2305 (72 SMs) at every K, and small N from
  // K 2048 on; on Volta every size.
  const Shape shapes[] = {{"one output", 1, 2048},
                          {"N 7", 7, 4096},
                          {"N 17, K off the step", 17, 4000},
                          {"N 1001, K off the step", 1001, 4128},
                          {"one K block", 2311, 32},
                          {"half a K step", 2311, 64},
                          {"K 96", 2311, 96},
                          {"one K step", 4097, 128},
                          {"K 1056", 2320, 1056},
                          {"full waves of 80 SMs", 5113, 2048},
                          {"full waves, K off the step", 5113, 2080}};
  uint64_t seed = 9000;
  for (const Shape& s : shapes) {
    const Weight w = make_weight(c, s.n, s.k, seed += 7);
    const auto bias = random_half(s.n, seed + 3);
    DevBuf d_bias = make_dev(c, bias);
    for (int m : {2, 3, 8, 9, 15, 16, 17}) {
      const auto input =
          random_half(static_cast<size_t>(m) * s.k, seed + 11 + m);
      DevBuf d_in = make_dev(c, input);
      GemmArgs a;
      a.m = m;
      a.input = &d_in;
      a.bias = (m & 1) ? &d_bias : nullptr;
      const std::string label = std::string(s.name) + " M=" + std::to_string(m);
      const auto out = check_equal(c, w, a, label.c_str());
      check_reference(w, m, input, (m & 1) ? &bias : nullptr, out,
                      label.c_str());
    }
  }
  // Whole K steps whose four scales of a row do not share an aligned word
  // (byte scales) or 16-byte vector (FP32 scales).
  for (size_t pad = 1; pad < 4; ++pad) {
    const Weight w = make_weight(c, 2320, 2048, seed += 7, 0, pad);
    for (int m : {2, 16}) {
      const auto input = random_half(static_cast<size_t>(m) * w.k, seed + m);
      DevBuf d_in = make_dev(c, input);
      GemmArgs a;
      a.m = m;
      a.input = &d_in;
      a.scale_pad = pad;
      const std::string label = "scales " + std::to_string(pad) +
                                " off a word M=" + std::to_string(m);
      const auto out = check_equal(c, w, a, label.c_str());
      check_reference(w, m, input, nullptr, out, label.c_str());
    }
  }
  // An input off a 16-byte boundary: the CUDA-core GEMV.
  constexpr size_t kInputPad = 4;
  const Weight w = make_weight(c, 4096, 2048, seed += 7);
  for (int m : {2, 9, 16}) {
    const auto input = random_half(static_cast<size_t>(m) * w.k, seed + m);
    std::vector<__half> shifted(kInputPad, __float2half_rn(0.0f));
    shifted.insert(shifted.end(), input.begin(), input.end());
    DevBuf d_in = make_dev(c, shifted);
    GemmArgs a;
    a.m = m;
    a.input = &d_in;
    a.input_pad = kInputPad;
    const std::string label = "input off 16 bytes M=" + std::to_string(m);
    const auto out = check_equal(c, w, a, label.c_str());
    check_reference(w, m, input, nullptr, out, label.c_str());
  }
}

// ---------------------------------------------------------------------------
// T4: a row does not depend on the rows it is called with
// ---------------------------------------------------------------------------

// The rows of an M = 16 call against calls of their first and of their last M
// rows, for every M from 2 to 15, and against the first rows of calls of 17 and
// 35 rows. The CUDA-core GEMV sums the K products in another order than the
// tensor-core GEMM: where the latter serves the weight, some outputs of the
// M = 16 call differ from the same call on the GEMV, and nowhere else.
void test_row_invariance(const Ctx& c) {
  constexpr int kRows = 16;
  constexpr size_t kGemvCodesPad = 8;
  const Shape shapes[] = {{"kda_qkv half", 3 * 4096, 4096},
                          {"kda_o half", 4096, 4096},
                          {"kda_o quarter", 2048, 4096},
                          {"full waves of 80 SMs", 5113, 2048},
                          {"N 1001, K off the step", 1001, 4128},
                          // 73 and 128 tiles of 16 rows: between one and two
                          // per SM of 72, on the tensor cores from K 2048 on.
                          {"N 1153, one tile past 72 SMs", 1153, 2048},
                          {"N 2048, K 2048", 2048, 2048},
                          {"N 2048, K 1920 (below K 2048)", 2048, 1920}};
  uint64_t seed = 7000;
  for (const Shape& s : shapes) {
    const Weight w = make_weight(c, s.n, s.k, seed += 7);
    const auto input = random_half(static_cast<size_t>(kRows) * s.k, seed + 11);
    DevBuf d_all = make_dev(c, input);
    GemmArgs a;
    a.m = kRows;
    a.input = &d_all;
    const auto all = run_guarded(c, w, true, a, s.name);
    size_t diff = 0, compared = 0;
    for (int m = 2; m < kRows; ++m) {
      for (const int first : {0, kRows - m}) {
        const auto begin = input.begin() + static_cast<size_t>(first) * s.k;
        DevBuf d_in = make_dev(
            c,
            std::vector<__half>(begin, begin + static_cast<size_t>(m) * s.k));
        a.m = m;
        a.input = &d_in;
        const auto part = run_guarded(c, w, true, a, s.name);
        const __half* want = &all[static_cast<size_t>(first) * s.n];
        for (size_t i = 0; i < part.size(); ++i) {
          diff += std::memcmp(&part[i], &want[i], sizeof(__half)) != 0;
        }
        compared += part.size();
      }
    }
    for (const int m : {17, 35}) {
      std::vector<__half> rows = random_half(
          static_cast<size_t>(m) * s.k, seed + 13 + static_cast<uint64_t>(m));
      std::copy(input.begin(), input.end(), rows.begin());
      DevBuf d_in = make_dev(c, rows);
      a.m = m;
      a.input = &d_in;
      const auto more = run_guarded(c, w, true, a, s.name);
      for (size_t i = 0; i < all.size(); ++i) {
        diff += std::memcmp(&more[i], &all[i], sizeof(__half)) != 0;
      }
      compared += all.size();
    }
    EXPECT(diff == 0, "%s: %zu of %zu outputs depend on the call", s.name, diff,
           compared);
    std::printf("[%s] %-46s %zu outputs the same at M = 2..16, 17, 35\n",
                diff == 0 ? " OK " : "FAIL", s.name, compared);

    // The same call on codes 8 bytes behind a 16-byte boundary, which the
    // tensor cores refuse and the vectorised GEMV reads as the aligned codes.
    const Weight behind = make_weight(c, s.n, s.k, seed, kGemvCodesPad);
    a.m = kRows;
    a.input = &d_all;
    a.code_pad = kGemvCodesPad;
    const auto gemv = run_guarded(c, behind, true, a, s.name);
    size_t other_order = 0;
    for (size_t i = 0; i < all.size(); ++i) {
      other_order += std::memcmp(&gemv[i], &all[i], sizeof(__half)) != 0;
    }
    const bool tensor_cores = fp8_tc_sizes_served(2, s.k, kBlockK) &&
                              fp8_tc_weight_served(s.n, s.k, c.sm_count);
    const bool routed = tensor_cores == (other_order != 0);
    EXPECT(routed, "%s: the rule gives %s, %zu outputs differ from the GEMV",
           s.name, tensor_cores ? "the tensor cores" : "the GEMV", other_order);
    std::printf("[%s] %-46s %s: %zu of %zu outputs differ from the GEMV\n",
                routed ? " OK " : "FAIL", s.name,
                tensor_cores ? "tensor cores" : "GEMV", other_order,
                all.size());
  }
}

// ---------------------------------------------------------------------------
// T5: argument checks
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
  c.sm_count = info.sm_count;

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
    test_edges(c);
    test_row_invariance(c);
    test_arguments(c);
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
