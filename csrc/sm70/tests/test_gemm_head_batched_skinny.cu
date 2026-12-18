// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — skinny head-batched FP16 GEMM (SM70/SM75 real silicon).
//
// onecat_gemm_fp16_head_batched_skinny against the cuBLAS strided-batched op and a double
// precision host reference, for the two absorbed MLA projections of GLM-5.3 (64 heads, 256 x 512
// and 512 x 256) and two more shapes, over every row count the device's kernel covers; the rule
// of `..._skinny_supported`; no write past the last row.
// `test_gemm_head_batched_skinny --bench` prints microseconds per call of both paths.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT(cond, ...)                                          \
  do {                                                             \
    if (!(cond)) {                                                 \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);  \
      std::fprintf(stderr, __VA_ARGS__);                           \
      std::fprintf(stderr, "\n");                                  \
      ++g_failures;                                                \
    }                                                              \
  } while (0)

#define MUST_OK(expr)                                                                  \
  do {                                                                                 \
    const OnecatStatus _st = (expr);                                                   \
    if (_st != ONECAT_OK) {                                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n", __FILE__,       \
                   __LINE__, #expr, static_cast<int>(_st), onecat_last_error());       \
      std::exit(2);                                                                    \
    }                                                                                  \
  } while (0)

struct Ctx {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
};

struct DevBuf {
  void* ptr = nullptr;
  explicit DevBuf(OnecatSession sess, size_t bytes) : sess_(sess) {
    MUST_OK(onecat_vram_alloc(sess, bytes, &ptr));
  }
  ~DevBuf() { onecat_vram_free(sess_, ptr); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

 private:
  OnecatSession sess_;
};

template <typename T>
void upload(const Ctx& c, void* dst, const std::vector<T>& src) {
  MUST_OK(onecat_memcpy_h2d_async(dst, src.data(), src.size() * sizeof(T), c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
}

template <typename T>
std::vector<T> download(const Ctx& c, const void* src, size_t count) {
  std::vector<T> out(count);
  MUST_OK(onecat_memcpy_d2h_async(out.data(), src, count * sizeof(T), c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
  return out;
}

struct Shape {
  const char* name;
  int heads, k, n;
};

// The two MLA projections of GLM-5.3-Flash (W_UK_T: nope 256 -> latent 512, W_UV: latent 512 ->
// value 256) and shapes with other head counts and extents that both kernels cover.
const Shape kShapes[] = {{"uk 64x256x512", 64, 256, 512},
                         {"uv 64x512x256", 64, 512, 256},
                         {"12x256x512", 12, 256, 512},
                         {"5x128x256", 5, 128, 256}};

OnecatGemmFp16HeadBatchedDesc make_desc(const Shape& s, int m, const void* x, const void* w,
                                        void* out) {
  OnecatGemmFp16HeadBatchedDesc d{};
  d.x = x;
  d.w = w;
  d.out = out;
  d.m = m;
  d.heads = s.heads;
  d.k = s.k;
  d.n = s.n;
  return d;
}

bool supported(const Ctx& c, const OnecatGemmFp16HeadBatchedDesc& d) {
  bool ok = false;
  MUST_OK(onecat_gemm_fp16_head_batched_skinny_supported(c.sess, &d, &ok));
  return ok;
}

// Weights like a trained matrix (scale 1/sqrt(k)) and activations of order one.
std::vector<__half> random_halves(std::mt19937_64& rng, size_t count, float sigma) {
  std::normal_distribution<float> gauss(0.0f, sigma);
  std::vector<__half> v(count);
  for (auto& h : v) h = __float2half_rn(gauss(rng));
  return v;
}

struct Errors {
  double rel_rms = 0.0;      // sqrt(sum (a - ref)^2 / sum ref^2)
  double max_abs = 0.0;      // max |a - ref|
  double identical = 0.0;    // fraction of elements bit-equal to the other path (filled by caller)
};

Errors compare(const std::vector<__half>& got, const std::vector<double>& ref) {
  double num = 0.0, den = 0.0, worst = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(__half2float(got[i])) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
    worst = std::max(worst, std::fabs(d));
  }
  Errors e;
  e.rel_rms = std::sqrt(num / den);
  e.max_abs = worst;
  return e;
}

std::vector<double> host_reference(const std::vector<__half>& x, const std::vector<__half>& w,
                                   const Shape& s, int m) {
  std::vector<double> ref(static_cast<size_t>(m) * s.heads * s.n, 0.0);
  for (int t = 0; t < m; ++t)
    for (int h = 0; h < s.heads; ++h) {
      double* dst = &ref[(static_cast<size_t>(t) * s.heads + h) * s.n];
      const __half* xv = &x[(static_cast<size_t>(t) * s.heads + h) * s.k];
      const __half* wh = &w[static_cast<size_t>(h) * s.k * s.n];
      for (int i = 0; i < s.k; ++i) {
        const double xi = __half2float(xv[i]);
        for (int j = 0; j < s.n; ++j) dst[j] += xi * __half2float(wh[static_cast<size_t>(i) * s.n + j]);
      }
    }
  return ref;
}

void check_shape(const Ctx& c, const Shape& s, int m, std::mt19937_64& rng) {
  const float sigma_w = 1.0f / std::sqrt(static_cast<float>(s.k));
  const std::vector<__half> x = random_halves(rng, static_cast<size_t>(m) * s.heads * s.k, 1.0f);
  const std::vector<__half> w = random_halves(rng, static_cast<size_t>(s.heads) * s.k * s.n, sigma_w);
  const size_t out_elems = static_cast<size_t>(m) * s.heads * s.n;
  constexpr size_t kGuardElems = 4096;  // poisoned halves behind the output

  DevBuf dx(c.sess, x.size() * 2), dw(c.sess, w.size() * 2);
  DevBuf dcublas(c.sess, out_elems * 2), dskinny(c.sess, (out_elems + kGuardElems) * 2);
  upload(c, dx.ptr, x);
  upload(c, dw.ptr, w);
  upload(c, dskinny.ptr, std::vector<uint16_t>(out_elems + kGuardElems, 0x7e00));

  const OnecatGemmFp16HeadBatchedDesc cublas = make_desc(s, m, dx.ptr, dw.ptr, dcublas.ptr);
  const OnecatGemmFp16HeadBatchedDesc skinny = make_desc(s, m, dx.ptr, dw.ptr, dskinny.ptr);
  MUST_OK(onecat_gemm_fp16_head_batched(c.sess, &cublas, c.stream));
  MUST_OK(onecat_gemm_fp16_head_batched_skinny(c.sess, &skinny, c.stream));
  MUST_OK(onecat_stream_sync(c.stream));

  const std::vector<double> ref = host_reference(x, w, s, m);
  const std::vector<__half> got_cublas = download<__half>(c, dcublas.ptr, out_elems);
  const std::vector<__half> got_all = download<__half>(c, dskinny.ptr, out_elems + kGuardElems);
  const std::vector<__half> got_skinny(got_all.begin(), got_all.begin() + out_elems);
  const Errors e_cublas = compare(got_cublas, ref);
  Errors e_skinny = compare(got_skinny, ref);
  size_t same = 0;
  double worst_between = 0.0;
  for (size_t i = 0; i < out_elems; ++i) {
    uint16_t a, b;
    std::memcpy(&a, &got_cublas[i], 2);
    std::memcpy(&b, &got_skinny[i], 2);
    same += (a == b);
    worst_between = std::max(
        worst_between, std::fabs(static_cast<double>(__half2float(got_cublas[i])) -
                                 static_cast<double>(__half2float(got_skinny[i]))));
  }
  e_skinny.identical = static_cast<double>(same) / static_cast<double>(out_elems);
  std::printf("[ERR] %-14s m=%2d  rel RMS vs fp64: skinny %.3e  cuBLAS %.3e | bit-identical to cuBLAS %6.2f %% | max |skinny - cuBLAS| %.3e\n",
              s.name, m, e_skinny.rel_rms, e_cublas.rel_rms, 100.0 * e_skinny.identical, worst_between);

  // One rounding to FP16 (relative 2^-11) on an FP32-accumulated sum: the skinny result may not
  // be worse than cuBLAS' beyond the other summation order.
  EXPECT(e_skinny.rel_rms <= 1.25 * e_cublas.rel_rms + 1e-6,
         "%s m=%d: skinny rel RMS %.3e vs cuBLAS %.3e", s.name, m, e_skinny.rel_rms,
         e_cublas.rel_rms);
  EXPECT(e_skinny.rel_rms < 4e-4, "%s m=%d: skinny rel RMS %.3e", s.name, m, e_skinny.rel_rms);
  for (size_t i = out_elems; i < out_elems + kGuardElems; ++i) {
    uint16_t bits;
    std::memcpy(&bits, &got_all[i], 2);
    if (bits != 0x7e00) {
      EXPECT(false, "%s m=%d: write past the last row at element %zu", s.name, m, i - out_elems);
      break;
    }
  }
}

void test_numerics(const Ctx& c, int sm) {
  std::mt19937_64 rng(0x5eed1234);
  for (const Shape& s : kShapes) {
    int covered = 0;
    for (int m = 1; m <= 40; ++m) {
      const OnecatGemmFp16HeadBatchedDesc probe = make_desc(s, m, nullptr, nullptr, nullptr);
      if (!supported(c, probe)) continue;
      ++covered;
      check_shape(c, s, m, rng);
    }
    EXPECT(covered > 0, "%s: no row count in the skinny range of SM%d", s.name, sm);
  }
}

// The rule: rows outside the range or an n, k off the tile go to cuBLAS; calling the skinny op
// there is an error, not a reroute.
void test_rule(const Ctx& c) {
  const Shape& uk = kShapes[0];
  DevBuf x(c.sess, 4096), w(c.sess, 4096), out(c.sess, 4096);
  OnecatGemmFp16HeadBatchedDesc d = make_desc(uk, 2, x.ptr, w.ptr, out.ptr);
  d.m = 0;
  EXPECT(!supported(c, d), "m=0 must not be skinny");
  d.m = 4096;
  EXPECT(!supported(c, d), "m=4096 must not be skinny");
  EXPECT(onecat_gemm_fp16_head_batched_skinny(c.sess, &d, c.stream) == ONECAT_ERR_INVALID_ARG,
         "skinny op accepted m=4096");
  d.m = 4;
  d.n = 500;
  EXPECT(!supported(c, d), "n=500 must not be skinny");
  d.n = uk.n;
  d.k = 100;
  EXPECT(!supported(c, d), "k=100 must not be skinny");
  d.k = uk.k;
  EXPECT(supported(c, d), "m=4 uk must be skinny");
  // Each operand on its own: a pointer 2 bytes off a 16-byte boundary is an error.
  const auto rejected = [&](const OnecatGemmFp16HeadBatchedDesc& desc) {
    return onecat_gemm_fp16_head_batched_skinny(c.sess, &desc, c.stream) == ONECAT_ERR_INVALID_ARG;
  };
  OnecatGemmFp16HeadBatchedDesc off = d;
  off.x = static_cast<const char*>(x.ptr) + 2;
  EXPECT(rejected(off), "skinny op accepted a misaligned x");
  off = d;
  off.w = static_cast<const char*>(w.ptr) + 2;
  EXPECT(rejected(off), "skinny op accepted a misaligned w");
  off = d;
  off.out = static_cast<char*>(out.ptr) + 2;
  EXPECT(rejected(off), "skinny op accepted a misaligned out");
  // An empty product is a no-op of the cuBLAS entry whatever else the desc holds; the path rule
  // must not turn it into an error (the dispatcher asks the rule first).
  const OnecatGemmFp16HeadBatchedDesc empty{};
  bool skinny = true;
  EXPECT(onecat_gemm_fp16_head_batched_skinny_supported(c.sess, &empty, &skinny) == ONECAT_OK &&
             !skinny,
         "supported() of an all-zero desc (m = 0) must be OK and false");
  EXPECT(onecat_gemm_fp16_head_batched(c.sess, &empty, c.stream) == ONECAT_OK,
         "cuBLAS entry of an all-zero desc (m = 0) must be OK");
  onecat_stream_sync(c.stream);
}

// ---------------------------------------------------------------------------
// Microbenchmark: both paths in a CUDA graph of back-to-back calls over distinct weight sets, so
// every call streams its weights from DRAM (launch gaps and L2 hits do not count).
// ---------------------------------------------------------------------------

constexpr int kWeightSets = 8;
constexpr int kCallsPerGraph = 32;
constexpr int kReplays = 20;

struct BenchBuffers {
  Shape shape;
  std::vector<DevBuf*> weights;
  DevBuf* x = nullptr;
  DevBuf* out = nullptr;
};

double graph_us(const Ctx& c, OnecatGraphCache cache, uint64_t key, OnecatEvent a,
                OnecatEvent b) {
  for (int i = 0; i < 3; ++i) MUST_OK(onecat_graph_launch(cache, key, c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
  MUST_OK(onecat_event_record(a, c.stream));
  for (int i = 0; i < kReplays; ++i) MUST_OK(onecat_graph_launch(cache, key, c.stream));
  MUST_OK(onecat_event_record(b, c.stream));
  MUST_OK(onecat_event_sync(b));
  float us = 0.0f;
  MUST_OK(onecat_event_elapsed_us(a, b, &us));
  return static_cast<double>(us) / (kReplays * kCallsPerGraph);
}

double time_path(const Ctx& c, const BenchBuffers& bb, int m, bool skinny, uint64_t key) {
  OnecatGraphCache cache = nullptr;
  OnecatEvent a = nullptr, b = nullptr;
  MUST_OK(onecat_graph_cache_create(c.sess, &cache));
  MUST_OK(onecat_event_create(c.sess, true, &a));
  MUST_OK(onecat_event_create(c.sess, true, &b));
  // Warm up outside the capture.
  const auto launch = [&](int call) {
    const OnecatGemmFp16HeadBatchedDesc d =
        make_desc(bb.shape, m, bb.x->ptr, bb.weights[call % kWeightSets]->ptr, bb.out->ptr);
    MUST_OK(skinny ? onecat_gemm_fp16_head_batched_skinny(c.sess, &d, c.stream)
                   : onecat_gemm_fp16_head_batched(c.sess, &d, c.stream));
  };
  for (int i = 0; i < kCallsPerGraph; ++i) launch(i);
  MUST_OK(onecat_stream_sync(c.stream));
  MUST_OK(onecat_graph_begin_capture(cache, c.stream));
  for (int i = 0; i < kCallsPerGraph; ++i) launch(i);
  MUST_OK(onecat_graph_end_capture(cache, key, c.stream));
  const double us = graph_us(c, cache, key, a, b);
  onecat_event_destroy(a);
  onecat_event_destroy(b);
  onecat_graph_cache_destroy(cache);
  return us;
}

void bench(const Ctx& c) {
  constexpr int kPairs = 5;
  std::mt19937_64 rng(7);
  for (const Shape& s : {kShapes[0], kShapes[1]}) {
    BenchBuffers bb;
    bb.shape = s;
    const size_t w_elems = static_cast<size_t>(s.heads) * s.k * s.n;
    const std::vector<__half> w = random_halves(rng, w_elems, 1.0f / std::sqrt(static_cast<float>(s.k)));
    for (int i = 0; i < kWeightSets; ++i) {
      bb.weights.push_back(new DevBuf(c.sess, w_elems * 2));
      upload(c, bb.weights.back()->ptr, w);
    }
    constexpr int kMaxRows = 64;
    const std::vector<__half> x = random_halves(rng, static_cast<size_t>(kMaxRows) * s.heads * s.k, 1.0f);
    bb.x = new DevBuf(c.sess, x.size() * 2);
    upload(c, bb.x->ptr, x);
    bb.out = new DevBuf(c.sess, static_cast<size_t>(kMaxRows) * s.heads * s.n * 2);
    std::printf("[BENCH] %s: us per call (less is better), %d alternating pairs, weight bytes %.1f MB\n",
                s.name, kPairs, w_elems * 2 / 1e6);
    for (int m : {1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 64}) {
      const OnecatGemmFp16HeadBatchedDesc probe = make_desc(s, m, nullptr, nullptr, nullptr);
      const bool skinny_ok = supported(c, probe);
      double cublas_sum = 0.0, skinny_sum = 0.0;
      std::printf("[BENCH] %s m=%2d:", s.name, m);
      for (int p = 0; p < kPairs; ++p) {
        const double tc = time_path(c, bb, m, false, 100 + 2 * p);
        cublas_sum += tc;
        if (skinny_ok) {
          const double ts = time_path(c, bb, m, true, 101 + 2 * p);
          skinny_sum += ts;
          std::printf("  [cuBLAS %6.2f skinny %6.2f]", tc, ts);
        } else {
          std::printf("  [cuBLAS %6.2f]", tc);
        }
      }
      if (skinny_ok) {
        std::printf("  mean cuBLAS %6.2f  skinny %6.2f  (%+.1f %%)\n", cublas_sum / kPairs,
                    skinny_sum / kPairs, 100.0 * (skinny_sum / cublas_sum - 1.0));
      } else {
        std::printf("  mean cuBLAS %6.2f  skinny n/a\n", cublas_sum / kPairs);
      }
    }
    for (DevBuf* b : bb.weights) delete b;
    delete bb.x;
    delete bb.out;
  }
}

}  // namespace

int main(int argc, char** argv) {
  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) != ONECAT_OK) {
    std::fprintf(stderr, "no CUDA device: %s\n", onecat_last_error());
    return 1;
  }
  std::printf("Device 0: %s (SM%d%d)\n", info.name, info.sm_major, info.sm_minor);
  Ctx c;
  MUST_OK(onecat_session_create(0, &c.sess));
  c.stream = onecat_session_compute_stream(c.sess);
  if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
    bench(c);
  } else {
    test_rule(c);
    test_numerics(c, info.sm_major * 10 + info.sm_minor);
  }
  onecat_session_sync(c.sess);
  onecat_session_destroy(c.sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "test_gemm_head_batched_skinny: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_gemm_head_batched_skinny: PASS\n");
  return 0;
}
