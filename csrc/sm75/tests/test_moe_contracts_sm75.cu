// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — SM75 MoE ABI contracts against FP64 host references.
//   test_moe_contracts_sm75 [glm]     (no argument: all groups)

#include "onecat/ops_gemm.h"
#include "onecat/ops_moe.h"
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
#include <vector>

#define CHECK_OK(expr)                                                  \
  do {                                                                  \
    OnecatStatus _st = (expr);                                          \
    if (_st != ONECAT_OK) {                                             \
      std::fprintf(stderr, "FAIL %s:%d: %s -> %d (%s)\n", __FILE__,     \
                   __LINE__, #expr, int(_st), onecat_last_error());     \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)

#define CHECK_CUDA(expr)                                            \
  do {                                                              \
    cudaError_t _e = (expr);                                        \
    if (_e != cudaSuccess) {                                        \
      std::fprintf(stderr, "CUDA FAIL %s:%d: %s -> %s\n", __FILE__, \
                   __LINE__, #expr, cudaGetErrorString(_e));        \
      std::exit(1);                                                 \
    }                                                               \
  } while (0)

namespace {

int g_failed = 0;
int g_passed = 0;
std::mt19937 g_rng(20261227u);
OnecatSession g_sess = nullptr;
OnecatStream g_stream = nullptr;

void report(const char* name, bool ok, const char* detail) {
  std::printf("[%s] %s %s\n", ok ? "ok" : "FAIL", name, detail);
  (ok ? g_passed : g_failed) += 1;
}

void sync() { CHECK_OK(onecat_stream_sync(g_stream)); }

template <typename T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  explicit Dev(size_t count) : n(count) {
    CHECK_CUDA(cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T)));
  }
  explicit Dev(const std::vector<T>& h) : Dev(h.size()) { put(h); }
  ~Dev() { cudaFree(p); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  void put(const std::vector<T>& h) {
    sync();
    CHECK_CUDA(cudaMemcpy(p, h.data(), h.size() * sizeof(T),
                          cudaMemcpyHostToDevice));
    // A pageable upload may return before the DMA has landed, and the kernels
    // under test run on their own stream.
    CHECK_CUDA(cudaDeviceSynchronize());
  }
  std::vector<T> get() {
    sync();
    std::vector<T> h(n);
    CHECK_CUDA(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
};

int rand_int(int lo, int hi) {
  return std::uniform_int_distribution<int>(lo, hi)(g_rng);
}

std::vector<half> random_half(size_t n, float sigma) {
  std::normal_distribution<float> d(0.0f, sigma);
  std::vector<half> v(n);
  for (auto& x : v) x = __float2half(d(g_rng));
  return v;
}

double e2m1(int nibble) {
  static const double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
  return (nibble & 8) ? -kMag[nibble & 7] : kMag[nibble & 7];
}

// Raw MXFP4 expert pack [E, N, K]: low nibble first, one UE8M0 byte per 32.
struct Mxfp4 {
  int E, N, K;
  std::vector<uint8_t> codes, scales;
  Mxfp4(int e, int n, int k)
      : E(e), N(n), K(k), codes(size_t(e) * n * (k / 2)),
        scales(size_t(e) * n * (k / 32)) {
    for (auto& c : codes) c = static_cast<uint8_t>(rand_int(0, 255));
    for (auto& s : scales) s = static_cast<uint8_t>(rand_int(121, 123));
  }
  double at(int e, int n, int k) const {
    const size_t row = size_t(e) * N + n;
    const uint8_t c = codes[row * (K / 2) + k / 2];
    const uint8_t s = scales[row * (K / 32) + k / 32];
    return e2m1((k & 1) ? (c >> 4) : (c & 15)) * std::ldexp(1.0, int(s) - 127);
  }
};

// Device copy of a pack after the backend's in-place QPN prepack.
struct Prepacked {
  Dev<uint8_t> codes, scales;
  Dev<float> gscales;
  Prepacked(const Mxfp4& w)
      : codes(w.codes), scales(w.scales), gscales(size_t(w.E)) {
    Dev<uint8_t> ws(size_t(w.N) * w.K);
    OnecatMoeMxfp4PrepackDesc d{};
    d.codes_inout = codes.p;
    d.scales_inout = scales.p;
    d.gscales_out = gscales.p;
    d.workspace = ws.p;
    d.workspace_bytes = ws.n;
    d.num_experts = w.E;
    d.n_rows = w.N;
    d.k_cols = w.K;
    CHECK_OK(onecat_moe_mxfp4_qpn_prepack(g_sess, &d, g_stream));
    sync();
  }
};

struct Ref {
  std::vector<double> val, mag;
  explicit Ref(size_t n) : val(n, 0.0), mag(n, 0.0) {}
  void add(size_t i, double term) {
    val[i] += term;
    mag[i] += std::fabs(term);
  }
};

// Activations are stored as FP16 inside the kernels, hence a bound relative to
// the sum of the absolute terms.
void compare(const char* name, const std::vector<float>& got, const Ref& ref) {
  double worst = 0.0;
  size_t at = 0;
  for (size_t i = 0; i < ref.val.size(); ++i) {
    const double err =
        std::fabs(double(got[i]) - ref.val[i]) / (2e-3 * ref.mag[i] + 1e-5);
    if (!(err <= worst)) {
      worst = std::isfinite(double(got[i])) ? err : 1e30;
      at = i;
    }
  }
  char msg[128];
  std::snprintf(msg, sizeof(msg), "err/bound=%.3g (i=%zu got=%g ref=%g)", worst,
                at, double(got[at]), ref.val[at]);
  report(name, worst <= 1.0, msg);
}

double silu_swiglu(double g, double u, double limit) {
  if (limit > 0.0) {
    g = std::min(g, limit);
    u = std::max(-limit, std::min(u, limit));
  }
  return g / (1.0 + std::exp(-g)) * u;
}

// Routed MXFP4 experts in FP64: out[m][h] += sum_k wt * (silu(W1 x) W3 x) W2.
void routed_ref(Ref* ref, const std::vector<half>& x, const Mxfp4& w13,
                const Mxfp4& w2, const std::vector<int32_t>& ids,
                const std::vector<float>& wts, int M, int top_k, double limit) {
  const int H = w2.N, I = w2.K;
  std::vector<double> act(I);
  std::vector<double> xv(H);
  // Decode each expert once.
  std::vector<std::vector<float>> d13(w13.E), d2(w2.E);
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < H; ++k) xv[k] = __half2float(x[size_t(m) * H + k]);
    for (int ki = 0; ki < top_k; ++ki) {
      const int e = ids[size_t(m) * top_k + ki];
      const float wt = wts[size_t(m) * top_k + ki];
      if (d13[e].empty()) {
        d13[e].resize(size_t(2 * I) * H);
        d2[e].resize(size_t(H) * I);
        for (int n = 0; n < 2 * I; ++n)
          for (int k = 0; k < H; ++k)
            d13[e][size_t(n) * H + k] = float(w13.at(e, n, k));
        for (int n = 0; n < H; ++n)
          for (int k = 0; k < I; ++k)
            d2[e][size_t(n) * I + k] = float(w2.at(e, n, k));
      }
      for (int i = 0; i < I; ++i) {
        const float* wg = &d13[e][size_t(i) * H];
        const float* wu = &d13[e][size_t(i + I) * H];
        double g = 0.0, u = 0.0;
        for (int k = 0; k < H; ++k) {
          g += wg[k] * xv[k];
          u += wu[k] * xv[k];
        }
        act[i] = silu_swiglu(g, u, limit);
      }
      for (int h = 0; h < H; ++h) {
        const float* w = &d2[e][size_t(h) * I];
        double s = 0.0, a = 0.0;
        for (int i = 0; i < I; ++i) {
          s += act[i] * w[i];
          a += std::fabs(act[i] * w[i]);
        }
        ref->val[size_t(m) * H + h] += wt * s;
        ref->mag[size_t(m) * H + h] += std::fabs(wt) * a;
      }
    }
  }
}

struct Route {
  std::vector<int32_t> ids;
  std::vector<float> wts;
  Route(int M, int top_k, int E) : ids(size_t(M) * top_k), wts(ids.size()) {
    std::vector<int32_t> all(E);
    for (int e = 0; e < E; ++e) all[e] = e;
    for (int m = 0; m < M; ++m) {
      std::shuffle(all.begin(), all.end(), g_rng);
      for (int k = 0; k < top_k; ++k) {
        ids[size_t(m) * top_k + k] = all[k];
        wts[size_t(m) * top_k + k] = rand_int(1, 16) / 32.0f;
      }
    }
  }
};

// ---------------------------------------------------------------------------
// GLM loader and decode path on SM75 (QPN experts, FP32 accumulator).
// ---------------------------------------------------------------------------
void group_glm() {
  // The accumulator epilogue: odd sizes and unaligned pointers, source zeroed.
  for (int numel : {1, 3, 255, 4097, 6144 * 5 + 2}) {
    for (int off : {0, 1}) {
      std::vector<float> src(size_t(numel) + 2 + off);
      for (auto& v : src) v = float(rand_int(-100000, 100000)) / 97.0f;
      Dev<float> d_src(src);
      Dev<half> d_dst(std::vector<half>(src.size(), __float2half(-7.0f)));
      const OnecatStatus st = onecat_moe_f32_to_f16_zero(
          d_src.p + off, d_dst.p + off, numel, g_stream);
      const auto got = d_dst.get();
      const auto left = d_src.get();
      bool ok = st == ONECAT_OK;
      for (size_t i = 0; ok && i < src.size(); ++i) {
        const bool in = i >= size_t(off) && i < size_t(off) + numel;
        const half want = in ? __float2half(src[i]) : __float2half(-7.0f);
        ok = __half2float(got[i]) == __half2float(want) &&
             left[i] == (in ? 0.0f : src[i]);
      }
      char name[64];
      std::snprintf(name, sizeof(name), "f32_to_f16_zero n=%d off=%d", numel,
                    off);
      report(name, ok, st == ONECAT_OK ? "" : onecat_last_error());
    }
  }

  const int H = 6144, I = 512, E = 6, top_k = 3;
  Mxfp4 w13(E, 2 * I, H), w2(E, H, I);
  Prepacked p13(w13), p2(w2);

  // The loader keeps the QPN layout when the backend refuses the GU repacks,
  // so the refusal must leave the prepacked bytes alone.
  {
    const auto before = p13.codes.get();
    Dev<uint8_t> ws(size_t(2 * I) * H);
    OnecatMoeMxfp4QpnGuRepackDesc d{};
    d.qcodes = p13.codes.p;
    d.qscales = p13.scales.p;
    d.workspace = ws.p;
    d.workspace_bytes = ws.n;
    d.num_experts = E;
    d.intermediate_size = I;
    d.hidden_size = H;
    const OnecatStatus st = onecat_moe_mxfp4_qpngu_repack(&d, g_stream);
    report("mxfp4_qpngu_repack refused, codes unchanged",
           st == ONECAT_ERR_UNSUPPORTED && p13.codes.get() == before, "");
  }

  for (int M : {1, 4, 17}) {
    const std::vector<half> x = random_half(size_t(M) * H, 0.5f);
    const std::vector<half> shared = random_half(size_t(M) * H, 0.5f);
    const Route route(M, top_k, E);
    Dev<half> d_x(x), d_sh(shared), d_out16(size_t(M) * H);
    Dev<int32_t> d_ids(route.ids);
    Dev<float> d_wts(route.wts);
    Dev<float> d_acc(std::vector<float>(size_t(M) * H, 0.0f));
    Dev<uint8_t> d_ws(size_t(M) * top_k * I * 2);
    OnecatMoeMxfp4ForwardDesc d{};
    d.hidden_states = d_x.p;
    d.w13_qcodes = p13.codes.p;
    d.w13_qscales = p13.scales.p;
    d.w13_gscales = p13.gscales.p;
    d.w2_qcodes = p2.codes.p;
    d.w2_qscales = p2.scales.p;
    d.w2_gscales = p2.gscales.p;
    d.expert_ids = d_ids.p;
    d.expert_weights = d_wts.p;
    d.shared_out_fp16 = d_sh.p;
    d.output_fp32 = d_acc.p;
    d.workspace = d_ws.p;
    d.workspace_bytes = d_ws.n;
    d.num_tokens = M;
    d.num_experts = E;
    d.top_k = top_k;
    d.hidden_size = H;
    d.intermediate_size = I;
    d.swiglu_limit = 0.0f;
    CHECK_OK(onecat_moe_mxfp4_qpn_forward_overlap_fp32(g_sess, &d, g_stream));
    const OnecatStatus st = onecat_moe_f32_to_f16_zero(
        d_acc.p, d_out16.p, M * H, g_stream);
    char name[96];
    std::snprintf(name, sizeof(name), "glm moe M=%d fp16 epilogue", M);
    if (st != ONECAT_OK) {
      report(name, false, onecat_last_error());
      continue;
    }
    Ref ref(size_t(M) * H);
    routed_ref(&ref, x, w13, w2, route.ids, route.wts, M, top_k, 0.0);
    for (size_t i = 0; i < ref.val.size(); ++i)
      ref.add(i, __half2float(shared[i]));
    std::vector<float> got;
    for (half h : d_out16.get()) got.push_back(__half2float(h));
    compare(name, got, ref);
  }
}

}  // namespace

int main(int argc, char** argv) {
  CHECK_OK(onecat_session_create(0, &g_sess));
  CHECK_OK(onecat_stream_create(g_sess, 0, &g_stream));
  auto want = [&](const char* group) {
    if (argc < 2) return true;
    for (int i = 1; i < argc; ++i)
      if (std::strcmp(argv[i], group) == 0) return true;
    return false;
  };
  if (want("glm")) group_glm();
  std::printf("passed=%d failed=%d\n", g_passed, g_failed);
  return g_failed == 0 ? 0 : 1;
}
