// SPDX-License-Identifier: Apache-2.0
// FP8-Block128 MoE prefill (`onecat_moe_skinny_fp8_prefill`) against a strict
// FP64 host reference. The launcher picks the kernel family for the device it
// runs on (Volta generic or Turing sm75), so running this test on each
// architecture covers that architecture's kernels with the same reference.
//
// Shapes cover tile interiors and edges (M not a multiple of the 64-row tile),
// experts with few or no tokens, and several intermediate sizes.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_OK(expr)                                                       \
  do {                                                                       \
    OnecatStatus _st = (expr);                                               \
    if (_st != ONECAT_OK) {                                                  \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n",       \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),         \
                   onecat_last_error());                                     \
      ++g_failures;                                                          \
      return false;                                                          \
    }                                                                        \
  } while (0)

double fp8_e4m3_to_f64(uint8_t b) {
  const uint32_t sign = (b >> 7) & 1u;
  const uint32_t exp = (b >> 3) & 0x0Fu;
  const uint32_t man = b & 0x07u;
  const double mag =
      exp == 0u ? static_cast<double>(man) * std::ldexp(1.0, -9)
                : (1.0 + static_cast<double>(man) / 8.0) *
                      std::ldexp(1.0, static_cast<int>(exp) - 7);
  return sign ? -mag : mag;
}

double silu(double v) { return v / (1.0 + std::exp(-v)); }

half to_half(float v) { return __float2half(v); }
double from_half(half v) { return static_cast<double>(__half2float(v)); }

struct DevBuf {
  OnecatSession sess = nullptr;
  void* ptr = nullptr;
  DevBuf(OnecatSession s, size_t nbytes) : sess(s) {
    if (onecat_vram_alloc(sess, nbytes, &ptr) != ONECAT_OK) {
      std::fprintf(stderr, "vram_alloc(%zu) failed: %s\n", nbytes,
                   onecat_last_error());
      std::exit(2);
    }
  }
  ~DevBuf() { onecat_vram_free(sess, ptr); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

template <typename T>
OnecatStatus upload(void* dst, const std::vector<T>& src, OnecatStream s) {
  return onecat_memcpy_h2d_async(dst, src.data(), src.size() * sizeof(T), s);
}

template <typename T>
OnecatStatus download(std::vector<T>& dst, const void* src, OnecatStream s) {
  OnecatStatus st =
      onecat_memcpy_d2h_async(dst.data(), src, dst.size() * sizeof(T), s);
  return st != ONECAT_OK ? st : onecat_stream_sync(s);
}

struct Case {
  int tokens;
  int experts;
  int top_k;
  int hidden;
  int inter;
  // Experts [0, active_experts) receive tokens, the rest stay empty.
  int active_experts;
};

bool run_case(OnecatSession sess, OnecatStream stream, const Case& c,
              uint32_t seed) {
  const int M = c.tokens, E = c.experts, K = c.top_k, H = c.hidden,
            I = c.inter;
  const int S = M * K;
  const int nb13 = (2 * I + 127) / 128, kb13 = H / 128;
  const int nb2 = (H + 127) / 128, kb2 = (I + 127) / 128;

  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> act_dist(-1.0f, 1.0f);
  std::uniform_real_distribution<float> scale_dist(0.25f, 1.0f);
  std::uniform_real_distribution<float> weight_dist(0.1f, 1.0f);

  // Finite E4M3 magnitudes in [2^-4, ~2^0].
  auto make_fp8 = [&]() -> uint8_t {
    const uint32_t r = rng();
    return static_cast<uint8_t>(((r & 1u) << 7) | (24u + ((r >> 1) % 36u)));
  };
  std::vector<uint8_t> w13(static_cast<size_t>(E) * 2 * I * H);
  std::vector<uint8_t> w2(static_cast<size_t>(E) * H * I);
  for (auto& b : w13) b = make_fp8();
  for (auto& b : w2) b = make_fp8();
  // Checkpoint scales are fp32; the prescale op turns them into the half
  // scales (x256) the kernels consume. Choosing values whose x256 is exactly
  // representable in half keeps the reference free of scale rounding.
  auto make_scale = [&]() -> float {
    return from_half(to_half(scale_dist(rng) * 256.0f)) / 256.0;
  };
  std::vector<float> s13(static_cast<size_t>(E) * nb13 * kb13);
  std::vector<float> s2(static_cast<size_t>(E) * nb2 * kb2);
  for (auto& v : s13) v = make_scale();
  for (auto& v : s2) v = make_scale();

  std::vector<half> x(static_cast<size_t>(M) * H);
  for (auto& v : x) v = to_half(act_dist(rng));
  std::vector<int32_t> topk_ids(S);
  std::vector<float> topk_w(S);
  for (int t = 0; t < M; ++t) {
    std::vector<int> pool(c.active_experts);
    std::iota(pool.begin(), pool.end(), 0);
    std::shuffle(pool.begin(), pool.end(), rng);
    for (int k = 0; k < K; ++k) {
      topk_ids[t * K + k] = pool[k];
      topk_w[t * K + k] = weight_dist(rng);
    }
  }

  const size_t ws_bytes = (4u << 20) +
                          static_cast<size_t>(S) * (I + H) * sizeof(half) +
                          static_cast<size_t>(S + E) * 32u;
  DevBuf d_x(sess, x.size() * sizeof(half));
  DevBuf d_w13_raw(sess, w13.size()), d_w13(sess, w13.size());
  DevBuf d_w2_raw(sess, w2.size()), d_w2(sess, w2.size());
  DevBuf d_s13_f32(sess, s13.size() * sizeof(float));
  DevBuf d_s2_f32(sess, s2.size() * sizeof(float));
  DevBuf d_s13(sess, s13.size() * sizeof(half));
  DevBuf d_s2(sess, s2.size() * sizeof(half));
  DevBuf d_ids(sess, topk_ids.size() * sizeof(int32_t));
  DevBuf d_wts(sess, topk_w.size() * sizeof(float));
  DevBuf d_out(sess, static_cast<size_t>(M) * H * sizeof(half));
  DevBuf d_ws(sess, ws_bytes);
  CHECK_OK(upload(d_x.ptr, x, stream));
  CHECK_OK(upload(d_w13_raw.ptr, w13, stream));
  CHECK_OK(upload(d_w2_raw.ptr, w2, stream));
  CHECK_OK(upload(d_s13_f32.ptr, s13, stream));
  CHECK_OK(upload(d_s2_f32.ptr, s2, stream));
  CHECK_OK(onecat_moe_fp8_prescale_f32_to_f16(
      static_cast<const float*>(d_s13_f32.ptr), d_s13.ptr,
      static_cast<int32_t>(s13.size()), stream));
  CHECK_OK(onecat_moe_fp8_prescale_f32_to_f16(
      static_cast<const float*>(d_s2_f32.ptr), d_s2.ptr,
      static_cast<int32_t>(s2.size()), stream));
  CHECK_OK(upload(d_ids.ptr, topk_ids, stream));
  CHECK_OK(upload(d_wts.ptr, topk_w, stream));
  CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_w13_raw.ptr, d_w13.ptr, E, 2 * I, H,
                                       stream));
  CHECK_OK(onecat_moe_fp8_qpn8_prepack(d_w2_raw.ptr, d_w2.ptr, E, H, I,
                                       stream));

  OnecatMoeSkinnyPrefillDesc desc{};
  desc.x = d_x.ptr;
  desc.w13_qcodes = d_w13.ptr;
  desc.w13_scales_f16 = d_s13.ptr;
  desc.w2_qcodes = d_w2.ptr;
  desc.w2_scales_f16 = d_s2.ptr;
  desc.topk_ids = static_cast<const int32_t*>(d_ids.ptr);
  desc.topk_weights = static_cast<const float*>(d_wts.ptr);
  desc.output = d_out.ptr;
  desc.workspace = d_ws.ptr;
  desc.workspace_bytes = ws_bytes;
  desc.num_tokens = M;
  desc.num_experts = E;
  desc.top_k = K;
  desc.hidden_size = H;
  desc.inter_size = I;
  desc.swiglu_limit = 0.0f;
  CHECK_OK(onecat_moe_skinny_fp8_prefill(&desc, stream));

  std::vector<half> out(static_cast<size_t>(M) * H);
  CHECK_OK(download(out, d_out.ptr, stream));

  // Reference for a sample of tokens: first, last, tile edges, a few random.
  std::vector<int> sample = {0, M - 1, std::min(M - 1, 63),
                             std::min(M - 1, 64), M / 2};
  for (int i = 0; i < 4; ++i) sample.push_back(static_cast<int>(rng() % M));
  std::sort(sample.begin(), sample.end());
  sample.erase(std::unique(sample.begin(), sample.end()), sample.end());

  double max_abs = 0.0, ref_max = 1.0, dot = 0.0, n_ref = 0.0, n_got = 0.0;
  int nans = 0;
  for (int t : sample) {
    std::vector<double> ref(H, 0.0);
    for (int k = 0; k < K; ++k) {
      const int e = topk_ids[t * K + k];
      const double wt = topk_w[t * K + k];
      std::vector<double> inter(I);
      for (int j = 0; j < I; ++j) {
        double g = 0.0, u = 0.0;
        for (int kb = 0; kb < kb13; ++kb) {
          const double sg = static_cast<double>(
              s13[(static_cast<size_t>(e) * nb13 + j / 128) * kb13 + kb]);
          const double su = static_cast<double>(
              s13[(static_cast<size_t>(e) * nb13 + (j + I) / 128) * kb13 + kb]);
          double pg = 0.0, pu = 0.0;
          for (int p = kb * 128; p < (kb + 1) * 128; ++p) {
            const double xv = from_half(x[static_cast<size_t>(t) * H + p]);
            pg += xv * fp8_e4m3_to_f64(
                           w13[(static_cast<size_t>(e) * 2 * I + j) * H + p]);
            pu += xv * fp8_e4m3_to_f64(
                           w13[(static_cast<size_t>(e) * 2 * I + I + j) * H + p]);
          }
          g += pg * sg;
          u += pu * su;
        }
        inter[j] = silu(g) * u;
      }
      for (int o = 0; o < H; ++o) {
        double y = 0.0;
        for (int kb = 0; kb < kb2; ++kb) {
          const double sc = static_cast<double>(
              s2[(static_cast<size_t>(e) * nb2 + o / 128) * kb2 + kb]);
          double part = 0.0;
          for (int j = kb * 128; j < std::min(I, (kb + 1) * 128); ++j) {
            part += inter[j] *
                    fp8_e4m3_to_f64(w2[(static_cast<size_t>(e) * H + o) * I + j]);
          }
          y += part * sc;
        }
        ref[o] += wt * y;
      }
    }
    for (int o = 0; o < H; ++o) {
      const double got = from_half(out[static_cast<size_t>(t) * H + o]);
      if (std::isnan(got) || std::isinf(got)) ++nans;
      max_abs = std::max(max_abs, std::abs(ref[o] - got));
      ref_max = std::max(ref_max, std::abs(ref[o]));
      dot += ref[o] * got;
      n_ref += ref[o] * ref[o];
      n_got += got * got;
    }
  }
  const double cosine = dot / (std::sqrt(n_ref) * std::sqrt(n_got) + 1e-30);
  const double tol = 1.5e-2 * ref_max + 5e-2;
  const bool ok = nans == 0 && max_abs <= tol && cosine >= 0.9995;
  std::printf("[%s] moe_fp8_prefill M=%d E=%d(active %d) K=%d H=%d I=%d "
              "max_abs=%.5f (tol %.5f) cos=%.7f nans=%d\n",
              ok ? "PASS" : "FAIL", M, E, c.active_experts, K, H, I, max_abs,
              tol, cosine, nans);
  if (!ok) ++g_failures;
  return ok;
}

}  // namespace

int main() {
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::fprintf(stderr, "No CUDA devices available: %s\n",
                 onecat_last_error());
    return 1;
  }

  const Case cases[] = {
      // tokens experts top_k hidden inter active_experts
      {1, 8, 2, 256, 32, 8},      // single token, tiny inter
      {5, 8, 2, 256, 128, 6},     // two empty experts
      {63, 8, 2, 256, 128, 8},    // just below one tile
      {64, 8, 2, 256, 128, 8},    // exactly one tile of slots per expert avg
      {65, 8, 2, 256, 128, 8},    // one over
      {200, 8, 4, 384, 128, 7},   // three hidden slices, top-4
      {517, 16, 8, 256, 512, 16}, // Qwen4-like top-8, inter 512
      {300, 8, 2, 256, 96, 8},    // inter not a multiple of 128 (partial block)
      {2125, 256, 8, 2048, 512, 256},  // Qwen4 prefill chunk (~66 slots/expert)
  };
  // Every visible device runs every case: each one picks its own kernel family.
  for (int32_t dev = 0; dev < dev_count; ++dev) {
    OnecatDeviceInfo info{};
    if (onecat_device_query(dev, &info) != ONECAT_OK) {
      std::fprintf(stderr, "onecat_device_query(%d) failed: %s\n", dev,
                   onecat_last_error());
      return 1;
    }
    std::printf("Device %d: %s (sm_%d%d)\n", dev, info.name, info.sm_major,
                info.sm_minor);
    OnecatSession sess = nullptr;
    if (onecat_session_create(dev, &sess) != ONECAT_OK) {
      std::fprintf(stderr, "onecat_session_create(%d) failed: %s\n", dev,
                   onecat_last_error());
      return 1;
    }
    if (cudaSetDevice(dev) != cudaSuccess) {
      std::fprintf(stderr, "cudaSetDevice(%d) failed\n", dev);
      return 1;
    }
    OnecatStream stream = onecat_session_compute_stream(sess);
    uint32_t seed = 4242;
    for (const Case& c : cases) run_case(sess, stream, c, seed++);
    onecat_session_destroy(sess);
  }
  std::printf(g_failures == 0 ? "ALL PASSED\n" : "FAILURES: %d\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
