// SPDX-License-Identifier: Apache-2.0
// Tensor-core varlen vision attention (`onecat_vision_varlen_sdpa_tc_fp16`, D = 64) against the FP32
// CUDA-core reference kernel `onecat_vision_varlen_sdpa_fp16` (and, for the small shapes, an FP64 CPU
// reference). Shapes: 1 patch, tile edges (63/65/...), unaligned images with an empty one and trailing
// tokens, 14 600 and 32 000 patches (one image and several, lengths not divisible by the 32-key and
// 64-row tiles). The public op runs the kernel of the device (Volta HMMA.884 on sm_70, Turing m16n8k8 on
// sm_75); on a Turing device the Volta kernel runs as well (same inputs, same limits).
//
// Error limit (FP16 frame): the tensor-core kernels round P to FP16 before the PV product and the output
// to FP16, the reference rounds the output only. Worst case per element, with |P error| <= 2^-11 per
// probability: |dO| <= 2^-11 * (max|v| + 2 max|O_ref|) (P rounding + both output roundings); FP32
// accumulation, exp2.approx and the order of summation are four orders of magnitude below. The test
// allows twice that bound and, for the whole tensor, a relative L2 error of 2e-3 (expected ~4e-4).
//
// Usage: test_vision_attn_tc [name filter]   (CUDA_VISIBLE_DEVICES selects the card)

#include "kernels/vision/vision_attn_tc.h"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using onecat::sm70::KernelArch;

constexpr int32_t kHeadDim = 64;
constexpr double kHalfEps = 1.0 / 2048.0;  // 2^-11
constexpr double kRelL2Limit = 2e-3;
constexpr double kMinCosine = 0.99999;
constexpr uint8_t kSentinelByte = 0x55;
int g_failures = 0;

#define CHECK_OK(expr)                                                 \
  do {                                                                 \
    OnecatStatus _st = (expr);                                         \
    if (_st != ONECAT_OK) {                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n", \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),   \
                   onecat_last_error());                               \
      ++g_failures;                                                    \
      return false;                                                    \
    }                                                                  \
  } while (0)

#define CHECK_COND(cond, msg)                                                \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
      ++g_failures;                                                          \
      return false;                                                          \
    }                                                                        \
  } while (0)

template <typename T>
struct DevBuf {
  OnecatSession sess = nullptr;
  T* ptr = nullptr;
  size_t count = 0;

  DevBuf(OnecatSession s, size_t n) : sess(s), count(n) {
    void* raw = nullptr;
    if (n > 0 && onecat_vram_alloc(sess, n * sizeof(T), &raw) == ONECAT_OK) {
      ptr = static_cast<T*>(raw);
    }
  }
  ~DevBuf() {
    if (ptr != nullptr) onecat_vram_free(sess, ptr);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  bool upload(const std::vector<T>& host, OnecatStream st) {
    return onecat_memcpy_h2d_async(ptr, host.data(), host.size() * sizeof(T),
                                   st) == ONECAT_OK;
  }
  bool download(std::vector<T>& host, OnecatStream st) const {
    host.resize(count);
    return onecat_memcpy_d2h_async(host.data(), ptr, count * sizeof(T), st) ==
               ONECAT_OK &&
           onecat_stream_sync(st) == ONECAT_OK;
  }
};

template <typename Fn>
float time_us(OnecatSession sess, OnecatStream st, int warmup, int iters,
              Fn&& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  onecat_stream_sync(st);
  OnecatEvent ev0 = nullptr, ev1 = nullptr;
  onecat_event_create(sess, true, &ev0);
  onecat_event_create(sess, true, &ev1);
  onecat_event_record(ev0, st);
  for (int i = 0; i < iters; ++i) fn();
  onecat_event_record(ev1, st);
  onecat_event_sync(ev1);
  float total_us = 0.0f;
  onecat_event_elapsed_us(ev0, ev1, &total_us);
  onecat_event_destroy(ev0);
  onecat_event_destroy(ev1);
  return total_us / static_cast<float>(iters);
}

struct Case {
  const char* label;
  int32_t num_heads;
  std::vector<int32_t> img_lens;
  int32_t trailing_tokens;  // tokens behind the last image: must stay untouched
  float q_scale;            // > 1: sharper softmax
  bool cpu_reference;       // else the FP32 GPU kernel is the reference
  int timing_iters;
};

struct Errors {
  double rel_l2 = 0.0;
  double max_abs = 0.0;
  double cosine = 1.0;
  double limit = 0.0;
  int nan_count = 0;
};

Errors compare(const std::vector<double>& ref, const std::vector<half>& got,
               size_t valid_elems, double max_abs_v) {
  Errors e;
  double sq_err = 0.0, sq_ref = 0.0, sq_got = 0.0, dot = 0.0, max_ref = 0.0;
  for (size_t i = 0; i < valid_elems; ++i) {
    const double x = static_cast<double>(__half2float(got[i]));
    if (!std::isfinite(x)) {
      ++e.nan_count;
      continue;
    }
    const double d = std::abs(ref[i] - x);
    e.max_abs = std::max(e.max_abs, d);
    max_ref = std::max(max_ref, std::abs(ref[i]));
    sq_err += d * d;
    sq_ref += ref[i] * ref[i];
    sq_got += x * x;
    dot += ref[i] * x;
  }
  e.rel_l2 = (sq_ref > 0.0) ? std::sqrt(sq_err / sq_ref) : std::sqrt(sq_err);
  const double denom = std::sqrt(sq_ref) * std::sqrt(sq_got);
  e.cosine = (denom > 0.0) ? dot / denom : (sq_err == 0.0 ? 1.0 : 0.0);
  e.limit = 2.0 * kHalfEps * (max_abs_v + 2.0 * max_ref);
  return e;
}

bool within_limits(const char* what, const Case& c, const Errors& e) {
  if (e.nan_count != 0 || e.rel_l2 > kRelL2Limit || e.cosine < kMinCosine ||
      e.max_abs > e.limit) {
    std::fprintf(stderr,
                 "[FAIL] %s %s: rel_l2=%.3e (lim %.1e) cos=%.8f (min %.5f) "
                 "max_abs=%.3e (lim %.3e) nans=%d\n",
                 c.label, what, e.rel_l2, kRelL2Limit, e.cosine, kMinCosine,
                 e.max_abs, e.limit, e.nan_count);
    ++g_failures;
    return false;
  }
  return true;
}

// Bidirectional per-image attention in FP64 on the host.
std::vector<double> cpu_reference(const std::vector<half>& q,
                                  const std::vector<half>& k,
                                  const std::vector<half>& v,
                                  const std::vector<int32_t>& cu,
                                  int32_t num_heads, float scale) {
  std::vector<double> ref(q.size(), 0.0);
  auto at = [&](const std::vector<half>& x, int32_t tok, int32_t h, int32_t d) {
    return static_cast<double>(__half2float(
        x[(static_cast<size_t>(tok) * num_heads + h) * kHeadDim + d]));
  };
  for (size_t img = 0; img + 1 < cu.size(); ++img) {
    const int32_t s0 = cu[img], len = cu[img + 1] - cu[img];
    std::vector<double> p(std::max(len, 1));
    for (int32_t h = 0; h < num_heads; ++h) {
      for (int32_t qi = 0; qi < len; ++qi) {
        double max_s = -1e300;
        for (int32_t ki = 0; ki < len; ++ki) {
          double dot = 0.0;
          for (int32_t d = 0; d < kHeadDim; ++d) {
            dot += at(q, s0 + qi, h, d) * at(k, s0 + ki, h, d);
          }
          p[ki] = dot * static_cast<double>(scale);
          max_s = std::max(max_s, p[ki]);
        }
        double sum = 0.0;
        for (int32_t ki = 0; ki < len; ++ki) {
          p[ki] = std::exp(p[ki] - max_s);
          sum += p[ki];
        }
        for (int32_t d = 0; d < kHeadDim; ++d) {
          double acc = 0.0;
          for (int32_t ki = 0; ki < len; ++ki) acc += p[ki] * at(v, s0 + ki, h, d);
          ref[(static_cast<size_t>(s0 + qi) * num_heads + h) * kHeadDim + d] =
              acc / sum;
        }
      }
    }
  }
  return ref;
}

bool run_case(OnecatSession sess, OnecatStream st, const Case& c, int32_t sm,
              std::mt19937& rng) {
  std::vector<int32_t> cu(c.img_lens.size() + 1, 0);
  for (size_t i = 0; i < c.img_lens.size(); ++i) cu[i + 1] = cu[i] + c.img_lens[i];
  const int32_t total_tokens = cu.back() + c.trailing_tokens;
  const size_t elems = static_cast<size_t>(total_tokens) * c.num_heads * kHeadDim;
  const size_t valid_elems =
      static_cast<size_t>(cu.back()) * c.num_heads * kHeadDim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<half> h_q(elems), h_k(elems), h_v(elems);
  for (auto& x : h_q) x = __float2half_rn(nd(rng) * c.q_scale);
  for (auto& x : h_k) x = __float2half_rn(nd(rng));
  double max_abs_v = 0.0;
  for (auto& x : h_v) {
    x = __float2half_rn(nd(rng));
    max_abs_v = std::max(max_abs_v, std::abs(static_cast<double>(__half2float(x))));
  }

  DevBuf<half> d_q(sess, elems), d_k(sess, elems), d_v(sess, elems);
  DevBuf<half> d_out(sess, elems), d_ref(sess, elems);
  DevBuf<int32_t> d_cu(sess, cu.size());
  CHECK_COND(d_q.ptr && d_k.ptr && d_v.ptr && d_out.ptr && d_ref.ptr && d_cu.ptr,
             "device allocation");
  CHECK_COND(d_q.upload(h_q, st) && d_k.upload(h_k, st) && d_v.upload(h_v, st) &&
                 d_cu.upload(cu, st),
             "upload");

  OnecatVisionSdpaDesc desc{};
  desc.q = d_q.ptr;
  desc.k = d_k.ptr;
  desc.v = d_v.ptr;
  desc.cu_seqlens = d_cu.ptr;
  desc.output = d_out.ptr;
  desc.total_tokens = total_tokens;
  desc.num_images = static_cast<int32_t>(c.img_lens.size());
  desc.num_heads = c.num_heads;
  desc.head_dim = kHeadDim;
  desc.softmax_scale = scale;

  // Reference: FP32 CUDA-core kernel (timed once), or FP64 on the host for the small shapes.
  OnecatVisionSdpaDesc ref_desc = desc;
  ref_desc.output = d_ref.ptr;
  CHECK_OK(onecat_memset_async(d_ref.ptr, kSentinelByte, elems * sizeof(half), st));
  const float ref_us = time_us(sess, st, 0, 1, [&]() {
    onecat_vision_varlen_sdpa_fp16(&ref_desc, st);
  });
  std::vector<half> h_ref_half;
  CHECK_COND(d_ref.download(h_ref_half, st), "download reference");
  std::vector<double> ref(valid_elems);
  if (c.cpu_reference) {
    ref = cpu_reference(h_q, h_k, h_v, cu, c.num_heads, scale);
    ref.resize(valid_elems);
    // The FP32 kernel is the reference of the large shapes: hold it to the FP64 result first.
    if (!within_limits("FP32 kernel against FP64", c,
                       compare(ref, h_ref_half, valid_elems, max_abs_v))) {
      return false;
    }
  } else {
    for (size_t i = 0; i < valid_elems; ++i) ref[i] = __half2float(h_ref_half[i]);
  }

  struct Variant {
    const char* name;
    KernelArch arch;
    bool via_public_op;
  };
  std::vector<Variant> variants = {{"public op", KernelArch::kSm70, true}};
  if (sm >= 75) variants.push_back({"Volta kernel", KernelArch::kSm70, false});

  for (const Variant& var : variants) {
    CHECK_OK(onecat_memset_async(d_out.ptr, kSentinelByte, elems * sizeof(half), st));
    auto launch = [&]() {
      return var.via_public_op
                 ? onecat_vision_varlen_sdpa_tc_fp16(&desc, st)
                 : onecat::vision::varlen_sdpa_tc_arch(&desc, st, var.arch);
    };
    CHECK_OK(launch());
    std::vector<half> h_got;
    CHECK_COND(d_out.download(h_got, st), "download output");
    if (!within_limits(var.name, c,
                       compare(ref, h_got, valid_elems, max_abs_v))) {
      return false;
    }
    // Tokens behind the last image must stay untouched.
    for (size_t i = valid_elems; i < elems; ++i) {
      uint16_t bits;
      std::memcpy(&bits, &h_got[i], sizeof(bits));
      CHECK_COND(bits == (kSentinelByte * 0x0101u), "trailing tokens were written");
    }
    const Errors e = compare(ref, h_got, valid_elems, max_abs_v);
    const float us = time_us(sess, st, 1, c.timing_iters, [&]() { launch(); });
    double flops = 0.0;
    for (int32_t len : c.img_lens) {
      flops += 4.0 * c.num_heads * static_cast<double>(len) * len * kHeadDim;
    }
    std::printf(
        "[PASS] %-34s %-12s rel_l2=%.2e max_abs=%.2e (lim %.2e) cos=%.7f | "
        "%10.1f us (%6.2f TFLOPS) | FP32 ref %10.1f us (%.1fx)\n",
        c.label, var.name, e.rel_l2, e.max_abs, e.limit, e.cosine, us,
        flops / 1e12 / (us * 1e-6), ref_us, ref_us / us);
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string filter = (argc > 1) ? argv[1] : "";
  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) != ONECAT_OK) {
    std::fprintf(stderr, "No CUDA device available for test_vision_attn_tc.\n");
    return 1;
  }
  std::printf("=== vision varlen SDPA (tensor cores, D=64) on %s (SM %d.%d) ===\n",
              info.name, info.sm_major, info.sm_minor);
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "Failed to create OnecatSession: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream st = onecat_session_compute_stream(sess);

  const std::vector<Case> cases = {
      {"1 patch", 16, {1}, 0, 1.0f, true, 50},
      {"tile edges 63/65/31/97/128/33", 16, {63, 65, 31, 97, 128, 33}, 0, 1.0f, true, 50},
      {"unaligned, empty image, tail", 16, {5, 13, 0, 37, 105, 1, 64, 200}, 7, 1.0f, true, 50},
      {"sharp softmax (q x4)", 16, {96, 31, 257}, 0, 4.0f, true, 50},
      {"14600 patches", 4, {14600}, 0, 1.0f, false, 5},
      {"32000 patches", 2, {32000}, 0, 1.0f, false, 3},
      {"32000 patches, 3 images", 2, {14600, 9999, 7401}, 0, 1.0f, false, 3},
      {"32000 patches, 30001 + 1999", 2, {30001, 1999}, 0, 1.0f, false, 3},
  };
  std::mt19937 rng(20261219);
  bool ok = true;
  for (const Case& c : cases) {
    if (!filter.empty() && std::string(c.label).find(filter) == std::string::npos) {
      continue;
    }
    ok &= run_case(sess, st, c, info.sm_major * 10 + info.sm_minor, rng);
  }
  onecat_session_sync(sess);
  onecat_session_destroy(sess);
  if (!ok || g_failures > 0) {
    std::fprintf(stderr, "test_vision_attn_tc FAILED with %d failure(s).\n", g_failures);
    return 1;
  }
  std::printf("=== test_vision_attn_tc PASSED ===\n");
  return 0;
}
