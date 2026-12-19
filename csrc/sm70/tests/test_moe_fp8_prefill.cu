// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// FP8-Block128 MoE prefill (`onecat_moe_skinny_fp8_prefill`) against a strict
// FP64 host reference. Each library is built for one architecture and contains
// that architecture's kernel family (Volta generic in lib1cat_sm70.so, Turing
// sm75 in lib1cat_sm75.so; the choice is made at compile time), so running this
// test against each library on a card of its architecture covers that
// library's kernels with the same reference.
//
// Shapes cover tile interiors and edges (M not a multiple of the 64-row tile),
// experts with few or no tokens, and several intermediate sizes. Cases up to 128
// tokens are compared on every token, larger ones on a sample. The host-only
// mutation probe at the start shows that the comparison rejects typical mistakes.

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
  // Workspace of exactly one 128-column slice of expert output: the W2 stage then
  // runs one stripe per hidden slice, and every stripe after the first starts at a
  // block offset (n_blk_base > 0) inside the weights and the scales.
  bool one_slice_workspace = false;
};

// Host data of one case: FP8 weights, the fp32 block scales (exactly
// representable after the x256 half prescale), activations and routing.
struct Problem {
  Case c;
  int nb13, kb13, nb2, kb2;
  std::vector<uint8_t> w13, w2;
  std::vector<float> s13, s2;
  std::vector<half> x;
  std::vector<int32_t> topk_ids;
  std::vector<float> topk_w;
  std::mt19937 rng;
};

Problem make_problem(const Case& c, uint32_t seed) {
  Problem p{c, (2 * c.inter + 127) / 128, c.hidden / 128,
            (c.hidden + 127) / 128, (c.inter + 127) / 128,
            {}, {}, {}, {}, {}, {}, {}, std::mt19937(seed)};
  const int M = c.tokens, E = c.experts, K = c.top_k, H = c.hidden,
            I = c.inter;
  std::mt19937& rng = p.rng;
  std::uniform_real_distribution<float> act_dist(-1.0f, 1.0f);
  std::uniform_real_distribution<float> scale_dist(0.25f, 1.0f);
  std::uniform_real_distribution<float> weight_dist(0.1f, 1.0f);

  // Finite E4M3 magnitudes in [2^-4, ~2^0].
  auto make_fp8 = [&]() -> uint8_t {
    const uint32_t r = rng();
    return static_cast<uint8_t>(((r & 1u) << 7) | (24u + ((r >> 1) % 36u)));
  };
  p.w13.resize(static_cast<size_t>(E) * 2 * I * H);
  p.w2.resize(static_cast<size_t>(E) * H * I);
  for (auto& b : p.w13) b = make_fp8();
  for (auto& b : p.w2) b = make_fp8();
  // Checkpoint scales are fp32; the prescale op turns them into the half
  // scales (x256) the kernels consume. Choosing values whose x256 is exactly
  // representable in half keeps the reference free of scale rounding.
  auto make_scale = [&]() -> float {
    return from_half(to_half(scale_dist(rng) * 256.0f)) / 256.0;
  };
  p.s13.resize(static_cast<size_t>(E) * p.nb13 * p.kb13);
  p.s2.resize(static_cast<size_t>(E) * p.nb2 * p.kb2);
  for (auto& v : p.s13) v = make_scale();
  for (auto& v : p.s2) v = make_scale();

  p.x.resize(static_cast<size_t>(M) * H);
  for (auto& v : p.x) v = to_half(act_dist(rng));
  p.topk_ids.resize(static_cast<size_t>(M) * K);
  p.topk_w.resize(static_cast<size_t>(M) * K);
  for (int t = 0; t < M; ++t) {
    std::vector<int> pool(c.active_experts);
    std::iota(pool.begin(), pool.end(), 0);
    std::shuffle(pool.begin(), pool.end(), rng);
    for (int k = 0; k < K; ++k) {
      p.topk_ids[t * K + k] = pool[k];
      p.topk_w[t * K + k] = weight_dist(rng);
    }
  }
  return p;
}

// Deliberate mistakes in the reference, used to show that the comparison
// below notices them (see run_mutation_probe).
enum class Mutation {
  kNone,
  kDropGateKBlock,     // one 128-wide K block of the gate dot product is skipped
  kWrongW2Scale,       // the W2 scale of the neighbouring output block is used
  kSwappedRouteWeight  // two routing weights of a token are exchanged
};

// FP64 reference of one token: W13 + SwiGLU per routed expert, W2, weighted sum.
std::vector<double> reference_token(const Problem& p, int t, Mutation mutation) {
  const int K = p.c.top_k, H = p.c.hidden, I = p.c.inter;
  std::vector<double> ref(H, 0.0);
  for (int k = 0; k < K; ++k) {
    const int e = p.topk_ids[t * K + k];
    double wt = p.topk_w[t * K + k];
    if (mutation == Mutation::kSwappedRouteWeight && k < 2) {
      wt = p.topk_w[t * K + (1 - k)];
    }
    std::vector<double> inter(I);
    for (int j = 0; j < I; ++j) {
      double g = 0.0, u = 0.0;
      for (int kb = 0; kb < p.kb13; ++kb) {
        const double sg = static_cast<double>(
            p.s13[(static_cast<size_t>(e) * p.nb13 + j / 128) * p.kb13 + kb]);
        const double su = static_cast<double>(
            p.s13[(static_cast<size_t>(e) * p.nb13 + (j + I) / 128) * p.kb13 +
                  kb]);
        double pg = 0.0, pu = 0.0;
        for (int q = kb * 128; q < (kb + 1) * 128; ++q) {
          const double xv = from_half(p.x[static_cast<size_t>(t) * H + q]);
          pg += xv * fp8_e4m3_to_f64(
                         p.w13[(static_cast<size_t>(e) * 2 * I + j) * H + q]);
          pu += xv * fp8_e4m3_to_f64(
                         p.w13[(static_cast<size_t>(e) * 2 * I + I + j) * H + q]);
        }
        if (!(mutation == Mutation::kDropGateKBlock && kb == 0)) g += pg * sg;
        u += pu * su;
      }
      inter[j] = silu(g) * u;
    }
    for (int o = 0; o < H; ++o) {
      const int scale_block =
          mutation == Mutation::kWrongW2Scale ? (o / 128 + 1) % p.nb2 : o / 128;
      double y = 0.0;
      for (int kb = 0; kb < p.kb2; ++kb) {
        const double sc = static_cast<double>(
            p.s2[(static_cast<size_t>(e) * p.nb2 + scale_block) * p.kb2 + kb]);
        double part = 0.0;
        for (int j = kb * 128; j < std::min(I, (kb + 1) * 128); ++j) {
          part += inter[j] *
                  fp8_e4m3_to_f64(p.w2[(static_cast<size_t>(e) * H + o) * I + j]);
        }
        y += part * sc;
      }
      ref[o] += wt * y;
    }
  }
  return ref;
}

// A correct kernel rounds its output and the SiLU intermediate to FP16 (2^-11
// each, about 3e-4 relative rms), so it lands near 5e-4 (measured relL2 4.84e-4
// to 5.59e-4 on the V100 and the RTX 8000, all cases); the bounds are a few
// times that. The absolute bound scales with the largest reference value.
constexpr double kMaxRelL2 = 1.5e-3;
constexpr double kMaxAbsOverRefMax = 2.5e-3;
constexpr double kMinCosine = 0.9995;

struct Comparison {
  double max_abs = 0.0, ref_max = 1.0, rel_l2 = 0.0, cosine = 0.0;
  int nans = 0;
  bool ok = false;
};

// Compares `got[i]` with `ref[i]` over the concatenation of all tokens given.
Comparison compare(const std::vector<double>& ref, const std::vector<double>& got) {
  Comparison r;
  double dot = 0.0, n_ref = 0.0, n_got = 0.0, n_err = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (std::isnan(got[i]) || std::isinf(got[i])) ++r.nans;
    const double err = ref[i] - got[i];
    r.max_abs = std::max(r.max_abs, std::abs(err));
    r.ref_max = std::max(r.ref_max, std::abs(ref[i]));
    dot += ref[i] * got[i];
    n_ref += ref[i] * ref[i];
    n_got += got[i] * got[i];
    n_err += err * err;
  }
  r.rel_l2 = std::sqrt(n_err / (n_ref + 1e-30));
  r.cosine = dot / (std::sqrt(n_ref) * std::sqrt(n_got) + 1e-30);
  r.ok = r.nans == 0 && r.max_abs <= kMaxAbsOverRefMax * r.ref_max &&
         r.rel_l2 <= kMaxRelL2 && r.cosine >= kMinCosine;
  return r;
}

// Small cases are checked on every token, large ones on a sample: first, last,
// tile edges and a few random tokens.
std::vector<int> tokens_to_check(int M, std::mt19937& rng) {
  std::vector<int> tokens;
  if (M <= 128) {
    tokens.resize(M);
    std::iota(tokens.begin(), tokens.end(), 0);
    return tokens;
  }
  tokens = {0, M - 1, 63, 64, M / 2};
  for (int i = 0; i < 4; ++i) tokens.push_back(static_cast<int>(rng() % M));
  std::sort(tokens.begin(), tokens.end());
  tokens.erase(std::unique(tokens.begin(), tokens.end()), tokens.end());
  return tokens;
}

size_t align256(size_t bytes) { return (bytes + 255u) & ~size_t{255}; }

// The smallest workspace onecat_moe_skinny_fp8_prefill accepts (one 128-column slice of
// expert output). It mirrors the layout in skinny_moe_fp8.cu; if the two drift apart the
// call fails with "workspace too small" and the case fails loudly.
size_t one_slice_workspace_bytes(int tokens, int experts, int top_k, int inter) {
  const size_t S = static_cast<size_t>(tokens) * top_k;
  const size_t E = static_cast<size_t>(experts);
  const size_t max_tiles = (S + 63u) / 64u + E;
  const size_t fixed = align256(E * 4u) + align256((E + 1u) * 4u) +
                       align256(E * 4u) + align256(S * 4u) + align256(S * 4u) +
                       3u * align256(max_tiles * 4u) + align256(4u) +
                       align256(S * static_cast<size_t>(inter) * 2u);
  return fixed + S * 128u * 2u;
}

bool run_case(OnecatSession sess, OnecatStream stream, const Case& c,
              uint32_t seed) {
  Problem p = make_problem(c, seed);
  const int M = c.tokens, E = c.experts, K = c.top_k, H = c.hidden,
            I = c.inter;
  const int S = M * K;

  const size_t ws_bytes =
      c.one_slice_workspace
          ? one_slice_workspace_bytes(M, E, K, I)
          : (4u << 20) + static_cast<size_t>(S) * (I + H) * sizeof(half) +
                static_cast<size_t>(S + E) * 32u;
  DevBuf d_x(sess, p.x.size() * sizeof(half));
  DevBuf d_w13_raw(sess, p.w13.size()), d_w13(sess, p.w13.size());
  DevBuf d_w2_raw(sess, p.w2.size()), d_w2(sess, p.w2.size());
  DevBuf d_s13_f32(sess, p.s13.size() * sizeof(float));
  DevBuf d_s2_f32(sess, p.s2.size() * sizeof(float));
  DevBuf d_s13(sess, p.s13.size() * sizeof(half));
  DevBuf d_s2(sess, p.s2.size() * sizeof(half));
  DevBuf d_ids(sess, p.topk_ids.size() * sizeof(int32_t));
  DevBuf d_wts(sess, p.topk_w.size() * sizeof(float));
  DevBuf d_out(sess, static_cast<size_t>(M) * H * sizeof(half));
  DevBuf d_ws(sess, ws_bytes);
  CHECK_OK(upload(d_x.ptr, p.x, stream));
  CHECK_OK(upload(d_w13_raw.ptr, p.w13, stream));
  CHECK_OK(upload(d_w2_raw.ptr, p.w2, stream));
  CHECK_OK(upload(d_s13_f32.ptr, p.s13, stream));
  CHECK_OK(upload(d_s2_f32.ptr, p.s2, stream));
  CHECK_OK(onecat_moe_fp8_prescale_f32_to_f16(
      static_cast<const float*>(d_s13_f32.ptr), d_s13.ptr,
      static_cast<int32_t>(p.s13.size()), stream));
  CHECK_OK(onecat_moe_fp8_prescale_f32_to_f16(
      static_cast<const float*>(d_s2_f32.ptr), d_s2.ptr,
      static_cast<int32_t>(p.s2.size()), stream));
  CHECK_OK(upload(d_ids.ptr, p.topk_ids, stream));
  CHECK_OK(upload(d_wts.ptr, p.topk_w, stream));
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

  std::vector<double> ref_all, got_all;
  for (int t : tokens_to_check(M, p.rng)) {
    const std::vector<double> ref = reference_token(p, t, Mutation::kNone);
    ref_all.insert(ref_all.end(), ref.begin(), ref.end());
    for (int o = 0; o < H; ++o) {
      got_all.push_back(from_half(out[static_cast<size_t>(t) * H + o]));
    }
  }
  const Comparison r = compare(ref_all, got_all);
  std::printf("[%s] moe_fp8_prefill M=%d E=%d(active %d) K=%d H=%d I=%d "
              "tokens=%zu max_abs=%.5f (tol %.5f) relL2=%.3e (<=%.1e) "
              "cos=%.7f nans=%d%s\n",
              r.ok ? "PASS" : "FAIL", M, E, c.active_experts, K, H, I,
              ref_all.size() / H, r.max_abs, kMaxAbsOverRefMax * r.ref_max,
              r.rel_l2, kMaxRelL2, r.cosine, r.nans,
              c.one_slice_workspace ? " one-slice-workspace" : "");
  if (!r.ok) ++g_failures;
  return r.ok;
}

// The comparison is only worth its bounds if it notices real mistakes. This
// host-only probe plays a correct kernel (the FP64 reference rounded to FP16)
// and kernels with a deliberate mistake against the comparison: the correct
// one must pass, each mistake must fail.
void run_mutation_probe() {
  const Case c{65, 8, 2, 256, 128, 8};
  const Problem p = make_problem(c, 777);
  std::vector<double> ref, ideal;
  for (int t = 0; t < c.tokens; ++t) {
    const std::vector<double> r = reference_token(p, t, Mutation::kNone);
    ref.insert(ref.end(), r.begin(), r.end());
  }
  auto played = [&](Mutation m) {
    std::vector<double> out;
    for (int t = 0; t < c.tokens; ++t) {
      for (const double v : reference_token(p, t, m)) {
        out.push_back(from_half(to_half(static_cast<float>(v))));
      }
    }
    return out;
  };
  struct Probe {
    const char* name;
    Mutation mutation;
    bool must_pass;
  };
  const Probe probes[] = {
      {"correct kernel (FP16-rounded reference)", Mutation::kNone, true},
      {"one gate K block skipped", Mutation::kDropGateKBlock, false},
      {"wrong W2 scale block", Mutation::kWrongW2Scale, false},
      {"two routing weights swapped", Mutation::kSwappedRouteWeight, false},
  };
  for (const Probe& probe : probes) {
    const Comparison r = compare(ref, played(probe.mutation));
    const bool as_expected = r.ok == probe.must_pass;
    std::printf("[%s] mutation probe (host): %s -> %s, relL2=%.3e max_abs=%.5f cos=%.7f\n",
                as_expected ? "PASS" : "FAIL", probe.name,
                r.ok ? "accepted" : "rejected", r.rel_l2, r.max_abs, r.cosine);
    if (!as_expected) ++g_failures;
  }
}

}  // namespace

int main() {
  run_mutation_probe();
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
      // Same shapes with room for one slice: W2 runs one stripe per hidden slice.
      {200, 8, 4, 384, 128, 7, true},
      {517, 16, 8, 1024, 512, 16, true},
  };
  // Every visible device runs every case with the linked library, which runs the kernel family
  // of its own architecture (sm_70 or sm_75) on whatever device it is given. Run each library
  // only on cards of its architecture.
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
