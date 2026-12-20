// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// NVFP4 grouped MoE prefill (`onecat_moe_nvfp4_grouped_forward`, tiled prefill
// path) against a strict FP64 host reference, in the weight format of the library
// (FRAG75 in lib1cat_sm75.so, QPN2 and VEC4 in lib1cat_sm70.so). Each library
// contains the kernels of its own architecture, so running this test against
// each library on a card of its architecture covers that architecture's
// kernels with the same reference. Token counts run from 1 to above the skinny-path
// limit (queried from the library) of every architecture, so both the skinny and the
// tiled prefill path are covered.
//
// Cases cover partial 64/96-row tiles, empty experts, a hidden size that is not
// a multiple of 128 (partial W2 strip), odd 32-column tile counts, GeGLU, the
// SwiGLU clamp, per-expert output scales and the gated shared expert.
//
//   test_moe_nvfp4_prefill                  run all cases against the reference
//   test_moe_nvfp4_prefill --dump <file>    also write all outputs (fp16) to <file>
//   test_moe_nvfp4_prefill --case <name>    run the single case <name>
//   test_moe_nvfp4_prefill --compare a b    compare two dump files (max |diff|,
//                                           bit-identical element count)

#include "kernels/moe/moe_skinny_sm75_grid.h"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

// Weight formats under test: the native Turing kernels read only FRAG75, the
// Volta kernels QPN2 and VEC4.
enum class Format { kQpn2, kVec4, kFrag75 };
std::vector<Format> g_formats;
const char* format_name(Format f) {
  return f == Format::kQpn2 ? "QPN2" : (f == Format::kVec4 ? "VEC4" : "FRAG75");
}
std::vector<half> g_dump;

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

constexpr double kE2M1[16] = {0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
                              -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0};

double fp8_e4m3_to_f64(uint8_t b) {
  const uint32_t exp = (b >> 3) & 0x0Fu;
  const uint32_t man = b & 0x07u;
  const double mag =
      exp == 0u ? static_cast<double>(man) * std::ldexp(1.0, -9)
                : (1.0 + static_cast<double>(man) / 8.0) *
                      std::ldexp(1.0, static_cast<int>(exp) - 7);
  return (b & 0x80u) ? -mag : mag;
}

double silu(double v) { return v / (1.0 + std::exp(-v)); }
double gelu_tanh(double v) {
  return 0.5 * v *
         (1.0 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
}
double from_half(half v) { return static_cast<double>(__half2float(v)); }

// Every buffer starts on the first page of a fresh mapping that follows an unmapped page, so a
// kernel that reads in front of a tensor (a negative group index) faults here instead of
// reading a neighbouring buffer unnoticed (the pool of onecat_vram_alloc packs buffers).
struct DevBuf {
  void* ptr = nullptr;
  DevBuf(OnecatSession, size_t nbytes) {
    int device = 0;
    cudaGetDevice(&device);
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    size_t granularity = 0;
    ok_ = cuMemGetAllocationGranularity(&granularity, &prop,
                                        CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS;
    mapped_ = (std::max<size_t>(nbytes, 1) + granularity - 1) / granularity * granularity;
    guard_ = granularity;
    ok_ = ok_ && cuMemAddressReserve(&base_, guard_ + mapped_, 0, 0, 0) == CUDA_SUCCESS &&
          cuMemCreate(&handle_, mapped_, &prop, 0) == CUDA_SUCCESS &&
          cuMemMap(base_ + guard_, mapped_, 0, handle_, 0) == CUDA_SUCCESS;
    CUmemAccessDesc access = {};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    ok_ = ok_ && cuMemSetAccess(base_ + guard_, mapped_, &access, 1) == CUDA_SUCCESS;
    if (!ok_) {
      std::fprintf(stderr, "guarded allocation of %zu bytes failed\n", nbytes);
      std::exit(2);
    }
    ptr = reinterpret_cast<void*>(base_ + guard_);
  }
  ~DevBuf() {
    cuMemUnmap(base_ + guard_, mapped_);
    cuMemRelease(handle_);
    cuMemAddressFree(base_, guard_ + mapped_);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

 private:
  bool ok_ = false;
  CUdeviceptr base_ = 0;
  CUmemGenericAllocationHandle handle_ = 0;
  size_t guard_ = 0, mapped_ = 0;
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
  const char* name;
  int tokens, experts, top_k, hidden, inter;
  int active_experts;  // experts [0, active) receive tokens
  bool geglu;
  float swiglu_limit;
  bool per_expert_scale;
  bool shared;
};

// Host copy of one case: raw checkpoint format (E2M1 nibble pairs, FP8 E4M3 scales per 16 k).
struct Problem {
  Case c;
  std::vector<uint8_t> w13, s13, w2, s2;
  std::vector<float> gs13, gs2, pes, wts;
  std::vector<half> x, shared_out, shared_gate;
  std::vector<int32_t> ids;
};

Problem make_problem(const Case& c, uint32_t seed) {
  const int M = c.tokens, E = c.experts, K = c.top_k, H = c.hidden, I = c.inter;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> act_dist(-1.0f, 1.0f);
  std::uniform_real_distribution<float> wgt_dist(0.1f, 1.0f);
  Problem p{c, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}};
  p.w13.resize(static_cast<size_t>(E) * 2 * I * (H / 2));
  p.s13.resize(static_cast<size_t>(E) * 2 * I * (H / 16));
  p.w2.resize(static_cast<size_t>(E) * H * (I / 2));
  p.s2.resize(static_cast<size_t>(E) * H * (I / 16));
  for (auto& b : p.w13) b = static_cast<uint8_t>(rng());
  for (auto& b : p.w2) b = static_cast<uint8_t>(rng());
  auto make_scale = [&]() { return static_cast<uint8_t>(0x28u + rng() % 16u); };
  for (auto& b : p.s13) b = make_scale();
  for (auto& b : p.s2) b = make_scale();
  p.gs13.resize(E);
  p.gs2.resize(E);
  p.pes.resize(E);
  for (int e = 0; e < E; ++e) {
    p.gs13[e] = 0.02f + 0.13f * wgt_dist(rng);
    p.gs2[e] = 0.02f + 0.13f * wgt_dist(rng);
    p.pes[e] = 0.5f + wgt_dist(rng);
  }
  p.x.resize(static_cast<size_t>(M) * H);
  for (auto& v : p.x) v = __float2half(act_dist(rng));
  p.shared_out.resize(static_cast<size_t>(M) * H);
  p.shared_gate.resize(M);
  for (auto& v : p.shared_out) v = __float2half(act_dist(rng));
  for (auto& v : p.shared_gate) v = __float2half(act_dist(rng) * 4.0f);
  p.ids.resize(static_cast<size_t>(M) * K);
  p.wts.resize(static_cast<size_t>(M) * K);
  for (int t = 0; t < M; ++t) {
    std::vector<int> pool(c.active_experts);
    std::iota(pool.begin(), pool.end(), 0);
    std::shuffle(pool.begin(), pool.end(), rng);
    for (int k = 0; k < K; ++k) {
      p.ids[t * K + k] = pool[k];
      p.wts[t * K + k] = wgt_dist(rng);
    }
  }
  return p;
}

// Error bound of the kernel against the exact result, derived from its arithmetic. With
// u16 = 2^-11 (FP16 rounding to nearest) and u32 = 2^-24 (FP32):
//   * Weights and activations are FP16 and the weight dequantization (E2M1 x E4M3 scale x 2^7) is
//     exact, so every product of the tensor cores is exact; each FP32 accumulation of n terms
//     errs by at most n * 2 * u32 * (sum of the absolute terms) (the factor 2 allows the hardware
//     to truncate instead of rounding).
//   * g, u of slot (t, e): error dg, du <= (H + 8) * 2 * u32 * (sum |x||W13|) (scales included).
//   * The activation a = F(g, u) (SwiGLU / GeGLU, clamp) is evaluated in FP32 with approximate
//     exp / reciprocal (8 u32 relative) and stored as FP16 (u16 relative). Its sensitivity is
//     |dF/du| = |fn(g)| and |dF/dg| <= 1.13 |u| (largest slope of SiLU 1.0998 and tanh-GELU 1.13).
//     da <= (u16 + 8 u32) |a| + 1.13 |u| dg + |fn(g)| du.
//   * W2: y_o = sum_j W2[o][j] a_j in FP32 (I terms), stored as FP16 (u16 |y|):
//     dy_o <= sum_j |W2[o][j]| da_j + ((I + 8) * 2 * u32 + u16) * sum_j |W2[o][j]||a_j|.
//   * The route sum is FP32 over K slots plus the shared expert, and the output is FP16:
//     bound_o = sum_k |r_k| dy_ko + ((K + 8) * 2 * u32 + u16) * (sum_k |r_k| Yabs_ko + |shared_o|),
//     with r_k = route weight (x per-expert scale).
// The bound is a worst case: the measured error is far below it, but a wrong kernel is not.
constexpr double kU16 = 1.0 / 2048.0;
constexpr double kU32 = 1.0 / 16777216.0;

enum class Mutation {
  kNone,
  kDropGateKBlock,     // the first k16 block of the gate sum is skipped
  kWrongW2Scale,       // W2 reads the scale of the next k16 block
  kSwappedRouteWeight, // the route weights of the first two slots are exchanged
  kWrongActivation,    // GeGLU where SwiGLU is configured and vice versa
  kWrongGlobalScale,   // W2 uses the W13 global scale
};

struct RefToken {
  std::vector<double> value, bound;
};

double weight_value(const std::vector<uint8_t>& codes,
                    const std::vector<uint8_t>& scales, double gscale, int e,
                    int rows, int row, int cols, int col, int scale_col) {
  const size_t base = (static_cast<size_t>(e) * rows + row);
  const uint8_t byte = codes[base * (cols / 2) + col / 2];
  const uint8_t nib = (col & 1) ? (byte >> 4) : (byte & 0x0F);
  return kE2M1[nib] * fp8_e4m3_to_f64(scales[base * (cols / 16) + scale_col / 16]) * gscale;
}

// FP64 result of token `t` for the configured case (mutation kNone) or of a wrong kernel
// (mutation), with the derived bound. With `played`, the result rounds where the real kernel
// rounds (activation, per-slot output and final output to FP16): the host probe plays a
// correct kernel with it.
RefToken reference_token(const Problem& p, int t, Mutation mutation, bool played) {
  const Case& c = p.c;
  const int K = c.top_k, H = c.hidden, I = c.inter;
  const auto round16 = [&](double v) { return played ? from_half(__float2half(static_cast<float>(v))) : v; };
  RefToken r{std::vector<double>(H, 0.0), std::vector<double>(H, 0.0)};
  std::vector<double> route_abs(H, 0.0);
  const bool geglu = mutation == Mutation::kWrongActivation ? !c.geglu : c.geglu;
  for (int k = 0; k < K; ++k) {
    const int e = p.ids[t * K + k];
    double route = p.wts[t * K + (mutation == Mutation::kSwappedRouteWeight && k < 2 ? 1 - k : k)] *
                   (c.per_expert_scale ? p.pes[e] : 1.0);
    const double route_bound_w = std::abs(p.wts[t * K + k]) * (c.per_expert_scale ? p.pes[e] : 1.0);
    std::vector<double> act(I), act_bound(I);
    for (int j = 0; j < I; ++j) {
      double g = 0.0, u = 0.0, g_abs = 0.0, u_abs = 0.0;
      for (int q = 0; q < H; ++q) {
        const double xv = from_half(p.x[static_cast<size_t>(t) * H + q]);
        const double wg = weight_value(p.w13, p.s13, p.gs13[e], e, 2 * I, j, H, q, q);
        const double wu = weight_value(p.w13, p.s13, p.gs13[e], e, 2 * I, I + j, H, q, q);
        if (!(mutation == Mutation::kDropGateKBlock && q < 16)) g += xv * wg;
        u += xv * wu;
        g_abs += std::abs(xv * wg);
        u_abs += std::abs(xv * wu);
      }
      const double dg = (H + 8) * 2.0 * kU32 * g_abs, du = (H + 8) * 2.0 * kU32 * u_abs;
      if (c.swiglu_limit > 0.0f) {
        g = std::min(g, static_cast<double>(c.swiglu_limit));
        u = std::min(std::max(u, -static_cast<double>(c.swiglu_limit)),
                     static_cast<double>(c.swiglu_limit));
      }
      const double fn = geglu ? gelu_tanh(g) : silu(g);
      act[j] = round16(fn * u);
      act_bound[j] = (kU16 + 8 * kU32) * std::abs(fn * u) + 1.13 * std::abs(u) * dg + std::abs(fn) * du;
    }
    for (int o = 0; o < H; ++o) {
      double y = 0.0, y_abs = 0.0, y_err = 0.0;
      const double gs2 = mutation == Mutation::kWrongGlobalScale ? p.gs13[e] : p.gs2[e];
      for (int j = 0; j < I; ++j) {
        const int scale_j = mutation == Mutation::kWrongW2Scale ? (j + 16) % I : j;
        const double w = weight_value(p.w2, p.s2, gs2, e, H, o, I, j, scale_j);
        y += act[j] * w;
        y_abs += std::abs(act[j] * w);
        y_err += std::abs(weight_value(p.w2, p.s2, p.gs2[e], e, H, o, I, j, j)) * act_bound[j];
      }
      y = round16(y);
      const double y_bound = y_err + ((I + 8) * 2.0 * kU32 + kU16) * y_abs;
      r.value[o] += route * y;
      r.bound[o] += route_bound_w * y_bound;
      route_abs[o] += route_bound_w * y_abs;
    }
  }
  for (int o = 0; o < H; ++o) {
    double shared_term = 0.0;
    if (c.shared) {
      const double gate = 1.0 / (1.0 + std::exp(-from_half(p.shared_gate[t])));
      shared_term = gate * from_half(p.shared_out[static_cast<size_t>(t) * H + o]);
      r.value[o] += shared_term;
    }
    r.bound[o] += ((K + 8) * 2.0 * kU32 + kU16) * (route_abs[o] + std::abs(shared_term));
    r.value[o] = round16(r.value[o]);
  }
  return r;
}

struct Comparison {
  double max_abs = 0.0, max_ratio = 0.0, mean_bound = 0.0, mean_ref = 0.0;
  int nans = 0;
  bool ok = true;
};

// Every element must lie within its own bound.
Comparison compare(const std::vector<RefToken>& ref, const std::vector<std::vector<double>>& got) {
  Comparison r;
  size_t count = 0;
  for (size_t si = 0; si < ref.size(); ++si) {
    for (size_t o = 0; o < ref[si].value.size(); ++o) {
      const double g = got[si][o];
      if (std::isnan(g) || std::isinf(g)) ++r.nans;
      const double d = std::abs(ref[si].value[o] - g);
      r.max_abs = std::max(r.max_abs, d);
      r.max_ratio = std::max(r.max_ratio, d / ref[si].bound[o]);
      r.mean_bound += ref[si].bound[o];
      r.mean_ref += std::abs(ref[si].value[o]);
      ++count;
    }
  }
  r.mean_bound /= static_cast<double>(count);
  r.mean_ref /= static_cast<double>(count);
  r.ok = r.nans == 0 && r.max_ratio <= 1.0;
  return r;
}

// The comparison is only worth its bound if it notices real mistakes. This host-only probe plays
// a correct kernel (the FP64 reference rounded where the kernel rounds) and kernels with one
// deliberate mistake against the same comparison: the correct one must pass, the others fail.
void run_mutation_probe() {
  const Case probe_case = {"probe", 40, 8, 3, 256, 128, 8, false, 10.0f, true, true};
  const Problem p = make_problem(probe_case, 4242);
  std::vector<RefToken> exact;
  const int tokens[] = {0, 7, 19, 39};
  for (int t : tokens) exact.push_back(reference_token(p, t, Mutation::kNone, false));
  struct Probe {
    const char* name;
    Mutation mutation;
    bool must_pass;
  };
  const Probe probes[] = {
      {"correct kernel (reference rounded to FP16)", Mutation::kNone, true},
      {"first k16 block of the gate sum skipped", Mutation::kDropGateKBlock, false},
      {"W2 reads the scale of the next k16 block", Mutation::kWrongW2Scale, false},
      {"route weights of the first two slots exchanged", Mutation::kSwappedRouteWeight, false},
      {"GeGLU instead of SwiGLU", Mutation::kWrongActivation, false},
      {"W2 uses the W13 global scale", Mutation::kWrongGlobalScale, false},
  };
  for (const Probe& probe : probes) {
    std::vector<std::vector<double>> got;
    for (int t : tokens) got.push_back(reference_token(p, t, probe.mutation, true).value);
    const Comparison r = compare(exact, got);
    const bool as_expected = r.ok == probe.must_pass;
    std::printf("[%s] mutation probe (host): %s -> %s, max_abs=%.5f max|d|/bound=%.3f\n",
                as_expected ? "PASS" : "FAIL", probe.name, r.ok ? "accepted" : "rejected",
                r.max_abs, r.max_ratio);
    if (!as_expected) ++g_failures;
  }
}

bool same_launch(const onecat::sm75::SkinnyLaunch& a, const onecat::sm75::SkinnyLaunch& b) {
  return a.token_blocks == b.token_blocks && a.ctas_per_sm == b.ctas_per_sm &&
         a.items_per_cta == b.items_per_cta;
}

// The launch rules of the Turing skinny kernels are pure functions (moe_skinny_sm75_grid.h).
// Host only: their values on both sides of every threshold, whole launches on 72 SMs (RTX 8000),
// and that a paired grid takes every expert group exactly once.
void check_launch_rules() {
  using namespace onecat::sm75;
  int bad = 0;
  auto expect = [&](bool ok, const char* what) {
    if (ok) return;
    std::printf("[FAIL] launch rule: %s\n", what);
    ++bad;
  };
  // 3.5 slots per expert: 288 experts, top-k 8.
  expect(skinny_single_token_block({125, 4096, 2048, 8, 288}), "125 tokens: one token block");
  expect(!skinny_single_token_block({126, 4096, 2048, 8, 288}), "126 tokens: two token blocks");
  expect(skinny_equal_items({8, 256, 128, 8, 64}), "8 tokens: equal items");
  expect(!skinny_equal_items({9, 256, 128, 8, 72}), "9 tokens: items differ");
  // Two equal waves: more than one wave and less than one and a half.
  expect(skinny_items_per_cta(288, 288) == 1, "one full wave stays");
  expect(skinny_items_per_cta(289, 288) == 2, "one CTA over a wave: paired");
  expect(skinny_items_per_cta(431, 288) == 2, "below one and a half waves: paired");
  expect(skinny_items_per_cta(432, 288) == 1, "one and a half waves stay");
  expect(skinny_items_per_cta(864, 288) == 1, "three full waves stay");
  // Of two resident counts: one wave first, else the fuller last wave.
  expect(skinny_pick_resident(360, 360, 432) == 360, "fits the instance with fewer CTAs");
  expect(skinny_pick_resident(361, 360, 432) == 432, "fits only the instance with more CTAs");
  expect(skinny_pick_resident(432, 360, 432) == 432, "fills the instance with more CTAs");
  expect(skinny_pick_resident(512, 360, 432) == 360, "last wave 152 of 360 against 80 of 432");
  expect(skinny_pick_resident(768, 360, 432) == 432, "last wave 48 of 360 against 336 of 432");
  expect(skinny_pick_resident(720, 360, 432) == 360, "two full waves of 360");
  // Whole launches on 72 SMs. W13: 22 tile pairs x 16 groups = 352 items on 288 resident CTAs.
  expect(same_launch(skinny_w13_launch({2, 2816, 704, 8, 16}, 72), {1, 4, 2}), "W13 352 items");
  expect(same_launch(skinny_w13_launch({1, 4096, 2048, 8, 8}, 72), {1, 4, 1}), "W13 512 items");
  expect(same_launch(skinny_w13_launch({9, 2048, 512, 8, 24}, 72), {1, 4, 1}),
         "W13 384 items that differ");
  expect(same_launch(skinny_w13_launch({7, 256, 128, 8, 16}, 72), {2, 4, 1}), "W13 two blocks");
  // W2: CTA strips x groups on 360 or 432 resident CTAs.
  expect(same_launch(skinny_w2_launch({1, 4096, 2048, 8, 8}, 32, 72), {1, 5, 1}), "W2 256 items");
  expect(same_launch(skinny_w2_launch({2, 4096, 2048, 6, 12}, 32, 72), {1, 6, 1}), "W2 384 items");
  expect(same_launch(skinny_w2_launch({4, 2048, 512, 8, 32}, 16, 72), {1, 5, 2}), "W2 512 items");
  expect(same_launch(skinny_w2_launch({4, 4096, 2048, 6, 24}, 32, 72), {1, 6, 1}), "W2 768 items");
  expect(same_launch(skinny_w2_launch({9, 2048, 512, 8, 24}, 16, 72), {1, 5, 1}),
         "W2 384 items that differ");
  expect(same_launch(skinny_w2_launch({7, 256, 128, 8, 16}, 2, 72), {2, 4, 1}), "W2 two blocks");
  for (int groups = 1; groups <= 65; ++groups) {
    for (int per_cta = 1; per_cta <= 2; ++per_cta) {
      std::vector<int> taken(groups, 0);
      const int rows = skinny_grid_rows(groups, per_cta);
      for (int y = 0; y < rows; ++y) {
        for (int item = 0; item < per_cta; ++item) {
          if (y + item * rows < groups) ++taken[y + item * rows];
        }
      }
      expect(std::all_of(taken.begin(), taken.end(), [](int n) { return n == 1; }),
             "a grid takes every group once");
    }
  }
  std::printf("[%s] launch rules of the Turing skinny kernels (host)\n", bad ? "FAIL" : "PASS");
  g_failures += bad;
}

// Shapes that take the special launches of the Turing skinny kernels on a device with `sm_count`
// SMs: both grids with two groups per CTA (an even and an odd number of groups) and the W2
// instance with more resident CTAs. A launch nobody found a shape for is a failure, so no device
// leaves one of them untested without saying so.
void add_launch_rule_cases(int sm_count, std::vector<Case>& cases) {
  using namespace onecat::sm75;
  constexpr int kExperts = 96;  // more than 8 tokens x top-k 10: one group per slot
  struct Target {
    const char* name;
    bool w2;
    bool odd_groups;
    SkinnyLaunch want;
  };
  const Target targets[] = {
      {"skinny_w13_paired", false, false, {1, kSkinnyW13CtasPerSm, 2}},
      {"skinny_w13_paired_odd", false, true, {1, kSkinnyW13CtasPerSm, 2}},
      {"skinny_w2_paired", true, false, {1, kSkinnyW2CtasPerSm, 2}},
      {"skinny_w2_paired_odd", true, true, {1, kSkinnyW2CtasPerSm, 2}},
      {"skinny_w2_lean", true, false, {1, kSkinnyW2CtasPerSmLean, 1}},
  };
  const int sizes[] = {128, 256, 512, 1024, 2048, 4096};
  for (const Target& t : targets) {
    bool found = false;
    for (int size : sizes) {
      // The kernel under test gets the swept size, the other one stays small.
      const int hidden = t.w2 ? size : 128, inter = t.w2 ? 128 : size;
      for (int tokens = 1; tokens <= kSkinnyTokensPerBlock && !found; ++tokens) {
        for (int top_k = 2; top_k <= 10 && !found; ++top_k) {
          const int groups = tokens * top_k;
          if ((groups % 2 != 0) != t.odd_groups) continue;
          const SkinnyDims dims = {tokens, hidden, inter, top_k, groups};
          const SkinnyLaunch got = t.w2 ? skinny_w2_launch(dims, hidden / 128, sm_count)
                                        : skinny_w13_launch(dims, sm_count);
          if (!same_launch(got, t.want)) continue;
          std::printf("[info] %s on %d SMs: tokens=%d top_k=%d H=%d I=%d\n", t.name, sm_count,
                      tokens, top_k, hidden, inter);
          cases.push_back({t.name, tokens, kExperts, top_k, hidden, inter, kExperts,
                           false, 0.0f, tokens % 2 == 0, false});
          found = true;
        }
      }
      if (found) break;
    }
    if (!found) {
      std::printf("[FAIL] no shape takes the launch %s on %d SMs\n", t.name, sm_count);
      ++g_failures;
    }
  }
}

bool run_case(OnecatSession sess, OnecatStream stream, const Case& c,
              uint32_t seed) {
  const int M = c.tokens, E = c.experts, K = c.top_k, H = c.hidden, I = c.inter;
  const int S = M * K;
  Problem prob = make_problem(c, seed);
  std::mt19937 rng(seed + 1000);
  auto& w13 = prob.w13; auto& s13 = prob.s13; auto& w2 = prob.w2; auto& s2 = prob.s2;
  auto& gs13 = prob.gs13; auto& gs2 = prob.gs2; auto& pes = prob.pes; auto& wts = prob.wts;
  auto& x = prob.x; auto& shared_out = prob.shared_out; auto& shared_gate = prob.shared_gate;
  auto& ids = prob.ids;

  const size_t ws_bytes = (8u << 20) +
                          static_cast<size_t>(S) * (I + H) * sizeof(half) * 2 +
                          static_cast<size_t>(S + E) * 64u;
  DevBuf d_x(sess, x.size() * 2), d_w13(sess, w13.size()), d_s13(sess, s13.size());
  DevBuf d_w2(sess, w2.size()), d_s2(sess, s2.size());
  DevBuf d_gs13(sess, E * 4), d_gs2(sess, E * 4), d_pes(sess, E * 4);
  DevBuf d_ids(sess, S * 4), d_wts(sess, S * 4);
  DevBuf d_sh(sess, shared_out.size() * 2), d_shg(sess, M * 2);
  DevBuf d_out(sess, static_cast<size_t>(M) * H * 2), d_ws(sess, ws_bytes);
  CHECK_OK(upload(d_x.ptr, x, stream));
  CHECK_OK(upload(d_w13.ptr, w13, stream));
  CHECK_OK(upload(d_s13.ptr, s13, stream));
  CHECK_OK(upload(d_w2.ptr, w2, stream));
  CHECK_OK(upload(d_s2.ptr, s2, stream));
  CHECK_OK(upload(d_gs13.ptr, gs13, stream));
  CHECK_OK(upload(d_gs2.ptr, gs2, stream));
  CHECK_OK(upload(d_pes.ptr, pes, stream));
  CHECK_OK(upload(d_ids.ptr, ids, stream));
  CHECK_OK(upload(d_wts.ptr, wts, stream));
  CHECK_OK(upload(d_sh.ptr, shared_out, stream));
  CHECK_OK(upload(d_shg.ptr, shared_gate, stream));

  // Reference for a sample of tokens (first, last, tile edges, random).
  std::vector<int> sample = {0, M - 1, std::min(M - 1, 63),
                             std::min(M - 1, 64), M / 2};
  for (int i = 0; i < 4; ++i) sample.push_back(static_cast<int>(rng() % M));
  std::sort(sample.begin(), sample.end());
  sample.erase(std::unique(sample.begin(), sample.end()), sample.end());
  std::vector<RefToken> ref;
  for (int t : sample) ref.push_back(reference_token(prob, t, Mutation::kNone, false));

  bool all_ok = true;
  for (const Format format : g_formats) {
    const bool vec4 = format == Format::kVec4;
    const OnecatQuantLayout layout = format == Format::kFrag75
                                         ? ONECAT_LAYOUT_NVFP4_FRAG75
                                         : ONECAT_LAYOUT_NVFP4_QPN2;
    DevBuf q13(sess, w13.size()), qs13(sess, s13.size());
    DevBuf q2(sess, w2.size()), qs2(sess, s2.size());
    OnecatMoeNvfp4PrepackDesc p13{d_w13.ptr, d_s13.ptr, q13.ptr, qs13.ptr, E,
                                  2 * I,     H,         vec4, true, layout, ONECAT_LAYOUT_NVFP4_RAW};
    OnecatMoeNvfp4PrepackDesc p2{d_w2.ptr, d_s2.ptr, q2.ptr, qs2.ptr, E,
                                 H,        I,        vec4, false, layout, ONECAT_LAYOUT_NVFP4_RAW};
    CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&p13, stream));
    CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&p2, stream));

    OnecatMoeNvfp4GroupedDesc gd{};
    gd.hidden_states = d_x.ptr;
    gd.w13_codes = q13.ptr;
    gd.w13_scales = qs13.ptr;
    gd.w13_gscales = static_cast<const float*>(d_gs13.ptr);
    gd.w2_codes = q2.ptr;
    gd.w2_scales = qs2.ptr;
    gd.w2_gscales = static_cast<const float*>(d_gs2.ptr);
    gd.expert_ids = static_cast<const int32_t*>(d_ids.ptr);
    gd.expert_weights = static_cast<const float*>(d_wts.ptr);
    gd.shared_out = c.shared ? d_sh.ptr : nullptr;
    gd.shared_gate_logits = c.shared ? d_shg.ptr : nullptr;
    gd.output = d_out.ptr;
    gd.workspace = d_ws.ptr;
    gd.workspace_bytes = ws_bytes;
    gd.num_tokens = M;
    gd.num_experts = E;
    gd.top_k = K;
    gd.hidden_size = H;
    gd.intermediate_size = I;
    gd.swiglu_limit = c.swiglu_limit;
    gd.layout = layout;
    gd.vec4_interleaved = vec4;
    gd.per_expert_scale =
        c.per_expert_scale ? static_cast<const float*>(d_pes.ptr) : nullptr;
    gd.activation = c.geglu ? ONECAT_MOE_ACT_GEGLU : ONECAT_MOE_ACT_SWIGLU;
    CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &gd, stream));

    std::vector<half> out(static_cast<size_t>(M) * H);
    CHECK_OK(download(out, d_out.ptr, stream));
    g_dump.insert(g_dump.end(), out.begin(), out.end());

    std::vector<std::vector<double>> got;
    for (int t : sample) {
      std::vector<double> row(H);
      for (int o = 0; o < H; ++o) row[o] = from_half(out[static_cast<size_t>(t) * H + o]);
      got.push_back(std::move(row));
    }
    const Comparison cmp = compare(ref, got);
    const bool ok = cmp.ok;
    std::printf("[%s] nvfp4_prefill %-12s %s M=%d E=%d(active %d) K=%d H=%d I=%d "
                "max_abs=%.5f max|d|/bound=%.4f (mean bound %.5f, mean |ref| %.5f) nans=%d\n",
                ok ? "PASS" : "FAIL", c.name, format_name(format), M, E,
                c.active_experts, K, H, I, cmp.max_abs, cmp.max_ratio,
                cmp.mean_bound, cmp.mean_ref, cmp.nans);
    if (!ok) {
      ++g_failures;
      all_ok = false;
    }
  }
  return all_ok;
}

// FRAG75 packed from the QPN2 layout of a .1cw file must equal FRAG75 packed from
// the RAW checkpoint bytes (0 differing bytes in codes and scales).
bool check_frag75_from_qpn2(OnecatSession sess, OnecatStream stream,
                            int E, int N, int K, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> raw(static_cast<size_t>(E) * N * (K / 2));
  std::vector<uint8_t> raw_scales(static_cast<size_t>(E) * N * (K / 16));
  for (auto& b : raw) b = static_cast<uint8_t>(rng());
  for (auto& b : raw_scales) b = static_cast<uint8_t>(rng());
  DevBuf d_raw(sess, raw.size()), d_raw_s(sess, raw_scales.size());
  DevBuf d_qpn(sess, raw.size()), d_qpn_s(sess, raw_scales.size());
  DevBuf d_a(sess, raw.size()), d_a_s(sess, raw_scales.size());
  DevBuf d_b(sess, raw.size()), d_b_s(sess, raw_scales.size());
  CHECK_OK(upload(d_raw.ptr, raw, stream));
  CHECK_OK(upload(d_raw_s.ptr, raw_scales, stream));
  OnecatMoeNvfp4PrepackDesc to_qpn{d_raw.ptr, d_raw_s.ptr, d_qpn.ptr, d_qpn_s.ptr,
                                   E,         N,           K,         false,
                                   false,     ONECAT_LAYOUT_NVFP4_QPN2,
                                   ONECAT_LAYOUT_NVFP4_RAW};
  OnecatMoeNvfp4PrepackDesc from_raw{d_raw.ptr, d_raw_s.ptr, d_a.ptr, d_a_s.ptr,
                                     E,         N,           K,        false,
                                     false,     ONECAT_LAYOUT_NVFP4_FRAG75,
                                     ONECAT_LAYOUT_NVFP4_RAW};
  OnecatMoeNvfp4PrepackDesc from_qpn{d_qpn.ptr, d_qpn_s.ptr, d_b.ptr, d_b_s.ptr,
                                     E,         N,           K,         false,
                                     false,     ONECAT_LAYOUT_NVFP4_FRAG75,
                                     ONECAT_LAYOUT_NVFP4_QPN2};
  CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&to_qpn, stream));
  CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&from_raw, stream));
  CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&from_qpn, stream));
  std::vector<uint8_t> a(raw.size()), b(raw.size());
  std::vector<uint8_t> as(raw_scales.size()), bs(raw_scales.size());
  CHECK_OK(download(a, d_a.ptr, stream));
  CHECK_OK(download(b, d_b.ptr, stream));
  CHECK_OK(download(as, d_a_s.ptr, stream));
  CHECK_OK(download(bs, d_b_s.ptr, stream));
  size_t diff = 0;
  for (size_t i = 0; i < a.size(); ++i) diff += a[i] != b[i];
  for (size_t i = 0; i < as.size(); ++i) diff += as[i] != bs[i];
  std::printf("[%s] frag75_from_qpn2 E=%d N=%d K=%d differing bytes=%zu\n",
              diff == 0 ? "PASS" : "FAIL", E, N, K, diff);
  if (diff != 0) ++g_failures;
  return diff == 0;
}

int compare_dumps(const char* a, const char* b) {
  auto read = [](const char* path) {
    std::vector<uint16_t> v;
    FILE* f = std::fopen(path, "rb");
    if (!f) {
      std::fprintf(stderr, "cannot open %s\n", path);
      std::exit(2);
    }
    uint16_t buf[4096];
    size_t n;
    while ((n = std::fread(buf, 2, 4096, f)) > 0) v.insert(v.end(), buf, buf + n);
    std::fclose(f);
    return v;
  };
  const auto va = read(a), vb = read(b);
  if (va.size() != vb.size()) {
    std::printf("size mismatch: %zu vs %zu\n", va.size(), vb.size());
    return 1;
  }
  size_t identical = 0;
  double max_diff = 0.0;
  for (size_t i = 0; i < va.size(); ++i) {
    if (va[i] == vb[i]) ++identical;
    half ha, hb;
    std::memcpy(&ha, &va[i], 2);
    std::memcpy(&hb, &vb[i], 2);
    max_diff = std::max(max_diff, std::abs(from_half(ha) - from_half(hb)));
  }
  std::printf("elements=%zu bit-identical=%zu (%.4f%%) max|diff|=%.6f\n",
              va.size(), identical, 100.0 * identical / va.size(), max_diff);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 4 && std::strcmp(argv[1], "--compare") == 0)
    return compare_dumps(argv[2], argv[3]);
  const char* dump_path =
      (argc == 3 && std::strcmp(argv[1], "--dump") == 0) ? argv[2] : nullptr;
  const char* only_case =
      (argc == 3 && std::strcmp(argv[1], "--case") == 0) ? argv[2] : nullptr;

  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) == ONECAT_OK)
    std::printf("Device 0: %s (sm_%d%d)\n", info.name, info.sm_major,
                info.sm_minor);
#if defined(ONECAT_TARGET_SM75)
  g_formats = {Format::kFrag75};
#else
  g_formats = {Format::kQpn2, Format::kVec4};
#endif
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "onecat_session_create failed: %s\n",
                 onecat_last_error());
    return 1;
  }
  OnecatStream stream = onecat_session_compute_stream(sess);

  std::vector<Case> cases = {
      // name tokens E k H I active geglu limit per_expert_scale shared
      {"base", 600, 8, 2, 256, 128, 8, false, 0.0f, false, false},
      {"limit+pes", 700, 6, 3, 160, 96, 6, false, 10.0f, true, false},
      {"geglu_i160", 520, 16, 8, 128, 160, 16, true, 0.0f, false, true},
      {"empty_exp", 900, 5, 2, 96, 64, 3, false, 0.0f, true, true},
      {"wide", 1200, 32, 4, 512, 256, 32, false, 10.0f, false, false},
      // Skinny route (M <= 512 on Volta, up to 10 slots per expert on Turing): decode sizes,
      // one and two token blocks per pass, several chunks per group, empty
      // experts, GLM-like (k 8) and a Qwen4-like shape (H 2048, I 512, k 8).
      {"skinny_m1", 1, 16, 8, 256, 128, 16, false, 0.0f, false, false},
      {"skinny_m4_limit", 4, 16, 8, 256, 128, 16, false, 10.0f, true, true},
      {"skinny_m8_geglu_i160", 8, 16, 8, 128, 160, 16, true, 0.0f, false, true},
      {"skinny_m16_empty", 16, 12, 6, 96, 64, 6, false, 10.0f, true, false},
      {"m64_k10", 64, 24, 10, 160, 96, 12, false, 0.0f, false, false},
      {"m192_chunks", 192, 16, 8, 256, 128, 16, false, 0.0f, true, false},
      {"m216_empty", 216, 24, 8, 128, 64, 10, true, 0.0f, false, true},
      // H = 32 leaves two of the four K slices of the Turing W13 kernel without a k16 group.
      {"skinny_h32", 8, 8, 4, 32, 32, 8, false, 0.0f, false, false},
      // Slots per expert 3.0 (one token block) and 3.5 (two blocks): the Turing rule switches there.
      {"skinny_m6_one_block", 6, 16, 8, 256, 128, 16, false, 0.0f, false, false},
      {"skinny_m7_two_blocks", 7, 16, 8, 256, 128, 16, false, 0.0f, false, false},
      // A mid-size shape on which the bound separates (mean bound / mean |ref| below 0.1).
      {"skinny_mid_m8", 8, 32, 8, 512, 256, 32, false, 0.0f, true, false},
      {"mid_m64", 64, 32, 8, 512, 256, 32, false, 0.0f, false, true},
      {"mid_m200", 200, 32, 8, 512, 256, 32, false, 10.0f, true, false},
      {"skinny_qwen4_m4", 4, 64, 8, 2048, 512, 64, false, 0.0f, false, false},
      {"skinny_qwen4_m64", 64, 64, 8, 2048, 512, 64, false, 0.0f, true, true},
  };
  // Both sides of the skinny limit come from the library, which owns the value: Volta serves 512
  // tokens for every shape, Turing the tokens up to 10 slots per expert (at most 512).
  const bool turing = g_formats[0] == Format::kFrag75;
  const struct { int experts, top_k; } limit_shapes[] = {
      {24, 8}, {288, 8}, {256, 8}, {128, 8}, {512, 10}, {256, 6}, {1024, 2}};
  for (const auto& s : limit_shapes) {
    const int got = onecat_moe_nvfp4_skinny_max_tokens(s.experts, s.top_k);
    const int want = turing ? std::min(512, 10 * s.experts / s.top_k) : 512;
    if (got != want) {
      std::printf("[FAIL] onecat_moe_nvfp4_skinny_max_tokens(%d, %d) = %d, expected %d\n",
                  s.experts, s.top_k, got, want);
      ++g_failures;
    }
  }
  // On the limit and above it, for a small shape and for the Qwen4 shape (the skinny kernels
  // with several chunks per group against the tiled kernels).
  const int small_limit = onecat_moe_nvfp4_skinny_max_tokens(24, 8);
  const int qwen4_limit = onecat_moe_nvfp4_skinny_max_tokens(64, 8);
  cases.push_back({"skinny_at_limit", small_limit, 24, 8, 128, 64, 10, false, 10.0f, true, false});
  cases.push_back({"prefill_above_limit", small_limit + 8, 24, 8, 128, 64, 10, false, 0.0f, true, true});
  cases.push_back({"skinny_qwen4_at_limit", qwen4_limit, 64, 8, 2048, 512, 64, false, 0.0f, false, false});
  cases.push_back({"prefill_qwen4_above_limit", qwen4_limit + 8, 64, 8, 2048, 512, 64, false, 0.0f, true, true});
  if (turing) add_launch_rule_cases(info.sm_count, cases);
  uint32_t seed = 9090;
  if (!only_case) {
    run_mutation_probe();
    check_launch_rules();
    if (g_formats[0] == Format::kFrag75) {
      check_frag75_from_qpn2(sess, stream, 3, 96, 48, 77);
      check_frag75_from_qpn2(sess, stream, 4, 1024, 2048, 78);
    }
  }
  int cases_run = 0;
  for (const Case& c : cases) {
    if (!only_case || std::strcmp(only_case, c.name) == 0) {
      run_case(sess, stream, c, seed);
      ++cases_run;
    }
    ++seed;  // a case keeps its seed under --case
  }
  if (cases_run == 0) {
    std::printf("[FAIL] no case named '%s'\n", only_case);
    ++g_failures;
  }

  if (dump_path) {
    FILE* f = std::fopen(dump_path, "wb");
    std::fwrite(g_dump.data(), 2, g_dump.size(), f);
    std::fclose(f);
  }
  onecat_session_destroy(sess);
  std::printf(g_failures == 0 ? "ALL PASSED\n" : "FAILURES: %d\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
