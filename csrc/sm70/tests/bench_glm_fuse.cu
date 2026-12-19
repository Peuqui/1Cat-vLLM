// SPDX-License-Identifier: Apache-2.0
// Microbenchmark and check of the fused small kernels of the GLM-5.3-Flash verify round (M = 1..8
// rows): per fusion the sequence of kernels it replaces (the "old" path, built from library entry
// points that stay) against the fused kernel (the "new" path), at the real GLM shapes.
//
// Modes (first argument after the device):
//   check    old and new path must agree bit for bit (exit 1 otherwise); the CTest.
//   negctl   the new path runs with one input perturbed; exits 0 only if the comparison sees it.
//   bench    time per call in microseconds (lower is better) from CUDA graphs that rotate over
//            weight copies, so every call reads weights that are not in L2; the old and the new
//            variant alternate over `kRounds` rounds, median of `kReplays` replays per round.
//   dump F   write the OLD path's output bytes to F; with the library of another build in the
//            loader path this records what that build computed.
//   compare F  compare the old and the new path with such a dump, byte for byte.
//
// Usage: bench_glm_fuse [device] [check|negctl|bench|dump F|compare F] [section,...]
//   sections: mhc, router, gemm, plan (default: all); gemmtune (only when named) sweeps the CTA
//   shapes of the tensor-core GEMM

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "kernels/gemm/fp16_dense_tc_kernels.cuh"
#include "kernels/moe/skinny_moe_nvfp4_plan.cuh"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <map>
#include <vector>

#define CHECK_OK(expr)                                                         \
  do {                                                                         \
    OnecatStatus _st = (expr);                                                 \
    if (_st != ONECAT_OK) {                                                    \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %d '%s'\n", __FILE__, __LINE__, \
                   #expr, static_cast<int>(_st), onecat_last_error());         \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CU(expr)                                                         \
  do {                                                                         \
    cudaError_t _e = (expr);                                                   \
    if (_e != cudaSuccess) {                                                   \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %s\n", __FILE__, __LINE__,      \
                   #expr, cudaGetErrorString(_e));                             \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

namespace {

constexpr int kRounds = 6;
constexpr int kReplays = 15;
constexpr int kCallsPerGraph = 84;  // the mHC blocks of one verify round

enum class Mode { kCheck, kNegCtl, kBench, kDump, kCompare };

struct Options {
  Mode mode = Mode::kCheck;
  std::FILE* file = nullptr;
  bool negctl() const { return mode == Mode::kNegCtl; }
};
Options g_opt;

// A function of the library under test that an older build of it may lack: only the sections that
// call it fail then.
template <class Fn>
Fn library_symbol(const char* name) {
  void* sym = dlsym(RTLD_DEFAULT, name);
  // A dump only runs the old path, which is what the build without the new function has.
  if (sym == nullptr && g_opt.mode != Mode::kDump) {
    std::fprintf(stderr, "[FAIL] the loaded library has no %s\n", name);
    std::exit(1);
  }
  return reinterpret_cast<Fn>(sym);
}

struct Rng {
  uint64_t s;
  uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  // Uniform in [-1, 1).
  float uniform() {
    return static_cast<float>(next() >> 40) / 8388608.0f - 1.0f;
  }
};

template <class T>
T* device_copy(const std::vector<T>& host) {
  T* d = nullptr;
  CHECK_CU(cudaMalloc(&d, host.size() * sizeof(T)));
  CHECK_CU(cudaMemcpy(d, host.data(), host.size() * sizeof(T),
                      cudaMemcpyHostToDevice));
  return d;
}

template <class T>
T* device_zeros(size_t count) {
  T* d = nullptr;
  CHECK_CU(cudaMalloc(&d, count * sizeof(T)));
  CHECK_CU(cudaMemset(d, 0, count * sizeof(T)));
  return d;
}

template <class T>
std::vector<uint8_t> read_bytes(const T* d, size_t count) {
  std::vector<uint8_t> out(count * sizeof(T));
  CHECK_CU(cudaMemcpy(out.data(), d, out.size(), cudaMemcpyDeviceToHost));
  return out;
}

// Enqueues one call of a path; `slot` picks the weight copy.
using Enqueue = std::function<void(cudaStream_t, int slot)>;

struct Path {
  Enqueue enqueue;
  // Output regions of one call with slot 0, concatenated for the comparison.
  std::function<std::vector<uint8_t>()> read_outputs;
  std::function<void()> clear_outputs;
};

struct Verdict {
  bool ok;
  std::string text;
};

// A case with an `old_path` compares two paths of this library; a case without one (the old
// kernel is gone from the library) checks the new path against `verify` and is compared with the
// build that still has the old kernel through dump / compare, and by running `bench` with each
// build in the loader path.
struct Case {
  std::string name;
  int slots = 1;
  Path old_path, new_path;
  bool paired = true;
  // Unpaired: judges the output bytes of the new path against a reference.
  std::function<Verdict(const std::vector<uint8_t>&)> verify;
  // Unpaired, for a path that is not bit-identical to the baseline library: describes how the
  // output differs from the baseline's dump (never a failure).
  std::function<std::string(const std::vector<uint8_t>& baseline, const std::vector<uint8_t>& now)>
      describe_difference;
};

cudaGraphExec_t capture(cudaStream_t s, const Enqueue& e, int slots) {
  CHECK_CU(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
  for (int i = 0; i < kCallsPerGraph; ++i) e(s, i % slots);
  cudaGraph_t graph = nullptr;
  CHECK_CU(cudaStreamEndCapture(s, &graph));
  cudaGraphExec_t exec = nullptr;
  CHECK_CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  CHECK_CU(cudaGraphDestroy(graph));
  return exec;
}

double replay_us(cudaStream_t s, cudaGraphExec_t exec) {
  cudaEvent_t a, b;
  CHECK_CU(cudaEventCreate(&a));
  CHECK_CU(cudaEventCreate(&b));
  CHECK_CU(cudaEventRecord(a, s));
  CHECK_CU(cudaGraphLaunch(exec, s));
  CHECK_CU(cudaEventRecord(b, s));
  CHECK_CU(cudaEventSynchronize(b));
  float ms = 0;
  CHECK_CU(cudaEventElapsedTime(&ms, a, b));
  CHECK_CU(cudaEventDestroy(a));
  CHECK_CU(cudaEventDestroy(b));
  return 1000.0 * ms / kCallsPerGraph;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Median per-call time of the old and the new path, alternating A B A B.
void time_pair(cudaStream_t s, const Case& c, double* old_us, double* new_us) {
  cudaGraphExec_t exec[2] = {capture(s, c.old_path.enqueue, c.slots),
                             capture(s, c.new_path.enqueue, c.slots)};
  for (cudaGraphExec_t e : exec) replay_us(s, e);
  std::vector<double> samples[2];
  for (int round = 0; round < kRounds; ++round) {
    for (int i = 0; i < 2; ++i) {
      const int v = (round & 1) ? 1 - i : i;
      std::vector<double> reps;
      for (int r = 0; r < kReplays; ++r) reps.push_back(replay_us(s, exec[v]));
      samples[v].push_back(median(reps));
    }
  }
  *old_us = median(samples[0]);
  *new_us = median(samples[1]);
  for (cudaGraphExec_t e : exec) CHECK_CU(cudaGraphExecDestroy(e));
}

// Median per-call time of one path.
double time_single(cudaStream_t s, const Case& c) {
  cudaGraphExec_t exec = capture(s, c.new_path.enqueue, c.slots);
  replay_us(s, exec);
  std::vector<double> rounds;
  for (int round = 0; round < kRounds; ++round) {
    std::vector<double> reps;
    for (int r = 0; r < kReplays; ++r) reps.push_back(replay_us(s, exec));
    rounds.push_back(median(reps));
  }
  CHECK_CU(cudaGraphExecDestroy(exec));
  return median(rounds);
}

struct ByteDiff {
  size_t differing_bytes = 0;
  size_t total = 0;
};

ByteDiff diff_bytes(const std::vector<uint8_t>& a,
                    const std::vector<uint8_t>& b) {
  ByteDiff d;
  d.total = std::min(a.size(), b.size());
  if (a.size() != b.size()) d.differing_bytes = std::max(a.size(), b.size());
  for (size_t i = 0; i < d.total; ++i) d.differing_bytes += a[i] != b[i];
  return d;
}

// Runs both paths once with slot 0 and returns their outputs.
void run_once(cudaStream_t s, const Case& c, std::vector<uint8_t>* old_out,
              std::vector<uint8_t>* new_out) {
  c.old_path.clear_outputs();
  c.old_path.enqueue(s, 0);
  CHECK_CU(cudaStreamSynchronize(s));
  *old_out = c.old_path.read_outputs();
  if (g_opt.mode == Mode::kDump) return;
  c.new_path.clear_outputs();
  c.new_path.enqueue(s, 0);
  CHECK_CU(cudaStreamSynchronize(s));
  *new_out = c.new_path.read_outputs();
}

// Returns false when a bit comparison failed (modes check, compare); in negctl, when the
// perturbation went unnoticed.
bool run_unpaired_case(cudaStream_t s, const Case& c) {
  c.new_path.clear_outputs();
  c.new_path.enqueue(s, 0);
  CHECK_CU(cudaStreamSynchronize(s));
  const std::vector<uint8_t> out = c.new_path.read_outputs();
  switch (g_opt.mode) {
    case Mode::kCheck:
    case Mode::kBench: {
      const Verdict verdict = c.verify(out);
      if (g_opt.mode == Mode::kBench) {
        std::printf("%-44s %8.2f us  %s\n", c.name.c_str(), time_single(s, c),
                    verdict.text.c_str());
        std::fflush(stdout);
        return true;
      }
      std::printf("%-44s %s\n", c.name.c_str(), verdict.text.c_str());
      return verdict.ok;
    }
    case Mode::kNegCtl: {
      const Verdict verdict = c.verify(out);
      std::printf("%-44s %s\n", c.name.c_str(),
                  verdict.ok ? "PERTURBATION NOT SEEN" : "perturbation seen");
      return !verdict.ok;
    }
    case Mode::kDump:
      std::fwrite(out.data(), 1, out.size(), g_opt.file);
      return true;
    case Mode::kCompare: {
      std::vector<uint8_t> before(out.size());
      if (std::fread(before.data(), 1, before.size(), g_opt.file) != before.size()) {
        std::fprintf(stderr, "dump ends before %s\n", c.name.c_str());
        std::exit(1);
      }
      if (c.describe_difference) {
        std::printf("%-44s against the baseline: %s\n", c.name.c_str(),
                    c.describe_difference(before, out).c_str());
        return true;
      }
      const ByteDiff d = diff_bytes(before, out);
      std::printf("%-44s against the dump: %zu of %zu bytes differ\n", c.name.c_str(),
                  d.differing_bytes, d.total);
      return d.differing_bytes == 0;
    }
  }
  return false;
}

bool run_case(cudaStream_t s, const Case& c) {
  if (!c.paired) return run_unpaired_case(s, c);
  std::vector<uint8_t> old_out, new_out;
  run_once(s, c, &old_out, &new_out);
  switch (g_opt.mode) {
    case Mode::kCheck:
    case Mode::kNegCtl: {
      const ByteDiff d = diff_bytes(old_out, new_out);
      const bool negctl = g_opt.negctl();
      const bool ok = negctl ? d.differing_bytes > 0 : d.differing_bytes == 0;
      std::printf("%-44s %s: %zu of %zu bytes differ\n", c.name.c_str(),
                  ok ? (negctl ? "perturbation seen" : "bit-identical")
                     : (negctl ? "PERTURBATION NOT SEEN" : "DIFFERENT"),
                  d.differing_bytes, d.total);
      return ok;
    }
    case Mode::kBench: {
      const ByteDiff d = diff_bytes(old_out, new_out);
      double old_us = 0, new_us = 0;
      time_pair(s, c, &old_us, &new_us);
      std::printf("%-44s old %8.2f us  new %8.2f us  %+7.1f %%  %s\n",
                  c.name.c_str(), old_us, new_us,
                  100.0 * (new_us - old_us) / old_us,
                  d.differing_bytes == 0 ? "bit-identical" : "DIFFERENT");
      std::fflush(stdout);
      return true;
    }
    case Mode::kDump:
      std::fwrite(old_out.data(), 1, old_out.size(), g_opt.file);
      return true;
    case Mode::kCompare: {
      std::vector<uint8_t> before(old_out.size());
      if (std::fread(before.data(), 1, before.size(), g_opt.file) != before.size()) {
        std::fprintf(stderr, "dump ends before %s\n", c.name.c_str());
        std::exit(1);
      }
      bool ok = true;
      for (const auto* out : {&old_out, &new_out}) {
        const ByteDiff d = diff_bytes(before, *out);
        std::printf("%-44s %s against the dump: %zu of %zu bytes differ\n", c.name.c_str(),
                    out == &old_out ? "old path" : "new path", d.differing_bytes, d.total);
        ok &= d.differing_bytes == 0;
      }
      return ok;
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
// mHC: mixes of the streams and the collapse of one block (GLM: hidden 4096, four streams).
// ---------------------------------------------------------------------------

using HcMixesCollapseFn = OnecatStatus (*)(const OnecatHcMixesDesc*,
                                           const void*, void*, OnecatStream);

std::vector<Case> mhc_cases(OnecatStream stream) {
  constexpr int kSlots = 48;  // 48 x 0.8 MB of fn: more than L2
  constexpr float kEps = 1e-6f;
  std::vector<Case> cases;
  struct Shape {
    int tokens, hidden;
  };
  const Shape shapes[] = {{1, 4096},  {2, 4096},  {3, 4096},   {7, 4096},
                          {8, 4096},  {16, 4096}, {127, 4096}, {128, 4096},
                          {7, 4098},  {7, 8200},  {7, 5120}};
  for (const Shape& sh : shapes) {
    const int t = sh.tokens, h = sh.hidden, k = 4 * h;
    Rng rng{0x9E3779B97F4A7C15ull ^ (static_cast<uint64_t>(t) << 20) ^ h};
    std::vector<float> hidden(static_cast<size_t>(t) * k);
    for (auto& v : hidden) v = 2.0f * rng.uniform();
    auto* d_hidden = device_copy(hidden);
    std::vector<__half*> fn(kSlots);
    std::vector<__half*> norm_w(kSlots);
    std::vector<float*> scale(kSlots), base(kSlots);
    for (int i = 0; i < kSlots; ++i) {
      std::vector<__half> f(static_cast<size_t>(24) * k);
      for (auto& v : f) v = __float2half(0.03f * rng.uniform());
      fn[i] = device_copy(f);
      std::vector<__half> w(h);
      for (auto& v : w) v = __float2half(1.0f + 0.25f * rng.uniform());
      norm_w[i] = device_copy(w);
      std::vector<float> sc = {0.7f + 0.2f * rng.uniform(),
                               0.7f + 0.2f * rng.uniform(),
                               0.7f + 0.2f * rng.uniform()};
      scale[i] = device_copy(sc);
      std::vector<float> b(24);
      for (auto& v : b) v = 0.5f * rng.uniform();
      base[i] = device_copy(b);
    }
    struct Out {
      float *pre, *post, *comb, *mixes;
      __half* collapsed;
    };
    auto make_out = [&]() {
      return Out{device_zeros<float>(static_cast<size_t>(t) * 4),
                 device_zeros<float>(static_cast<size_t>(t) * 4),
                 device_zeros<float>(static_cast<size_t>(t) * 16),
                 device_zeros<float>(static_cast<size_t>(t) * 24),
                 device_zeros<__half>(static_cast<size_t>(t) * h)};
    };
    const Out o_old = make_out(), o_new = make_out();
    auto desc = [=](const Out& o, int slot, bool perturb) {
      OnecatHcMixesDesc d{};
      d.hidden_fp32 = d_hidden;
      d.fn_weight_fp16 = fn[slot];
      d.scale_fp32 = scale[slot];
      d.base_fp32 = base[slot];
      d.out_pre_fp32 = o.pre;
      d.out_post_fp32 = o.post;
      d.out_comb_fp32 = o.comb;
      d.ws_mixes_fp32 = o.mixes;
      d.num_tokens = t;
      d.hidden_size = h;
      d.norm_eps = kEps;
      d.hc_eps = kEps;
      d.sinkhorn_iters = perturb ? 19 : 20;
      return d;
    };
    auto outputs = [=](const Out& o) {
      std::vector<uint8_t> all;
      auto add = [&](std::vector<uint8_t> v) {
        all.insert(all.end(), v.begin(), v.end());
      };
      add(read_bytes(o.mixes, static_cast<size_t>(t) * 24));
      add(read_bytes(o.pre, static_cast<size_t>(t) * 4));
      add(read_bytes(o.post, static_cast<size_t>(t) * 4));
      add(read_bytes(o.comb, static_cast<size_t>(t) * 16));
      add(read_bytes(o.collapsed, static_cast<size_t>(t) * h));
      return all;
    };
    auto clear = [=](const Out& o) {
      CHECK_CU(cudaMemset(o.pre, 0, sizeof(float) * t * 4));
      CHECK_CU(cudaMemset(o.post, 0, sizeof(float) * t * 4));
      CHECK_CU(cudaMemset(o.comb, 0, sizeof(float) * t * 16));
      CHECK_CU(cudaMemset(o.mixes, 0, sizeof(float) * t * 24));
      CHECK_CU(cudaMemset(o.collapsed, 0, sizeof(__half) * t * h));
    };
    Case c;
    c.name = "mhc collapse M=" + std::to_string(t) + " H=" + std::to_string(h);
    c.slots = kSlots;
    c.old_path.enqueue = [=](cudaStream_t, int slot) {
      const OnecatHcMixesDesc d = desc(o_old, slot, false);
      CHECK_OK(onecat_hc_mixes_fp32(&d, stream));
      OnecatHcCollapseExpandDesc cd{};
      cd.hidden_fp32 = d_hidden;
      cd.pre_fp32 = o_old.pre;
      cd.norm_w_fp16 = norm_w[slot];
      cd.out_fp16 = o_old.collapsed;
      cd.num_tokens = t;
      cd.hidden_size = h;
      cd.eps = kEps;
      CHECK_OK(onecat_hc_collapse_norm_fp16(&cd, stream));
    };
    c.old_path.read_outputs = [=] { return outputs(o_old); };
    c.old_path.clear_outputs = [=] { clear(o_old); };
    const auto fused =
        library_symbol<HcMixesCollapseFn>("onecat_hc_mixes_collapse_norm_fp16");
    const bool perturb = g_opt.negctl();
    c.new_path.enqueue = [=](cudaStream_t, int slot) {
      const OnecatHcMixesDesc d = desc(o_new, slot, perturb);
      CHECK_OK(fused(&d, norm_w[slot], o_new.collapsed, stream));
    };
    c.new_path.read_outputs = [=] { return outputs(o_new); };
    c.new_path.clear_outputs = [=] { clear(o_new); };
    cases.push_back(std::move(c));
  }
  return cases;
}

// ---------------------------------------------------------------------------
// MoE router: sigmoid scoring with selection bias, as the GLM-5.3 layers run it.
// ---------------------------------------------------------------------------

// The experts and weights of one token in double precision. `perturb` flips the selection of
// the reference (negative control).
void router_reference(const float* logits, const float* bias, int experts, int top_k,
                      float scale, std::vector<int>* ids, std::vector<double>* weights) {
  std::vector<double> score(experts), choice(experts);
  for (int e = 0; e < experts; ++e) {
    score[e] = 1.0 / (1.0 + std::exp(-static_cast<double>(logits[e])));
    choice[e] = score[e] + bias[e];
  }
  double sum = 0;
  for (int k = 0; k < top_k; ++k) {
    int best = 0;
    for (int e = 1; e < experts; ++e) {
      if (choice[e] > choice[best]) best = e;
    }
    ids->push_back(best);
    weights->push_back(score[best]);
    sum += score[best];
    choice[best] = -INFINITY;
  }
  for (double& w : *weights) w = w * scale / std::max(sum, 1e-20);
}

std::vector<Case> router_cases(OnecatStream stream) {
  constexpr int kExperts = 288, kTopK = 8;
  constexpr float kScale = 2.5f;
  std::vector<Case> cases;
  for (const int t : {1, 2, 7, 8, 33, 128}) {
    Rng rng{0xC0FFEEull + static_cast<uint64_t>(t)};
    std::vector<float> logits(static_cast<size_t>(t) * kExperts), bias(kExperts);
    for (auto& v : logits) v = 4.0f * rng.uniform();
    for (auto& v : bias) v = 0.3f * rng.uniform();
    auto* d_logits = device_copy(logits);
    auto* d_bias = device_copy(bias);
    auto* d_ids = device_zeros<int32_t>(static_cast<size_t>(t) * kTopK);
    auto* d_w = device_zeros<float>(static_cast<size_t>(t) * kTopK);
    Case c;
    c.name = "router sigmoid E=288 k=8 M=" + std::to_string(t);
    c.paired = false;
    c.new_path.enqueue = [=](cudaStream_t, int) {
      OnecatMoeRouterDesc d{};
      d.logits = d_logits;
      d.e_score_bias = d_bias;
      d.out_expert_ids = d_ids;
      d.out_expert_weights = d_w;
      d.num_tokens = t;
      d.num_experts = kExperts;
      d.top_k = kTopK;
      d.scoring_func = 1;
      d.norm_topk_prob = true;
      d.routed_scaling_factor = kScale;
      d.logits_fp32 = true;
      CHECK_OK(onecat_moe_router_topk(&d, stream));
    };
    c.new_path.read_outputs = [=] {
      std::vector<uint8_t> all = read_bytes(d_ids, static_cast<size_t>(t) * kTopK);
      const std::vector<uint8_t> w = read_bytes(d_w, static_cast<size_t>(t) * kTopK);
      all.insert(all.end(), w.begin(), w.end());
      return all;
    };
    c.new_path.clear_outputs = [=] {
      CHECK_CU(cudaMemset(d_ids, 0, sizeof(int32_t) * t * kTopK));
      CHECK_CU(cudaMemset(d_w, 0, sizeof(float) * t * kTopK));
    };
    const bool perturb = g_opt.negctl();
    c.verify = [=](const std::vector<uint8_t>& out) -> Verdict {
      const auto* ids = reinterpret_cast<const int32_t*>(out.data());
      const auto* w = reinterpret_cast<const float*>(out.data()) + static_cast<size_t>(t) * kTopK;
      int wrong_ids = 0;
      double worst = 0;
      for (int tok = 0; tok < t; ++tok) {
        std::vector<int> ref_ids;
        std::vector<double> ref_w;
        router_reference(logits.data() + static_cast<size_t>(tok) * kExperts, bias.data(),
                         kExperts, kTopK, kScale, &ref_ids, &ref_w);
        if (perturb) std::swap(ref_ids[0], ref_ids[1]);
        for (int k = 0; k < kTopK; ++k) {
          wrong_ids += ids[tok * kTopK + k] != ref_ids[k];
          worst = std::max(worst, std::fabs(w[tok * kTopK + k] - ref_w[k]) / ref_w[k]);
        }
      }
      char text[160];
      std::snprintf(text, sizeof text, "%d wrong experts, worst weight error %.2e", wrong_ids,
                    worst);
      return {wrong_ids == 0 && worst <= 1e-5, text};
    };
    cases.push_back(std::move(c));
  }
  return cases;
}

// ---------------------------------------------------------------------------
// Small FP16 GEMMs of the verify round (C = alpha A W^T, A [M, K] activations, W [N, K] weights).
// ---------------------------------------------------------------------------

struct GemmShape {
  const char* name;
  int n, k;
  bool out_fp32;
  float alpha;
};

// The GLM-5.3 projections that run through onecat_gemm_fp16 at the decode rows: the router, the
// KDA gate branches, and the DSA indexer (the weights of its heads fold in alpha); then the
// compressor of DeepSeek-V4 (the shape the cuBLAS route was kept for) and a plain tile.
const GemmShape kGemmShapes[] = {
    {"router", 288, 4096, true, 1.0f},        {"kda bfg_a", 320, 4096, false, 1.0f},
    {"kda f_b/g_b", 8192, 128, false, 1.0f},  {"indexer wq_b", 4096, 2048, false, 1.0f},
    {"indexer wk/gate", 128, 4096, false, 1.0f}, {"indexer weights", 32, 4096, true, 0.015625f},
    {"dsv4 compressor", 512, 5120, false, 1.0f}, {"tail rows", 7, 512, false, 1.0f},
    // Shapes of the other models that reach the same entry point: plain dense layers. They bound where the tensor-core route may replace the GEMV and cuBLAS.
    {"dense small", 2048, 2048, false, 1.0f}, {"dense mlp", 11008, 4096, false, 1.0f},
};

std::string describe_fp16_difference(const std::vector<uint8_t>& baseline,
                                     const std::vector<uint8_t>& now, bool fp32) {
  const size_t count = baseline.size() / (fp32 ? 4 : 2);
  size_t differing = 0;
  double worst_relative = 0.0;
  for (size_t i = 0; i < count; ++i) {
    const double a = fp32 ? reinterpret_cast<const float*>(baseline.data())[i]
                          : __half2float(reinterpret_cast<const __half*>(baseline.data())[i]);
    const double b = fp32 ? reinterpret_cast<const float*>(now.data())[i]
                          : __half2float(reinterpret_cast<const __half*>(now.data())[i]);
    differing += a != b;
    worst_relative = std::max(worst_relative, std::fabs(a - b) / (std::fabs(a) + 1e-3));
  }
  char text[160];
  std::snprintf(text, sizeof text, "%.2f %% of %zu elements differ, worst |diff| / (|baseline| + 1e-3) %.2e",
                100.0 * static_cast<double>(differing) / static_cast<double>(count), count,
                worst_relative);
  return text;
}

// A launch of one CTA shape of the tensor-core kernels (for the sweep), or the library's own
// onecat_gemm_fp16 when null.
using TcLaunch = OnecatStatus (*)(const OnecatGemmFp16Desc*, cudaStream_t);

Case build_gemm_case(OnecatSession session, OnecatStream stream, const GemmShape& sh, int m,
                     const char* variant, TcLaunch launch) {
  const size_t weight_elems = static_cast<size_t>(sh.n) * sh.k;
  // The weights of a shape are shared by all of its cases (rows, kernel variants): one host copy
  // and the rotating device copies, built on first use.
  struct ShapeWeights {
    std::vector<__half> host;
    std::vector<__half*> device;
  };
  static std::map<std::pair<int, int>, ShapeWeights> weights_of_shape;
  ShapeWeights& shared = weights_of_shape[{sh.n, sh.k}];
  const int slots = std::max<int>(2, static_cast<int>(40'000'000 / (weight_elems * 2) + 1));
  if (shared.host.empty()) {
    Rng weight_rng{0xFEEDull * (static_cast<uint64_t>(sh.n) + 3) + static_cast<uint64_t>(sh.k) * 7};
    const float w_amp = 1.7f / std::sqrt(static_cast<float>(sh.k));
    shared.host.resize(weight_elems);
    for (auto& v : shared.host) v = __float2half(w_amp * weight_rng.uniform());
    for (int i = 0; i < slots; ++i) shared.device.push_back(device_copy(shared.host));
  }
  const std::vector<__half>& w = shared.host;
  const std::vector<__half*>& d_w = shared.device;
  Rng rng{0xBEEFull * (static_cast<uint64_t>(sh.k) + 5) + static_cast<uint64_t>(m)};
  std::vector<__half> x(static_cast<size_t>(m) * sh.k);
  for (auto& v : x) v = __float2half(rng.uniform());
  auto* d_x = device_copy(x);
  const size_t out_elems = static_cast<size_t>(m) * sh.n;
  void* d_out = nullptr;
  CHECK_CU(cudaMalloc(&d_out, out_elems * (sh.out_fp32 ? 4 : 2)));
  Case c;
  c.name = std::string(sh.name) + " M=" + std::to_string(m) + " N=" + std::to_string(sh.n) +
           " K=" + std::to_string(sh.k) + (sh.out_fp32 ? " f32" : "") + variant;
  c.paired = false;
  c.slots = slots;
  const bool out_fp32 = sh.out_fp32;
  c.new_path.enqueue = [=, &d_w](cudaStream_t cu, int slot) {
    OnecatGemmFp16Desc d{};
    d.a = d_x;
    d.b = d_w[slot];
    d.c = d_out;
    d.m = m;
    d.n = sh.n;
    d.k = sh.k;
    d.alpha = sh.alpha;
    d.beta = 0.0f;
    d.out_fp32 = out_fp32;
    d.accumulate_fp32 = true;
    if (launch != nullptr) {
      if (launch(&d, cu) != ONECAT_OK) {
        std::fprintf(stderr, "[FAIL] tensor-core launch: %s\n", onecat_last_error());
        std::exit(1);
      }
    } else {
      CHECK_OK(onecat_gemm_fp16(session, &d, stream));
    }
  };
  c.new_path.clear_outputs = [=] {
    CHECK_CU(cudaMemset(d_out, 0xFF, out_elems * (out_fp32 ? 4 : 2)));
  };
  c.new_path.read_outputs = [=] {
    return out_fp32 ? read_bytes(static_cast<const float*>(d_out), out_elems)
                    : read_bytes(static_cast<const __half*>(d_out), out_elems);
  };
  const bool perturb = g_opt.negctl();
  c.verify = [=, &w, x = std::move(x)](const std::vector<uint8_t>& out) -> Verdict {
    double worst = 0, rms = 0;
    std::vector<double> ref(out_elems);
    for (int row = 0; row < m; ++row) {
      for (int col = 0; col < sh.n; ++col) {
        double acc = 0;
        for (int p = 0; p < sh.k; ++p) {
          acc += static_cast<double>(__half2float(w[static_cast<size_t>(col) * sh.k + p])) *
                 __half2float(x[static_cast<size_t>(row) * sh.k + p]);
        }
        const size_t at = static_cast<size_t>(row) * sh.n + col;
        ref[at] = acc * sh.alpha * (perturb ? 1.01 : 1.0);
        rms += ref[at] * ref[at];
      }
    }
    rms = std::sqrt(rms / static_cast<double>(out_elems));
    bool ok = true;
    for (size_t i = 0; i < out_elems; ++i) {
      const double got = out_fp32 ? reinterpret_cast<const float*>(out.data())[i]
                                  : __half2float(reinterpret_cast<const __half*>(out.data())[i]);
      const double err = std::fabs(got - ref[i]);
      // FP16 output: half an ulp (2^-11 relative) of the result; FP32 output: the FP32
      // accumulation of K products.
      const double bound = out_fp32 ? 2e-6 * rms * std::sqrt(static_cast<double>(sh.k)) / 8.0
                                    : 4.9e-4 * std::fabs(ref[i]) + 1e-5 * rms;
      ok &= err <= bound;
      worst = std::max(worst, err / (bound + 1e-30));
    }
    char text[120];
    std::snprintf(text, sizeof text, "worst error %.2f of the bound against FP64%s", worst,
                  ok ? "" : "  FAILED");
    return {ok, text};
  };
  c.describe_difference = [=](const std::vector<uint8_t>& baseline,
                              const std::vector<uint8_t>& now) {
    return describe_fp16_difference(baseline, now, out_fp32);
  };
  return c;
}

std::vector<Case> gemm_cases(OnecatSession session, OnecatStream stream, int max_rows) {
  std::vector<Case> cases;
  for (const GemmShape& sh : kGemmShapes) {
    for (const int m : {2, 3, 7, 8}) {
      if (m <= max_rows) cases.push_back(build_gemm_case(session, stream, sh, m, "", nullptr));
    }
  }
  return cases;
}

struct TcVariant {
  const char* name;
  TcLaunch launch;
};

#define ONECAT_TC_VARIANTS(PREFIX, LAUNCH)                                                    \
  {" " PREFIX "w4s1", LAUNCH<4, 1>},  {" " PREFIX "w4s2", LAUNCH<4, 2>},                     \
      {" " PREFIX "w4s4", LAUNCH<4, 4>}, {" " PREFIX "w8s1", LAUNCH<8, 1>},                  \
      {" " PREFIX "w8s2", LAUNCH<8, 2>}, {" " PREFIX "w8s4", LAUNCH<8, 4>},                  \
      {" " PREFIX "w16s1", LAUNCH<16, 1>}, {" " PREFIX "w16s2", LAUNCH<16, 2>},              \
      {" " PREFIX "w16s4", LAUNCH<16, 4>}

// Every CTA shape the tensor-core kernel of the device's architecture can take, over the shapes
// and rows of the GEMM section: the table the library's `select_fp16_tc_shape` is read from.
std::vector<Case> gemm_tune_cases(OnecatSession session, OnecatStream stream, bool turing,
                                  int max_rows) {
  using onecat::sm70::fp16_detail::launch_fp16_tc_sm70;
  using onecat::sm70::fp16_detail::launch_fp16_tc_sm75;
  static const TcVariant kVolta[] = {ONECAT_TC_VARIANTS("", launch_fp16_tc_sm70)};
  static const TcVariant kTuring[] = {ONECAT_TC_VARIANTS("", launch_fp16_tc_sm75)};
  std::vector<Case> cases;
  for (const GemmShape& sh : kGemmShapes) {
    for (const int m : {2, 7}) {
      if (m > max_rows) continue;
      for (const TcVariant& v : turing ? kTuring : kVolta) {
        cases.push_back(build_gemm_case(session, stream, sh, m, v.name, v.launch));
      }
    }
  }
  return cases;
}

#undef ONECAT_TC_VARIANTS

// ---------------------------------------------------------------------------
// Route plan of the skinny NVFP4 MoE: the serial plan of the previous library (copied verbatim,
// one thread walks all experts) against the parallel plan of the library.
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(256, 2) void serial_plan_kernel(
    const int32_t* __restrict__ expert_ids, int32_t* __restrict__ counts,
    int32_t* __restrict__ perm, int32_t* __restrict__ gids,
    int32_t* __restrict__ goff, int S, int E, int max_groups) {
  const int tid = static_cast<int>(threadIdx.x);
  for (int e = tid; e < E; e += 256) counts[e] = 0;
  __syncthreads();
  for (int i = tid; i < S; i += 256) {
    const int e = __ldg(expert_ids + i);
    if (e >= 0 && e < E) atomicAdd(counts + e, 1);
  }
  __syncthreads();
  if (tid == 0) {
    int grp = 0, off = 0;
    for (int e = 0; e < E; ++e) {
      const int c = counts[e];
      if (c > 0 && grp < max_groups) {
        gids[grp] = e;
        goff[grp] = off;
        counts[e] = off;
        off += c;
        ++grp;
      } else {
        counts[e] = -1;
      }
    }
    for (int g = grp; g <= max_groups; ++g) {
      goff[g] = off;
      if (g < max_groups) gids[g] = 0;
    }
  }
  __syncthreads();
  for (int i = tid; i < S; i += 256) {
    const int e = __ldg(expert_ids + i);
    if (e >= 0 && e < E && counts[e] >= 0) perm[atomicAdd(counts + e, 1)] = i;
  }
}

struct PlanShape {
  int tokens, experts, top_k;
  const char* pattern;  // "uniform", "skewed" (a few hot experts), "invalid" (ids outside 0..E)
};

std::vector<Case> plan_cases() {
  std::vector<Case> cases;
  const PlanShape shapes[] = {{1, 288, 8, "uniform"},  {2, 288, 8, "uniform"},
                              {7, 288, 8, "uniform"},  {8, 288, 8, "uniform"},
                              {33, 288, 8, "uniform"}, {128, 288, 8, "uniform"},
                              {7, 288, 8, "skewed"},   {7, 288, 8, "invalid"},
                              {7, 256, 8, "uniform"},  {7, 64, 8, "uniform"},
                              {7, 600, 8, "uniform"},  {33, 1100, 4, "skewed"},
                              {3, 31, 8, "skewed"}};
  for (const PlanShape& sh : shapes) {
    const int S = sh.tokens * sh.top_k;
    const int E = sh.experts;
    const int max_groups = std::min(E, S);
    Rng rng{0xA5A5ull * (1 + static_cast<uint64_t>(S)) + static_cast<uint64_t>(E)};
    std::vector<int32_t> ids(S);
    const bool skewed = std::string(sh.pattern) == "skewed";
    const bool invalid = std::string(sh.pattern) == "invalid";
    for (int tok = 0; tok < sh.tokens; ++tok) {
      for (int k = 0; k < sh.top_k; ++k) {
        int32_t e = static_cast<int32_t>(rng.next() % static_cast<uint64_t>(E));
        if (skewed && (rng.next() & 1)) e = e % 5;
        if (invalid && (rng.next() % 5) == 0) e = (rng.next() & 1) ? -1 : E + 3;
        ids[static_cast<size_t>(tok) * sh.top_k + k] = e;
      }
    }
    struct Out {
      int32_t *counts, *perm, *gids, *goff;
    };
    auto make_out = [&]() {
      return Out{device_zeros<int32_t>(E), device_zeros<int32_t>(S),
                 device_zeros<int32_t>(max_groups), device_zeros<int32_t>(max_groups + 1)};
    };
    const Out o_old = make_out(), o_new = make_out();
    auto* d_ids = device_copy(ids);
    // The selections of one group are placed in the order of an atomic cursor, which is not
    // fixed: the outputs are compared with each group's positions sorted.
    auto outputs = [=](const Out& o) {
      std::vector<int32_t> perm(S), gids(max_groups), goff(max_groups + 1), counts(E);
      CHECK_CU(cudaMemcpy(perm.data(), o.perm, S * 4, cudaMemcpyDeviceToHost));
      CHECK_CU(cudaMemcpy(gids.data(), o.gids, max_groups * 4, cudaMemcpyDeviceToHost));
      CHECK_CU(cudaMemcpy(goff.data(), o.goff, (max_groups + 1) * 4, cudaMemcpyDeviceToHost));
      CHECK_CU(cudaMemcpy(counts.data(), o.counts, E * 4, cudaMemcpyDeviceToHost));
      for (int g = 0; g < max_groups; ++g) {
        if (goff[g + 1] > goff[g] && goff[g + 1] <= S) {
          std::sort(perm.begin() + goff[g], perm.begin() + goff[g + 1]);
        }
      }
      std::vector<uint8_t> all;
      for (const auto* v : {&perm, &gids, &goff, &counts}) {
        const auto* b = reinterpret_cast<const uint8_t*>(v->data());
        all.insert(all.end(), b, b + v->size() * 4);
      }
      return all;
    };
    auto clear = [=](const Out& o) {
      CHECK_CU(cudaMemset(o.counts, 0x55, E * 4));
      CHECK_CU(cudaMemset(o.perm, 0x55, S * 4));
      CHECK_CU(cudaMemset(o.gids, 0x55, max_groups * 4));
      CHECK_CU(cudaMemset(o.goff, 0x55, (max_groups + 1) * 4));
    };
    Case c;
    c.name = "moe plan " + std::string(sh.pattern) + " M=" + std::to_string(sh.tokens) +
             " E=" + std::to_string(E) + " k=" + std::to_string(sh.top_k);
    c.old_path.enqueue = [=](cudaStream_t st, int) {
      serial_plan_kernel<<<1, 256, 0, st>>>(d_ids, o_old.counts, o_old.perm, o_old.gids,
                                            o_old.goff, S, E, max_groups);
    };
    c.old_path.read_outputs = [=] { return outputs(o_old); };
    c.old_path.clear_outputs = [=] { clear(o_old); };
    const int perturbed_S = g_opt.negctl() ? S - 1 : S;
    c.new_path.enqueue = [=](cudaStream_t st, int) {
      onecat::sm70::skinny_moe_detail::moe_nvfp4_compact_plan_kernel<<<
          1, onecat::sm70::skinny_moe_detail::kPlanThreads, 0, st>>>(
          d_ids, o_new.counts, o_new.perm, o_new.gids, o_new.goff, perturbed_S, E, max_groups);
    };
    c.new_path.read_outputs = [=] { return outputs(o_new); };
    c.new_path.clear_outputs = [=] { clear(o_new); };
    cases.push_back(std::move(c));
  }
  return cases;
}

}  // namespace

int main(int argc, char** argv) {
  const int device = argc > 1 ? std::atoi(argv[1]) : 0;
  const std::string mode = argc > 2 ? argv[2] : "check";
  int next_arg = 3;
  if (mode == "check") {
    g_opt.mode = Mode::kCheck;
  } else if (mode == "negctl") {
    g_opt.mode = Mode::kNegCtl;
  } else if (mode == "bench") {
    g_opt.mode = Mode::kBench;
  } else if (mode == "dump" || mode == "compare") {
    g_opt.mode = mode == "dump" ? Mode::kDump : Mode::kCompare;
    if (argc < 4) {
      std::fprintf(stderr, "%s needs a file\n", mode.c_str());
      return 1;
    }
    g_opt.file = std::fopen(argv[3], mode == "dump" ? "wb" : "rb");
    if (g_opt.file == nullptr) {
      std::fprintf(stderr, "cannot open %s\n", argv[3]);
      return 1;
    }
    next_arg = 4;
  } else {
    std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 1;
  }
  const std::string sections = argc > next_arg ? argv[next_arg] : "";
  const auto wanted = [&](const char* name) {
    if (sections.empty()) return true;
    for (size_t at = 0; at < sections.size();) {
      const size_t end = std::min(sections.find(',', at), sections.size());
      if (sections.compare(at, end - at, name) == 0) return true;
      at = end + 1;
    }
    return false;
  };

  OnecatDeviceInfo info{};
  CHECK_OK(onecat_device_query(device, &info));
  std::printf("Device %d: %s (sm_%d%d); mode %s; us per call, lower is better\n",
              device, info.name, info.sm_major, info.sm_minor, mode.c_str());
  CHECK_CU(cudaSetDevice(device));
  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(device, &sess));
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);

  bool ok = true;
  if (wanted("mhc")) {
    for (const Case& c : mhc_cases(stream)) ok &= run_case(cu, c);
  }
  if (wanted("router")) {
    for (const Case& c : router_cases(stream)) ok &= run_case(cu, c);
  }
  const bool turing = info.sm_major * 10 + info.sm_minor >= 75;
  if (wanted("gemm")) {
    for (const Case& c : gemm_cases(sess, stream, 8)) ok &= run_case(cu, c);
  }
  if (wanted("gemmtune") && !sections.empty()) {
    for (const Case& c : gemm_tune_cases(sess, stream, turing, 8)) {
      ok &= run_case(cu, c);
    }
  }
  if (wanted("plan")) {
    for (const Case& c : plan_cases()) ok &= run_case(cu, c);
  }
  if (g_opt.file != nullptr) std::fclose(g_opt.file);
  std::printf(ok ? "RESULT ok\n" : "RESULT FAILED\n");
  return ok ? 0 : 1;
}
