// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Bilinear edge scoring and greedy path walk of
// onecat_spec_selector_score_and_walk_greedy for top_k 16 and rank 256
// (lib1cat_sm70.so: the Volta kernel, lib1cat_sm75.so: the Turing kernel)
// against a CPU reference.
//
// 1. score[b, l, p, c] = unary[b, l, c] + fp16(dot(fp16(pred * h), succ[c])):
//    every score lies in the interval the FP32 accumulation error of the dot
//    product allows around the FP64 value. Predecessors and successors come
//    from the codebooks by clamped token id (ids below zero and past the
//    vocabulary included) or from the reduced lookup rows of the sharded path,
//    for batches, step counts and anchor strides.
// 2. The walk picks the best successor per step, ties to the lowest index.
// 3. Nothing is written before or past the score and draft id outputs.
// 4. Score and unary buffers aligned to 4 bytes only.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/ops_norm_quant.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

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

namespace {

int g_failures = 0;

#define CHECK(cond, ...)                                          \
  do {                                                            \
    if (!(cond)) {                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                          \
      std::fprintf(stderr, "\n");                                 \
      ++g_failures;                                               \
    }                                                             \
  } while (0)

#define CUDA_OK(expr)                                                     \
  do {                                                                    \
    cudaError_t _e = (expr);                                              \
    if (_e != cudaSuccess) {                                              \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %s\n", __FILE__, __LINE__, \
                   #expr, cudaGetErrorString(_e));                        \
      std::exit(1);                                                       \
    }                                                                     \
  } while (0)

#define ONECAT_OK_OR_EXIT(expr)                                                \
  do {                                                                         \
    OnecatStatus _st = (expr);                                                 \
    if (_st != ONECAT_OK) {                                                    \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %d '%s'\n", __FILE__, __LINE__, \
                   #expr, static_cast<int>(_st), onecat_last_error());         \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

constexpr int kTopK = 16;
constexpr int kRank = 256;
constexpr int kVocab = 997;
constexpr int kGuard = 256;
constexpr float kScoreSentinel = -12345.5f;
constexpr int32_t kIdSentinel = -777;

struct Case {
  int batch;
  int steps;
  bool sharded;
  int anchor_stride;
  int float_offset;  // of unary and scores, in floats
};

template <typename T>
T* to_device(const std::vector<T>& host) {
  void* p = nullptr;
  CUDA_OK(cudaMalloc(&p, host.size() * sizeof(T)));
  CUDA_OK(cudaMemcpy(p, host.data(), host.size() * sizeof(T),
                     cudaMemcpyHostToDevice));
  return static_cast<T*>(p);
}

template <typename T>
std::vector<T> from_device(const T* dev, size_t count) {
  std::vector<T> host(count);
  CUDA_OK(cudaMemcpy(host.data(), dev, count * sizeof(T),
                     cudaMemcpyDeviceToHost));
  return host;
}

std::vector<__half> random_halves(size_t count, float sigma,
                                  std::mt19937& rng) {
  std::normal_distribution<float> dist(0.0f, sigma);
  std::vector<__half> v(count);
  for (auto& x : v) x = __float2half_rn(dist(rng));
  return v;
}

float round_to_half(double x) {
  return __half2float(__float2half_rn(static_cast<float>(x)));
}

void run_case(const Case& cs, OnecatStream stream, double* worst_abs_err) {
  std::mt19937 rng(static_cast<uint32_t>(
      cs.batch * 1009 + cs.steps * 101 + cs.anchor_stride * 7 +
      (cs.sharded ? 3 : 0) + cs.float_offset));
  const int total_bl = cs.batch * cs.steps;
  const int rows_succ = cs.steps * kTopK;
  const int rows_per_b = rows_succ + 1 + (cs.steps - 1) * kTopK;

  const auto hidden = random_halves(static_cast<size_t>(total_bl) * kRank, 1.0f, rng);
  const auto pred = random_halves(static_cast<size_t>(kVocab) * kRank, 0.25f, rng);
  const auto succ = random_halves(static_cast<size_t>(kVocab) * kRank, 0.25f, rng);
  const auto lookup = random_halves(
      static_cast<size_t>(cs.batch) * rows_per_b * kRank, 0.25f, rng);

  std::uniform_int_distribution<int32_t> id_dist(-20, kVocab + 19);
  std::vector<int32_t> cand(static_cast<size_t>(total_bl) * kTopK);
  for (auto& x : cand) x = id_dist(rng);
  std::vector<int32_t> anchor(static_cast<size_t>(cs.batch) * cs.anchor_stride,
                              kIdSentinel);
  for (int b = 0; b < cs.batch; ++b) anchor[b * cs.anchor_stride] = id_dist(rng);
  // One id past each end of the vocabulary in every case.
  cand[1] = -5;
  cand[2] = kVocab + 5;

  std::normal_distribution<float> unary_dist(0.0f, 5.0f);
  std::vector<float> unary(static_cast<size_t>(total_bl) * kTopK + cs.float_offset);
  for (auto& x : unary) x = unary_dist(rng);

  const size_t score_count = static_cast<size_t>(total_bl) * kTopK * kTopK;
  const std::vector<float> score_init(score_count + 2 * kGuard + cs.float_offset,
                                      kScoreSentinel);
  const std::vector<int32_t> id_init(total_bl + 2 * kGuard, kIdSentinel);

  __half* d_hidden = to_device(hidden);
  __half* d_pred = to_device(pred);
  __half* d_succ = to_device(succ);
  __half* d_lookup = to_device(lookup);
  int32_t* d_cand = to_device(cand);
  int32_t* d_anchor = to_device(anchor);
  float* d_unary = to_device(unary);
  float* d_scores = to_device(score_init);
  int32_t* d_ids = to_device(id_init);

  OnecatSpecSelectorDesc desc{};
  desc.hidden_proj = d_hidden;
  desc.unary_logits = d_unary + cs.float_offset;
  if (cs.sharded) {
    desc.lookup_reduced = d_lookup;
  } else {
    desc.pred_table = d_pred;
    desc.succ_table = d_succ;
    desc.anchor_ids = d_anchor;
  }
  desc.candidate_ids = d_cand;
  desc.out_scores = d_scores + kGuard + cs.float_offset;
  desc.out_draft_ids = d_ids + kGuard;
  desc.batch_size = cs.batch;
  desc.steps = cs.steps;
  desc.top_k = kTopK;
  desc.rank_dim = kRank;
  desc.vocab_size = kVocab;
  desc.rows_per_rank = kVocab;
  desc.anchor_stride = cs.anchor_stride;
  ONECAT_OK_OR_EXIT(onecat_spec_selector_score_and_walk_greedy(&desc, stream));
  ONECAT_OK_OR_EXIT(onecat_stream_sync(stream));

  const auto scores = from_device(d_scores, score_init.size());
  const auto ids = from_device(d_ids, id_init.size());
  const float* got = scores.data() + kGuard + cs.float_offset;

  const auto clamp_id = [](int32_t id) {
    return std::min(std::max(id, 0), kVocab - 1);
  };
  size_t bad = 0;
  for (int bl = 0; bl < total_bl; ++bl) {
    const int b = bl / cs.steps;
    const int l = bl - b * cs.steps;
    for (int p = 0; p < kTopK; ++p) {
      const __half* pred_row =
          cs.sharded
              ? &lookup[static_cast<size_t>(
                            b * rows_per_b + rows_succ +
                            (l == 0 ? 0 : 1 + (l - 1) * kTopK + p)) *
                        kRank]
              : &pred[static_cast<size_t>(clamp_id(
                          l == 0 ? anchor[b * cs.anchor_stride]
                                 : cand[(bl - 1) * kTopK + p])) *
                      kRank];
      for (int c = 0; c < kTopK; ++c) {
        const __half* succ_row =
            cs.sharded
                ? &lookup[static_cast<size_t>(b * rows_per_b + l * kTopK + c) *
                          kRank]
                : &succ[static_cast<size_t>(clamp_id(cand[bl * kTopK + c])) *
                        kRank];
        double dot = 0.0;
        double magnitude = 0.0;
        for (int k = 0; k < kRank; ++k) {
          const float ph = round_to_half(
              static_cast<double>(__half2float(pred_row[k])) *
              __half2float(hidden[static_cast<size_t>(bl) * kRank + k]));
          const double term =
              static_cast<double>(ph) * __half2float(succ_row[k]);
          dot += term;
          magnitude += std::fabs(term);
        }
        // FP32 accumulation of kRank exact products.
        const double bound = kRank * std::ldexp(1.0, -24) * magnitude;
        const float u = unary[cs.float_offset + bl * kTopK + c];
        const float lo = u + round_to_half(dot - bound);
        const float hi = u + round_to_half(dot + bound);
        const float value = got[static_cast<size_t>(bl) * kTopK * kTopK + p * kTopK + c];
        if (!(value >= lo && value <= hi)) {
          if (bad == 0) {
            std::fprintf(stderr, "  first mismatch bl %d p %d c %d: %g not in [%g, %g]\n",
                         bl, p, c, value, lo, hi);
          }
          ++bad;
        }
        const double err = std::fabs(value - (static_cast<double>(u) + dot));
        if (err > *worst_abs_err) *worst_abs_err = err;
      }
    }
  }
  CHECK(bad == 0, "B %d steps %d sharded %d stride %d offset %d: %zu scores outside the reference interval",
        cs.batch, cs.steps, cs.sharded, cs.anchor_stride, cs.float_offset, bad);

  size_t touched = 0;
  for (size_t i = 0; i < kGuard + static_cast<size_t>(cs.float_offset); ++i)
    touched += scores[i] != kScoreSentinel;
  for (size_t i = kGuard + cs.float_offset + score_count; i < scores.size(); ++i)
    touched += scores[i] != kScoreSentinel;
  CHECK(touched == 0, "B %d steps %d: %zu guard scores written", cs.batch,
        cs.steps, touched);

  size_t bad_ids = 0;
  for (int b = 0; b < cs.batch; ++b) {
    int prev = 0;
    for (int l = 0; l < cs.steps; ++l) {
      const int flat = b * cs.steps + l;
      int best = 0;
      for (int c = 1; c < kTopK; ++c) {
        if (got[(flat * kTopK + prev) * kTopK + c] >
            got[(flat * kTopK + prev) * kTopK + best])
          best = c;
      }
      bad_ids += ids[kGuard + flat] != cand[flat * kTopK + best];
      prev = best;
    }
  }
  CHECK(bad_ids == 0, "B %d steps %d: %zu draft ids differ", cs.batch, cs.steps,
        bad_ids);
  size_t touched_ids = 0;
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i < kGuard || i >= static_cast<size_t>(kGuard + total_bl))
      touched_ids += ids[i] != kIdSentinel;
  }
  CHECK(touched_ids == 0, "B %d steps %d: %zu guard draft ids written",
        cs.batch, cs.steps, touched_ids);

  for (void* p : {static_cast<void*>(d_hidden), static_cast<void*>(d_pred),
                  static_cast<void*>(d_succ), static_cast<void*>(d_lookup),
                  static_cast<void*>(d_cand), static_cast<void*>(d_anchor),
                  static_cast<void*>(d_unary), static_cast<void*>(d_scores),
                  static_cast<void*>(d_ids)}) {
    CUDA_OK(cudaFree(p));
  }
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  ONECAT_OK_OR_EXIT(onecat_session_create(0, &sess));
  OnecatStream stream = nullptr;
  ONECAT_OK_OR_EXIT(onecat_stream_create(sess, 0, &stream));

  std::vector<Case> cases;
  for (const bool sharded : {false, true}) {
    for (const int batch : {1, 2, 3, 8}) {
      for (const int steps : {1, 2, 6, 7, 15}) cases.push_back({batch, steps, sharded, 1, 0});
    }
    // Enough CTAs to run several per SM.
    cases.push_back({64, 15, sharded, 1, 0});
    cases.push_back({3, 6, sharded, 7, 0});
    cases.push_back({2, 7, sharded, 1, 1});
    cases.push_back({1, 6, sharded, 1, 3});
  }
  double worst_abs_err = 0.0;
  for (const Case& cs : cases) run_case(cs, stream, &worst_abs_err);

  onecat_stream_destroy(stream);
  std::printf("%zu cases, largest |score - FP64| %.3e, %d failures\n",
              cases.size(), worst_abs_err, g_failures);
  return g_failures == 0 ? 0 : 1;
}
