// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Timing and order quality (not a CTest) of the Top-K over an MXFP8 LM head of
// a given shape with random codes, scales and inputs. Per card it compares
//   (a)  onecat_lm_head_fp8_topk straight on the FP8 codes,
//   (c)  onecat_gemm_fp8 on the same MXFP8 weight (FP16 logits of all rows) +
//        onecat_local_topk_fp16,
//   (c1) like (c), one input row per head read.
// Timing: one CUDA graph per variant, `pairs` pairs of rounds that run the
// variants forward and then backward, per round the median over `iters`
// launches; the output is the median (min..max) over the rounds in us.
// Quality (--quality): exact f64 reference on the CPU, rows whose Top-K order
// equals the reference, and the gap between rank k and k + 1.
//
// Usage: bench_lm_head_topk [rows] [n] [k] [pairs] [iters] [top_k] [--quality]

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "tests/host_fp8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

#define CHECK_OK(expr)                                                         \
  do {                                                                         \
    OnecatStatus _st = (expr);                                                 \
    if (_st != ONECAT_OK) {                                                    \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %d '%s'\n", __FILE__, __LINE__, \
                   #expr, static_cast<int>(_st), onecat_last_error());         \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CU(expr)                                                    \
  do {                                                                    \
    cudaError_t _e = (expr);                                              \
    if (_e != cudaSuccess) {                                              \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %s\n", __FILE__, __LINE__, \
                   #expr, cudaGetErrorString(_e));                        \
      std::exit(1);                                                       \
    }                                                                     \
  } while (0)

constexpr int kMaxTopK = 32;
constexpr int kScaleBlock = 32;
// Scratch of the logits GEMM; above 16 rows it sets how many vocabulary rows
// one dequantised chunk holds.
constexpr size_t kGemmWorkspaceBytes = 256u << 20;

int g_top_k = 16;  // candidates per input row, from the command line

struct Head {
  int n, k;
  std::vector<uint8_t> codes;  // [n, k] E4M3
  std::vector<uint8_t> e8m0;   // [n, k / 32], what the kernels read
  std::vector<float> scales;   // the same scales as FP32, for the reference
};

Head make_head(int n, int k) {
  std::mt19937 rng(20261222u);
  Head h{n, k, {}, {}, {}};
  h.codes.resize(static_cast<size_t>(n) * k);
  for (auto& c : h.codes) {
    c = static_cast<uint8_t>(rng() & 0xffu);
    if ((c & 0x7f) == 0x7f) c ^= 1u;
  }
  h.e8m0.resize(static_cast<size_t>(n) * (k / kScaleBlock));
  h.scales.resize(h.e8m0.size());
  for (size_t i = 0; i < h.e8m0.size(); ++i) {
    h.e8m0[i] = static_cast<uint8_t>(115 + rng() % 5);
    h.scales[i] = static_cast<float>(host_fp8::e8m0_to_f64(h.e8m0[i]));
  }
  return h;
}

struct Cand {
  double v;
  int id;
};

// Exact scores of all rows for input row `x`, best first (ties: smaller id),
// the first g_top_k + 1 kept.
std::vector<Cand> reference(const Head& h, const __half* x) {
  std::vector<double> lut(256), xr(static_cast<size_t>(h.k));
  for (int b = 0; b < 256; ++b) {
    lut[static_cast<size_t>(b)] =
        host_fp8::e4m3_to_f64(static_cast<uint8_t>(b));
  }
  for (int c = 0; c < h.k; ++c) xr[static_cast<size_t>(c)] = __half2float(x[c]);
  const int slices = h.k / kScaleBlock;
  std::vector<Cand> all(static_cast<size_t>(h.n));
  for (int v = 0; v < h.n; ++v) {
    const uint8_t* row = h.codes.data() + static_cast<size_t>(v) * h.k;
    double acc = 0.0;
    for (int s = 0; s < slices; ++s) {
      double part = 0.0;
      for (int c = s * kScaleBlock; c < (s + 1) * kScaleBlock; ++c) {
        part += xr[static_cast<size_t>(c)] * lut[row[c]];
      }
      acc += part * h.scales[static_cast<size_t>(v) * slices + s];
    }
    all[static_cast<size_t>(v)] = {acc, v};
  }
  std::partial_sort(all.begin(), all.begin() + g_top_k + 1, all.end(),
                    [](const Cand& a, const Cand& b) {
                      return a.v > b.v || (a.v == b.v && a.id < b.id);
                    });
  all.resize(g_top_k + 1);
  return all;
}

struct Variant {
  std::string name;
  std::function<void()> launch;  // writes g_top_k (vals, ids) per row
  float* vals;
  int32_t* ids;
  OnecatGraphCache cache = nullptr;
  std::vector<double> round_us;
};

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  const bool quality =
      argc > 1 && std::strcmp(argv[argc - 1], "--quality") == 0;
  const int nargs = quality ? argc - 1 : argc;
  const int rows = nargs > 1 ? std::atoi(argv[1]) : 6;
  const int n = nargs > 2 ? std::atoi(argv[2]) : 154880;
  const int k = nargs > 3 ? std::atoi(argv[3]) : 4096;
  const int pairs = nargs > 4 ? std::atoi(argv[4]) : 5;
  const int iters = nargs > 5 ? std::atoi(argv[5]) : 20;
  if (nargs > 6) g_top_k = std::atoi(argv[6]);
  if (rows < 1 || rows > 64 || g_top_k < 1 || g_top_k > kMaxTopK ||
      n < g_top_k + 1 || k < kScaleBlock || k % kScaleBlock != 0 || pairs < 1 ||
      iters < 1) {
    std::fprintf(stderr,
                 "usage: bench_lm_head_topk [rows] [n] [k] [pairs] [iters] "
                 "[top_k] [--quality]\n");
    return 2;
  }

  const Head h = make_head(n, k);
  std::vector<__half> x(static_cast<size_t>(rows) * k);
  {
    std::mt19937 rng(7u);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (auto& v : x) v = __float2half_rn(normal(rng));
  }

  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  auto dev_alloc = [&](size_t bytes) {
    void* p = nullptr;
    CHECK_OK(onecat_vram_alloc(sess, bytes, &p));
    return p;
  };
  auto dev_upload = [&](const void* host, size_t bytes) {
    void* p = dev_alloc(bytes);
    CHECK_CU(cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice));
    return p;
  };
  void* d_codes = dev_upload(h.codes.data(), h.codes.size());
  void* d_e8m0 = dev_upload(h.e8m0.data(), h.e8m0.size());
  void* d_x = dev_upload(x.data(), x.size() * sizeof(__half));
  void* d_logits = dev_alloc(static_cast<size_t>(rows) * n * 2);
  const size_t ws_bytes =
      onecat_lm_head_fp8_topk_workspace_bytes(rows, g_top_k);
  void* d_ws = dev_alloc(ws_bytes);
  void* d_ws_gemm = dev_alloc(kGemmWorkspaceBytes);
  // The uploads ran on the default stream; the launches below use a
  // non-blocking stream.
  CHECK_CU(cudaDeviceSynchronize());

  std::vector<Variant> vars;
  auto out_bufs = [&]() {
    const size_t bytes = static_cast<size_t>(rows) * g_top_k * 4;
    return std::make_pair(static_cast<float*>(dev_alloc(bytes)),
                          static_cast<int32_t*>(dev_alloc(bytes)));
  };
  {
    auto [v, i] = out_bufs();
    vars.push_back({"(a)  FP8 Top-K direct",
                    [&, v, i]() {
                      OnecatLmHeadFp8TopkDesc d{};
                      d.input = d_x;
                      d.weight_codes = d_codes;
                      d.weight_scales = static_cast<const uint8_t*>(d_e8m0);
                      d.out_vals = v;
                      d.out_ids = i;
                      d.workspace = d_ws;
                      d.workspace_bytes = ws_bytes;
                      d.m = rows;
                      d.n = n;
                      d.k = k;
                      d.top_k = g_top_k;
                      CHECK_OK(onecat_lm_head_fp8_topk(&d, stream));
                    },
                    v, i});
  }
  for (int per_row = 0; per_row < 2; ++per_row) {
    auto [v, i] = out_bufs();
    vars.push_back({per_row ? "(c1) logits per row + local_topk"
                            : "(c)  logits + local_topk",
                    [&, v, i, per_row]() {
                      const int chunk = per_row ? 1 : rows;
                      for (int r0 = 0; r0 < rows; r0 += chunk) {
                        OnecatGemmFp8Desc g{};
                        g.input = static_cast<const __half*>(d_x) +
                                  static_cast<size_t>(r0) * k;
                        g.weight_codes = d_codes;
                        g.weight_scales = d_e8m0;
                        g.output = d_logits;
                        g.workspace = d_ws_gemm;
                        g.workspace_bytes = kGemmWorkspaceBytes;
                        g.m = chunk;
                        g.n = n;
                        g.k = k;
                        g.block_n = 1;
                        g.block_k = kScaleBlock;
                        g.layout = ONECAT_LAYOUT_FP8_MX32;
                        CHECK_OK(onecat_gemm_fp8(sess, &g, stream));
                        OnecatLocalTopkDesc t{};
                        t.logits = d_logits;
                        t.out_topk_vals = v + static_cast<size_t>(r0) * g_top_k;
                        t.out_topk_ids = i + static_cast<size_t>(r0) * g_top_k;
                        t.num_rows = chunk;
                        t.local_vocab_size = n;
                        t.k = g_top_k;
                        t.rows_per_seq = 1;
                        CHECK_OK(onecat_local_topk_fp16(&t, stream));
                      }
                    },
                    v, i});
  }

  if (quality) {
    std::vector<std::vector<Cand>> ref;
    double gap = INFINITY;
    for (int r = 0; r < rows; ++r) {
      ref.push_back(reference(h, x.data() + static_cast<size_t>(r) * k));
      gap = std::min(gap, ref.back()[g_top_k - 1].v - ref.back()[g_top_k].v);
    }
    std::printf("Order against the exact f64 reference, Top-%d, %d rows\n",
                g_top_k, rows);
    std::printf("%-36s %10s %8s %12s\n", "variant", "coverage", "order",
                "max|dvalue|");
    for (auto& var : vars) {
      var.launch();
      CHECK_OK(onecat_stream_sync(stream));
      std::vector<float> vals(static_cast<size_t>(rows) * g_top_k);
      std::vector<int32_t> ids(vals.size());
      CHECK_CU(cudaMemcpy(vals.data(), var.vals, vals.size() * 4,
                          cudaMemcpyDeviceToHost));
      CHECK_CU(cudaMemcpy(ids.data(), var.ids, ids.size() * 4,
                          cudaMemcpyDeviceToHost));
      int hit = 0, order = 0;
      double max_dv = 0.0;
      for (int r = 0; r < rows; ++r) {
        const auto& want = ref[static_cast<size_t>(r)];
        bool same_order = true;
        for (int j = 0; j < g_top_k; ++j) {
          const size_t at = static_cast<size_t>(r) * g_top_k + j;
          same_order &= (ids[at] == want[static_cast<size_t>(j)].id);
          for (int w = 0; w < g_top_k; ++w) {
            if (want[static_cast<size_t>(w)].id == ids[at]) {
              ++hit;
              max_dv = std::max(
                  max_dv, std::fabs(vals[at] - want[static_cast<size_t>(w)].v));
            }
          }
        }
        order += same_order;
      }
      std::printf("%-36s %4d/%-5d %3d/%-4d %12.3e\n", var.name.c_str(), hit,
                  rows * g_top_k, order, rows, max_dv);
    }
    std::printf("Smallest gap between rank %d and %d of the reference: %.3e\n",
                g_top_k, g_top_k + 1, gap);
  }

  uint64_t key = 1;
  for (auto& var : vars) {
    var.launch();
    CHECK_OK(onecat_stream_sync(stream));
    CHECK_OK(onecat_graph_cache_create(sess, &var.cache));
    CHECK_OK(onecat_graph_begin_capture(var.cache, stream));
    var.launch();
    CHECK_OK(onecat_graph_end_capture(var.cache, key, stream));
    for (int w = 0; w < 5; ++w) {
      CHECK_OK(onecat_graph_launch(var.cache, key, stream));
    }
  }
  CHECK_OK(onecat_stream_sync(stream));
  OnecatEvent ev_a = nullptr, ev_b = nullptr;
  CHECK_OK(onecat_event_create(sess, true, &ev_a));
  CHECK_OK(onecat_event_create(sess, true, &ev_b));
  for (int round = 0; round < 2 * pairs; ++round) {
    for (size_t vi = 0; vi < vars.size(); ++vi) {
      auto& var = vars[(round & 1) ? vars.size() - 1 - vi : vi];
      std::vector<double> us;
      for (int it = 0; it < iters; ++it) {
        CHECK_OK(onecat_event_record(ev_a, stream));
        CHECK_OK(onecat_graph_launch(var.cache, key, stream));
        CHECK_OK(onecat_event_record(ev_b, stream));
        CHECK_OK(onecat_event_sync(ev_b));
        float t_us = 0.0f;
        CHECK_OK(onecat_event_elapsed_us(ev_a, ev_b, &t_us));
        us.push_back(t_us);
      }
      var.round_us.push_back(median(us));
    }
  }
  int dev = 0;
  cudaDeviceProp prop{};
  CHECK_CU(cudaGetDevice(&dev));
  CHECK_CU(cudaGetDeviceProperties(&prop, dev));
  std::printf(
      "\nTime per call, %s, M = %d, Top-%d, head %d x %d, %d rounds (%d pairs) "
      "of %d launches each, us (lower is better)\n",
      prop.name, rows, g_top_k, n, k, 2 * pairs, pairs, iters);
  for (auto& var : vars) {
    std::printf("%-36s %9.1f  (%.1f .. %.1f)\n", var.name.c_str(),
                median(var.round_us),
                *std::min_element(var.round_us.begin(), var.round_us.end()),
                *std::max_element(var.round_us.begin(), var.round_us.end()));
  }
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  return 0;
}
