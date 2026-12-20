// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Measurement (not a correctness test): the single-pass skinny NVFP4 MoE decode path
// (compact plan, W13 + SwiGLU, W2 + reduce, shared add) with the GLM-5.3-Flash shapes,
// on one card, at 1 .. 512 token rows (the decode range of the path), with the FP8
// scale raster.
//
// Why a separate tool: the decode kernels read a new expert per routed slot, so their
// time depends on the number of DISTINCT experts of a call, not on the row count. The
// tool replays real routings (`--routes`) or draws random ones, times every call as a
// CUDA graph and prints the distinct experts and the weight bytes it reads, so the
// result can be put against the DRAM roof. `--eager` launches each call once without a
// graph (for ncu); `--dump` writes the outputs for a byte-wise A/B between two builds.
//
// Weights are reproducible random bytes in the packed format (the time does not depend
// on the values); the outputs are only compared against another build of the same tool.
//
// Usage: bench_moe_skinny_decode [--routes file] [--rows R] [--calls N] [--reps n]
//                                [--eager] [--dump file] [--shape H I E K]
//                                [--device N]
// Routes file: one call per line, `<rows> <id>,<id>,...` (rows * K ids, token-major).

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

int kHidden = 4096;  // GLM-5.3-Flash config.json
int kInter = 2048;
int kExperts = 288;
int kTopK = 8;
constexpr size_t kWorkspaceBytes = 512ull << 20;

#define CHECK_OK(expr)                                                         \
  do {                                                                         \
    OnecatStatus _st = (expr);                                                 \
    if (_st != ONECAT_OK) {                                                    \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %d '%s'\n", __FILE__, __LINE__, \
                   #expr, static_cast<int>(_st), onecat_last_error());         \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CU(expr)                                                     \
  do {                                                                     \
    cudaError_t _e = (expr);                                               \
    if (_e != cudaSuccess) {                                               \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %s\n", __FILE__, __LINE__,  \
                   #expr, cudaGetErrorString(_e));                         \
      std::exit(1);                                                        \
    }                                                                      \
  } while (0)

__device__ uint64_t mix64(uint64_t z) {
  z += 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

__global__ void fill_bytes_kernel(uint8_t* p, size_t n, uint32_t seed) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       i < n; i += stride) {
    p[i] = static_cast<uint8_t>(mix64(i ^ (static_cast<uint64_t>(seed) << 32)));
  }
}

template <typename T>
__global__ void fill_uniform_kernel(T* p, size_t n, uint32_t seed, float lo,
                                    float hi) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       i < n; i += stride) {
    const uint64_t h = mix64(i ^ (static_cast<uint64_t>(seed) << 32));
    const float v = lo + (hi - lo) * (static_cast<float>(h >> 40) * (1.0f / 16777216.0f));
    if constexpr (sizeof(T) == 2) {
      p[i] = __float2half(v);
    } else {
      p[i] = v;
    }
  }
}

struct DevBuf {
  OnecatSession sess;
  void* ptr = nullptr;
  size_t bytes;
  DevBuf(OnecatSession s, size_t n) : sess(s), bytes(n) {
    if (onecat_vram_alloc(sess, n, &ptr) != ONECAT_OK) {
      std::fprintf(stderr, "vram_alloc(%zu) failed: %s\n", n, onecat_last_error());
      std::exit(2);
    }
  }
  ~DevBuf() { onecat_vram_free(sess, ptr); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

uint32_t g_seed = 1;

void fill_bytes(void* p, size_t n) {
  fill_bytes_kernel<<<4096, 256>>>(static_cast<uint8_t*>(p), n, g_seed++);
  CHECK_CU(cudaGetLastError());
}
template <typename T>
void fill_uniform(void* p, size_t n, float lo, float hi) {
  fill_uniform_kernel<T><<<4096, 256>>>(static_cast<T*>(p), n, g_seed++, lo, hi);
  CHECK_CU(cudaGetLastError());
}

struct Call {
  int rows;
  std::vector<int32_t> ids;  // rows * K, token-major
};

std::vector<Call> read_routes(const char* path, int rows, int max_calls) {
  std::ifstream in(path);
  if (!in) {
    std::fprintf(stderr, "cannot read %s\n", path);
    std::exit(2);
  }
  std::vector<Call> calls;
  std::string line;
  while (std::getline(in, line) && static_cast<int>(calls.size()) < max_calls) {
    std::istringstream ls(line);
    int r = 0;
    std::string ids;
    if (!(ls >> r >> ids) || r != rows) continue;
    Call c{r, {}};
    std::stringstream is(ids);
    std::string tok;
    while (std::getline(is, tok, ',')) c.ids.push_back(std::atoi(tok.c_str()));
    if (static_cast<int>(c.ids.size()) != rows * kTopK) {
      std::fprintf(stderr, "route line with %zu ids for %d rows (K=%d)\n",
                   c.ids.size(), rows, kTopK);
      std::exit(2);
    }
    calls.push_back(std::move(c));
  }
  return calls;
}

// Reproducible random routing: K distinct experts per token.
std::vector<Call> random_routes(int rows, int n_calls) {
  std::mt19937 rng(12345u + static_cast<uint32_t>(rows));
  std::vector<Call> calls;
  std::vector<int> pool(kExperts);
  for (int i = 0; i < n_calls; ++i) {
    Call c{rows, {}};
    for (int t = 0; t < rows; ++t) {
      std::iota(pool.begin(), pool.end(), 0);
      for (int k = 0; k < kTopK; ++k) {
        std::swap(pool[k], pool[k + rng() % (kExperts - k)]);
        c.ids.push_back(pool[k]);
      }
    }
    calls.push_back(std::move(c));
  }
  return calls;
}

// Median of `reps` single graph launches, microseconds.
template <typename Fn>
double time_graph_us(OnecatSession sess, OnecatStream stream, uint64_t key,
                     int reps, Fn&& launch) {
  launch();  // first launch outside the graph (function attributes, caches)
  CHECK_OK(onecat_stream_sync(stream));
  OnecatGraphCache cache = nullptr;
  CHECK_OK(onecat_graph_cache_create(sess, &cache));
  CHECK_OK(onecat_graph_begin_capture(cache, stream));
  launch();
  CHECK_OK(onecat_graph_end_capture(cache, key, stream));
  for (int i = 0; i < 10; ++i) CHECK_OK(onecat_graph_launch(cache, key, stream));
  CHECK_OK(onecat_stream_sync(stream));
  OnecatEvent a = nullptr, b = nullptr;
  CHECK_OK(onecat_event_create(sess, true, &a));
  CHECK_OK(onecat_event_create(sess, true, &b));
  std::vector<double> us;
  for (int i = 0; i < reps; ++i) {
    CHECK_OK(onecat_event_record(a, stream));
    CHECK_OK(onecat_graph_launch(cache, key, stream));
    CHECK_OK(onecat_event_record(b, stream));
    CHECK_OK(onecat_event_sync(b));
    float t = 0;
    CHECK_OK(onecat_event_elapsed_us(a, b, &t));
    us.push_back(t);
  }
  onecat_event_destroy(a);
  onecat_event_destroy(b);
  onecat_graph_cache_destroy(cache);
  std::sort(us.begin(), us.end());
  return us[us.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  const char* routes_path = nullptr;
  const char* dump_path = nullptr;
  int rows = 7, n_calls = 21, reps = 50, device = 0;
  bool eager = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--routes" && i + 1 < argc) routes_path = argv[++i];
    else if (a == "--rows" && i + 1 < argc) rows = std::atoi(argv[++i]);
    else if (a == "--calls" && i + 1 < argc) n_calls = std::atoi(argv[++i]);
    else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
    else if (a == "--dump" && i + 1 < argc) dump_path = argv[++i];
    else if (a == "--device" && i + 1 < argc) device = std::atoi(argv[++i]);
    else if (a == "--eager") eager = true;
    else if (a == "--shape" && i + 4 < argc) {
      kHidden = std::atoi(argv[++i]);
      kInter = std::atoi(argv[++i]);
      kExperts = std::atoi(argv[++i]);
      kTopK = std::atoi(argv[++i]);
    } else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  const std::vector<Call> calls =
      routes_path ? read_routes(routes_path, rows, n_calls) : random_routes(rows, n_calls);
  if (calls.empty()) {
    std::fprintf(stderr, "no calls with %d rows\n", rows);
    return 2;
  }

  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_session_create(device, &sess));
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  OnecatDeviceInfo info{};
  CHECK_OK(onecat_device_query(device, &info));
  if (info.sm_major != 7) {
    std::fprintf(stderr, "Volta only: this tool feeds the QPN2 / VEC4 layout\n");
    return 2;
  }

  // Per-expert bytes: codes H*2I/2 and I*H/2, one FP8 scale per 16 weights.
  const size_t w13_codes = static_cast<size_t>(kExperts) * 2 * kInter * kHidden / 2;
  const size_t w13_scales = static_cast<size_t>(kExperts) * 2 * kInter * kHidden / 16;
  const size_t w2_codes = static_cast<size_t>(kExperts) * kHidden * kInter / 2;
  const size_t w2_scales = static_cast<size_t>(kExperts) * kHidden * kInter / 16;
  DevBuf d_w13(sess, w13_codes), d_s13(sess, w13_scales);
  DevBuf d_w2(sess, w2_codes), d_s2(sess, w2_scales);
  DevBuf d_gs13(sess, kExperts * 4), d_gs2(sess, kExperts * 4);
  DevBuf d_ws(sess, kWorkspaceBytes);
  fill_bytes(d_w13.ptr, w13_codes);
  fill_bytes(d_s13.ptr, w13_scales);
  fill_bytes(d_w2.ptr, w2_codes);
  fill_bytes(d_s2.ptr, w2_scales);
  fill_uniform<float>(d_gs13.ptr, kExperts, 0.02f, 0.15f);
  fill_uniform<float>(d_gs2.ptr, kExperts, 0.02f, 0.15f);

  const size_t x_n = static_cast<size_t>(rows) * kHidden;
  DevBuf d_x(sess, x_n * 2), d_shared(sess, x_n * 2), d_out(sess, x_n * 2);
  DevBuf d_ids(sess, static_cast<size_t>(rows) * kTopK * 4);
  DevBuf d_wts(sess, static_cast<size_t>(rows) * kTopK * 4);
  fill_uniform<__half>(d_x.ptr, x_n, -1.0f, 1.0f);
  fill_uniform<__half>(d_shared.ptr, x_n, -0.1f, 0.1f);
  fill_uniform<float>(d_wts.ptr, static_cast<size_t>(rows) * kTopK, 0.1f, 1.0f);
  CHECK_CU(cudaDeviceSynchronize());

  OnecatMoeNvfp4GroupedDesc gd{};
  gd.hidden_states = d_x.ptr;
  gd.w13_codes = d_w13.ptr;
  gd.w13_scales = d_s13.ptr;
  gd.w13_gscales = static_cast<const float*>(d_gs13.ptr);
  gd.w13_global_scale_host = 1.0f;
  gd.w2_codes = d_w2.ptr;
  gd.w2_scales = d_s2.ptr;
  gd.w2_gscales = static_cast<const float*>(d_gs2.ptr);
  gd.w2_global_scale_host = 1.0f;
  gd.expert_ids = static_cast<const int32_t*>(d_ids.ptr);
  gd.expert_weights = static_cast<const float*>(d_wts.ptr);
  gd.shared_out = d_shared.ptr;
  gd.output = d_out.ptr;
  gd.workspace = d_ws.ptr;
  gd.workspace_bytes = d_ws.bytes;
  gd.num_tokens = rows;
  gd.num_experts = kExperts;
  gd.top_k = kTopK;
  gd.hidden_size = kHidden;
  gd.intermediate_size = kInter;
  gd.layout = ONECAT_LAYOUT_NVFP4_QPN2;
  gd.vec4_interleaved = true;

  // Bytes one expert costs: codes plus one FP8 scale per 16 weights.
  const double w13_codes_bytes = static_cast<double>(2 * kInter) * kHidden / 2;
  const double w2_codes_bytes = static_cast<double>(kHidden) * kInter / 2;
  const double w13_bytes = w13_codes_bytes * (1.0 + 1.0 / 8);
  const double w2_bytes = w2_codes_bytes * (1.0 + 1.0 / 8);

  std::vector<uint16_t> dumped;
  double sum_us = 0, sum_distinct = 0;
  std::printf("rows %d, %zu calls, %s\n", rows, calls.size(),
              eager ? "eager" : "CUDA graph, median of reps");
  std::printf("  call distinct_experts time_us weight_MB GBps\n");
  for (size_t i = 0; i < calls.size(); ++i) {
    CHECK_OK(onecat_memcpy_h2d_async(d_ids.ptr, calls[i].ids.data(), d_ids.bytes, stream));
    CHECK_OK(onecat_stream_sync(stream));
    const std::set<int> distinct(calls[i].ids.begin(), calls[i].ids.end());
    auto launch = [&] { CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &gd, stream)); };
    double us = 0;
    if (eager) {
      launch();
      CHECK_OK(onecat_stream_sync(stream));
    } else {
      us = time_graph_us(sess, stream, 1 + i, reps, launch);
    }
    const double mb = distinct.size() * (w13_bytes + w2_bytes) / 1e6;
    std::printf("  %4zu %3zu %9.1f %8.1f %7.1f\n", i, distinct.size(), us, mb,
                us > 0 ? mb * 1e-3 / (us * 1e-6) : 0.0);
    sum_us += us;
    sum_distinct += static_cast<double>(distinct.size());
    if (dump_path != nullptr) {
      std::vector<uint16_t> host(x_n);
      CHECK_CU(cudaMemcpy(host.data(), d_out.ptr, x_n * 2, cudaMemcpyDeviceToHost));
      dumped.insert(dumped.end(), host.begin(), host.end());
    }
  }
  const double n = static_cast<double>(calls.size());
  const double mean_mb = sum_distinct / n * (w13_bytes + w2_bytes) / 1e6;
  std::printf("MEAN distinct %.1f time_us %.1f weight_MB %.1f GBps %.1f\n",
              sum_distinct / n, sum_us / n, mean_mb,
              sum_us > 0 ? mean_mb * 1e-3 / (sum_us / n * 1e-6) : 0.0);
  if (dump_path != nullptr) {
    FILE* f = std::fopen(dump_path, "wb");
    if (f == nullptr) {
      std::fprintf(stderr, "cannot write %s\n", dump_path);
      return 2;
    }
    std::fwrite(dumped.data(), 2, dumped.size(), f);
    std::fclose(f);
  }
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  return 0;
}
