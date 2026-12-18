// SPDX-License-Identifier: Apache-2.0
// Measurement (no correctness gate): GLM latent MLA attention over the INT8
// cache, scalar kernel (`mla_attn_scalar.cuh`, with its split-K decode path)
// against the tensor-core kernel (`mla_latent_int8_tc*`), GLM-5.3-Flash shapes:
// 64 heads, latent 512, top-k width 2051. Top-k lists follow the indexer: every
// visible position below 2048, beyond that 512 random pools of 4 tokens plus
// the tail after the last complete pool (independent per token: no L2 reuse
// between neighbouring tokens, the pessimistic case).
// Times: CUDA graph per kernel, 5 alternating old/new pairs, ms per call.
//
// Usage: bench_mla_latent_tc <device>             full table
//        bench_mla_latent_tc <device> T context  one call of the new kernel
//                                                 (for ncu)

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include "kernels/attention/mla_attn_scalar.cuh"
#include "kernels/attention/mla_latent_int8_tc.cuh"
#include "kernels/common/device_caps.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

constexpr int kHeads = 64;
constexpr int kDim = 512;
constexpr int kBlock = 16;
constexpr int kTopk = 2051;
constexpr int kPool = 4;
constexpr int kIndexTopk = 2048;
constexpr float kScale = 0.0625f;
constexpr size_t kWorkspaceBytes = 64u << 20;

#define CHECK_CU(expr)                                                        \
  do {                                                                        \
    const cudaError_t e_ = (expr);                                            \
    if (e_ != cudaSuccess) {                                                  \
      std::fprintf(stderr, "[FAIL] %s:%d %s: %s\n", __FILE__, __LINE__, #expr, \
                   cudaGetErrorString(e_));                                   \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

#define CHECK_OK(expr)                                                        \
  do {                                                                        \
    const OnecatStatus st_ = (expr);                                          \
    if (st_ != ONECAT_OK) {                                                   \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %d '%s'\n", __FILE__, __LINE__, \
                   #expr, static_cast<int>(st_), onecat_last_error());        \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

template <typename T>
T* to_device(const std::vector<T>& host) {
  T* dev = nullptr;
  CHECK_CU(cudaMalloc(&dev, host.size() * sizeof(T)));
  CHECK_CU(cudaMemcpy(dev, host.data(), host.size() * sizeof(T),
                      cudaMemcpyHostToDevice));
  return dev;
}

// The indexer's row for a token at `pos`: visible positions, or 512 pools of
// four plus the tail after the last complete pool; -1 fills the width.
void topk_row(std::mt19937& rng, int pos, int32_t* row) {
  int n = 0;
  if (pos + 1 <= kIndexTopk) {
    for (int p = 0; p <= pos; ++p) row[n++] = p;
  } else {
    const int pools = (pos + 1) / kPool;
    std::vector<int> pick;
    std::vector<char> taken(pools, 0);
    std::uniform_int_distribution<int> any(0, pools - 1);
    while (static_cast<int>(pick.size()) < kIndexTopk / kPool) {
      const int p = any(rng);
      if (!taken[p]) {
        taken[p] = 1;
        pick.push_back(p);
      }
    }
    for (int p : pick)
      for (int i = 0; i < kPool; ++i) row[n++] = p * kPool + i;
    for (int p = pools * kPool; p <= pos; ++p) row[n++] = p;
  }
  for (; n < kTopk; ++n) row[n] = -1;
}

struct Case {
  int tokens;
  int context;
  int seqs;
  OnecatMlaLatentInt8Desc desc{};
  void* workspace = nullptr;
};

Case make_case(int tokens, int context, std::mt19937& rng) {
  Case c;
  c.tokens = tokens;
  c.context = context;
  c.seqs = std::max(1, tokens / context);
  const int per_seq = tokens / c.seqs;
  const int max_blocks = (context + kBlock - 1) / kBlock;
  const size_t rows = static_cast<size_t>(c.seqs) * max_blocks * kBlock;

  std::uniform_int_distribution<int> code(-127, 127);
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  std::vector<int8_t> cache(rows * kDim);
  for (auto& v : cache) v = static_cast<int8_t>(code(rng));
  std::vector<float> scales(rows * (kDim / 64));
  for (auto& v : scales) v = 0.01f + 0.01f * std::fabs(gauss(rng));
  // Logical block b of sequence s lives in physical block (s + 1) * mb - 1 - b.
  std::vector<int32_t> table(static_cast<size_t>(c.seqs) * max_blocks);
  for (int s = 0; s < c.seqs; ++s)
    for (int b = 0; b < max_blocks; ++b)
      table[static_cast<size_t>(s) * max_blocks + b] = (s + 1) * max_blocks - 1 - b;
  std::vector<int32_t> seq(tokens), pos(tokens),
      topk(static_cast<size_t>(tokens) * kTopk);
  for (int t = 0; t < tokens; ++t) {
    seq[t] = t / per_seq;
    pos[t] = context - per_seq + t % per_seq;
    topk_row(rng, pos[t], topk.data() + static_cast<size_t>(t) * kTopk);
  }
  std::vector<__half> q(static_cast<size_t>(tokens) * kHeads * kDim);
  for (auto& v : q) v = __float2half_rn(gauss(rng));

  OnecatMlaLatentInt8Desc& d = c.desc;
  d.q_fp16 = to_device(q);
  d.comp_cache_i8 = to_device(cache);
  d.comp_scales_fp32 = to_device(scales);
  d.block_table = to_device(table);
  d.token_to_seq = to_device(seq);
  d.positions = to_device(pos);
  d.topk_indices = to_device(topk);
  CHECK_CU(cudaMalloc(&d.out_fp16, q.size() * sizeof(__half)));
  CHECK_CU(cudaMalloc(&c.workspace, kWorkspaceBytes));
  d.workspace = c.workspace;
  d.workspace_bytes = kWorkspaceBytes;
  d.num_tokens = tokens;
  d.num_q_heads = kHeads;
  d.head_dim = kDim;
  d.max_blocks_per_seq = max_blocks;
  d.block_size = kBlock;
  d.topk = kTopk;
  d.softmax_scale = kScale;
  return c;
}

void free_case(Case& c) {
  const OnecatMlaLatentInt8Desc& d = c.desc;
  const void* const buffers[] = {d.q_fp16,      d.comp_cache_i8, d.comp_scales_fp32,
                                 d.block_table, d.token_to_seq,  d.positions,
                                 d.topk_indices, d.out_fp16,     c.workspace};
  for (const void* p : buffers) CHECK_CU(cudaFree(const_cast<void*>(p)));
}

OnecatStatus run_old(const Case& c, cudaStream_t stream) {
  const OnecatMlaLatentInt8Desc& d = c.desc;
  const ScalarAttnLaunch launch{static_cast<const __half*>(d.q_fp16), nullptr,
                                d.comp_cache_i8, d.comp_scales_fp32,
                                d.block_table, d.token_to_seq, d.positions,
                                d.topk_indices, nullptr,
                                static_cast<__half*>(d.out_fp16), d.workspace,
                                d.workspace_bytes, d.num_tokens, d.num_q_heads,
                                d.max_blocks_per_seq, d.block_size, 1, 0, d.topk,
                                d.softmax_scale};
  return v41_mla_scalar_launch<true>(launch, stream);
}

// The device the kernels run on and its kernel architecture.
struct Target {
  int device;
  bool turing;
};

OnecatStatus run_new(const Case& c, cudaStream_t stream, const Target& target) {
  const auto args = onecat::mla_detail::make_latent_tc_args(c.desc);
  return target.turing
             ? onecat::sm75::mla_latent_int8_tc_launch(args, target.device, stream)
             : onecat::mla_detail::mla_latent_int8_tc_launch(args, target.device, stream);
}

// Graph of `calls` launches; mean ms per call over `replays` replays.
template <typename Launch>
float time_graph(cudaStream_t stream, int calls, int replays, Launch launch) {
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CHECK_CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < calls; ++i) CHECK_OK(launch());
  CHECK_CU(cudaStreamEndCapture(stream, &graph));
  CHECK_CU(cudaGraphInstantiate(&exec, graph, 0));
  CHECK_CU(cudaGraphLaunch(exec, stream));  // warm-up
  cudaEvent_t start, end;
  CHECK_CU(cudaEventCreate(&start));
  CHECK_CU(cudaEventCreate(&end));
  CHECK_CU(cudaEventRecord(start, stream));
  for (int r = 0; r < replays; ++r) CHECK_CU(cudaGraphLaunch(exec, stream));
  CHECK_CU(cudaEventRecord(end, stream));
  CHECK_CU(cudaEventSynchronize(end));
  float ms = 0.0f;
  CHECK_CU(cudaEventElapsedTime(&ms, start, end));
  CHECK_CU(cudaEventDestroy(start));
  CHECK_CU(cudaEventDestroy(end));
  CHECK_CU(cudaGraphExecDestroy(exec));
  CHECK_CU(cudaGraphDestroy(graph));
  return ms / static_cast<float>(calls * replays);
}

std::vector<float> read_out(const Case& c, cudaStream_t stream) {
  std::vector<__half> h(static_cast<size_t>(c.tokens) * kHeads * kDim);
  CHECK_CU(cudaStreamSynchronize(stream));
  CHECK_CU(cudaMemcpy(h.data(), c.desc.out_fp16, h.size() * sizeof(__half),
                      cudaMemcpyDeviceToHost));
  std::vector<float> f(h.size());
  for (size_t i = 0; i < h.size(); ++i) f[i] = __half2float(h[i]);
  return f;
}

double rel_rms(const std::vector<float>& got, const std::vector<float>& want) {
  double err = 0.0, norm = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    err += (got[i] - want[i]) * double(got[i] - want[i]);
    norm += want[i] * double(want[i]);
  }
  return std::sqrt(err / norm);
}

void measure(int tokens, int context, cudaStream_t stream, const Target& target,
             std::mt19937& rng) {
  Case c = make_case(tokens, context, rng);
  CHECK_OK(run_old(c, stream));
  const auto old_out = read_out(c, stream);
  CHECK_OK(run_new(c, stream, target));
  const double diff = rel_rms(read_out(c, stream), old_out);
  const int calls = std::max(1, 2048 / tokens);
  const int replays = 3;
  std::vector<float> old_ms, new_ms;
  for (int pair = 0; pair < 5; ++pair) {
    old_ms.push_back(time_graph(stream, calls, replays,
                                [&] { return run_old(c, stream); }));
    new_ms.push_back(time_graph(stream, calls, replays,
                                [&] { return run_new(c, stream, target); }));
  }
  std::printf("T=%5d ctx=%6d | old ms:", tokens, context);
  for (float v : old_ms) std::printf(" %8.3f", v);
  std::printf(" | new ms:");
  for (float v : new_ms) std::printf(" %8.3f", v);
  std::sort(old_ms.begin(), old_ms.end());
  std::sort(new_ms.begin(), new_ms.end());
  std::printf(" | median old %8.3f new %8.3f x%.2f | rel diff %.2e\n",
              old_ms[2], new_ms[2], old_ms[2] / new_ms[2], diff);
  std::fflush(stdout);
  free_case(c);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 && argc != 4) {
    std::fprintf(stderr, "usage: %s <device> [T context]\n", argv[0]);
    return 2;
  }
  const int device = std::atoi(argv[1]);
  CHECK_CU(cudaSetDevice(device));
  cudaStream_t stream;
  CHECK_CU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  const Target target{
      device, onecat::sm70::kernel_arch(onecat::sm70::device_caps(device)) ==
                  onecat::sm70::KernelArch::kSm75};
  cudaDeviceProp prop;
  CHECK_CU(cudaGetDeviceProperties(&prop, device));
  std::mt19937 rng(20261218u);
  if (argc == 4) {
    Case c = make_case(std::atoi(argv[2]), std::atoi(argv[3]), rng);
    CHECK_OK(run_new(c, stream, target));
    CHECK_CU(cudaStreamSynchronize(stream));
    free_case(c);
    return 0;
  }
  std::printf("device %d: %s (%s kernel), 64 heads, top-k %d\n", device,
              prop.name, target.turing ? "sm75" : "sm70", kTopk);
  for (int context : {2048, 32768, 131072}) {
    for (int tokens : {64, 256, 1024, 4096}) measure(tokens, context, stream, target, rng);
  }
  for (int tokens : {1, 2, 3, 4, 8, 16, 32}) measure(tokens, 32768, stream, target, rng);
  CHECK_CU(cudaStreamDestroy(stream));
  return 0;
}
