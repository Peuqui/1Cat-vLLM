// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — FP16 GEMM of 1..8 decode tokens and of prefill rows up to 1024 (SM70 / SM75
// real silicon): check and benchmark.
//
// onecat_gemm_fp16 over the FP16 projections of the models (Qwen4-35B-A3B, DeepSeek-V4.1,
// GLM-5.3, Qwen3.8-27B, a dense layer) at M = 1..8 and 9..1024 rows: every call of up to eight
// rows, and every larger call the tensor cores serve (`judged_route`), is judged against a double
// precision host reference (half an FP16 ulp of every result for FP16 output, the FP32
// accumulation for FP32 output), and timed as a CUDA graph of calls over rotating copies of the
// weights (the weight stream, not the L2, is what the decode GEMM costs).
//
//   bench_fp16_dense_tc [device] check   the error against FP64 of every call; exit code 1 on a miss
//   bench_fp16_dense_tc [device] bench   the same, and microseconds per call
//
// The route of a call is the library's, so running the binary with another build of the library in
// the loader path (LD_LIBRARY_PATH) times that build's route for the same calls.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "kernels/gemm/fp16_dense_tc.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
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
// Calls of a timed graph: kCallsPerGraph, fewer for a call of more than kProductsPerGraph / 84
// products (M * N * K), down to kMinCallsPerGraph.
constexpr int kCallsPerGraph = 84;
constexpr int kMinCallsPerGraph = 3;
constexpr double kProductsPerGraph = 2e10;
// The reference of a call costs M * N * K double products; large calls are checked on every
// `stride`-th column.
constexpr double kReferenceProducts = 2e8;
// FP32 accumulation over K products on top of the half-ulp rounding of the output.
constexpr double kAccumulationMargin = 2.0;
// Bytes behind each output that a call must leave untouched (a 16-row tile of a kernel that
// lost its column guard writes up to 15 elements of FP32 past the end of the last token).
constexpr size_t kOutputGuardBytes = 256;

struct Rng {
  uint64_t s;
  uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
  // Uniform in [-1, 1).
  float uniform() { return static_cast<float>(next() >> 40) / 8388608.0f - 1.0f; }
};

template <class T>
T* device_copy(const std::vector<T>& host) {
  T* d = nullptr;
  CHECK_CU(cudaMalloc(&d, host.size() * sizeof(T)));
  CHECK_CU(cudaMemcpy(d, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  // A copy from pageable memory returns once the data is staged; the DMA into `d` may still be
  // running while the call under test launches on its own stream.
  CHECK_CU(cudaDeviceSynchronize());
  return d;
}

// One call of the library; `slot` picks the weight copy.
using Enqueue = std::function<void(cudaStream_t, int slot)>;

struct Case {
  std::string name;
  int slots = 1;
  int calls_per_graph = kCallsPerGraph;
  Enqueue enqueue;
  std::function<std::string()> verify;  // reads the output of slot 0; empty text = in bound
  std::function<void()> clear_output;
};

// Whether a miss of the bound fails the run: for every call of up to eight rows, and beyond them
// where the tensor cores serve the call. The older routes of a larger call (cuBLAS, with FP16
// accumulation if the caller did not ask for FP32; the tiny-N kernels) are timed and their error
// printed, not judged: their bound is the one of test_fp16_gemm_accuracy.
bool judged_route(const OnecatGemmFp16Desc& d) {
  return d.m <= onecat::sm70::fp16_detail::kTcMaxTokens ||
         onecat::sm70::fp16_detail::fp16_tc_decode_served(&d);
}

cudaGraphExec_t capture(cudaStream_t s, const Case& c) {
  CHECK_CU(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
  for (int i = 0; i < c.calls_per_graph; ++i) c.enqueue(s, i % c.slots);
  cudaGraph_t graph = nullptr;
  CHECK_CU(cudaStreamEndCapture(s, &graph));
  cudaGraphExec_t exec = nullptr;
  CHECK_CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  CHECK_CU(cudaGraphDestroy(graph));
  return exec;
}

double replay_us(cudaStream_t s, cudaGraphExec_t exec, int calls) {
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
  return 1000.0 * ms / calls;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Median per-call time.
double time_call(cudaStream_t s, const Case& c) {
  cudaGraphExec_t exec = capture(s, c);
  replay_us(s, exec, c.calls_per_graph);
  std::vector<double> rounds;
  for (int round = 0; round < kRounds; ++round) {
    std::vector<double> reps;
    for (int r = 0; r < kReplays; ++r) reps.push_back(replay_us(s, exec, c.calls_per_graph));
    rounds.push_back(median(reps));
  }
  CHECK_CU(cudaGraphExecDestroy(exec));
  return median(rounds);
}

struct Shape {
  const char* name;
  int n, k;
  bool out_fp32;
  float alpha;
  // The descriptor's accumulate_fp32: the callers set it; its default (false) must not cost
  // accuracy either (the old cuBLAS route then accumulated in FP16).
  bool accumulate_fp32 = true;
};

// Shapes of the callers of onecat_gemm_fp16 (model configs): Qwen4-35B-A3B (hidden 2048, 256
// experts, 32 value heads) router, gated-delta b+a and shared expert down projection;
// DeepSeek-V4.1 (hidden 4096) router and compressor; GLM-5.3 KDA gate branches and DSA indexer;
// Qwen3.8-27B b+a; plain dense layers that bound where the route may be used.
const Shape kShapes[] = {
    {"qwen4 router", 256, 2048, true, 1.0f},
    {"qwen4 b+a", 64, 2048, false, 1.0f},
    {"qwen4 shared down", 2048, 512, false, 0.5f},
    {"dsv4.1 router", 256, 4096, true, 1.0f},
    {"dsv4.1 compressor", 512, 4096, false, 1.0f},
    {"dsv4.1 compressor wide", 512, 5120, false, 1.0f},
    {"glm router", 288, 4096, true, 1.0f},
    {"glm kda bfg_a", 320, 4096, false, 1.0f},
    {"glm kda f_b/g_b", 8192, 128, false, 1.0f},
    {"glm indexer wq_b", 4096, 2048, false, 1.0f},
    {"glm indexer wk/gate", 128, 4096, false, 1.0f},
    {"27b b+a", 96, 5120, false, 1.0f},
    {"gdn in_proj_ba", 24, 5120, false, 1.0f},
    {"N 64, K 8192", 64, 8192, false, 1.0f},
    {"dense small", 2048, 2048, false, 1.0f},
    {"dense mlp", 11008, 4096, false, 1.0f},
    {"narrow N 288, K 1536", 288, 1536, false, 1.0f},
    {"N 1001 (not a multiple of 8), K 1536", 1001, 1536, false, 1.0f},
    {"glm kda bfg_a, accumulate_fp32 off", 320, 4096, false, 1.0f, false},
    {"dsv4.1 router, accumulate_fp32 off", 256, 4096, true, 1.0f, false},
    // Edges of the tensor-core route: one K window, an output tile (8 or 16 rows) that is empty
    // or half empty, a long K split over 16 warps with and without FP32 accumulation requested.
    {"one K window (K 64)", 96, 64, false, 1.0f},
    {"N 1000 (last 16-row tile half empty)", 1000, 1536, false, 1.0f},
    {"N 1001, accumulate_fp32 off", 1001, 1536, false, 1.0f, false},
    {"N 1017 (not a multiple of 8), K 3072", 1017, 3072, false, 1.0f},
    {"long K 16384, accumulate_fp32 off", 320, 16384, false, 1.0f, false},
    {"fp32 output, N 1001, alpha 0.5", 1001, 1536, true, 0.5f},
    // Turing splits K over CTAs for a few tiles on a long K: FP32 output, and a last tile and a
    // last K slice that are not full (65 K windows in 9 slices).
    {"narrow fp32 output (N 96, K 4096)", 96, 4096, true, 1.0f},
    {"N 100, K 4160 (ragged tile and K slice)", 100, 4160, false, 1.0f},
    // The session scratch caps the slices: 14 tiles x 256 K windows take 18 slices, not 32.
    {"N 224, K 16384 (slices capped by the scratch)", 224, 16384, false, 1.0f},
    // The CTA shapes Turing picks by K that no call above takes: 8 warps (K 512), 16 warps on a
    // short K (K 768), 4 warps on a K around 1024 and for one wave of 4-warp CTAs.
    {"N 320, K 512", 320, 512, false, 1.0f},
    {"N 320, K 768", 320, 768, false, 1.0f},
    {"N 320, K 1024", 320, 1024, false, 1.0f},
    {"fp32 output, N 2048, K 2048", 2048, 2048, true, 1.0f},
};

// M = 1 is not served by the tensor cores (one token wastes seven of the eight MMA columns); it
// keeps the CUDA-core GEMV and must stay in bound next to the calls that are. Beyond the eight
// tokens of one MMA column group a call is token groups: a second group of one row and a full one,
// a third of one row, and the rows of prefill chunks.
constexpr int kRows[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 64, 256, 1024};

Case build_case(OnecatSession session, OnecatStream stream, const Shape& sh, int m) {
  const size_t weight_elems = static_cast<size_t>(sh.n) * sh.k;
  // The weights of a shape are shared by its cases: one host copy and the rotating device copies.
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
  const size_t out_bytes = out_elems * (sh.out_fp32 ? sizeof(float) : sizeof(__half));
  void* d_out = nullptr;
  CHECK_CU(cudaMalloc(&d_out, out_bytes + kOutputGuardBytes));

  Case c;
  c.name = std::string(sh.name) + " M=" + std::to_string(m) + " N=" + std::to_string(sh.n) +
           " K=" + std::to_string(sh.k) + (sh.out_fp32 ? " f32" : "");
  c.slots = slots;
  c.calls_per_graph = static_cast<int>(
      std::clamp(kProductsPerGraph / (static_cast<double>(m) * static_cast<double>(weight_elems)),
                 static_cast<double>(kMinCallsPerGraph), static_cast<double>(kCallsPerGraph)));
  const bool out_fp32 = sh.out_fp32;
  const auto desc_of = [=, &d_w](int slot) {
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
    d.accumulate_fp32 = sh.accumulate_fp32;
    return d;
  };
  const bool judged = judged_route(desc_of(0));
  c.enqueue = [=](cudaStream_t, int slot) {
    const OnecatGemmFp16Desc d = desc_of(slot);
    CHECK_OK(onecat_gemm_fp16(session, &d, stream));
  };
  c.clear_output = [=] {
    CHECK_CU(cudaMemset(d_out, 0xFF, out_bytes + kOutputGuardBytes));
    // A memset on the default stream may still be pending when the call under test launches on
    // its own non-blocking stream; it could then overwrite the result.
    CHECK_CU(cudaDeviceSynchronize());
  };
  c.verify = [=, &w, x = std::move(x)]() -> std::string {
    std::vector<uint8_t> out(out_bytes + kOutputGuardBytes);
    CHECK_CU(cudaMemcpy(out.data(), d_out, out.size(), cudaMemcpyDeviceToHost));
    for (size_t i = out_bytes; i < out.size(); ++i) {
      if (out[i] != 0xFF) return "wrote behind the output  FAILED";
    }
    const int stride =
        std::max(1, static_cast<int>(static_cast<double>(out_elems) * sh.k / kReferenceProducts));
    std::vector<double> ref(out_elems, 0.0);
    double sum_squares = 0;
    size_t checked = 0;
    for (int row = 0; row < m; ++row) {
      for (int col = 0; col < sh.n; col += stride) {
        double acc = 0;
        for (int p = 0; p < sh.k; ++p) {
          acc += static_cast<double>(__half2float(w[static_cast<size_t>(col) * sh.k + p])) *
                 __half2float(x[static_cast<size_t>(row) * sh.k + p]);
        }
        const size_t at = static_cast<size_t>(row) * sh.n + col;
        ref[at] = acc * sh.alpha;
        sum_squares += ref[at] * ref[at];
        ++checked;
      }
    }
    const double rms = std::sqrt(sum_squares / static_cast<double>(checked));
    double worst = 0;
    for (int row = 0; row < m; ++row) {
      for (int col = 0; col < sh.n; col += stride) {
        const size_t i = static_cast<size_t>(row) * sh.n + col;
        const double got = out_fp32 ? reinterpret_cast<const float*>(out.data())[i]
                                    : __half2float(reinterpret_cast<const __half*>(out.data())[i]);
        // FP16 output: half an ulp (2^-11 relative) of the result; FP32 output: the FP32
        // accumulation of K products.
        const double bound = out_fp32 ? 2e-6 * rms * std::sqrt(static_cast<double>(sh.k)) / 8.0
                                      : 4.9e-4 * std::fabs(ref[i]) + 1e-5 * rms;
        const double error = std::fabs(got - ref[i]);
        // An element the call never wrote (NaN) counts as an unbounded error.
        worst = std::isnan(error) ? HUGE_VAL : std::max(worst, error / bound);
      }
    }
    const char* miss = judged ? "  FAILED" : "  (older route, not judged)";
    char text[96];
    std::snprintf(text, sizeof text, "worst error %6.2f of the bound against FP64%s", worst,
                  worst <= kAccumulationMargin ? "" : miss);
    return text;
  };
  return c;
}

}  // namespace

int main(int argc, char** argv) {
  const int device = argc > 1 ? std::atoi(argv[1]) : 0;
  const bool bench = argc > 2 && std::strcmp(argv[2], "bench") == 0;
  OnecatDeviceInfo info{};
  CHECK_OK(onecat_device_query(device, &info));
  std::printf("Device %d: %s (sm_%d%d); %s; us per call, lower is better\n", device, info.name,
              info.sm_major, info.sm_minor, bench ? "bench" : "check");
  CHECK_CU(cudaSetDevice(device));
  OnecatSession session = nullptr;
  CHECK_OK(onecat_session_create(device, &session));
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_stream_create(session, 0, &stream));
  // The library enqueues on its own stream; the graphs capture that one.
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  bool ok = true;
  for (const Shape& sh : kShapes) {
    for (const int m : kRows) {
      const Case c = build_case(session, stream, sh, m);
      // Two calls, each into a cleared output: a kernel that leaves state behind in the session
      // (the counters of a split-K reduction) fails the second.
      std::string verdict;
      for (int call = 0; call < 2 && verdict.find("FAILED") == std::string::npos; ++call) {
        c.clear_output();
        c.enqueue(cu, call);
        CHECK_CU(cudaDeviceSynchronize());
        verdict = c.verify();
      }
      ok &= verdict.find("FAILED") == std::string::npos;
      if (bench) {
        std::printf("%-44s %8.2f us  %s\n", c.name.c_str(), time_call(cu, c), verdict.c_str());
      } else {
        std::printf("%-44s %s\n", c.name.c_str(), verdict.c_str());
      }
      std::fflush(stdout);
    }
  }
  std::printf(ok ? "RESULT ok\n" : "RESULT FAILED\n");
  return ok ? 0 : 1;
}
