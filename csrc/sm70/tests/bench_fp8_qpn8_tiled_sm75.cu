// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Benchmark of the native Turing FP8-QPN8 tile against the route the engine takes without it: the
// Volta kernels (HMMA.884), M up to 512. Both arms run on the same sm_75 card with the same packed
// weights and workspace, the Volta arm twice (A/A), alternating forward and backward. Each run is a
// CUDA graph of kLaunches launches over rotating weight copies (so no run reads its weights from L2).
// Reported: median microseconds per call, lower is better; the ratio is tile over Volta (rounds of
// both Volta arms), a/a the second Volta arm over the first. The error against the Volta path is the
// job of test_fp8_qpn8_tiled_sm75.
//
// Shapes: the engine's projections and widths at the rule's limits with 44 token counts, then a grid of
// column CTAs x K, plain and fused, with 15.
//
// Workspace levels: full (default), half (of what the tile's split-K needs for that launch), none.
// The pick column says whether the engine takes the tile with that workspace.
//
// Usage: bench_fp8_qpn8_tiled_sm75 [device index [shape filter [M (0: all) [full|half|none
//                                   [shard/shards [rounds]]]]]]

#include <deque>
#include <string>

#include "fp8_qpn8_sm75_common.hpp"

namespace {

using namespace fp8_sm75;

constexpr int kTokenCounts[] = {9,   12,  16,  17,  18,  20,  24,  28,  32,  33,  40,  44,  48,  49,
                               56,  64,  65,  72,  80,  81,  88,  96,  97,  104, 112, 120, 128, 129,
                               136, 144, 152, 160, 192, 193, 208, 224, 256, 320, 352, 384, 416, 448,
                               500, 512};
// Widths besides the engine shapes, around the rule's column-CTA limits (an eighth of the SM count,
// half of it, two thirds of it), at both ends of the range, and fused gate+up shapes narrow enough to
// take split-K (12, 24, 40 and 64 column CTAs).
const Shape kWidths[] = {
    {"w1         n=128   k=4096", 128, 4096, 1, 1, {128, 0, 0, 0}, false, true},
    {"w4         n=512   k=4096", 512, 4096, 1, 1, {512, 0, 0, 0}, false, true},
    {"w18        n=2304  k=4096", 2304, 4096, 1, 1, {2304, 0, 0, 0}, false, true},
    {"w24        n=3072  k=4096", 3072, 4096, 1, 1, {3072, 0, 0, 0}, false, true},
    {"w12        n=1536  k=4096", 1536, 4096, 1, 1, {1536, 0, 0, 0}, false, true},
    {"w19        n=2432  k=4096", 2432, 4096, 1, 1, {2432, 0, 0, 0}, false, true},
    {"w22        n=2816  k=4096", 2816, 4096, 1, 1, {2816, 0, 0, 0}, false, true},
    {"w32        n=4096  k=4096", 4096, 4096, 1, 1, {4096, 0, 0, 0}, false, true},
    {"w72        n=9216  k=4096", 9216, 4096, 1, 1, {9216, 0, 0, 0}, false, true},
    {"w73        n=9344  k=4096", 9344, 4096, 1, 1, {9344, 0, 0, 0}, false, true},
    {"w200       n=25600 k=4096", 25600, 4096, 1, 1, {25600, 0, 0, 0}, false, true},
    {"g12        n=1536  k=4096 (silu, out 768)", 1536, 4096, 2, 1, {768, 0, 0, 0}, true, false},
    {"g24        n=3072  k=4096 (silu, out 1536)", 3072, 4096, 2, 1, {1536, 0, 0, 0}, true, false},
    {"g40        n=5120  k=4096 (silu, out 2560)", 5120, 4096, 2, 1, {2560, 0, 0, 0}, true, false},
    {"g64        n=8192  k=4096 (silu, out 4096)", 8192, 4096, 2, 1, {4096, 0, 0, 0}, true, false},
    // Column CTAs between half and the whole of 72 SMs, around the rule's limits for M 129..160.
    {"w44        n=5632  k=4096 [band]", 5632, 4096, 1, 1, {5632, 0, 0, 0}, false, true},
    {"w48        n=6144  k=4096 [band]", 6144, 4096, 1, 1, {6144, 0, 0, 0}, false, true},
    {"w52        n=6656  k=4096 [band]", 6656, 4096, 1, 1, {6656, 0, 0, 0}, false, true},
    {"w56        n=7168  k=4096 [band]", 7168, 4096, 1, 1, {7168, 0, 0, 0}, false, true},
    {"w60        n=7680  k=4096 [band]", 7680, 4096, 1, 1, {7680, 0, 0, 0}, false, true},
    {"g44        n=5632  k=4096 [band] (silu, out 2816)", 5632, 4096, 2, 1, {2816, 0, 0, 0}, true, false},
    {"g48        n=6144  k=4096 [band] (silu, out 3072)", 6144, 4096, 2, 1, {3072, 0, 0, 0}, true, false},
    {"g52        n=6656  k=4096 [band] (silu, out 3328)", 6656, 4096, 2, 1, {3328, 0, 0, 0}, true, false},
    {"g56        n=7168  k=4096 [band] (silu, out 3584)", 7168, 4096, 2, 1, {3584, 0, 0, 0}, true, false},
    {"g60        n=7680  k=4096 [band] (silu, out 3840)", 7680, 4096, 2, 1, {3840, 0, 0, 0}, true, false},
    {"w44        n=5632  k=2048 [band]", 5632, 2048, 1, 1, {5632, 0, 0, 0}, false, true},
    {"w48        n=6144  k=2048 [band]", 6144, 2048, 1, 1, {6144, 0, 0, 0}, false, true},
    {"w52        n=6656  k=2048 [band]", 6656, 2048, 1, 1, {6656, 0, 0, 0}, false, true},
    {"w56        n=7168  k=2048 [band]", 7168, 2048, 1, 1, {7168, 0, 0, 0}, false, true},
    {"w60        n=7680  k=2048 [band]", 7680, 2048, 1, 1, {7680, 0, 0, 0}, false, true},
    {"g44        n=5632  k=2048 [band] (silu, out 2816)", 5632, 2048, 2, 1, {2816, 0, 0, 0}, true, false},
    {"g48        n=6144  k=2048 [band] (silu, out 3072)", 6144, 2048, 2, 1, {3072, 0, 0, 0}, true, false},
    {"g52        n=6656  k=2048 [band] (silu, out 3328)", 6656, 2048, 2, 1, {3328, 0, 0, 0}, true, false},
    {"g56        n=7168  k=2048 [band] (silu, out 3584)", 7168, 2048, 2, 1, {3584, 0, 0, 0}, true, false},
    {"g60        n=7680  k=2048 [band] (silu, out 3840)", 7680, 2048, 2, 1, {3840, 0, 0, 0}, true, false},
};
// The grid: every width in column CTAs with every K, plain and fused gate+up.
constexpr int kGridColumnCtas[] = {1,  2,  3,  4,  6,  8,  9,  12, 16, 18, 20, 24,  28,  32,  36,  37, 40,
                                   44, 48, 49, 52, 56, 60, 64, 72, 73, 80, 96, 100, 120, 144, 145, 200};
constexpr int kGridK[] = {1024, 2048, 4096, 8192};
constexpr int kGridTokens[] = {17, 32, 48, 64, 81, 96, 128, 129, 144, 160, 192, 193, 256, 384, 512};
constexpr int kMaxTokens = 512;
constexpr int kLaunches = 8;
constexpr int kRounds = 8;  // default; even: as often forward (A B A) as backward
constexpr size_t kWorkspaceBytes = 128u << 20;
constexpr size_t kBeyondL2Bytes = 48u << 20;

// One CUDA graph of kLaunches launches, cycling through the weight copies: the tile, or the Volta
// kernels.
cudaGraphExec_t capture(bool tile, const Shape& s, const std::vector<Weight>& weights,
                        const Arm& arm, Mode mode, const half* a, int m, void* ws,
                        size_t ws_bytes, cudaStream_t cu_stream) {
  CHECK_CU(cudaStreamBeginCapture(cu_stream, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < kLaunches; ++i) {
    const Pods pods = make_pods(s, weights, i % weights[0].copies, arm, mode);
    CHECK_OK(tile ? launch_tile(a, pods, arm, m, s.k, mode, ws, ws_bytes, cu_stream)
                  : launch_volta(a, pods, arm, m, s.k, mode, ws, ws_bytes, cu_stream));
  }
  cudaGraph_t graph = nullptr;
  CHECK_CU(cudaStreamEndCapture(cu_stream, &graph));
  cudaGraphExec_t exec = nullptr;
  CHECK_CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  cudaGraphDestroy(graph);
  return exec;
}

float time_ms(cudaGraphExec_t exec, cudaStream_t stream) {
  cudaEvent_t t0, t1;
  CHECK_CU(cudaEventCreate(&t0));
  CHECK_CU(cudaEventCreate(&t1));
  CHECK_CU(cudaGraphLaunch(exec, stream));  // warm-up
  CHECK_CU(cudaEventRecord(t0, stream));
  CHECK_CU(cudaGraphLaunch(exec, stream));
  CHECK_CU(cudaEventRecord(t1, stream));
  CHECK_CU(cudaEventSynchronize(t1));
  float ms = 0;
  CHECK_CU(cudaEventElapsedTime(&ms, t0, t1));
  cudaEventDestroy(t0);
  cudaEventDestroy(t1);
  return ms / kLaunches;
}

float median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  const int device = argc > 1 ? std::atoi(argv[1]) : 0;
  const char* name_filter = argc > 2 ? argv[2] : nullptr;
  const int only_m = argc > 3 ? std::atoi(argv[3]) : 0;
  const char* level = argc > 4 ? argv[4] : "full";
  const bool no_ws = std::strcmp(level, "none") == 0;
  const bool half_ws = std::strcmp(level, "half") == 0;
  if (!no_ws && !half_ws && std::strcmp(level, "full") != 0) {
    std::fprintf(stderr, "workspace level must be full, half or none\n");
    return 1;
  }
  int shard = 0, shards = 1;
  if (argc > 5 && (std::sscanf(argv[5], "%d/%d", &shard, &shards) != 2 || shards < 1)) {
    std::fprintf(stderr, "shard must be index/count\n");
    return 1;
  }
  const int rounds = argc > 6 ? std::atoi(argv[6]) : kRounds;
  if (rounds < 2 || rounds % 2 != 0) {
    std::fprintf(stderr, "rounds must be even and positive\n");
    return 1;
  }
  OnecatDeviceInfo info{};
  CHECK_OK(onecat_device_query(device, &info));
  std::printf("Device %d: %s (sm_%d%d)\n", device, info.name, info.sm_major, info.sm_minor);
  if (info.sm_major * 10 + info.sm_minor < 75) {
    std::printf("not an sm_75 device: nothing to compare\n");
    return 0;
  }
  CHECK_CU(cudaSetDevice(device));
  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(device, &sess));
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  void* ws = nullptr;
  CHECK_CU(cudaMalloc(&ws, kWorkspaceBytes));

  std::mt19937 rng(20261219);
  std::uniform_real_distribution<float> act_dist(-0.4f, 0.4f);
  std::printf("workspace: %s\n", level);
  std::printf("%-46s %-5s %5s | %10s %10s %7s %6s | %s\n", "shape", "mode", "M", "volta us",
              "tile us", "ratio", "a/a", "pick");

  std::vector<Shape> shapes(std::begin(kShapes), std::end(kShapes));
  shapes.insert(shapes.end(), std::begin(kWidths), std::end(kWidths));
  const size_t first_grid_shape = shapes.size();
  std::deque<std::string> grid_names;  // a deque keeps the c_str() of its elements valid
  for (const int k : kGridK) {
    for (const int c : kGridColumnCtas) {
      for (const bool fused : {false, true}) {
        const int n = c * 128;
        grid_names.push_back("grid c=" + std::to_string(c) + " n=" + std::to_string(n) +
                             " k=" + std::to_string(k) + (fused ? " (silu)" : ""));
        const char* const name = grid_names.back().c_str();
        shapes.push_back(fused ? Shape{name, n, k, 2, 1, {n / 2, 0, 0, 0}, true, false}
                               : Shape{name, n, k, 1, 1, {n, 0, 0, 0}, false, true});
      }
    }
  }
  for (size_t shape_index = 0; shape_index < shapes.size(); ++shape_index) {
    const Shape& s = shapes[shape_index];
    if (static_cast<int>(shape_index % shards) != shard) continue;
    if (name_filter != nullptr && std::strstr(s.name, name_filter) == nullptr) continue;
    const size_t weight_bytes = static_cast<size_t>(s.n) * s.k;
    const int copies = static_cast<int>(std::max<size_t>(2, kBeyondL2Bytes / weight_bytes + 1));
    std::vector<Weight> weights;
    for (int i = 0; i < s.num_weights; ++i) {
      weights.push_back(make_weight(s.n / s.num_weights, s.k, copies, rng, stream));
    }
    std::vector<half> acts(static_cast<size_t>(kMaxTokens) * s.k);
    for (auto& v : acts) v = __float2half(act_dist(rng));
    half* a_dev = nullptr;
    CHECK_CU(cudaMalloc(&a_dev, acts.size() * sizeof(half)));
    CHECK_CU(cudaMemcpy(a_dev, acts.data(), acts.size() * sizeof(half), cudaMemcpyHostToDevice));

    std::vector<int> token_counts(std::begin(kTokenCounts), std::end(kTokenCounts));
    if (shape_index >= first_grid_shape) {
      token_counts.assign(std::begin(kGridTokens), std::end(kGridTokens));
    }
    for (const int m : token_counts) {
      if (only_m != 0 && m != only_m) continue;
      for (Mode mode : modes_of(s, m)) {
        if (mode == Mode::kPush4) continue;  // same kernel as TP2 with two more stores
        Arm arm = make_arm(s, m, false);
        void* const arm_ws = no_ws ? nullptr : ws;
        const size_t arm_ws_bytes =
            no_ws ? 0 : (half_ws ? half_workspace_bytes(s, m, s.k, mode) : kWorkspaceBytes);
        std::vector<cudaGraphExec_t> graphs;  // the Volta kernels, the tile, the Volta kernels
        std::vector<std::vector<float>> times(3);
        for (const bool tile : {false, true, false}) {
          const Pods pods = make_pods(s, weights, 0, arm, mode);
          CHECK_OK(tile ? launch_tile(a_dev, pods, arm, m, s.k, mode, arm_ws, arm_ws_bytes, cu_stream)
                        : launch_volta(a_dev, pods, arm, m, s.k, mode, arm_ws, arm_ws_bytes,
                                       cu_stream));
          CHECK_CU(cudaStreamSynchronize(cu_stream));
          graphs.push_back(capture(tile, s, weights, arm, mode, a_dev, m, arm_ws, arm_ws_bytes,
                                   cu_stream));
        }
        for (int round = 0; round < rounds; ++round) {
          for (size_t j = 0; j < graphs.size(); ++j) {
            const size_t i = (round % 2 == 0) ? j : graphs.size() - 1 - j;
            times[i].push_back(time_ms(graphs[i], cu_stream));
          }
        }
        const double a_over_a = median(times[2]) / median(times[0]);
        times[0].insert(times[0].end(), times[2].begin(), times[2].end());
        const double us_volta = 1e3 * median(times[0]);
        const double us_tile = 1e3 * median(times[1]);
        bool pick = false;
        CHECK_OK(onecat::sm75::fp8_qpn8_tile_choice(m, total_out(s), mode == Mode::kSilu, s.k,
                                                    arm_ws, arm_ws_bytes, &pick));
        std::printf("%-46s %-5s %5d | %10.2f %10.2f %7.4f %6.3f | %d\n", s.name,
                    mode_name(mode), m, us_volta, us_tile, us_tile / us_volta, a_over_a,
                    pick ? 1 : 0);
        std::fflush(stdout);
        for (cudaGraphExec_t g : graphs) cudaGraphExecDestroy(g);
        free_arm(arm);
      }
    }
    cudaFree(a_dev);
    for (auto& w : weights) free_weight(w);
  }
  cudaFree(ws);
  return 0;
}
