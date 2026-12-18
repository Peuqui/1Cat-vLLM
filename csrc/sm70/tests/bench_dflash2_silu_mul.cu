// SPDX-License-Identifier: Apache-2.0
// Benchmark and bit comparison of the DFlash2 SwiGLU (onecat_spec_silu_mul_sm70): the library
// (general path split into column chunks, caller-owned scratch) against the previous general
// kernel with one CTA per row, kept unchanged in dflash2_silu_reference.cuh (old). The vec8 path
// (n_cols <= 2048, aligned) is the same call in both arms. Per shape: number of differing output
// bits and row-scale bits, then 5 alternating pairs (one CUDA graph of 100 launches each, mean per
// launch, median of the pairs).
//
// Usage: bench_dflash2_silu_mul [device index]

#include "dflash2_silu_reference.cuh"
#include "onecat/ops_norm_quant.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"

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

#define CHECK_CU(expr)                                                         \
  do {                                                                         \
    cudaError_t _e = (expr);                                                   \
    if (_e != cudaSuccess) {                                                   \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %s\n", __FILE__, __LINE__,      \
                   #expr, cudaGetErrorString(_e));                             \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

using SiluFn = OnecatStatus (*)(const void*, void*, void*, void*, size_t, int32_t, int32_t,
                                float, float, OnecatStream);

constexpr int kLaunches = 100;
constexpr int kPairs = 5;

struct Shape {
  const char* name;
  int rows, n_cols;
  float min_row_scale;
  int misalign_halves;  // 0: aligned buffers (vec8 path where n_cols <= 2048)
};

constexpr Shape kShapes[] = {
    {"GLM 12288 7 rows", 7, 12288, 1.0f, 0},
    {"GLM 12288 8 rows", 8, 12288, 1.0f, 0},
    {"GLM 12288 16 rows", 16, 12288, 4.0f, 0},
    {"GLM 12288 64 rows", 64, 12288, 4.0f, 0},
    {"GLM 12288 256 rows", 256, 12288, 1.0f, 0},
    {"4096 unaligned 8 rows", 8, 4096, 1.0f, 1},
    {"2000 unaligned 8 rows", 8, 2000, 1.0f, 1},
    {"Qwen 512 vec8 8 rows", 8, 512, 1.0f, 0},
    {"Qwen 2048 vec8 16 rows", 16, 2048, 1.0f, 0},
    // Beyond the former limits of the global scratch (1024 rows, 16384 columns); 40000 columns
    // are 40 chunks, more than one warp of the row reduction.
    {"17408 cols 24 rows", 24, 17408, 1.0f, 0},
    {"40000 cols 8 rows", 8, 40000, 2.0f, 0},
    {"4096 cols 2048 rows", 2048, 4096, 1.0f, 0},
};

double graph_time_us(SiluFn fn, const Shape& s, const void* gate_up, void* out, float* scales,
                     void* scratch, size_t scratch_bytes, OnecatStream stream,
                     cudaStream_t cu_stream) {
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CHECK_CU(cudaStreamBeginCapture(cu_stream, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < kLaunches; ++i) {
    if (fn(gate_up, out, scales, scratch, scratch_bytes, s.rows, s.n_cols, 32.0f,
           s.min_row_scale, stream) != ONECAT_OK) {
      std::fprintf(stderr, "[FAIL] silu_mul %s: %s\n", s.name, onecat_last_error());
      std::exit(1);
    }
  }
  CHECK_CU(cudaStreamEndCapture(cu_stream, &graph));
  CHECK_CU(cudaGraphInstantiate(&exec, graph, 0));
  CHECK_CU(cudaGraphLaunch(exec, cu_stream));  // warm-up
  CHECK_CU(cudaStreamSynchronize(cu_stream));
  cudaEvent_t e0, e1;
  CHECK_CU(cudaEventCreate(&e0));
  CHECK_CU(cudaEventCreate(&e1));
  CHECK_CU(cudaEventRecord(e0, cu_stream));
  CHECK_CU(cudaGraphLaunch(exec, cu_stream));
  CHECK_CU(cudaEventRecord(e1, cu_stream));
  CHECK_CU(cudaEventSynchronize(e1));
  float ms = 0.0f;
  CHECK_CU(cudaEventElapsedTime(&ms, e0, e1));
  CHECK_CU(cudaEventDestroy(e0));
  CHECK_CU(cudaEventDestroy(e1));
  CHECK_CU(cudaGraphExecDestroy(exec));
  CHECK_CU(cudaGraphDestroy(graph));
  return ms * 1000.0 / kLaunches;
}

}  // namespace

int main(int argc, char** argv) {
  const int device = argc > 1 ? std::atoi(argv[1]) : 0;
  const SiluFn old_fn = &dflash2_silu_reference::launch;
  const SiluFn new_fn = &onecat_spec_silu_mul_sm70;

  OnecatDeviceInfo info{};
  if (onecat_device_query(device, &info) != ONECAT_OK) return 2;
  std::printf("Device %d: %s (sm_%d%d)\n", device, info.name, info.sm_major, info.sm_minor);
  CHECK_CU(cudaSetDevice(device));
  OnecatSession sess = nullptr;
  if (onecat_session_create(device, &sess) != ONECAT_OK) return 2;
  OnecatStream stream = nullptr;
  if (onecat_stream_create(sess, 0, &stream) != ONECAT_OK) return 2;
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  std::mt19937 rng(20261218);
  std::normal_distribution<float> dist(0.0f, 0.6f);
  int mismatches_total = 0;
  std::printf("%-30s | %-9s %-9s | %-10s %-10s %-8s\n", "shape", "bits out", "bits scale",
              "old us", "new us", "new/old");
  for (const Shape& s : kShapes) {
    const size_t gu_halves = static_cast<size_t>(s.rows) * 2 * s.n_cols;
    std::vector<half> h(gu_halves);
    for (size_t i = 0; i < gu_halves; ++i) {
      float v = dist(rng);
      if (i % 977 == 0) v *= 40.0f;  // outliers: row scale > 1
      h[i] = __float2half(v);
    }
    half* d_in = nullptr;
    CHECK_CU(cudaMalloc(&d_in, (gu_halves + 8) * sizeof(half)));
    half* in_ptr = d_in + s.misalign_halves;
    CHECK_CU(cudaMemcpy(in_ptr, h.data(), gu_halves * sizeof(half), cudaMemcpyHostToDevice));
    const size_t out_halves = static_cast<size_t>(s.rows) * s.n_cols;
    half *d_out_old = nullptr, *d_out_new = nullptr;
    float *d_sc_old = nullptr, *d_sc_new = nullptr;
    CHECK_CU(cudaMalloc(&d_out_old, out_halves * sizeof(half)));
    CHECK_CU(cudaMalloc(&d_out_new, out_halves * sizeof(half)));
    CHECK_CU(cudaMalloc(&d_sc_old, s.rows * sizeof(float)));
    CHECK_CU(cudaMalloc(&d_sc_new, s.rows * sizeof(float)));
    const size_t scratch_bytes = onecat_spec_silu_mul_scratch_bytes(s.rows, s.n_cols);
    void* d_scratch = nullptr;
    CHECK_CU(cudaMalloc(&d_scratch, scratch_bytes));
    // The uploads run on the legacy default stream; the benchmark stream does not wait for it.
    CHECK_CU(cudaDeviceSynchronize());

    graph_time_us(old_fn, s, in_ptr, d_out_old, d_sc_old, d_scratch, scratch_bytes, stream, cu_stream);
    graph_time_us(new_fn, s, in_ptr, d_out_new, d_sc_new, d_scratch, scratch_bytes, stream, cu_stream);
    std::vector<uint16_t> o_old(out_halves), o_new(out_halves);
    std::vector<float> s_old(s.rows), s_new(s.rows);
    CHECK_CU(cudaMemcpy(o_old.data(), d_out_old, out_halves * 2, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(o_new.data(), d_out_new, out_halves * 2, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(s_old.data(), d_sc_old, s.rows * 4, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(s_new.data(), d_sc_new, s.rows * 4, cudaMemcpyDeviceToHost));
    int bad_out = 0, bad_sc = 0;
    for (size_t i = 0; i < out_halves; ++i) bad_out += (o_old[i] != o_new[i]);
    for (int r = 0; r < s.rows; ++r) bad_sc += (std::memcmp(&s_old[r], &s_new[r], 4) != 0);
    mismatches_total += bad_out + bad_sc;

    double t_old[kPairs], t_new[kPairs];
    for (int p = 0; p < kPairs; ++p) {
      t_old[p] = graph_time_us(old_fn, s, in_ptr, d_out_old, d_sc_old, d_scratch, scratch_bytes, stream, cu_stream);
      t_new[p] = graph_time_us(new_fn, s, in_ptr, d_out_new, d_sc_new, d_scratch, scratch_bytes, stream, cu_stream);
    }
    std::sort(t_old, t_old + kPairs);
    std::sort(t_new, t_new + kPairs);
    std::printf("%-30s | %-9d %-9d | %-10.2f %-10.2f %+6.1f %%\n", s.name, bad_out, bad_sc,
                t_old[kPairs / 2], t_new[kPairs / 2],
                (t_new[kPairs / 2] / t_old[kPairs / 2] - 1.0) * 100.0);
    CHECK_CU(cudaFree(d_in));
    CHECK_CU(cudaFree(d_out_old));
    CHECK_CU(cudaFree(d_out_new));
    CHECK_CU(cudaFree(d_sc_old));
    CHECK_CU(cudaFree(d_sc_new));
    CHECK_CU(cudaFree(d_scratch));
  }
  std::printf("%s\n", mismatches_total == 0 ? "OK|bit-identical" : "FAIL|differing bits");
  return mismatches_total == 0 ? 0 : 1;
}
