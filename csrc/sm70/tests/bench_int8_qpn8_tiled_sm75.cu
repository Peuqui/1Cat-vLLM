// SPDX-License-Identifier: Apache-2.0
// Benchmark and error table: Turing kernel (mma.m16n8k8) against the Volta kernel (mma.m8n8k4) of
// the tiled INT8-QPN8 projections of the GLM-DFlash2 drafter (M = 17..512, e.g. the context K/V
// fill). Both kernels run on the same card (sm_75) with the same packed weights; the Volta kernel
// is launched directly.
//
// Per shape: (1) error of both kernels against an FP64 reference of the FP16 weights (the
// quantisation noise is in both), (2) difference new against old (max |delta|, relative RMS,
// share of bit-identical halves), (3) time: 5 alternating pairs old/new, each run is a CUDA graph
// of `kLaunches` launches with events over rotating weight copies, so no run reads from L2 (like
// the drafter, which reads ~200 MB per layer).
//
// Usage: bench_int8_qpn8_tiled_sm75 [device index [name filter [M]]]

#include "bench_int8_qpn8_common.hpp"
#include "runtime/internal.hpp"
#include "kernels/gemm/fp8_gemm_common.cuh"
#include "kernels/gemm/dense_int8_qpn8_tiled_sm75.h"

namespace {

using onecat::sm70::dense_detail::MultiOutPod;
using qpn8_bench::Shape;

const int kTokenCounts[] = {17, 56, 64, 80, 128, 300, 512};

struct Case {
  const Shape& shape;
  int m;
  cudaStream_t cu_stream;
  std::vector<void*> codes, scales;
  half* a = nullptr;
  MultiOutPod mo_old{}, mo_new{};
  std::vector<half*> outs_old, outs_new;
};

MultiOutPod make_mo(const Shape& s, const std::vector<half*>& outs) {
  MultiOutPod mo{};
  const int ns[3] = {s.n0, s.n1, s.n2};
  mo.num_outs = s.num_outs;
  int acc = 0;
  for (int i = 0; i < s.num_outs; ++i) {
    mo.outs[i] = outs[i];
    mo.out_n[i] = ns[i];
    acc += ns[i];
    mo.out_end[i] = acc;
  }
  return mo;
}

void launch(const Case& c, int copy, bool use_new) {
  const auto* codes = c.codes[copy];
  const auto* scales = c.scales[copy];
  if (use_new) {
    CHECK_OK(onecat::sm75::launch_int8_qpn8_tiled(c.a, codes, scales, c.mo_new, c.m, c.shape.n,
                                                  c.shape.k, 1.0f, c.cu_stream));
  } else {
    CHECK_OK(onecat::sm70::dense_detail::launch_int8_qpn8_tiled_hmma_sm70(
        c.a, codes, scales, c.mo_old, c.m, c.shape.n, c.shape.k, 1.0f, c.cu_stream));
  }
}

std::vector<half> read_outputs(const Case& c, const std::vector<half*>& outs) {
  std::vector<half> flat;
  const int ns[3] = {c.shape.n0, c.shape.n1, c.shape.n2};
  for (int i = 0; i < c.shape.num_outs; ++i) {
    std::vector<half> h(static_cast<size_t>(c.m) * ns[i]);
    CHECK_CU(cudaMemcpy(h.data(), outs[i], h.size() * sizeof(half), cudaMemcpyDeviceToHost));
    flat.insert(flat.end(), h.begin(), h.end());
  }
  return flat;
}

// The launches run as a CUDA graph (like in operation): the time then does not depend on the CPU load.
double time_us(const Case& c, bool use_new, int launches) {
  cudaEvent_t e0, e1;
  CHECK_CU(cudaEventCreate(&e0));
  CHECK_CU(cudaEventCreate(&e1));
  const int copies = static_cast<int>(c.codes.size());
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CHECK_CU(cudaStreamBeginCapture(c.cu_stream, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < launches; ++i) launch(c, i % copies, use_new);
  CHECK_CU(cudaStreamEndCapture(c.cu_stream, &graph));
  CHECK_CU(cudaGraphInstantiate(&exec, graph, 0));
  CHECK_CU(cudaGraphLaunch(exec, c.cu_stream));  // warm-up
  CHECK_CU(cudaStreamSynchronize(c.cu_stream));
  CHECK_CU(cudaEventRecord(e0, c.cu_stream));
  CHECK_CU(cudaGraphLaunch(exec, c.cu_stream));
  CHECK_CU(cudaEventRecord(e1, c.cu_stream));
  CHECK_CU(cudaEventSynchronize(e1));
  float ms = 0;
  CHECK_CU(cudaEventElapsedTime(&ms, e0, e1));
  CHECK_CU(cudaEventDestroy(e0));
  CHECK_CU(cudaEventDestroy(e1));
  CHECK_CU(cudaGraphExecDestroy(exec));
  CHECK_CU(cudaGraphDestroy(graph));
  return ms * 1000.0 / launches;
}

}  // namespace

int main(int argc, char** argv) {
  const int device = argc > 1 ? std::atoi(argv[1]) : 0;
  const char* name_filter = argc > 2 ? argv[2] : nullptr;
  const int only_m = argc > 3 ? std::atoi(argv[3]) : 0;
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

  std::mt19937 rng(20261218);
  std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
  int failures = 0;

  constexpr int kRefCols = 64, kRefRows = 64;
  qpn8_bench::print_error_header(kRefCols, kRefRows);
  std::vector<qpn8_bench::TimeRow> times;

  for (const Shape& shape : qpn8_bench::kShapes) {
    if (name_filter != nullptr && std::strstr(shape.name, name_filter) == nullptr) continue;
    qpn8_bench::Weights weights = qpn8_bench::make_weights(shape, rng, dist, stream);
    const int copies = weights.copies;

    for (int m : kTokenCounts) {
      if (only_m != 0 && m != only_m) continue;
      Case c{shape, m, cu_stream, weights.codes, weights.scales};
      std::vector<half> h_a(static_cast<size_t>(m) * shape.k);
      for (auto& v : h_a) v = __float2half(dist(rng));
      CHECK_CU(cudaMalloc(&c.a, h_a.size() * sizeof(half)));
      CHECK_CU(cudaMemcpy(c.a, h_a.data(), h_a.size() * sizeof(half), cudaMemcpyHostToDevice));
      const int ns[3] = {shape.n0, shape.n1, shape.n2};
      c.outs_old.assign(shape.num_outs, nullptr);
      c.outs_new.assign(shape.num_outs, nullptr);
      for (int i = 0; i < shape.num_outs; ++i) {
        CHECK_CU(cudaMalloc(&c.outs_old[i], static_cast<size_t>(m) * ns[i] * 2));
        CHECK_CU(cudaMalloc(&c.outs_new[i], static_cast<size_t>(m) * ns[i] * 2));
        CHECK_CU(cudaMemset(c.outs_old[i], 0, static_cast<size_t>(m) * ns[i] * 2));
        CHECK_CU(cudaMemset(c.outs_new[i], 0, static_cast<size_t>(m) * ns[i] * 2));
      }
      c.mo_old = make_mo(shape, c.outs_old);
      c.mo_new = make_mo(shape, c.outs_new);

      // cudaMemset / cudaMemcpy run on the legacy stream, the kernels on a non-blocking one.
      CHECK_CU(cudaDeviceSynchronize());
      launch(c, 0, false);
      launch(c, 0, true);
      CHECK_CU(cudaStreamSynchronize(cu_stream));
      const std::vector<half> got_old = read_outputs(c, c.outs_old);
      const std::vector<half> got_new = read_outputs(c, c.outs_new);

      const double rms_new = qpn8_bench::print_error_row(shape, m, h_a, weights.host, got_old,
                                                         got_new, kRefCols, kRefRows);
      if (!(rms_new < 5e-3)) {
        std::printf("  FAIL: error of the new kernel too large\n");
        ++failures;
      }

      const int launches = std::max(20, static_cast<int>(1000 / copies) * copies);
      times.push_back(qpn8_bench::time_pairs(
          shape.name, m, [&](bool use_new) { return time_us(c, use_new, launches); }));
      cudaFree(c.a);
      for (int i = 0; i < shape.num_outs; ++i) {
        cudaFree(c.outs_old[i]);
        cudaFree(c.outs_new[i]);
      }
    }
    qpn8_bench::free_weights(weights);
  }

  qpn8_bench::print_time_table(times);
  std::printf("%s\n", failures == 0 ? "OK" : "FAIL");
  return failures == 0 ? 0 : 1;
}
