// SPDX-License-Identifier: Apache-2.0
// Benchmark and error table: Turing kernel (mma.m16n8k8) against the Volta kernel (mma.m8n8k4) of
// the INT8-QPN8 projections of the GLM-DFlash2 drafter (K % 128 == 0, M <= 8). Both kernels run on
// the same card (sm_75) with the same packed weights; the Volta kernel is launched directly.
//
// Per shape: (1) error of both kernels against an FP64 reference of the FP16 weights (the
// quantisation noise is in both), (2) difference new against old (max |delta|, relative RMS,
// share of bit-identical halves), (3) time: 5 alternating pairs old/new, each run is `kLaunches`
// launches with events over rotating weight copies, so no run reads from L2 (like the drafter,
// which reads ~200 MB per layer).
//
// Usage: bench_int8_qpn8_gen_k_sm75 [device index]

#include "bench_int8_qpn8_common.hpp"
#include "runtime/internal.hpp"
#include "kernels/gemm/fp8_gemm_common.cuh"
#include "kernels/gemm/fp8_qpn8_gen_k_sm75.h"

namespace {

using onecat::sm70::fp8_detail::SplitOutPod;
using qpn8_bench::Shape;

const int kTokenCounts[] = {1, 4, 7, 8};

struct Case {
  const Shape& shape;
  int m;
  cudaStream_t cu_stream;
  OnecatStream stream;
  // weight copies (same content) in rotation
  std::vector<void*> codes;
  std::vector<void*> scales;
  half* a = nullptr;
  half* out_old = nullptr;
  half* out_new = nullptr;
  SplitOutPod pod{};
  std::vector<half*> split_old, split_new;
};

void launch_old(const Case& c, int copy, half* out, const SplitOutPod& pod) {
  CHECK_OK(onecat::sm70::fp8_detail::launch_int8_qpn8_gen_k_sm70(
      c.a, static_cast<const uint8_t*>(c.codes[copy]),
      static_cast<const half*>(c.scales[copy]), out, pod, c.shape.n, c.m,
      c.shape.k, 1.0f, c.shape.num_outs > 1, c.cu_stream));
}

void launch_new(const Case& c, int copy, half* out, const SplitOutPod& pod) {
  CHECK_OK(onecat::sm75::launch_int8_qpn8_gen_k(
      c.a, static_cast<const uint8_t*>(c.codes[copy]),
      static_cast<const half*>(c.scales[copy]), out, pod, c.shape.n, c.m,
      c.shape.k, 1.0f, c.shape.num_outs > 1, c.cu_stream));
}

SplitOutPod make_pod(const Shape& s, const std::vector<half*>& outs) {
  SplitOutPod pod{};
  if (s.num_outs == 1) return pod;
  pod.o0 = outs[0];
  pod.n0 = s.n0;
  pod.e0 = s.n0;
  pod.o1 = outs[1];
  pod.n1 = s.n1;
  pod.e1 = s.n0 + s.n1;
  pod.o2 = outs[2];
  pod.n2 = s.n2;
  pod.e2 = s.n0 + s.n1 + s.n2;
  return pod;
}

std::vector<half> read_outputs(const Case& c, half* single,
                               const std::vector<half*>& split) {
  std::vector<half> flat;
  auto grab = [&](const half* d, size_t count) {
    std::vector<half> h(count);
    CHECK_CU(cudaMemcpy(h.data(), d, count * sizeof(half),
                        cudaMemcpyDeviceToHost));
    flat.insert(flat.end(), h.begin(), h.end());
  };
  if (c.shape.num_outs == 1) {
    grab(single, static_cast<size_t>(c.m) * c.shape.n);
  } else {
    grab(split[0], static_cast<size_t>(c.m) * c.shape.n0);
    grab(split[1], static_cast<size_t>(c.m) * c.shape.n1);
    grab(split[2], static_cast<size_t>(c.m) * c.shape.n2);
  }
  return flat;
}

double time_us(const Case& c, bool use_new, int launches) {
  cudaEvent_t e0, e1;
  CHECK_CU(cudaEventCreate(&e0));
  CHECK_CU(cudaEventCreate(&e1));
  const int copies = static_cast<int>(c.codes.size());
  half* out = use_new ? c.out_new : c.out_old;
  const SplitOutPod& pod = c.pod;
  for (int i = 0; i < 20; ++i) {
    (use_new ? launch_new : launch_old)(c, i % copies, out, pod);
  }
  CHECK_CU(cudaStreamSynchronize(c.cu_stream));
  CHECK_CU(cudaEventRecord(e0, c.cu_stream));
  for (int i = 0; i < launches; ++i) {
    (use_new ? launch_new : launch_old)(c, i % copies, out, pod);
  }
  CHECK_CU(cudaEventRecord(e1, c.cu_stream));
  CHECK_CU(cudaEventSynchronize(e1));
  float ms = 0;
  CHECK_CU(cudaEventElapsedTime(&ms, e0, e1));
  CHECK_CU(cudaEventDestroy(e0));
  CHECK_CU(cudaEventDestroy(e1));
  return ms * 1000.0 / launches;
}

}  // namespace

int main(int argc, char** argv) {
  const int device = argc > 1 ? std::atoi(argv[1]) : 0;
  OnecatDeviceInfo info{};
  CHECK_OK(onecat_device_query(device, &info));
  std::printf("Device %d: %s (sm_%d%d)\n", device, info.name, info.sm_major,
              info.sm_minor);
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

  constexpr int kRefCols = 512, kRefRows = 64;
  qpn8_bench::print_error_header(kRefCols, kRefRows);
  std::vector<qpn8_bench::TimeRow> times;

  for (const Shape& shape : qpn8_bench::kShapes) {
    qpn8_bench::Weights weights = qpn8_bench::make_weights(shape, rng, dist, stream);
    const int copies = weights.copies;

    for (int m : kTokenCounts) {
      Case c{shape, m, cu_stream, stream, weights.codes, weights.scales};
      std::vector<half> h_a(static_cast<size_t>(m) * shape.k);
      for (auto& v : h_a) v = __float2half(dist(rng));
      CHECK_CU(cudaMalloc(&c.a, h_a.size() * sizeof(half)));
      CHECK_CU(cudaMemcpy(c.a, h_a.data(), h_a.size() * sizeof(half),
                          cudaMemcpyHostToDevice));
      const size_t out_elems = static_cast<size_t>(m) * shape.n;
      CHECK_CU(cudaMalloc(&c.out_old, out_elems * sizeof(half)));
      CHECK_CU(cudaMalloc(&c.out_new, out_elems * sizeof(half)));
      std::vector<half*> sp_old(3, nullptr), sp_new(3, nullptr);
      const int ns[3] = {shape.n0, shape.n1, shape.n2};
      for (int i = 0; shape.num_outs > 1 && i < 3; ++i) {
        CHECK_CU(cudaMalloc(&sp_old[i], static_cast<size_t>(m) * ns[i] * 2));
        CHECK_CU(cudaMalloc(&sp_new[i], static_cast<size_t>(m) * ns[i] * 2));
      }
      c.pod = make_pod(shape, sp_old);
      const SplitOutPod pod_new = make_pod(shape, sp_new);
      c.split_old = sp_old;
      c.split_new = sp_new;

      launch_old(c, 0, c.out_old, c.pod);
      launch_new(c, 0, c.out_new, pod_new);
      CHECK_CU(cudaStreamSynchronize(cu_stream));
      const std::vector<half> got_old = read_outputs(c, c.out_old, sp_old);
      const std::vector<half> got_new = read_outputs(c, c.out_new, sp_new);

      const double rms_new = qpn8_bench::print_error_row(shape, m, h_a, weights.host, got_old,
                                                         got_new, kRefCols, kRefRows);
      if (!(rms_new < 5e-3)) {
        std::printf("  FAIL: error of the new kernel too large\n");
        ++failures;
      }

      if (m == 7 || m == 8 || m == 1) {
        const int launches = std::max(20, static_cast<int>(2000 / copies) * copies);
        times.push_back(qpn8_bench::time_pairs(
            shape.name, m, [&](bool use_new) { return time_us(c, use_new, launches); }));
      }
      cudaFree(c.a);
      cudaFree(c.out_old);
      cudaFree(c.out_new);
      for (int i = 0; i < 3; ++i) {
        if (sp_old[i]) cudaFree(sp_old[i]);
        if (sp_new[i]) cudaFree(sp_new[i]);
      }
    }
    qpn8_bench::free_weights(weights);
  }

  qpn8_bench::print_time_table(times);
  std::printf("%s\n", failures == 0 ? "OK" : "FAIL");
  return failures == 0 ? 0 : 1;
}
