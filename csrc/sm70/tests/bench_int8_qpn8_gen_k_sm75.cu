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

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"
#include "kernels/gemm/fp8_gemm_common.cuh"
#include "kernels/gemm/fp8_qpn8_gen_k_sm75.h"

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

using onecat::sm70::fp8_detail::SplitOutPod;

struct Shape {
  const char* name;
  int n, k;
  int num_outs;  // 1, or 3 for the fused q/k/v projection
  int n0, n1, n2;
};

// GLM-5.3-Flash DFlash2 drafter projections (hidden 4096, local intermediate 12288).
const Shape kShapes[] = {
    {"conv_proj  n=1024  k=4096", 1024, 4096, 1, 1024, 0, 0},
    {"qkv        n=6144  k=4096 (split 4096+1024+1024)", 6144, 4096, 3, 4096,
     1024, 1024},
    {"o_proj     n=4096  k=4096", 4096, 4096, 1, 4096, 0, 0},
    {"gate_up    n=24576 k=4096", 24576, 4096, 1, 24576, 0, 0},
    {"down       n=4096  k=12288", 4096, 12288, 1, 4096, 0, 0},
};
const int kTokenCounts[] = {1, 4, 7, 8};

float h2f(half h) { return __half2float(h); }
uint16_t bits_of(half h) {
  uint16_t b;
  std::memcpy(&b, &h, sizeof b);
  return b;
}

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

  std::printf(
      "Error table (relative RMS against the FP64 reference of the FP16 weights; new-old: max|d|, "
      "relative RMS, bit-identical values)\n");
  std::printf(
      "%-48s %2s | %-10s %-10s | %-9s %-10s %-8s\n", "shape", "M", "RMS old",
      "RMS new", "max|d|", "RMS d/ref", "equal %");
  struct TimeRow {
    std::string label;
    int m;
    double old_us[5], new_us[5];
  };
  std::vector<TimeRow> times;

  for (const Shape& shape : kShapes) {
    const size_t wbytes = static_cast<size_t>(shape.n) * shape.k;
    const int copies =
        static_cast<int>(std::clamp<size_t>((128u << 20) / wbytes, 1, 32));
    // Weights (FP16) on the host: one column per n; packed once, then copied.
    std::vector<half> h_w(wbytes);
    for (auto& v : h_w) v = __float2half(dist(rng));
    void* d_w = nullptr;
    CHECK_CU(cudaMalloc(&d_w, wbytes * sizeof(half)));
    CHECK_CU(cudaMemcpy(d_w, h_w.data(), wbytes * sizeof(half),
                        cudaMemcpyHostToDevice));
    std::vector<void*> codes(copies), scales(copies);
    const size_t sbytes = static_cast<size_t>(shape.k / 128) * shape.n * 2;
    for (int i = 0; i < copies; ++i) {
      CHECK_CU(cudaMalloc(&codes[i], wbytes));
      CHECK_CU(cudaMalloc(&scales[i], sbytes));
    }
    // quant_pack takes one source [n_i, k] per output: rows one after the other in the same buffer.
    const void* srcs[3];
    int32_t n_list[3] = {shape.n0, shape.n1, shape.n2};
    size_t row = 0;
    for (int i = 0; i < shape.num_outs; ++i) {
      srcs[i] = static_cast<const half*>(d_w) + row * shape.k;
      row += static_cast<size_t>(n_list[i]);
    }
    CHECK_OK(onecat_int8_qpn8_quant_pack_fp16(srcs, n_list, shape.num_outs,
                                              codes[0], scales[0], shape.k,
                                              stream));
    CHECK_OK(onecat_stream_sync(stream));
    for (int i = 1; i < copies; ++i) {
      CHECK_CU(cudaMemcpy(codes[i], codes[0], wbytes, cudaMemcpyDeviceToDevice));
      CHECK_CU(cudaMemcpy(scales[i], scales[0], sbytes,
                          cudaMemcpyDeviceToDevice));
    }

    for (int m : kTokenCounts) {
      Case c{shape, m, cu_stream, stream, codes, scales};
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

      // FP64 reference on the first 512 columns of every output (all rows m).
      double se_old = 0, se_new = 0, sr = 0, sd = 0;
      double maxd = 0;
      size_t same = 0, total = 0;
      size_t offs = 0;  // offset in the flat output
      size_t wrow = 0;  // first weight row of the output
      const int outs = shape.num_outs;
      for (int o = 0; o < outs; ++o) {
        const int no = outs == 1 ? shape.n : ns[o];
        for (int r = 0; r < m; ++r) {
          for (int j = 0; j < no; ++j) {
            const size_t flat = offs + static_cast<size_t>(r) * no + j;
            const double d =
                static_cast<double>(h2f(got_new[flat])) - h2f(got_old[flat]);
            maxd = std::max(maxd, std::abs(d));
            sd += d * d;
            same += (bits_of(got_new[flat]) == bits_of(got_old[flat]));
            ++total;
            if (j < 512) {
              double ref = 0;
              for (int p = 0; p < shape.k; ++p) {
                ref += static_cast<double>(h2f(h_a[static_cast<size_t>(r) * shape.k + p])) *
                       h2f(h_w[(wrow + j) * shape.k + p]);
              }
              se_old += (h2f(got_old[flat]) - ref) * (h2f(got_old[flat]) - ref);
              se_new += (h2f(got_new[flat]) - ref) * (h2f(got_new[flat]) - ref);
              sr += ref * ref;
            }
          }
        }
        offs += static_cast<size_t>(m) * no;
        wrow += no;
      }
      const double rms_old = std::sqrt(se_old / sr);
      const double rms_new = std::sqrt(se_new / sr);
      std::printf("%-48s %2d | %-10.3e %-10.3e | %-9.3e %-10.3e %-8.2f\n",
                  shape.name, m, rms_old, rms_new, maxd,
                  std::sqrt(sd / total) / std::sqrt(sr / (512.0 * m * outs)),
                  100.0 * same / total);
      if (!(rms_new < 5e-3)) {
        std::printf("  FAIL: error of the new kernel too large\n");
        ++failures;
      }

      if (m == 7 || m == 8 || m == 1) {
        TimeRow row_t{shape.name, m, {}, {}};
        const int launches = std::max(20, static_cast<int>(2000 / copies) * copies);
        for (int pair = 0; pair < 5; ++pair) {
          // alternating, order reversed per pair (same number of launches at the same position)
          if (pair % 2 == 0) {
            row_t.old_us[pair] = time_us(c, false, launches);
            row_t.new_us[pair] = time_us(c, true, launches);
          } else {
            row_t.new_us[pair] = time_us(c, true, launches);
            row_t.old_us[pair] = time_us(c, false, launches);
          }
        }
        times.push_back(row_t);
      }
      cudaFree(c.a);
      cudaFree(c.out_old);
      cudaFree(c.out_new);
      for (int i = 0; i < 3; ++i) {
        if (sp_old[i]) cudaFree(sp_old[i]);
        if (sp_new[i]) cudaFree(sp_new[i]);
      }
    }
    for (int i = 0; i < copies; ++i) {
      cudaFree(codes[i]);
      cudaFree(scales[i]);
    }
    cudaFree(d_w);
  }

  std::printf("\nTime per launch in us (lower is better), 5 alternating pairs old (Volta m8n8k4) / new (Turing m16n8k8)\n");
  std::printf("%-48s %2s | %-34s | %-34s | %s\n", "shape", "M", "old: 5 runs", "new: 5 runs",
              "median old -> new (change)");
  for (const auto& r : times) {
    std::vector<double> o(r.old_us, r.old_us + 5), n(r.new_us, r.new_us + 5);
    std::printf("%-48s %2d |", r.label.c_str(), r.m);
    for (double v : o) std::printf(" %6.1f", v);
    std::printf("  |");
    for (double v : n) std::printf(" %6.1f", v);
    std::sort(o.begin(), o.end());
    std::sort(n.begin(), n.end());
    std::printf("  | %7.1f -> %7.1f (%+.1f %%)\n", o[2], n[2],
                100.0 * (n[2] - o[2]) / o[2]);
  }
  std::printf("%s\n", failures == 0 ? "OK" : "FAIL");
  return failures == 0 ? 0 : 1;
}
