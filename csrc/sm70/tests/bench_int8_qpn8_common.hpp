// SPDX-License-Identifier: Apache-2.0
// Shared parts of the INT8-QPN8 Turing benchmarks (bench_int8_qpn8_gen_k_sm75.cu and
// bench_int8_qpn8_tiled_sm75.cu): the GLM-DFlash2 drafter projection shapes, the weight setup
// (one packed copy per rotation slot), the FP64 error table against the FP16 weights and the
// alternating old/new timing pairs. Each benchmark supplies its own launches and its own timing
// loop (`time_once`).
#pragma once

#include "onecat/ops.h"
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

namespace qpn8_bench {

struct Shape {
  const char* name;
  int n, k;
  int num_outs;  // 1, or 3 for the fused q/k/v projection
  int n0, n1, n2;
};

// GLM-5.3-Flash DFlash2 drafter projections (hidden 4096, local intermediate 12288).
inline const Shape kShapes[] = {
    {"conv_proj  n=1024  k=4096", 1024, 4096, 1, 1024, 0, 0},
    {"qkv        n=6144  k=4096 (split 4096+1024+1024)", 6144, 4096, 3, 4096, 1024, 1024},
    {"o_proj     n=4096  k=4096", 4096, 4096, 1, 4096, 0, 0},
    {"gate_up    n=24576 k=4096", 24576, 4096, 1, 24576, 0, 0},
    {"down       n=4096  k=12288", 4096, 12288, 1, 4096, 0, 0},
};

inline float h2f(half h) { return __half2float(h); }
inline uint16_t bits_of(half h) {
  uint16_t b;
  std::memcpy(&b, &h, sizeof b);
  return b;
}

// Width of the output `o` of a shape (`shape.n` for a single output).
inline int output_width(const Shape& shape, int o) {
  const int ns[3] = {shape.n0, shape.n1, shape.n2};
  return shape.num_outs == 1 ? shape.n : ns[o];
}

// The FP16 weights of a shape on the host and `copies` identical packed (codes, scales) copies on
// the device, so that consecutive launches do not read from L2 (like the drafter, which reads
// ~200 MB per layer).
struct Weights {
  std::vector<half> host;  // [n, k], one row per output column
  std::vector<void*> codes, scales;
  int copies = 0;
  void* source = nullptr;
};

inline Weights make_weights(const Shape& shape, std::mt19937& rng,
                            std::uniform_real_distribution<float>& dist, OnecatStream stream) {
  Weights w;
  const size_t wbytes = static_cast<size_t>(shape.n) * shape.k;
  w.copies = static_cast<int>(std::clamp<size_t>((128u << 20) / wbytes, 1, 32));
  w.host.resize(wbytes);
  for (auto& v : w.host) v = __float2half(dist(rng));
  CHECK_CU(cudaMalloc(&w.source, wbytes * sizeof(half)));
  CHECK_CU(cudaMemcpy(w.source, w.host.data(), wbytes * sizeof(half), cudaMemcpyHostToDevice));
  w.codes.resize(w.copies);
  w.scales.resize(w.copies);
  const size_t sbytes = static_cast<size_t>(shape.k / 128) * shape.n * 2;
  for (int i = 0; i < w.copies; ++i) {
    CHECK_CU(cudaMalloc(&w.codes[i], wbytes));
    CHECK_CU(cudaMalloc(&w.scales[i], sbytes));
  }
  // quant_pack takes one source [n_i, k] per output: rows one after the other in the same buffer.
  const void* srcs[3];
  int32_t n_list[3] = {shape.n0, shape.n1, shape.n2};
  size_t row = 0;
  for (int i = 0; i < shape.num_outs; ++i) {
    srcs[i] = static_cast<const half*>(w.source) + row * shape.k;
    row += static_cast<size_t>(n_list[i]);
  }
  CHECK_OK(onecat_int8_qpn8_quant_pack_fp16(srcs, n_list, shape.num_outs, w.codes[0], w.scales[0],
                                            shape.k, stream));
  CHECK_OK(onecat_stream_sync(stream));
  for (int i = 1; i < w.copies; ++i) {
    CHECK_CU(cudaMemcpy(w.codes[i], w.codes[0], wbytes, cudaMemcpyDeviceToDevice));
    CHECK_CU(cudaMemcpy(w.scales[i], w.scales[0], sbytes, cudaMemcpyDeviceToDevice));
  }
  return w;
}

inline void free_weights(Weights& w) {
  for (int i = 0; i < w.copies; ++i) {
    cudaFree(w.codes[i]);
    cudaFree(w.scales[i]);
  }
  cudaFree(w.source);
}

// ---- error table ------------------------------------------------------------------------------

inline void print_error_header(int ref_cols, int ref_rows) {
  std::printf(
      "Error table (relative RMS against the FP64 reference of the FP16 weights, first %d columns "
      "and up to %d rows; new-old: max|d|, relative RMS, bit-identical values)\n",
      ref_cols, ref_rows);
  std::printf("%-48s %3s | %-10s %-10s | %-9s %-10s %-8s\n", "shape", "M", "RMS old", "RMS new",
              "max|d|", "RMS d/ref", "equal %");
}

// Compares the flat outputs (outputs one after the other, each [m, width]) of the old and the new
// kernel with each other and with the FP64 reference on the first `ref_cols` columns and
// `ref_rows` rows of every output. Prints the table row and returns the relative RMS of the new
// kernel.
inline double print_error_row(const Shape& shape, int m, const std::vector<half>& activations,
                              const std::vector<half>& weights, const std::vector<half>& got_old,
                              const std::vector<half>& got_new, int ref_cols, int ref_rows) {
  double se_old = 0, se_new = 0, sr = 0, sd = 0, maxd = 0;
  size_t same = 0, total = 0, offs = 0, wrow = 0, ref_count = 0;
  for (int o = 0; o < shape.num_outs; ++o) {
    const int no = output_width(shape, o);
    for (int r = 0; r < m; ++r) {
      for (int j = 0; j < no; ++j) {
        const size_t flat = offs + static_cast<size_t>(r) * no + j;
        const double d = static_cast<double>(h2f(got_new[flat])) - h2f(got_old[flat]);
        maxd = std::max(maxd, std::abs(d));
        sd += d * d;
        same += (bits_of(got_new[flat]) == bits_of(got_old[flat]));
        ++total;
        if (j < ref_cols && r < ref_rows) {
          double ref = 0;
          for (int p = 0; p < shape.k; ++p) {
            ref += static_cast<double>(h2f(activations[static_cast<size_t>(r) * shape.k + p])) *
                   h2f(weights[(wrow + j) * shape.k + p]);
          }
          se_old += (h2f(got_old[flat]) - ref) * (h2f(got_old[flat]) - ref);
          se_new += (h2f(got_new[flat]) - ref) * (h2f(got_new[flat]) - ref);
          sr += ref * ref;
          ++ref_count;
        }
      }
    }
    offs += static_cast<size_t>(m) * no;
    wrow += no;
  }
  const double rms_old = std::sqrt(se_old / sr);
  const double rms_new = std::sqrt(se_new / sr);
  std::printf("%-48s %3d | %-10.3e %-10.3e | %-9.3e %-10.3e %-8.2f\n", shape.name, m, rms_old,
              rms_new, maxd, std::sqrt(sd / total) / std::sqrt(sr / ref_count),
              100.0 * same / total);
  return rms_new;
}

// ---- timing -----------------------------------------------------------------------------------

struct TimeRow {
  std::string label;
  int m;
  double old_us[5], new_us[5];
};

// 5 alternating pairs; the order is reversed per pair, so both arms see the same clock drift.
// `time_once(use_new)` returns the time per launch in microseconds.
template <typename TimeOnce>
TimeRow time_pairs(const char* label, int m, TimeOnce&& time_once) {
  TimeRow row{label, m, {}, {}};
  for (int pair = 0; pair < 5; ++pair) {
    if (pair % 2 == 0) {
      row.old_us[pair] = time_once(false);
      row.new_us[pair] = time_once(true);
    } else {
      row.new_us[pair] = time_once(true);
      row.old_us[pair] = time_once(false);
    }
  }
  return row;
}

inline void print_time_table(const std::vector<TimeRow>& times) {
  std::printf(
      "\nTime per launch in us (lower is better), 5 alternating pairs old (Volta m8n8k4) / new "
      "(Turing m16n8k8)\n");
  std::printf("%-48s %3s | %-34s | %-34s | %s\n", "shape", "M", "old: 5 runs", "new: 5 runs",
              "median old -> new (change)");
  for (const auto& r : times) {
    std::vector<double> o(r.old_us, r.old_us + 5), n(r.new_us, r.new_us + 5);
    std::printf("%-48s %3d |", r.label.c_str(), r.m);
    for (double v : o) std::printf(" %6.1f", v);
    std::printf("  |");
    for (double v : n) std::printf(" %6.1f", v);
    std::sort(o.begin(), o.end());
    std::sort(n.begin(), n.end());
    std::printf("  | %7.1f -> %7.1f (%+.1f %%)\n", o[2], n[2], 100.0 * (n[2] - o[2]) / o[2]);
  }
}

}  // namespace qpn8_bench
