// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Shared parts of the FP8-QPN8 Turing test and benchmark (test_fp8_qpn8_tiled_sm75.cu,
// bench_fp8_qpn8_tiled_sm75.cu): dense projection shapes (Qwen3.8-27B per TP2 rank, Qwen4-35B
// widths, edge widths), random block-scaled FP8 weights in the QPN8 pack (one host copy for the FP64
// reference, rotating device copies so that consecutive launches do not read from L2) and the launch
// of the Volta kernels and the Turing tile on the same GEMM.
#pragma once

#include "kernels/gemm/dense_fp8_qpn8_tiled_sm75.h"
#include "onecat/ops.h"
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
#include <limits>
#include <random>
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

namespace fp8_sm75 {

namespace dd = onecat::sm70::dense_detail;

inline constexpr int kBlock = 128;  // FP8 block_n of the checkpoint
inline constexpr int kBlockK = 64;  // block_k 64 lets K be any multiple of 64

// Which epilogue a case exercises.
enum class Mode { kStandard, kPush2, kPush4, kSilu };

inline const char* mode_name(Mode mode) {
  switch (mode) {
    case Mode::kStandard: return "std";
    case Mode::kPush2: return "push2";
    case Mode::kPush4: return "push4";
    case Mode::kSilu: return "silu";
  }
  return "?";
}

// One dense projection of the 27B per TP2 rank (hidden 5120, intermediate 8704, GDN 1024+1024+3072
// qkv and 3072 z, attention 24 q heads x 256 x 2 (gate) / 2 + 2 x 512 kv).
struct Shape {
  const char* name;
  int n, k;
  int num_weights;  // silu: gate and up as two weights of n / 2 columns
  int num_outs;
  int outs[4];
  bool silu;
  bool push;  // row-parallel projection: the output is pushed to the TP peers
};

inline const Shape kShapes[] = {
    {"gdn_qkv    n=5120  k=5120 (1024+1024+3072)", 5120, 5120, 1, 3, {1024, 1024, 3072, 0}, false, false},
    {"gdn_qkvz   n=8192  k=5120 (1024+1024+3072+3072)", 8192, 5120, 1, 4, {1024, 1024, 3072, 3072}, false, false},
    {"gdn_z      n=3072  k=5120", 3072, 5120, 1, 1, {3072, 0, 0, 0}, false, false},
    {"attn_qkv   n=7168  k=5120 (6144+512+512)", 7168, 5120, 1, 3, {6144, 512, 512, 0}, false, false},
    {"o_proj     n=5120  k=3072", 5120, 3072, 1, 1, {5120, 0, 0, 0}, false, true},
    {"gate_up    n=17408 k=5120 (silu, out 8704)", 17408, 5120, 2, 1, {8704, 0, 0, 0}, true, false},
    {"down       n=5120  k=8704", 5120, 8704, 1, 1, {5120, 0, 0, 0}, false, true},
    {"q4_qkv     n=2560  k=2048 (2048+256+256)", 2560, 2048, 1, 3, {2048, 256, 256, 0}, false, false},
    {"q4_o_proj  n=2048  k=2048", 2048, 2048, 1, 1, {2048, 0, 0, 0}, false, true},
    {"narrow     n=1056  k=4160 (edge)", 1056, 4160, 1, 1, {1056, 0, 0, 0}, false, false},
};

// Exact value of an E4M3FN byte; NaN for 0x7F and 0xFF.
inline double e4m3_to_f64(uint8_t b) {
  if ((b & 0x7F) == 0x7F) return std::numeric_limits<double>::quiet_NaN();
  const double sign = (b & 0x80) ? -1.0 : 1.0;
  const int exp = (b >> 3) & 0xF;
  const int man = b & 7;
  return sign * (exp == 0 ? man / 8.0 * std::ldexp(1.0, -6)
                          : (1.0 + man / 8.0) * std::ldexp(1.0, exp - 7));
}

// One weight tensor of a shape: the raw E4M3 bytes and FP32 block scales on the host (reference) and
// `copies` identical packed copies on the device.
struct Weight {
  int n = 0, k = 0, copies = 0;
  float global_scale = 1.0f;
  std::vector<uint8_t> raw;     // [n, k] E4M3FN
  std::vector<float> scales;    // [n / 128, k / 64]
  std::vector<void*> codes;     // QPN8 pack per copy
  std::vector<void*> dev_scales;

  // Exact value of weight element (row, col) as the checkpoint defines it.
  double value(int row, int col) const {
    return e4m3_to_f64(raw[static_cast<size_t>(row) * k + col]) * global_scale *
           scales[static_cast<size_t>(row / kBlock) * (k / kBlockK) + col / kBlockK];
  }
};

// `scale_log2` != 0 gives every block the scale 2^scale_log2 and the codes a value the FP16 scaling
// keeps exactly, so that an FP64 reference is exact for what the kernels compute from.
inline Weight make_weight(int n, int k, int copies, std::mt19937& rng, OnecatStream stream,
                          int scale_log2 = 0) {
  Weight w;
  w.n = n;
  w.k = k;
  w.copies = copies;
  w.raw.resize(static_cast<size_t>(n) * k);
  std::uniform_int_distribution<int> sign(0, 1), expo(0, 10), mant(0, 7);
  for (auto& b : w.raw) {
    b = static_cast<uint8_t>((sign(rng) << 7) | (expo(rng) << 3) | mant(rng));
  }
  std::uniform_real_distribution<float> scale_dist(0.002f, 0.02f);
  w.scales.resize(static_cast<size_t>((n + kBlock - 1) / kBlock) * (k / kBlockK));
  for (auto& s : w.scales) s = scale_log2 != 0 ? std::ldexp(1.0f, scale_log2) : scale_dist(rng);

  void* raw_dev = nullptr;
  CHECK_CU(cudaMalloc(&raw_dev, w.raw.size()));
  CHECK_CU(cudaMemcpy(raw_dev, w.raw.data(), w.raw.size(), cudaMemcpyHostToDevice));
  for (int i = 0; i < copies; ++i) {
    void* codes = nullptr;
    void* scales = nullptr;
    CHECK_CU(cudaMalloc(&codes, w.raw.size()));
    CHECK_CU(cudaMalloc(&scales, w.scales.size() * sizeof(float)));
    CHECK_CU(cudaMemcpy(scales, w.scales.data(), w.scales.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
    CHECK_OK(onecat_moe_fp8_qpn8_prepack(raw_dev, codes, 1, n, k, stream));
    w.codes.push_back(codes);
    w.dev_scales.push_back(scales);
  }
  CHECK_OK(onecat_stream_sync(stream));
  cudaFree(raw_dev);
  return w;
}

inline void free_weight(Weight& w) {
  for (void* p : w.codes) cudaFree(p);
  for (void* p : w.dev_scales) cudaFree(p);
  w.codes.clear();
  w.dev_scales.clear();
}

// Device buffers and pods of one launch of a shape in one mode (outputs of one arm).
struct Arm {
  std::vector<half*> outs;  // num_outs outputs [m, outs[i]]
  half* k16 = nullptr;      // K16 twin of a silu output, or null
  uint4* push[2][3] = {};   // DirectPush mailbox slots (peer buffers on the same device)
  uint32_t* push_gen = nullptr;
};

inline int out_width(const Shape& s, int o) { return s.outs[o]; }
inline int total_out(const Shape& s) {
  int total = 0;
  for (int i = 0; i < s.num_outs; ++i) total += s.outs[i];
  return total;
}

inline Arm make_arm(const Shape& s, int m, bool with_k16) {
  Arm a;
  for (int i = 0; i < s.num_outs; ++i) {
    half* p = nullptr;
    const size_t bytes = static_cast<size_t>(m) * out_width(s, i) * sizeof(half);
    CHECK_CU(cudaMalloc(&p, bytes));
    CHECK_CU(cudaMemset(p, 0, bytes));
    a.outs.push_back(p);
  }
  if (with_k16) {
    const size_t bytes = static_cast<size_t>(m) * s.outs[0] * sizeof(half);
    CHECK_CU(cudaMalloc(&a.k16, bytes));
    CHECK_CU(cudaMemset(a.k16, 0, bytes));
  }
  if (s.push) {
    const size_t bytes = static_cast<size_t>(m) * s.outs[0] * sizeof(half);
    for (auto& slot : a.push) {
      for (auto& peer : slot) {
        CHECK_CU(cudaMalloc(&peer, bytes));
        CHECK_CU(cudaMemset(peer, 0, bytes));
      }
    }
    CHECK_CU(cudaMalloc(&a.push_gen, sizeof(uint32_t)));
    CHECK_CU(cudaMemset(a.push_gen, 0, sizeof(uint32_t)));  // gen 0: pushes go to slot 1
  }
  // The memsets run on the legacy stream, the kernels on a non-blocking one.
  CHECK_CU(cudaDeviceSynchronize());
  return a;
}

inline void free_arm(Arm& a) {
  for (half* p : a.outs) cudaFree(p);
  cudaFree(a.k16);
  for (auto& slot : a.push) {
    for (auto& peer : slot) cudaFree(peer);
  }
  cudaFree(a.push_gen);
  a = Arm{};
}

// The pods of a launch with weight copy `copy`.
struct Pods {
  dd::MultiWeightPod mw{};
  dd::MultiOutPod mo{};
  onecat::sm70::nvfp4_detail::DirectPushMailbox mb{};
  int32_t push_world = 0;
  int32_t n_out = 0;
};

inline Pods make_pods(const Shape& s, const std::vector<Weight>& weights, int copy, const Arm& arm,
                      Mode mode) {
  Pods p;
  int acc = 0;
  for (size_t i = 0; i < weights.size(); ++i) {
    p.mw.codes[i] = weights[i].codes[copy];
    p.mw.scales[i] = weights[i].dev_scales[copy];
    p.mw.global_scales[i] = weights[i].global_scale;
    p.mw.w_n[i] = weights[i].n;
    acc += weights[i].n;
    p.mw.w_end[i] = acc;
  }
  p.mw.num_weights = static_cast<int32_t>(weights.size());
  p.mw.total_n = acc;
  p.mw.block_n = kBlock;
  p.mw.block_k = kBlockK;
  acc = 0;
  for (int i = 0; i < s.num_outs; ++i) {
    p.mo.outs[i] = arm.outs[i];
    p.mo.out_n[i] = s.outs[i];
    acc += s.outs[i];
    p.mo.out_end[i] = acc;
  }
  p.mo.num_outs = s.num_outs;
  p.n_out = acc;
  if (mode == Mode::kPush2 || mode == Mode::kPush4) {
    p.push_world = (mode == Mode::kPush2) ? 2 : 4;
    for (int i = 0; i < 3; ++i) {
      p.mb.slot0[i] = arm.push[0][i];
      p.mb.slot1[i] = arm.push[1][i];
    }
    p.mb.push_gen = arm.push_gen;
  }
  return p;
}

// Half of the workspace the tile's split-K partials of this launch need: too little for them.
inline size_t half_workspace_bytes(const Shape& s, int m, int k, Mode mode) {
  const bool silu = mode == Mode::kSilu;
  const int n_out = total_out(s);
  int device = 0, sms = 0;
  CHECK_CU(cudaGetDevice(&device));
  CHECK_CU(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  const int split_k = onecat::sm75::fp8_qpn8_tile_split(
      m, onecat::sm75::fp8_qpn8_column_ctas(n_out, silu), silu, k, sms);
  return static_cast<size_t>(split_k) * m * (silu ? 2 * n_out : n_out) * sizeof(float) / 2;
}

// The Volta kernels of the GEMM (what runs on sm_70, and on sm_75 before this tile): the small-M and
// tiled HMMA.884 kernels up to M = 512, the generic Volta tile above.
inline OnecatStatus launch_volta(const half* a, const Pods& p, const Arm& arm, int m, int k,
                                 Mode mode, void* ws, size_t ws_bytes, cudaStream_t stream) {
  if (m <= 512) {
    bool ba_handled = false;
    return dd::launch_fp8_qpn8_dense_sm70(a, nullptr, p.mw, p.mo, arm.k16, nullptr, nullptr, 0, ws,
                                          ws_bytes, p.mb, p.push_world, mode == Mode::kSilu, m,
                                          p.n_out, k, &ba_handled, stream);
  }
  return dd::launch_dense_tiled_hmma_typed<onecat::sm70::wload::Fp8Qpn8Tag>(
      a, p.mw, p.mo, arm.k16, ws, ws_bytes, p.mb, p.push_world, mode == Mode::kSilu, m, p.n_out, k,
      stream);
}

// The Turing tile.
inline OnecatStatus launch_tile(const half* a, const Pods& p, const Arm& arm, int m, int k,
                                Mode mode, void* ws, size_t ws_bytes, cudaStream_t stream) {
  return onecat::sm75::launch_fp8_qpn8_tile(a, p.mw, p.mo, arm.k16, ws, ws_bytes, p.mb,
                                            p.push_world, mode == Mode::kSilu, m, p.n_out, k,
                                            stream);
}

// Epilogues a shape runs in the engine (DirectPush only up to the M the engine pushes).
inline std::vector<Mode> modes_of(const Shape& s, int m) {
  if (s.silu) return {Mode::kSilu};
  std::vector<Mode> modes = {Mode::kStandard};
  if (s.push && m <= 512) {
    modes.push_back(Mode::kPush2);
    modes.push_back(Mode::kPush4);
  }
  return modes;
}

}  // namespace fp8_sm75
