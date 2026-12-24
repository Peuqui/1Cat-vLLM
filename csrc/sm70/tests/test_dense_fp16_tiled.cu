// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// CTest of the tiled dense FP16 GEMM with several outputs (onecat_dense_linear_ex, M = 9..512).
//
// Exact cases: activations are multiples of 2^-6 and weights of 2^-10, small enough that every
// partial sum is exact in FP32. Whatever the order of the additions, the output must then be the
// FP64 reference rounded to FP16, bit for bit, on both library builds.
// Long case (Turing): positive operands, so that truncated FP32 additions would all err to the same
// side. The output must stay within FP16 rounding of the reference.

#include "onecat/ops.h"
#include "onecat/runtime.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct Case {
  int m, k;
  std::vector<int> weight_n, out_n;
  size_t workspace_bytes;
  bool long_sums;
};

constexpr int kGuardRows = 4;
constexpr uint16_t kGuard = 0xF800u;  // -32768, outside every result
constexpr size_t kGuardBytes = 256;
constexpr size_t kRoom = 64u << 20;

bool ok(int status, const char* what) {
  if (status == 0) return true;
  std::fprintf(stderr, "[FAIL] %s: status %d\n", what, status);
  return false;
}

uint16_t bits(half value) {
  uint16_t out;
  std::memcpy(&out, &value, sizeof(out));
  return out;
}

template <class T>
T* upload(const std::vector<T>& host) {
  T* device = nullptr;
  if (!ok(cudaMalloc(&device, host.size() * sizeof(T)), "cudaMalloc") ||
      !ok(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice),
          "cudaMemcpy")) {
    return nullptr;
  }
  return device;
}

template <class T>
std::vector<T> download(const T* device, size_t count) {
  std::vector<T> host(count);
  ok(cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy");
  return host;
}

bool run_case(OnecatSession session, OnecatStream stream, const Case& c) {
  char label[160];
  int at = std::snprintf(label, sizeof(label), "M=%d K=%d weights", c.m, c.k);
  for (int n : c.weight_n) at += std::snprintf(label + at, sizeof(label) - at, " %d", n);
  at += std::snprintf(label + at, sizeof(label) - at, " outputs");
  for (int n : c.out_n) at += std::snprintf(label + at, sizeof(label) - at, " %d", n);
  std::snprintf(label + at, sizeof(label) - at, " workspace %zu%s", c.workspace_bytes,
                c.long_sums ? " long sums" : "");

  int total_n = 0;
  for (int n : c.weight_n) total_n += n;
  std::mt19937 rng(static_cast<unsigned>(c.m * 131 + c.k + total_n));
  const auto draw = [&](int lowest, int highest, int exponent) {
    const int span = highest - lowest + 1;
    return __float2half(std::ldexp(static_cast<float>(lowest + static_cast<int>(rng() % span)),
                                   exponent));
  };
  std::vector<half> a(static_cast<size_t>(c.m) * c.k), w(static_cast<size_t>(total_n) * c.k);
  for (half& v : a) v = c.long_sums ? draw(512, 1023, -11) : draw(-63, 63, -6);
  for (half& v : w) v = c.long_sums ? draw(512, 1023, -11) : draw(-127, 127, -10);

  half* const d_a = upload(a);
  std::vector<void*> weights, outputs;
  size_t first = 0;
  for (int n : c.weight_n) {
    const size_t count = static_cast<size_t>(n) * c.k;
    weights.push_back(upload(std::vector<half>(w.begin() + first, w.begin() + first + count)));
    first += count;
  }
  for (int n : c.out_n) {
    outputs.push_back(upload(std::vector<uint16_t>(static_cast<size_t>(c.m + kGuardRows) * n,
                                                   kGuard)));
  }
  const std::vector<uint8_t> room(c.workspace_bytes + kGuardBytes, 0xA5);
  uint8_t* const workspace = upload(room);

  OnecatDenseLinearExDesc desc{};
  desc.a_fp16 = d_a;
  desc.w_codes = const_cast<const void**>(weights.data());
  desc.outputs = outputs.data();
  desc.w_n_list = c.weight_n.data();
  desc.out_n_list = c.out_n.data();
  desc.num_weights = static_cast<int>(weights.size());
  desc.num_outs = static_cast<int>(outputs.size());
  desc.workspace = c.workspace_bytes > 0 ? workspace : nullptr;
  desc.workspace_bytes = c.workspace_bytes;
  desc.m = c.m;
  desc.k = c.k;
  desc.weight_dtype = ONECAT_DTYPE_FP16;
  desc.layout = ONECAT_LAYOUT_ROW_MAJOR;
  // cudaMemcpy from pageable memory returns before the data is on the device: without this the fill
  // of the workspace would land on the partial sums of the call.
  bool good = ok(cudaDeviceSynchronize(), label) &&
              ok(onecat_dense_linear_ex(session, &desc, stream), label) &&
              ok(cudaDeviceSynchronize(), label);

  int col0 = 0;
  for (size_t o = 0; good && o < outputs.size(); ++o) {
    const int n = c.out_n[o];
    const std::vector<half> got = download(static_cast<const half*>(outputs[o]),
                                           static_cast<size_t>(c.m + kGuardRows) * n);
    for (int row = 0; good && row < c.m; ++row) {
      const half* const x = a.data() + static_cast<size_t>(row) * c.k;
      // Every element of the first and the last row, a moving eighth of the others.
      const int step = row == 0 || row == c.m - 1 ? 1 : 8;
      for (int col = step == 1 ? 0 : row % 8; col < n; col += step) {
        const half* const y = w.data() + static_cast<size_t>(col0 + col) * c.k;
        double sum = 0.0;
        for (int i = 0; i < c.k; ++i) {
          sum += static_cast<double>(__half2float(x[i])) * static_cast<double>(__half2float(y[i]));
        }
        const half value = got[static_cast<size_t>(row) * n + col];
        const double half_ulp = std::ldexp(1.0, std::ilogb(sum == 0.0 ? 1.0 : sum) - 11);
        const bool match =
            c.long_sums ? std::fabs(__half2float(value) - sum) <= 1.05 * half_ulp
                        : bits(value) == bits(__float2half_rn(static_cast<float>(sum)));
        if (!match) {
          std::fprintf(stderr, "[FAIL] %s: output %zu row %d column %d: %.9g, expected %.9g\n",
                       label, o, row, col, static_cast<double>(__half2float(value)), sum);
          good = false;
          break;
        }
      }
    }
    for (size_t i = static_cast<size_t>(c.m) * n; good && i < got.size(); ++i) {
      if (bits(got[i]) != kGuard) {
        std::fprintf(stderr, "[FAIL] %s: output %zu wrote behind its last row\n", label, o);
        good = false;
      }
    }
    col0 += n;
  }
  const std::vector<uint8_t> room_after = download(workspace, room.size());
  for (size_t i = c.workspace_bytes; good && i < room.size(); ++i) {
    if (room_after[i] != 0xA5) {
      std::fprintf(stderr, "[FAIL] %s: wrote behind the workspace\n", label);
      good = false;
    }
  }
  cudaFree(d_a);
  cudaFree(workspace);
  for (void* p : weights) cudaFree(p);
  for (void* p : outputs) cudaFree(p);
  if (good) std::printf("[PASS] %s\n", label);
  return good;
}

}  // namespace

int main() {
  OnecatSession session = nullptr;
  OnecatStream stream = nullptr;
  if (!ok(cudaSetDevice(0), "cudaSetDevice") ||
      !ok(onecat_session_create(0, &session), "onecat_session_create") ||
      !ok(onecat_stream_create(session, 0, &stream), "onecat_stream_create")) {
    return 1;
  }
  std::vector<Case> cases;
  // The drafter's context K/V: two outputs of 512 columns.
  for (int m : {9, 16, 17, 31, 32, 33, 48, 64, 65, 80, 81, 100, 128, 129, 144, 160, 161, 192, 193,
                256, 257, 320, 383, 512}) {
    cases.push_back({m, 4096, {512, 512}, {512, 512}, kRoom, false});
  }
  // Other column counts, uneven slices along K, columns beside a 128-column CTA.
  for (int m : {13, 50, 97, 200, 400}) {
    cases.push_back({m, 1984, {32, 96}, {32, 96}, kRoom, false});
    cases.push_back({m, 1088, {288, 160, 64}, {288, 160, 64}, kRoom, false});
    cases.push_back({m, 3136, {1056, 64, 32, 320}, {1056, 64, 32, 320}, kRoom, false});
    cases.push_back({m, 64, {256, 256}, {256, 256}, kRoom, false});
    cases.push_back({m, 192, {2048, 2048}, {2048, 2048}, kRoom, false});
  }
  // Weights and outputs split at different columns.
  cases.push_back({150, 2048, {512}, {320, 192}, kRoom, false});
  cases.push_back({40, 2048, {320, 192}, {512}, kRoom, false});
  // No workspace; room for exactly `slices` slices along K (M * N * 4 bytes each), one byte less.
  // The guard behind the workspace shows a call that takes more than it has.
  cases.push_back({100, 4096, {512, 512}, {512, 512}, 0, false});
  for (int m : {24, 100, 144, 300}) {
    for (const std::vector<int>& out_n : {std::vector<int>{512, 512}, std::vector<int>{672, 96}}) {
      const size_t slice = static_cast<size_t>(m) * (out_n[0] + out_n[1]) * sizeof(float);
      for (size_t slices : {1, 2, 3, 4, 6, 8, 9}) {
        cases.push_back({m, 4096, out_n, out_n, slices * slice, false});
        cases.push_back({m, 4096, out_n, out_n, slices * slice - 1, false});
      }
    }
  }
#if defined(ONECAT_TARGET_SM75)
  cases.push_back({200, 12288, {256, 256}, {256, 256}, 0, true});
  cases.push_back({24, 12288, {256, 256}, {256, 256}, 0, true});
#endif
  int failures = 0;
  for (const Case& c : cases) failures += run_case(session, stream, c) ? 0 : 1;
  std::printf("%zu cases, %d failures\n%s\n", cases.size(), failures, failures ? "FAIL" : "OK");
  return failures ? 1 : 0;
}
