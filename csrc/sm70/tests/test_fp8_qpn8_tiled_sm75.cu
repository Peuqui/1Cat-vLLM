// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// CTest of the native Turing FP8-QPN8 tile (dense_fp8_qpn8_tiled_sm75.cu) against the Volta path (HMMA.884
// kernels of the same GEMM): every epilogue (single/multi output, DirectPush TP2/TP4, fused gate+up
// SiLU-Mul with the K16 twin), without a split-K workspace, with half of what the split needs and with
// enough, token counts from 9 (up to M = 8 the Volta decode kernels stay) to 4096, output widths that
// are not a multiple of 128 (the last column CTA partly filled), two weights with global scales, and
// fused gate+up shapes narrow enough to take split-K.
//
// Both paths run on the same sm_75 card with the same packed weights. The products are exact in FP32
// and the weight loader is shared, so a difference can only come from the order in which the tensor
// cores sum the FP32 terms or from where the block scale is applied. The criterion (every case):
//   relative RMS error against the FP64 reference of the checkpoint values (sampled rows and columns)
//   of the tile <= 1.1 * that of the Volta path + 1e-5.
// Long K (12288) with block scales of one power of two, where the FP64 reference is exact for what the
// kernels compute from: every sampled value within the FP16 rounding of the reference (the FP32
// partial sums inside mma.m16n8k8 truncate; the tile adds them with rounded adds).
// The dispatcher (launch_fp8_qpn8_dense) must give bit for bit what fp8_qpn8_tile_choice picks: the
// tile or the Volta kernels.
// On a device older than sm_75 the test has nothing to compare and passes.
//
// Usage: test_fp8_qpn8_tiled_sm75 [device index [shape filter [M]]]

#include "fp8_qpn8_sm75_common.hpp"

namespace {

using namespace fp8_sm75;

// Both sides of the tile's M bands, ragged counts and the generic path above 512.
constexpr int kTokenCounts[] = {1,   2,   4,   8,   9,   16,  17,  24,  48,  65,  70,  96,  97,
                                112, 129, 160, 200, 224, 320, 512, 513, 2048, 4096};
constexpr int kMaxTokens = 4096;
constexpr size_t kWorkspaceBytes = 128u << 20;
constexpr double kFloorRel = 1.0 / 65536.0;  // 2^-16 of the output rms
constexpr double kRefErrorSlack = 1.1;
constexpr double kRefErrorFloor = 1e-5;
constexpr int kRefCols = 24;
constexpr int kRefRows = 8;
// Shapes of the kernel's branches and split-K counts that the projection shapes do not reach.
const Shape kEdgeShapes[] = {
    {"silu_8     n=1024  k=3072 (silu, out 512)", 1024, 3072, 2, 1, {512, 0, 0, 0}, true, false},
    {"push_12    n=1536  k=4096", 1536, 4096, 1, 1, {1536, 0, 0, 0}, false, true},
    {"silu_12    n=1536  k=4096 (silu, out 768)", 1536, 4096, 2, 1, {768, 0, 0, 0}, true, false},
    {"silu_40    n=5120  k=4096 (silu, out 2560)", 5120, 4096, 2, 1, {2560, 0, 0, 0}, true, false},
    {"silu_half  n=1600  k=4224 (silu, out 800)", 1600, 4224, 2, 1, {800, 0, 0, 0}, true, false},
    {"push_edge  n=1056  k=4224", 1056, 4224, 1, 1, {1056, 0, 0, 0}, false, true},
    {"two_w      n=1536  k=4096 (global scales)", 1536, 4096, 2, 1, {1536, 0, 0, 0}, false, false},
};
constexpr float kGlobalScales[] = {0.5f, 3.0f};  // of the two weights of two_w
constexpr const char* kWorkspaceNames[] = {"none", "half", "full"};
constexpr int kLongK = 12288;
constexpr int kExactScaleLog2 = -7;

uint16_t bits_of(half h) {
  uint16_t b;
  std::memcpy(&b, &h, sizeof b);
  return b;
}

double h2d(half h) { return static_cast<double>(__half2float(h)); }

// FP16 spacing at the magnitude of x (normal range; the subnormal spacing below).
double half_ulp(double x) {
  int e = 0;
  std::frexp(std::abs(x), &e);
  return std::ldexp(1.0, std::max(e - 11, -24));
}

struct Stats {
  size_t total = 0, same = 0, violations = 0, non_finite = 0;
  double max_delta = 0;
};

Stats compare(const std::vector<half>& old_out, const std::vector<half>& new_out) {
  double sq = 0;
  for (half h : old_out) sq += h2d(h) * h2d(h);
  const double floor_abs = kFloorRel * std::sqrt(sq / std::max<size_t>(1, old_out.size()));
  Stats s;
  s.total = old_out.size();
  for (size_t i = 0; i < old_out.size(); ++i) {
    const double a = h2d(old_out[i]), b = h2d(new_out[i]);
    if (!std::isfinite(a) || !std::isfinite(b)) {
      ++s.non_finite;
      continue;
    }
    s.same += (bits_of(old_out[i]) == bits_of(new_out[i]));
    const double d = std::abs(a - b);
    s.max_delta = std::max(s.max_delta, d);
    if (d > std::max(half_ulp(std::max(std::abs(a), std::abs(b))), floor_abs)) ++s.violations;
  }
  return s;
}

std::vector<half> read_half(const void* dev, size_t count) {
  std::vector<half> h(count);
  CHECK_CU(cudaMemcpy(h.data(), dev, count * sizeof(half), cudaMemcpyDeviceToHost));
  return h;
}

// Everything one arm produced, flattened: the outputs, the K16 twin and the pushed peer buffers.
std::vector<half> read_arm(const Shape& s, const Arm& arm, int m, Mode mode) {
  std::vector<half> flat;
  for (int i = 0; i < s.num_outs; ++i) {
    const auto h = read_half(arm.outs[i], static_cast<size_t>(m) * out_width(s, i));
    flat.insert(flat.end(), h.begin(), h.end());
  }
  if (arm.k16 != nullptr) {
    const auto h = read_half(arm.k16, static_cast<size_t>(m) * s.outs[0]);
    flat.insert(flat.end(), h.begin(), h.end());
  }
  if (mode == Mode::kPush2 || mode == Mode::kPush4) {
    const int peers = (mode == Mode::kPush2) ? 1 : 3;
    for (int i = 0; i < peers; ++i) {
      const auto h = read_half(arm.push[1][i], static_cast<size_t>(m) * s.outs[0]);
      flat.insert(flat.end(), h.begin(), h.end());
    }
  }
  return flat;
}

// Whether the K16 twin and the pushed peer buffers of `flat` (read_arm's layout, one output) hold the
// values of the output. The K16 layout is that of k16_half_index (16 columns x M rows per block).
bool copies_match_output(const Shape& s, const std::vector<half>& flat, int m, bool with_k16,
                         Mode mode) {
  const int peers = mode == Mode::kPush2 ? 1 : (mode == Mode::kPush4 ? 3 : 0);
  if (!with_k16 && peers == 0) return true;
  const size_t n = static_cast<size_t>(s.outs[0]), cells = static_cast<size_t>(m) * n;
  const auto bits = [&flat](size_t i) { return __half_as_ushort(flat[i]); };
  for (size_t row = 0; row < static_cast<size_t>(m); ++row) {
    for (size_t col = 0; col < n; ++col) {
      const auto value = bits(row * n + col);
      size_t copy = cells;
      if (with_k16) {
        if (bits(copy + ((col >> 4) * m + row) * 16 + (col & 15)) != value) return false;
        copy += cells;
      }
      for (int peer = 0; peer < peers; ++peer, copy += cells) {
        if (bits(copy + row * n + col) != value) return false;
      }
    }
  }
  return true;
}

// Relative RMS error of the outputs against the FP64 reference on sampled rows and columns.
double reference_error(const Shape& s, const std::vector<Weight>& weights,
                       const std::vector<half>& acts, const std::vector<half>& out, int m, Mode mode,
                       std::mt19937& rng) {
  const int k = s.k;
  std::vector<int> rows;
  for (int r = 0; r < std::min(m, kRefRows); ++r) {
    rows.push_back(r == 0 ? 0 : (r == 1 ? m - 1 : static_cast<int>(rng() % m)));
  }
  double se = 0, sr = 0;
  size_t offs = 0;
  for (int o = 0; o < s.num_outs; ++o) {
    const int width = out_width(s, o);
    for (int c = 0; c < kRefCols; ++c) {
      const int col = c == 0 ? 0 : (c == 1 ? width - 1 : static_cast<int>(rng() % width));
      for (int row : rows) {
        double ref = 0;
        if (mode == Mode::kSilu) {
          double g = 0, u = 0;
          for (int p = 0; p < k; ++p) {
            const double av = h2d(acts[static_cast<size_t>(row) * k + p]);
            g += av * weights[0].value(col, p);
            u += av * weights[1].value(col, p);
          }
          ref = (g / (1.0 + std::exp(-g))) * u;
        } else {
          int global_row = col;
          for (int i = 0; i < o; ++i) global_row += s.outs[i];
          size_t w = 0;  // the weights are stacked along the output columns
          while (global_row >= weights[w].n) global_row -= weights[w++].n;
          for (int p = 0; p < k; ++p) {
            ref += h2d(acts[static_cast<size_t>(row) * k + p]) * weights[w].value(global_row, p);
          }
        }
        const double got = h2d(out[offs + static_cast<size_t>(row) * width + col]);
        se += (got - ref) * (got - ref);
        sr += ref * ref;
      }
    }
    offs += static_cast<size_t>(m) * width;
  }
  return std::sqrt(se / sr);
}

// Largest error of the sampled values as a share of the FP16 rounding bound (half an ulp of the result,
// 4.9e-4 |ref|, plus 1e-5 of the RMS for results near 0).
double rounding_bound_share(const Weight& w, const std::vector<half>& acts,
                            const std::vector<half>& out, int m, int width) {
  std::vector<double> ref, got;
  for (int c = 0; c < kRefCols; ++c) {
    const int col = (c * (width - 1)) / (kRefCols - 1);
    for (int r = 0; r < kRefRows; ++r) {
      const int row = (r * (m - 1)) / (kRefRows - 1);
      double sum = 0;
      for (int p = 0; p < w.k; ++p) {
        sum += h2d(acts[static_cast<size_t>(row) * w.k + p]) * w.value(col, p);
      }
      ref.push_back(sum);
      got.push_back(h2d(out[static_cast<size_t>(row) * width + col]));
    }
  }
  double sq = 0;
  for (double v : ref) sq += v * v;
  const double floor_abs = 1e-5 * std::sqrt(sq / static_cast<double>(ref.size()));
  double worst = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    worst = std::max(worst, std::abs(got[i] - ref[i]) / (4.9e-4 * std::abs(ref[i]) + floor_abs));
  }
  return worst;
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
    std::printf("[SKIP] not an sm_75 device: nothing to compare\n");
    return 0;
  }
  CHECK_CU(cudaSetDevice(device));
  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(device, &sess));
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  void* ws_dev = nullptr;
  CHECK_CU(cudaMalloc(&ws_dev, kWorkspaceBytes));

  std::mt19937 rng(20261219);
  std::uniform_real_distribution<float> act_dist(-0.4f, 0.4f);
  int failures = 0, cases = 0;
  std::printf("%-46s %-5s %5s %4s | %8s %10s %9s | %-10s %-10s | verdict\n", "shape", "mode", "M",
              "ws", "equal %", "max|d|", "ulp>1", "ref old", "ref new");

  std::vector<Shape> shapes(std::begin(kShapes), std::end(kShapes));
  shapes.insert(shapes.end(), std::begin(kEdgeShapes), std::end(kEdgeShapes));
  for (const Shape& s : shapes) {
    if (name_filter != nullptr && std::strstr(s.name, name_filter) == nullptr) continue;
    std::vector<Weight> weights;
    for (int i = 0; i < s.num_weights; ++i) {
      weights.push_back(make_weight(s.n / s.num_weights, s.k, 1, rng, stream));
      if (std::strstr(s.name, "global scales") != nullptr) {
        weights[i].global_scale = kGlobalScales[i];
      }
    }
    std::vector<half> acts(static_cast<size_t>(kMaxTokens) * s.k);
    for (auto& v : acts) v = __float2half(act_dist(rng));
    half* a_dev = nullptr;
    CHECK_CU(cudaMalloc(&a_dev, acts.size() * sizeof(half)));
    CHECK_CU(cudaMemcpy(a_dev, acts.data(), acts.size() * sizeof(half), cudaMemcpyHostToDevice));

    for (int m : kTokenCounts) {
      if (only_m != 0 && m != only_m) continue;
      for (Mode mode : modes_of(s, m)) {
        for (int level = 0; level < 3; ++level) {
          void* ws = level == 0 ? nullptr : ws_dev;
          const size_t ws_bytes =
              level == 0 ? 0
                         : (level == 1 ? half_workspace_bytes(s, m, s.k, mode) : kWorkspaceBytes);
          // The K16 twin of the fused SiLU-Mul is only requested for 9..40 tokens (like the engine).
          const bool k16 = (mode == Mode::kSilu && m >= 9 && m <= 40);
          Arm arm_old = make_arm(s, m, k16);
          const Pods pods_old = make_pods(s, weights, 0, arm_old, mode);
          CHECK_OK(launch_volta(a_dev, pods_old, arm_old, m, s.k, mode, ws, ws_bytes, cu_stream));
          CHECK_CU(cudaStreamSynchronize(cu_stream));
          const std::vector<half> got_old = read_arm(s, arm_old, m, mode);
          std::mt19937 ref_rng(1234u + static_cast<unsigned>(m));
          // The outputs come first in the flat vector; the references use the same sample for both.
          const double err_old = reference_error(s, weights, acts, got_old, m, mode, ref_rng);

          if (m > onecat::sm75::kFp8ExactMaxTokens) {
            Arm arm_new = make_arm(s, m, k16);
            const Pods pods_new = make_pods(s, weights, 0, arm_new, mode);
            CHECK_OK(launch_tile(a_dev, pods_new, arm_new, m, s.k, mode, ws, ws_bytes,
                                 cu_stream));
            CHECK_CU(cudaStreamSynchronize(cu_stream));
            const std::vector<half> got_new = read_arm(s, arm_new, m, mode);
            const Stats st = compare(got_old, got_new);
            std::mt19937 ref_rng2(1234u + static_cast<unsigned>(m));
            const double err_new = reference_error(s, weights, acts, got_new, m, mode, ref_rng2);
            const bool copies = copies_match_output(s, got_new, m, k16, mode);
            const bool ok = copies && st.non_finite == 0 &&
                            err_new <= kRefErrorSlack * err_old + kRefErrorFloor;
            std::printf("%-46s %-5s %5d %4s | %8.4f %10.3e %9zu | %-10.3e %-10.3e | %s\n",
                        s.name, mode_name(mode), m, kWorkspaceNames[level],
                        100.0 * static_cast<double>(st.same) / static_cast<double>(st.total),
                        st.max_delta, st.violations, err_old, err_new, ok ? "ok" : "FAIL");
            failures += ok ? 0 : 1;
            ++cases;
            free_arm(arm_new);
          }

          // The dispatcher: bit for bit what the tile choice says.
          if (m <= 512) {
            bool picked = false;
            CHECK_OK(onecat::sm75::fp8_qpn8_tile_choice(m, total_out(s), mode == Mode::kSilu, s.k,
                                                        ws, ws_bytes, &picked));
            Arm arm_pick = make_arm(s, m, k16), arm_disp = make_arm(s, m, k16);
            const Pods pods_pick = make_pods(s, weights, 0, arm_pick, mode);
            const Pods pods_disp = make_pods(s, weights, 0, arm_disp, mode);
            if (picked) {
              CHECK_OK(launch_tile(a_dev, pods_pick, arm_pick, m, s.k, mode, ws, ws_bytes,
                                   cu_stream));
            } else {
              CHECK_OK(launch_volta(a_dev, pods_pick, arm_pick, m, s.k, mode, ws, ws_bytes,
                                    cu_stream));
            }
            bool ba_handled = true;
            CHECK_OK(dd::launch_fp8_qpn8_dense(a_dev, nullptr, pods_disp.mw, pods_disp.mo,
                                               arm_disp.k16, nullptr, nullptr, 0, ws, ws_bytes,
                                               pods_disp.mb, pods_disp.push_world,
                                               mode == Mode::kSilu, m, pods_disp.n_out, s.k,
                                               &ba_handled, cu_stream));
            CHECK_CU(cudaStreamSynchronize(cu_stream));
            const Stats st = compare(read_arm(s, arm_pick, m, mode), read_arm(s, arm_disp, m, mode));
            const bool ok = st.same == st.total && !ba_handled;
            if (!ok) {
              std::printf("%-46s %-5s %5d dispatch (tile %d): %zu of %zu differ FAIL\n", s.name,
                          mode_name(mode), m, picked ? 1 : 0, st.total - st.same, st.total);
            }
            failures += ok ? 0 : 1;
            ++cases;
            free_arm(arm_pick);
            free_arm(arm_disp);
          }
          free_arm(arm_old);
        }
      }
    }
    cudaFree(a_dev);
    for (auto& w : weights) free_weight(w);
  }
  // Long K, exact weights: the tile's error must stay within the FP16 rounding of the result.
  const Shape long_shape{"long_k     n=2304 k=12288 (exact weights)", 2304, kLongK, 1, 1,
                         {2304, 0, 0, 0}, false, false};
  if (name_filter == nullptr || std::strstr(long_shape.name, name_filter) != nullptr) {
    std::vector<Weight> weights;
    weights.push_back(make_weight(long_shape.n, kLongK, 1, rng, stream, kExactScaleLog2));
    constexpr int kLongTokens[] = {9, 96, 160};
    std::vector<half> acts(static_cast<size_t>(160) * kLongK);
    for (auto& v : acts) v = __float2half(act_dist(rng));
    half* a_dev = nullptr;
    CHECK_CU(cudaMalloc(&a_dev, acts.size() * sizeof(half)));
    CHECK_CU(cudaMemcpy(a_dev, acts.data(), acts.size() * sizeof(half), cudaMemcpyHostToDevice));
    for (int m : kLongTokens) {
      if (only_m != 0 && m != only_m) continue;
      {
        Arm arm = make_arm(long_shape, m, false);
        const Pods pods = make_pods(long_shape, weights, 0, arm, Mode::kStandard);
        CHECK_OK(launch_tile(a_dev, pods, arm, m, kLongK, Mode::kStandard, nullptr, 0,
                             cu_stream));
        CHECK_CU(cudaStreamSynchronize(cu_stream));
        const std::vector<half> got = read_arm(long_shape, arm, m, Mode::kStandard);
        const double worst = rounding_bound_share(weights[0], acts, got, m, long_shape.n);
        const bool ok = worst <= 1.0;
        std::printf("%-46s M=%d: %.3f of the FP16 rounding bound %s\n", long_shape.name, m,
                    worst, ok ? "ok" : "FAIL");
        failures += ok ? 0 : 1;
        ++cases;
        free_arm(arm);
      }
    }
    cudaFree(a_dev);
    free_weight(weights[0]);
  }
  cudaFree(ws_dev);
  std::printf("%d cases, %d failures\n%s\n", cases, failures, failures == 0 ? "OK" : "FAIL");
  return failures == 0 ? 0 : 1;
}
