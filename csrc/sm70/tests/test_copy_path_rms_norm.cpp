// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 all-reduce + residual + RMSNorm on the copy path
// (onecat_comm_copy_path_rms_norm_fp16): every row bit-identical to the prefill PUSH RS+Norm+AG kernel
// (onecat_comm_prefill_push_rs_rms_norm_ag_fp16), for its H=5120 and its generic variant.
// Pure C++20 consuming ONLY the pure C ABI headers (onecat/*.h).
//
// Registered with ONECAT_DISABLE_NVLINK=1 (CMakeLists.txt): the two ranks form a host-mapped group,
// where both entry points exist; without a second GPU the test skips (exit code 77).
#include "copy_path_test_group.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace copy_path_test;

struct Case {
  const char* name;
  int32_t hidden;
  int32_t rows;  // rows of the prefill kernel (a multiple of the world size)
  bool gemma;
  bool residual;
};

// FP16 bit patterns of random sign with magnitudes 2^-7 .. 2^2 (no overflow in the sums, every
// rounding mode of the adds exercised).
std::vector<uint16_t> random_halves(size_t count, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint16_t> out(count);
  for (auto& h : out) {
    const uint32_t bits = rng();
    const uint16_t exp = static_cast<uint16_t>(8u + (bits >> 10) % 10u);
    h = static_cast<uint16_t>(((bits >> 20) & 0x8000u) | (exp << 10) | (bits & 0x3FFu));
  }
  return out;
}

struct RankBufs {
  void* hidden = nullptr;
  void* residual = nullptr;
  void* weight = nullptr;
};

struct Outputs {
  std::vector<uint16_t> hidden[kRanks];
  std::vector<uint16_t> residual[kRanks];
};

// Uploads the inputs, runs `call(rank, desc)` on every rank and downloads hidden and residual.
bool run_once(Group& g, const Case& c, int32_t num_tokens, const std::vector<uint16_t> (&partial)[kRanks],
              const std::vector<uint16_t>& residual, const std::vector<uint16_t>& weight,
              auto&& call, Outputs& out) {
  const size_t bytes = static_cast<size_t>(c.rows) * static_cast<size_t>(c.hidden) * 2u;
  RankBufs bufs[kRanks];
  for (int32_t r = 0; r < kRanks; ++r) {
    EXPECT_OK(onecat_vram_alloc(g.sess[r], bytes, &bufs[r].hidden));
    EXPECT_OK(onecat_vram_alloc(g.sess[r], bytes, &bufs[r].residual));
    EXPECT_OK(onecat_vram_alloc(g.sess[r], static_cast<size_t>(c.hidden) * 2u, &bufs[r].weight));
    EXPECT_OK(onecat_memcpy_h2d_async(bufs[r].hidden, partial[r].data(), bytes, g.compute[r]));
    EXPECT_OK(onecat_memcpy_h2d_async(bufs[r].residual, residual.data(), bytes, g.compute[r]));
    EXPECT_OK(onecat_memcpy_h2d_async(bufs[r].weight, weight.data(), weight.size() * 2u,
                                      g.compute[r]));
    EXPECT_OK(onecat_stream_sync(g.compute[r]));
  }
  const bool ran = run_ranks([&](int32_t r) {
    OnecatCommRmsNormDesc desc{};
    desc.hidden_inout = bufs[r].hidden;
    desc.residual_inout = c.residual ? bufs[r].residual : nullptr;
    desc.norm_weight = bufs[r].weight;
    desc.num_tokens = num_tokens;
    desc.hidden_size = c.hidden;
    desc.eps = 1e-6f;
    desc.gemma_style = c.gemma;
    EXPECT_OK(call(r, desc));
    EXPECT_OK(onecat_stream_sync(g.compute[r]));
    return true;
  });
  for (int32_t r = 0; r < kRanks; ++r) {
    out.hidden[r].resize(bytes / 2u);
    out.residual[r].resize(bytes / 2u);
    EXPECT_OK(onecat_memcpy_d2h_async(out.hidden[r].data(), bufs[r].hidden, bytes, g.compute[r]));
    EXPECT_OK(onecat_memcpy_d2h_async(out.residual[r].data(), bufs[r].residual, bytes,
                                      g.compute[r]));
    EXPECT_OK(onecat_stream_sync(g.compute[r]));
    onecat_vram_free(g.sess[r], bufs[r].hidden);
    onecat_vram_free(g.sess[r], bufs[r].residual);
    onecat_vram_free(g.sess[r], bufs[r].weight);
  }
  return ran;
}

// First differing element of rows [first, last) of `a` and `b`, or -1.
long first_difference(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, int32_t hidden,
                      int32_t first, int32_t last) {
  const size_t begin = static_cast<size_t>(first) * static_cast<size_t>(hidden);
  const size_t end = static_cast<size_t>(last) * static_cast<size_t>(hidden);
  for (size_t i = begin; i < end; ++i) {
    if (a[i] != b[i]) return static_cast<long>(i);
  }
  return -1;
}

bool same_rows(const char* what, const Case& c, int32_t r, const std::vector<uint16_t>& got,
               const std::vector<uint16_t>& want, int32_t first, int32_t last) {
  const long i = first_difference(got, want, c.hidden, first, last);
  if (i >= 0) {
    std::fprintf(stderr, "[FAIL] %s %s: rank %d row %ld column %ld: 0x%04x instead of 0x%04x\n", c.name,
                 what, r, i / c.hidden, i % c.hidden, got[static_cast<size_t>(i)],
                 want[static_cast<size_t>(i)]);
    ++g_failures;
    return false;
  }
  return true;
}

// The copy path over all rows and over all but the last row against the prefill kernel over all
// rows: normalised rows on every rank, and the residual rows the prefill kernel owns on a rank (it
// updates only its slice); the copy path's residual is whole and alike on every rank.
bool test_rows_like_the_prefill_kernel(const Case& c, uint32_t seed) {
  const size_t count = static_cast<size_t>(c.rows) * static_cast<size_t>(c.hidden);
  std::vector<uint16_t> partial[kRanks];
  for (int32_t r = 0; r < kRanks; ++r) partial[r] = random_halves(count, seed + 17u * r);
  const std::vector<uint16_t> residual = random_halves(count, seed + 101u);
  const std::vector<uint16_t> weight = random_halves(static_cast<size_t>(c.hidden), seed + 202u);

  Group g;
  if (!g.create()) return false;
  bool ok = true;
  Outputs sp;
  ok = ok && run_once(g, c, c.rows, partial, residual, weight,
                      [&](int32_t r, const OnecatCommRmsNormDesc& d) {
                        return onecat_comm_prefill_push_rs_rms_norm_ag_fp16(g.comm[r], &d, g.compute[r]);
                      },
                      sp);
  ok = ok && g.set_copy_path(true);
  for (const int32_t rows : {c.rows, c.rows - 1}) {
    Outputs cp;
    ok = ok && run_once(g, c, rows, partial, residual, weight,
                        [&](int32_t r, const OnecatCommRmsNormDesc& d) {
                          return onecat_comm_copy_path_rms_norm_fp16(g.comm[r], &d, g.compute[r]);
                        },
                        cp);
    const int32_t tpr = c.rows / kRanks;
    for (int32_t r = 0; ok && r < kRanks; ++r) {
      ok = same_rows("hidden", c, r, cp.hidden[r], sp.hidden[r], 0, rows);
      if (ok && c.residual) {
        const int32_t own_last = r * tpr + tpr < rows ? r * tpr + tpr : rows;
        ok = same_rows("residual", c, r, cp.residual[r], sp.residual[r], r * tpr, own_last) &&
             same_rows("residual of rank 0", c, r, cp.residual[r], cp.residual[0], 0, rows);
      }
    }
  }
  g.destroy();
  if (ok) std::printf("  [ok] %s: %d and %d rows like the prefill kernel\n", c.name, c.rows, c.rows - 1);
  return ok;
}

bool test_refusals() {
  Group g;
  if (!g.create()) return false;
  void* buf = nullptr;
  EXPECT_OK(onecat_vram_alloc(g.sess[0], 8200u * 4u * 2u, &buf));
  OnecatCommRmsNormDesc desc{};
  desc.hidden_inout = buf;
  desc.norm_weight = buf;
  desc.num_tokens = 4;
  desc.hidden_size = 5120;
  desc.eps = 1e-6f;
  EXPECT(onecat_comm_copy_path_rms_norm_fp16(g.comm[0], &desc, g.compute[0]) == ONECAT_ERR_UNSUPPORTED,
         "refuses while the copy path is off");
  if (!g.set_copy_path(true)) return false;
  desc.hidden_size = 8200;
  EXPECT(onecat_comm_copy_path_rms_norm_fp16(g.comm[0], &desc, g.compute[0]) == ONECAT_ERR_UNSUPPORTED,
         "refuses a hidden size above 8192");
  desc.hidden_size = 5124;
  EXPECT(onecat_comm_copy_path_rms_norm_fp16(g.comm[0], &desc, g.compute[0]) == ONECAT_ERR_UNSUPPORTED,
         "refuses a hidden size that is no multiple of 8");
  desc.hidden_size = 1032;
  desc.num_tokens = 1;
  EXPECT(onecat_comm_copy_path_rms_norm_fp16(g.comm[0], &desc, g.compute[0]) == ONECAT_ERR_UNSUPPORTED,
         "refuses a call too small for the chunks");
  desc.hidden_size = 5120;
  desc.num_tokens = 0;
  EXPECT_OK(onecat_comm_copy_path_rms_norm_fp16(g.comm[0], &desc, g.compute[0]));
  onecat_vram_free(g.sess[0], buf);
  g.destroy();
  std::printf("  [ok] refusals: copy path off, hidden sizes outside the prefill kernel, too few bytes\n");
  return true;
}

}  // namespace

int main() {
  std::printf("=== 1Cat-vLLM 2.0.0 L1 copy-path all-reduce + residual + RMSNorm ===\n");
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count < kRanks) {
    std::printf("[SKIP] needs %d CUDA devices, found %d\n", kRanks, dev_count);
    return 77;
  }
  // H=5120 takes the 320-thread kernel; 2048, 4096, 6144 and 8192 the generic one with 256 and 512
  // threads (one vector per thread, some threads with two, all with two). 2048 rows of 5120 need
  // two stage slots of the prefill kernel.
  const Case cases[] = {
      {"H5120 130 rows", 5120, 130, false, true},
      {"H5120 2048 rows gemma", 5120, 2048, true, true},
      {"H5120 66 rows no residual", 5120, 66, false, false},
      {"H2048 258 rows", 2048, 258, false, true},
      {"H4096 1030 rows gemma", 4096, 1030, true, true},
      {"H6144 514 rows", 6144, 514, false, true},
      {"H8192 130 rows no residual", 8192, 130, true, false},
  };
  bool ok = true;
  uint32_t seed = 1;
  for (const Case& c : cases) ok = test_rows_like_the_prefill_kernel(c, seed++ * 1000u) && ok;
  ok = test_refusals() && ok;
  if (!ok || g_failures > 0) {
    std::fprintf(stderr, "=== FAILED (%d failure(s)) ===\n", g_failures);
    return 1;
  }
  std::printf("=== ALL COPY-PATH RMSNORM TESTS PASSED ===\n");
  return 0;
}
