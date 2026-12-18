// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — onecat_lm_head_fp8_topk tests (SM70/SM75 real silicon): exact full-vocabulary
// Top-K of a block-scaled FP8 LM head against a CPU reference in double precision.
//
//   T1  MXFP8 layout (block 1 x 32), vocabulary tail (n % 64 != 0), 6 rows, top-16, offset ids.
//   T2  Block-128 layout (block 128 x 128), 20 rows over three CTA row groups, top-32.
//   T3  Exact ties: 20 copies of the strongest row spread over the vocabulary and 10 copies of a
//       second one; Top-16 and Top-24 must keep the smallest ids of each tied group, in order.
//   T4  Argument checks: rows over 64, short workspace, misaligned input.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT(cond, ...)                                         \
  do {                                                            \
    if (!(cond)) {                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                          \
      std::fprintf(stderr, "\n");                                 \
      ++g_failures;                                               \
    }                                                             \
  } while (0)

#define MUST_OK(expr)                                                  \
  do {                                                                 \
    const OnecatStatus _st = (expr);                                   \
    if (_st != ONECAT_OK) {                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n", \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),   \
                   onecat_last_error());                               \
      ++g_failures;                                                    \
      return;                                                          \
    }                                                                  \
  } while (0)

double e4m3(uint8_t b) {
  const double sign = (b & 0x80) ? -1.0 : 1.0;
  const int exp = (b >> 3) & 15;
  const int man = b & 7;
  if (exp == 0) return sign * man / 8.0 * std::ldexp(1.0, -6);
  return sign * (1.0 + man / 8.0) * std::ldexp(1.0, exp - 7);
}

// A finite E4M3 code (never the NaN codes 0x7f / 0xff).
uint8_t random_code(std::mt19937& rng) {
  uint8_t b = static_cast<uint8_t>(rng() & 0xffu);
  if ((b & 0x7f) == 0x7f) b ^= 1u;
  return b;
}

struct Problem {
  int m, n, k, block_n, block_k, top_k, vocab_offset;
  std::vector<uint8_t> codes;   // [n, k]
  std::vector<float> scales;    // [n / block_n, k / block_k], powers of two
  std::vector<__half> input;    // [m, k]
};

Problem make_problem(int m, int n, int k, int block_n, int block_k, int top_k, int vocab_offset,
                     uint32_t seed) {
  std::mt19937 rng(seed);
  Problem p{m, n, k, block_n, block_k, top_k, vocab_offset, {}, {}, {}};
  p.codes.resize(static_cast<size_t>(n) * k);
  for (auto& c : p.codes) c = random_code(rng);
  p.scales.resize(static_cast<size_t>(n / block_n) * (k / block_k));
  for (auto& s : p.scales) s = std::ldexp(1.0f, static_cast<int>(rng() % 9) - 12);
  p.input.resize(static_cast<size_t>(m) * k);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  for (auto& x : p.input) x = __float2half_rn(normal(rng));
  return p;
}

struct Scored {
  double v;
  int32_t id;
};

// All rows of input row `r`, best first (equal scores: smaller id first), plus the magnitude
// bound sum |x * w| of the largest row, which scales the FP32 rounding tolerance.
std::vector<Scored> reference(const Problem& p, int r, double* mag) {
  std::vector<Scored> out(static_cast<size_t>(p.n));
  const int scale_cols = p.k / p.block_k;
  *mag = 0.0;
  for (int v = 0; v < p.n; ++v) {
    double acc = 0.0, a = 0.0;
    for (int c = 0; c < p.k; ++c) {
      const double w = e4m3(p.codes[static_cast<size_t>(v) * p.k + c]) *
                       p.scales[static_cast<size_t>(v / p.block_n) * scale_cols + c / p.block_k];
      const double x = __half2float(p.input[static_cast<size_t>(r) * p.k + c]);
      acc += x * w;
      a += std::fabs(x * w);
    }
    out[static_cast<size_t>(v)] = {acc, p.vocab_offset + v};
    *mag = std::max(*mag, a);
  }
  std::sort(out.begin(), out.end(), [](const Scored& x, const Scored& y) {
    return x.v > y.v || (x.v == y.v && x.id < y.id);
  });
  return out;
}

struct Device {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
};

void* upload(const Device& dev, const void* host, size_t bytes) {
  void* d = nullptr;
  if (onecat_vram_alloc(dev.sess, bytes, &d) != ONECAT_OK) return nullptr;
  // The session stream is non-blocking and a pageable cudaMemcpy may return before the DMA has
  // landed, so a kernel on that stream could read the buffer half written (seen under load).
  if (host != nullptr && (cudaMemcpy(d, host, bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                          cudaDeviceSynchronize() != cudaSuccess)) {
    return nullptr;
  }
  return d;
}

// Runs the op and checks every row. `strict`: the id order must equal the reference exactly
// (exact ties); otherwise a swap is allowed only between scores within the FP32 tolerance.
void run_and_check(const Device& dev, const Problem& p, const char* name, bool strict) {
  void* d_x = upload(dev, p.input.data(), p.input.size() * sizeof(__half));
  void* d_w = upload(dev, p.codes.data(), p.codes.size());
  void* d_s = upload(dev, p.scales.data(), p.scales.size() * sizeof(float));
  const size_t out_bytes = static_cast<size_t>(p.m) * p.top_k * 4;
  void* d_v = upload(dev, nullptr, out_bytes);
  void* d_i = upload(dev, nullptr, out_bytes);
  const size_t ws_bytes = onecat_lm_head_fp8_topk_workspace_bytes(p.m, p.top_k);
  void* d_ws = upload(dev, nullptr, ws_bytes);
  EXPECT(d_x && d_w && d_s && d_v && d_i && d_ws, "%s: device buffers", name);
  if (!(d_x && d_w && d_s && d_v && d_i && d_ws)) return;

  OnecatLmHeadFp8TopkDesc d{};
  d.input = d_x;
  d.weight_codes = d_w;
  d.weight_scales = static_cast<const float*>(d_s);
  d.out_vals = static_cast<float*>(d_v);
  d.out_ids = static_cast<int32_t*>(d_i);
  d.workspace = d_ws;
  d.workspace_bytes = ws_bytes;
  d.m = p.m;
  d.n = p.n;
  d.k = p.k;
  d.block_n = p.block_n;
  d.block_k = p.block_k;
  d.vocab_offset = p.vocab_offset;
  d.top_k = p.top_k;
  MUST_OK(onecat_lm_head_fp8_topk(&d, dev.stream));
  MUST_OK(onecat_stream_sync(dev.stream));
  std::vector<float> vals(static_cast<size_t>(p.m) * p.top_k);
  std::vector<int32_t> ids(vals.size());
  EXPECT(cudaMemcpy(vals.data(), d_v, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(ids.data(), d_i, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess,
         "%s: copy back", name);

  int swaps = 0;
  double max_err = 0.0;
  for (int r = 0; r < p.m; ++r) {
    double mag = 0.0;
    const auto ref = reference(p, r, &mag);
    const double tol = 1e-5 * mag;
    std::vector<double> ref_of(static_cast<size_t>(p.n));
    for (const auto& s : ref) ref_of[static_cast<size_t>(s.id - p.vocab_offset)] = s.v;
    std::vector<int32_t> seen;
    for (int j = 0; j < p.top_k; ++j) {
      const int32_t id = ids[static_cast<size_t>(r) * p.top_k + j];
      const float v = vals[static_cast<size_t>(r) * p.top_k + j];
      const bool in_range = id >= p.vocab_offset && id < p.vocab_offset + p.n;
      EXPECT(in_range, "%s row %d rank %d: id %d out of range", name, r, j, id);
      if (!in_range) return;
      EXPECT(std::find(seen.begin(), seen.end(), id) == seen.end(),
             "%s row %d: id %d twice", name, r, id);
      seen.push_back(id);
      const double own = ref_of[static_cast<size_t>(id - p.vocab_offset)];
      max_err = std::max(max_err, std::fabs(v - own));
      EXPECT(std::fabs(v - own) <= tol, "%s row %d rank %d: id %d value %.9g vs %.9g", name, r,
             j, id, v, own);
      if (id != ref[static_cast<size_t>(j)].id) {
        ++swaps;
        EXPECT(!strict && std::fabs(own - ref[static_cast<size_t>(j)].v) <= tol,
               "%s row %d rank %d: id %d (%.9g), reference id %d (%.9g)", name, r, j, id, own,
               ref[static_cast<size_t>(j)].id, ref[static_cast<size_t>(j)].v);
      }
    }
  }
  std::printf("[INFO] %s: m=%d n=%d k=%d block=%dx%d top_k=%d max|err|=%.3e near-tie swaps=%d\n",
              name, p.m, p.n, p.k, p.block_n, p.block_k, p.top_k, max_err, swaps);
}

// The strongest possible row for input row 0 (largest code with the sign of x), copied to
// `copies` spread-out rows; `scale_shift` halves its scale per step.
void plant_copies(Problem& p, int copies, int first, int stride, int scale_shift) {
  std::vector<uint8_t> row(static_cast<size_t>(p.k));
  for (int c = 0; c < p.k; ++c) {
    row[static_cast<size_t>(c)] = __half2float(p.input[static_cast<size_t>(c)]) >= 0.0f ? 0x7e : 0xfe;
  }
  const int scale_cols = p.k / p.block_k;
  for (int i = 0; i < copies; ++i) {
    const int v = (first + i * stride) % p.n;
    std::copy(row.begin(), row.end(), p.codes.begin() + static_cast<long>(v) * p.k);
    for (int s = 0; s < scale_cols; ++s) {
      p.scales[static_cast<size_t>(v) * scale_cols + s] = std::ldexp(1.0f, -6 - scale_shift);
    }
  }
}

void test_mxfp8_tail(const Device& dev) {
  run_and_check(dev, make_problem(6, 1000, 256, 1, 32, 16, 4096, 11u), "T1 mxfp8 tail", false);
}

void test_block128(const Device& dev) {
  run_and_check(dev, make_problem(20, 4224, 512, 128, 128, 32, 0, 23u), "T2 block128", false);
}

void test_ties(const Device& dev) {
  for (int top_k : {16, 24}) {
    Problem p = make_problem(1, 2900, 128, 1, 32, top_k, 0, 37u);
    plant_copies(p, 20, 2899, 131, 0);
    plant_copies(p, 10, 17, 257, 1);
    run_and_check(dev, p, top_k == 16 ? "T3 ties top16" : "T3 ties top24", true);
  }
}

void test_args(const Device& dev) {
  Problem p = make_problem(1, 64, 64, 1, 32, 4, 0, 5u);
  void* d_x = upload(dev, p.input.data(), p.input.size() * sizeof(__half));
  void* d_w = upload(dev, p.codes.data(), p.codes.size());
  void* d_s = upload(dev, p.scales.data(), p.scales.size() * sizeof(float));
  void* d_out = upload(dev, nullptr, 4096);
  const size_t ws_bytes = onecat_lm_head_fp8_topk_workspace_bytes(65, 4);
  void* d_ws = upload(dev, nullptr, ws_bytes);
  OnecatLmHeadFp8TopkDesc d{};
  d.input = d_x;
  d.weight_codes = d_w;
  d.weight_scales = static_cast<const float*>(d_s);
  d.out_vals = static_cast<float*>(d_out);
  d.out_ids = static_cast<int32_t*>(d_out) + 512;
  d.workspace = d_ws;
  d.workspace_bytes = ws_bytes;
  d.m = 65;
  d.n = 64;
  d.k = 64;
  d.block_n = 1;
  d.block_k = 32;
  d.top_k = 4;
  EXPECT(onecat_lm_head_fp8_topk(&d, dev.stream) == ONECAT_ERR_INVALID_ARG, "m = 65 accepted");
  d.m = 1;
  d.workspace_bytes = onecat_lm_head_fp8_topk_workspace_bytes(1, 4) - 1;
  EXPECT(onecat_lm_head_fp8_topk(&d, dev.stream) == ONECAT_ERR_INVALID_ARG,
         "short workspace accepted");
  d.workspace_bytes = ws_bytes;
  d.input = static_cast<const uint8_t*>(d_x) + 2;
  EXPECT(onecat_lm_head_fp8_topk(&d, dev.stream) == ONECAT_ERR_INVALID_ARG,
         "misaligned input accepted");
}

}  // namespace

int main() {
  Device dev;
  if (onecat_session_create(0, &dev.sess) != ONECAT_OK ||
      onecat_stream_create(dev.sess, 0, &dev.stream) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] session: %s\n", onecat_last_error());
    return 1;
  }
  test_mxfp8_tail(dev);
  test_block128(dev);
  test_ties(dev);
  test_args(dev);
  onecat_stream_destroy(dev.stream);
  onecat_session_destroy(dev.sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "[FAIL] test_lm_head_fp8_topk: %d failures\n", g_failures);
    return 1;
  }
  std::printf("[PASS] test_lm_head_fp8_topk\n");
  return 0;
}
