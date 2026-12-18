// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — onecat_lm_head_fp8_topk tests (SM70/SM75 real silicon): exact full-vocabulary
// Top-K of an MXFP8 (MX32: E4M3 codes, one E8M0 scale byte per 32 K) LM head against a CPU
// reference in double precision.
//
//   T1  Vocabulary tail (n % 64 != 0), 6 rows, top-16, offset ids.
//   T2  20 rows over three CTA row groups, wider K (several slices per warp), top-32.
//   T3  Exact ties: 20 copies of the strongest row spread over the vocabulary and 10 copies of a
//       second one; Top-16 and Top-24 must keep the smallest ids of each tied group, in order.
//   T4  A NaN scale byte (255) makes its row score NaN, which ranks last: the planted strongest
//       row with such a byte never appears.
//   T5  Argument checks: rows over 64, short workspace, misaligned input.
//   M1-M3  Mutations: the same kernel output is compared with a reference whose scale table is
//       read wrongly (next K slice, next row, a constant byte). The comparison must reject each
//       one, which shows the checks of T1-T4 see a misread scale.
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

// OCP E8M0: 2^(b - 127), 0 is the subnormal 2^-127 and 255 is NaN.
double e8m0(uint8_t b) {
  if (b == 255) return std::nan("");
  return b == 0 ? std::ldexp(1.0, -127) : std::ldexp(1.0, static_cast<int>(b) - 127);
}

constexpr int kScaleBlock = 32;  // K per E8M0 scale byte
constexpr uint8_t kE8m0Nan = 255;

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
  int m, n, k, top_k, vocab_offset;
  std::vector<uint8_t> codes;   // [n, k]
  std::vector<uint8_t> scales;  // [n, k / 32] E8M0, what the kernel reads
  std::vector<__half> input;    // [m, k]
};

Problem make_problem(int m, int n, int k, int top_k, int vocab_offset, uint32_t seed) {
  std::mt19937 rng(seed);
  Problem p{m, n, k, top_k, vocab_offset, {}, {}, {}};
  p.codes.resize(static_cast<size_t>(n) * k);
  for (auto& c : p.codes) c = random_code(rng);
  p.scales.resize(static_cast<size_t>(n) * (k / kScaleBlock));
  for (auto& s : p.scales) s = static_cast<uint8_t>(127 + static_cast<int>(rng() % 9) - 12);
  p.input.resize(static_cast<size_t>(m) * k);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  for (auto& x : p.input) x = __float2half_rn(normal(rng));
  return p;
}

struct Scored {
  double v;
  int32_t id;
};

// All rows of input row `r` scored with the scale table `scales`, best first (equal scores:
// smaller id first), plus the magnitude bound sum |x * w| of the largest row, which scales the
// FP32 rounding tolerance. A row with a NaN scale scores -inf, the rank the kernel gives it.
std::vector<Scored> reference(const Problem& p, const std::vector<uint8_t>& scales, int r,
                              double* mag) {
  std::vector<Scored> out(static_cast<size_t>(p.n));
  const int scale_cols = p.k / kScaleBlock;
  *mag = 0.0;
  for (int v = 0; v < p.n; ++v) {
    double acc = 0.0, a = 0.0;
    for (int c = 0; c < p.k; ++c) {
      const double w = e4m3(p.codes[static_cast<size_t>(v) * p.k + c]) *
                       e8m0(scales[static_cast<size_t>(v) * scale_cols + c / kScaleBlock]);
      const double x = __half2float(p.input[static_cast<size_t>(r) * p.k + c]);
      acc += x * w;
      a += std::fabs(x * w);
    }
    out[static_cast<size_t>(v)] = {std::isnan(acc) ? -INFINITY : acc, p.vocab_offset + v};
    if (!std::isnan(a)) *mag = std::max(*mag, a);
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

// Top-K of the kernel for every input row: [m, top_k] scores and ids.
struct KernelResult {
  std::vector<float> vals;
  std::vector<int32_t> ids;
};

// Uploads `p`, runs the op and copies the result back. False (and a failure) when a step fails.
bool run_kernel(const Device& dev, const Problem& p, const char* name, KernelResult* out) {
  void* d_x = upload(dev, p.input.data(), p.input.size() * sizeof(__half));
  void* d_w = upload(dev, p.codes.data(), p.codes.size());
  void* d_s = upload(dev, p.scales.data(), p.scales.size());
  const size_t out_bytes = static_cast<size_t>(p.m) * p.top_k * 4;
  void* d_v = upload(dev, nullptr, out_bytes);
  void* d_i = upload(dev, nullptr, out_bytes);
  const size_t ws_bytes = onecat_lm_head_fp8_topk_workspace_bytes(p.m, p.top_k);
  void* d_ws = upload(dev, nullptr, ws_bytes);
  EXPECT(d_x && d_w && d_s && d_v && d_i && d_ws, "%s: device buffers", name);
  if (!(d_x && d_w && d_s && d_v && d_i && d_ws)) return false;

  OnecatLmHeadFp8TopkDesc d{};
  d.input = d_x;
  d.weight_codes = d_w;
  d.weight_scales = static_cast<const uint8_t*>(d_s);
  d.out_vals = static_cast<float*>(d_v);
  d.out_ids = static_cast<int32_t*>(d_i);
  d.workspace = d_ws;
  d.workspace_bytes = ws_bytes;
  d.m = p.m;
  d.n = p.n;
  d.k = p.k;
  d.vocab_offset = p.vocab_offset;
  d.top_k = p.top_k;
  if (onecat_lm_head_fp8_topk(&d, dev.stream) != ONECAT_OK ||
      onecat_stream_sync(dev.stream) != ONECAT_OK) {
    EXPECT(false, "%s: launch -> err='%s'", name, onecat_last_error());
    return false;
  }
  out->vals.resize(static_cast<size_t>(p.m) * p.top_k);
  out->ids.resize(out->vals.size());
  const bool copied = cudaMemcpy(out->vals.data(), d_v, out_bytes, cudaMemcpyDeviceToHost) ==
                          cudaSuccess &&
                      cudaMemcpy(out->ids.data(), d_i, out_bytes, cudaMemcpyDeviceToHost) ==
                          cudaSuccess;
  EXPECT(copied, "%s: copy back", name);
  return copied;
}

// Compares the kernel result with the reference built from `scales` and returns the number of
// violated expectations (printed as failures unless `quiet`). `strict`: the id order must equal
// the reference exactly (exact ties); otherwise a swap is allowed only between scores within the
// FP32 tolerance.
int check_result(const Problem& p, const std::vector<uint8_t>& scales, const KernelResult& got,
                 const char* name, bool strict, bool quiet) {
  int violations = 0;
  const auto expect = [&](bool ok, const char* fmt, auto... args) {
    if (ok) return;
    ++violations;
    if (!quiet) {
      std::fprintf(stderr, "[FAIL] %s: ", name);
      std::fprintf(stderr, fmt, args...);
      std::fprintf(stderr, "\n");
    }
  };
  int swaps = 0;
  double max_err = 0.0;
  for (int r = 0; r < p.m; ++r) {
    double mag = 0.0;
    const auto ref = reference(p, scales, r, &mag);
    const double tol = 1e-5 * mag;
    std::vector<double> ref_of(static_cast<size_t>(p.n));
    for (const auto& s : ref) ref_of[static_cast<size_t>(s.id - p.vocab_offset)] = s.v;
    std::vector<int32_t> seen;
    for (int j = 0; j < p.top_k; ++j) {
      const int32_t id = got.ids[static_cast<size_t>(r) * p.top_k + j];
      const float v = got.vals[static_cast<size_t>(r) * p.top_k + j];
      const bool in_range = id >= p.vocab_offset && id < p.vocab_offset + p.n;
      expect(in_range, "row %d rank %d: id %d out of range", r, j, id);
      if (!in_range) return violations;
      expect(std::find(seen.begin(), seen.end(), id) == seen.end(), "row %d: id %d twice", r, id);
      seen.push_back(id);
      const double own = ref_of[static_cast<size_t>(id - p.vocab_offset)];
      const bool value_ok = std::fabs(v - own) <= tol;
      max_err = std::max(max_err, std::fabs(v - own));
      expect(value_ok, "row %d rank %d: id %d value %.9g vs %.9g", r, j, id, v, own);
      if (id != ref[static_cast<size_t>(j)].id) {
        ++swaps;
        expect(!strict && std::fabs(own - ref[static_cast<size_t>(j)].v) <= tol,
               "row %d rank %d: id %d (%.9g), reference id %d (%.9g)", r, j, id, own,
               ref[static_cast<size_t>(j)].id, ref[static_cast<size_t>(j)].v);
      }
    }
  }
  if (!quiet) {
    std::printf("[INFO] %s: m=%d n=%d k=%d top_k=%d max|err|=%.3e near-tie swaps=%d\n", name,
                p.m, p.n, p.k, p.top_k, max_err, swaps);
    g_failures += violations;
  }
  return violations;
}

// Runs the op on `p` and checks every row against the scales the kernel was given.
KernelResult run_and_check(const Device& dev, const Problem& p, const char* name, bool strict) {
  KernelResult got;
  if (run_kernel(dev, p, name, &got)) check_result(p, p.scales, got, name, strict, false);
  return got;
}

// The strongest possible row for input row 0 (largest code with the sign of x), copied to
// `copies` spread-out rows; `scale_shift` halves its scale per step.
void plant_copies(Problem& p, int copies, int first, int stride, int scale_shift) {
  std::vector<uint8_t> row(static_cast<size_t>(p.k));
  for (int c = 0; c < p.k; ++c) {
    row[static_cast<size_t>(c)] = __half2float(p.input[static_cast<size_t>(c)]) >= 0.0f ? 0x7e : 0xfe;
  }
  const int scale_cols = p.k / kScaleBlock;
  for (int i = 0; i < copies; ++i) {
    const int v = (first + i * stride) % p.n;
    std::copy(row.begin(), row.end(), p.codes.begin() + static_cast<long>(v) * p.k);
    for (int s = 0; s < scale_cols; ++s) {
      p.scales[static_cast<size_t>(v) * scale_cols + s] =
          static_cast<uint8_t>(127 - 6 - scale_shift);
    }
  }
}

void test_tail(const Device& dev) {
  run_and_check(dev, make_problem(6, 1000, 256, 16, 4096, 11u), "T1 tail", false);
}

void test_row_groups(const Device& dev) {
  run_and_check(dev, make_problem(20, 4224, 512, 32, 0, 23u), "T2 row groups", false);
}

void test_ties(const Device& dev) {
  for (int top_k : {16, 24}) {
    Problem p = make_problem(1, 2900, 128, top_k, 0, 37u);
    plant_copies(p, 20, 2899, 131, 0);
    plant_copies(p, 10, 17, 257, 1);
    run_and_check(dev, p, top_k == 16 ? "T3 ties top16" : "T3 ties top24", true);
  }
}

// One of the 20 planted strongest rows carries a NaN scale in its last slice: its score is NaN,
// the kernel ranks it last, so the Top-16 is the 16 smallest ids of the other 19 copies.
void test_nan_scale(const Device& dev) {
  Problem p = make_problem(1, 2900, 128, 16, 0, 41u);
  plant_copies(p, 20, 2899, 131, 0);
  const int nan_row = (2899 + 3 * 131) % p.n;
  p.scales[static_cast<size_t>(nan_row) * (p.k / kScaleBlock) + (p.k / kScaleBlock) - 1] = kE8m0Nan;
  const KernelResult got = run_and_check(dev, p, "T4 nan scale", true);
  EXPECT(std::find(got.ids.begin(), got.ids.end(), nan_row) == got.ids.end(),
         "T4: NaN-scale row %d returned", nan_row);
}

// The scale table as a kernel with a misread scale would see it.
std::vector<uint8_t> next_slice_scales(const Problem& p) {
  const int cols = p.k / kScaleBlock;
  std::vector<uint8_t> out(p.scales.size());
  for (int v = 0; v < p.n; ++v) {
    for (int s = 0; s < cols; ++s) {
      out[static_cast<size_t>(v) * cols + s] = p.scales[static_cast<size_t>(v) * cols + (s + 1) % cols];
    }
  }
  return out;
}

std::vector<uint8_t> next_row_scales(const Problem& p) {
  const size_t cols = static_cast<size_t>(p.k / kScaleBlock);
  std::vector<uint8_t> out(p.scales.size());
  for (int v = 0; v < p.n; ++v) {
    std::copy_n(p.scales.begin() + static_cast<long>((v + 1) % p.n) * cols, cols,
                out.begin() + static_cast<long>(v) * cols);
  }
  return out;
}

std::vector<uint8_t> constant_scales(const Problem& p) {
  return std::vector<uint8_t>(p.scales.size(), 127);
}

// The kernel result of an unmodified problem must be rejected by a reference that reads the scale
// table wrongly in `how`; the same comparison with the right table has to accept it.
void test_mutations(const Device& dev) {
  const Problem p = make_problem(6, 1000, 256, 16, 0, 53u);
  KernelResult got;
  if (!run_kernel(dev, p, "M0", &got)) return;
  EXPECT(check_result(p, p.scales, got, "M0 control", false, true) == 0,
         "M0: the right scale table is rejected");
  const struct {
    const char* name;
    std::vector<uint8_t> scales;
  } mutations[] = {{"M1 next K slice", next_slice_scales(p)},
                   {"M2 next row", next_row_scales(p)},
                   {"M3 constant byte", constant_scales(p)}};
  for (const auto& m : mutations) {
    const int violations = check_result(p, m.scales, got, m.name, false, true);
    EXPECT(violations > 0, "%s: a misread scale table passed the checks", m.name);
    std::printf("[INFO] %s: %d violations (rejected)\n", m.name, violations);
  }
}

void test_args(const Device& dev) {
  Problem p = make_problem(1, 64, 64, 4, 0, 5u);
  void* d_x = upload(dev, p.input.data(), p.input.size() * sizeof(__half));
  void* d_w = upload(dev, p.codes.data(), p.codes.size());
  void* d_s = upload(dev, p.scales.data(), p.scales.size());
  void* d_out = upload(dev, nullptr, 4096);
  const size_t ws_bytes = onecat_lm_head_fp8_topk_workspace_bytes(65, 4);
  void* d_ws = upload(dev, nullptr, ws_bytes);
  OnecatLmHeadFp8TopkDesc d{};
  d.input = d_x;
  d.weight_codes = d_w;
  d.weight_scales = static_cast<const uint8_t*>(d_s);
  d.out_vals = static_cast<float*>(d_out);
  d.out_ids = static_cast<int32_t*>(d_out) + 512;
  d.workspace = d_ws;
  d.workspace_bytes = ws_bytes;
  d.m = 65;
  d.n = 64;
  d.k = 64;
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
  test_tail(dev);
  test_row_groups(dev);
  test_ties(dev);
  test_nan_scale(dev);
  test_mutations(dev);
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
