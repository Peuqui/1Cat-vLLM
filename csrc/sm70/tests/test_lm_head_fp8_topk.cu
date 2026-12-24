// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// onecat_lm_head_fp8_topk on a card: exact full-vocabulary Top-K of an MXFP8 LM
// head (E4M3 codes, one E8M0 scale byte per 32 K). Every case is checked twice:
//   - values and order against a CPU reference in double precision (a swap is
//     allowed only between scores closer than the FP32 rounding tolerance, no
//     swap at all in the cases with exact ties);
//   - the selection bit for bit against the kernel's own FP32 scores: the same
//     entry scores the vocabulary in windows of 32 rows with top_k = window
//     size, which returns every score, and the Top-K of those scores (score
//     descending, then id ascending) must equal the direct result in every bit.
//
//   T1  Vocabulary tail (n % 64 != 0), 6 rows, top-16, offset ids.
//   T2  20 rows over three CTA row groups, several K slices per warp, top-32;
//       and a hidden size of 4096 (16 K slices per warp), 7 rows.
//   T3  Exact ties: 20 copies of the strongest row spread over the vocabulary
//       and 10 copies of a second one; Top-16 and Top-24 must keep the smallest
//       ids of each tied group, in order.
//   T4  A NaN scale byte (255) makes its row score NaN, which ranks last: the
//       planted strongest row with such a byte never appears.
//   T5  More tiles than any card has resident CTAs (every CTA walks several
//       tiles), 9 rows (a row group of one row), vocabulary tail.
//   T6  Limits: n = 1, top_k = n = 32, top_k = 1, k = 32 (one slice, seven
//       idle warps), m = 8 / 9 / 64, n = 63 / 64 / 65.
//   T7  Non-finite inputs: a +inf activation (scores +inf, -inf and NaN, ties
//       among the +inf rows by id) and a row of NaN activations (every score
//       NaN: the first ids at -inf).
//   T8  Argument checks.
//   T9  Every E8M0 scale byte 0..254 (2^-127 .. 2^127): each vocabulary row
//       carries one byte in all its slices, and every score of every row is
//       finite and matches the reference at the row's own magnitude.
//   Each case prints a hash over the bits of all its vocabulary scores, so two
//   builds of the kernel can be compared score for score.
//   M1-M3  The reference is given a scale table read wrongly (next K slice,
//       next row, a constant byte); the comparison must reject each one, which
//       shows the checks above see a misread scale.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "tests/host_fp8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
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

constexpr int kScaleBlock = 32;  // K per E8M0 scale byte
constexpr int kWindow = 32;      // rows per score window (the largest top_k)
constexpr int kMaxRows = 64;     // the most input rows of one call
constexpr uint8_t kE8m0Nan = 255;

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

Problem make_problem(int m, int n, int k, int top_k, int vocab_offset,
                     uint32_t seed) {
  std::mt19937 rng(seed);
  Problem p{m, n, k, top_k, vocab_offset, {}, {}, {}};
  p.codes.resize(static_cast<size_t>(n) * k);
  for (auto& c : p.codes) c = random_code(rng);
  p.scales.resize(static_cast<size_t>(n) * (k / kScaleBlock));
  for (auto& s : p.scales) {
    s = static_cast<uint8_t>(127 + static_cast<int>(rng() % 9) - 12);
  }
  p.input.resize(static_cast<size_t>(m) * k);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  for (auto& x : p.input) x = __float2half_rn(normal(rng));
  return p;
}

struct Scored {
  double v;
  int32_t id;
};

bool ranks_before(double va, int32_t ia, double vb, int32_t ib) {
  return va > vb || (va == vb && ia < ib);
}

// All rows of input row `r` scored with the scale table `scales`, best first
// (equal scores: smaller id first), plus the magnitude bound sum |x * w| of the
// largest finite row, which scales the FP32 rounding tolerance. A NaN score is
// -inf, the rank the kernel gives it.
std::vector<Scored> reference(const Problem& p,
                              const std::vector<uint8_t>& scales, int r,
                              double* mag) {
  std::vector<Scored> out(static_cast<size_t>(p.n));
  const int scale_cols = p.k / kScaleBlock;
  *mag = 0.0;
  for (int v = 0; v < p.n; ++v) {
    double acc = 0.0, a = 0.0;
    for (int c = 0; c < p.k; ++c) {
      const double w =
          host_fp8::e4m3_to_f64(p.codes[static_cast<size_t>(v) * p.k + c]) *
          host_fp8::e8m0_to_f64(
              scales[static_cast<size_t>(v) * scale_cols + c / kScaleBlock]);
      const double x = __half2float(p.input[static_cast<size_t>(r) * p.k + c]);
      acc += x * w;
      a += std::fabs(x * w);
    }
    out[static_cast<size_t>(v)] = {std::isnan(acc) ? -INFINITY : acc,
                                   p.vocab_offset + v};
    if (std::isfinite(a)) *mag = std::max(*mag, a);
  }
  std::sort(out.begin(), out.end(), [](const Scored& x, const Scored& y) {
    return ranks_before(x.v, x.id, y.v, y.id);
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
  // The session stream is non-blocking and a pageable cudaMemcpy may return
  // before the copy has landed, so a kernel on that stream could read the
  // buffer half written.
  if (host != nullptr &&
      (cudaMemcpy(d, host, bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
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

// A problem on the card, with result and workspace buffers large enough for
// its own top_k and for a score window.
struct OnCard {
  void* x = nullptr;
  void* codes = nullptr;
  void* scales = nullptr;
  void* vals = nullptr;
  void* ids = nullptr;
  void* ws = nullptr;
  size_t ws_bytes = 0;
  bool ok = false;
};

OnCard put_on_card(const Device& dev, const Problem& p) {
  OnCard c;
  const int list = std::max(p.top_k, kWindow);
  c.x = upload(dev, p.input.data(), p.input.size() * sizeof(__half));
  c.codes = upload(dev, p.codes.data(), p.codes.size());
  c.scales = upload(dev, p.scales.data(), p.scales.size());
  c.vals = upload(dev, nullptr, static_cast<size_t>(p.m) * list * 4);
  c.ids = upload(dev, nullptr, static_cast<size_t>(p.m) * list * 4);
  c.ws_bytes =
      onecat_lm_head_fp8_topk_workspace_bytes(std::min(p.m, kMaxRows), list);
  c.ws = upload(dev, nullptr, c.ws_bytes);
  c.ok = c.x && c.codes && c.scales && c.vals && c.ids && c.ws;
  return c;
}

// Runs the op on the vocabulary rows [first, first + n) of `p` and copies the
// `top_k` results per input row back. False (and a failure) when a step fails.
bool run_rows(const Device& dev, const Problem& p, const OnCard& c, int first,
              int n, int top_k, const char* name, KernelResult* out) {
  OnecatLmHeadFp8TopkDesc d{};
  d.input = c.x;
  d.weight_codes =
      static_cast<const uint8_t*>(c.codes) + static_cast<size_t>(first) * p.k;
  d.weight_scales = static_cast<const uint8_t*>(c.scales) +
                    static_cast<size_t>(first) * (p.k / kScaleBlock);
  d.out_vals = static_cast<float*>(c.vals);
  d.out_ids = static_cast<int32_t*>(c.ids);
  d.workspace = c.ws;
  d.workspace_bytes = c.ws_bytes;
  d.m = p.m;
  d.n = n;
  d.k = p.k;
  d.vocab_offset = p.vocab_offset + first;
  d.top_k = top_k;
  if (onecat_lm_head_fp8_topk(&d, dev.stream) != ONECAT_OK ||
      onecat_stream_sync(dev.stream) != ONECAT_OK) {
    EXPECT(false, "%s: launch -> err='%s'", name, onecat_last_error());
    return false;
  }
  const size_t bytes = static_cast<size_t>(p.m) * top_k * 4;
  out->vals.resize(static_cast<size_t>(p.m) * top_k);
  out->ids.resize(out->vals.size());
  const bool copied = cudaMemcpy(out->vals.data(), c.vals, bytes,
                                 cudaMemcpyDeviceToHost) == cudaSuccess &&
                      cudaMemcpy(out->ids.data(), c.ids, bytes,
                                 cudaMemcpyDeviceToHost) == cudaSuccess;
  EXPECT(copied, "%s: copy back", name);
  return copied;
}

// Compares the kernel result with the reference built from `scales` and
// returns the number of violated expectations (printed as failures unless
// `quiet`). `strict`: the id order must equal the reference exactly (exact
// ties); otherwise a swap is allowed only between scores within the FP32
// tolerance.
int check_result(const Problem& p, const std::vector<uint8_t>& scales,
                 const KernelResult& got, const char* name, bool strict,
                 bool quiet) {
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
  double max_err = 0.0, max_rel = 0.0;
  for (int r = 0; r < p.m; ++r) {
    double mag = 0.0;
    const auto ref = reference(p, scales, r, &mag);
    const double tol = 1e-5 * mag;
    std::vector<double> ref_of(static_cast<size_t>(p.n));
    for (const auto& s : ref) {
      ref_of[static_cast<size_t>(s.id - p.vocab_offset)] = s.v;
    }
    std::vector<int32_t> seen;
    for (int j = 0; j < p.top_k; ++j) {
      const int32_t id = got.ids[static_cast<size_t>(r) * p.top_k + j];
      const float v = got.vals[static_cast<size_t>(r) * p.top_k + j];
      const bool in_range = id >= p.vocab_offset && id < p.vocab_offset + p.n;
      expect(in_range, "row %d rank %d: id %d out of range", r, j, id);
      if (!in_range) return violations;
      expect(std::find(seen.begin(), seen.end(), id) == seen.end(),
             "row %d: id %d twice", r, id);
      seen.push_back(id);
      const double own = ref_of[static_cast<size_t>(id - p.vocab_offset)];
      // Equal infinities are equal; their difference is NaN.
      const double err = (v == own) ? 0.0 : std::fabs(v - own);
      expect(err <= tol, "row %d rank %d: id %d value %.9g vs %.9g", r, j, id,
             v, own);
      if (std::isfinite(err)) {
        max_err = std::max(max_err, err);
        if (mag > 0.0) max_rel = std::max(max_rel, err / mag);
      }
      const Scored& want = ref[static_cast<size_t>(j)];
      if (id != want.id) {
        ++swaps;
        expect(!strict && std::fabs(own - want.v) <= tol,
               "row %d rank %d: id %d (%.9g), reference id %d (%.9g)", r, j, id,
               own, want.id, want.v);
      }
    }
  }
  if (!quiet) {
    std::printf(
        "[INFO] %s: m=%d n=%d k=%d top_k=%d max|err|=%.3e "
        "max|err|/sum|x*w|=%.3e near-tie swaps=%d\n",
        name, p.m, p.n, p.k, p.top_k, max_err, max_rel, swaps);
    g_failures += violations;
  }
  return violations;
}

// The selection against the kernel's own scores: every vocabulary row scored in
// windows of kWindow rows (top_k = window size returns each row of the window
// once), the Top-K of those scores taken on the host, compared bit for bit.
// Returns the bits of every score, [m][n]; empty when a step failed.
std::vector<std::vector<uint32_t>> check_selection(const Device& dev,
                                                   const Problem& p,
                                                   const OnCard& c,
                                                   const KernelResult& got,
                                                   const char* name) {
  std::vector<std::vector<Scored>> all(static_cast<size_t>(p.m));
  std::vector<std::vector<uint32_t>> bits(static_cast<size_t>(p.m));
  for (int r = 0; r < p.m; ++r) {
    bits[static_cast<size_t>(r)].resize(static_cast<size_t>(p.n));
  }
  for (int first = 0; first < p.n; first += kWindow) {
    const int rows = std::min(kWindow, p.n - first);
    KernelResult win;
    if (!run_rows(dev, p, c, first, rows, rows, name, &win)) return {};
    for (int r = 0; r < p.m; ++r) {
      std::vector<bool> seen(static_cast<size_t>(rows), false);
      for (int j = 0; j < rows; ++j) {
        const size_t at = static_cast<size_t>(r) * rows + j;
        const int local = win.ids[at] - p.vocab_offset - first;
        const bool fresh =
            local >= 0 && local < rows && !seen[static_cast<size_t>(local)];
        EXPECT(fresh, "%s: window at %d, row %d: id %d missing or twice", name,
               first, r, win.ids[at]);
        if (!fresh) return {};
        seen[static_cast<size_t>(local)] = true;
        all[static_cast<size_t>(r)].push_back({win.vals[at], win.ids[at]});
        std::memcpy(
            &bits[static_cast<size_t>(r)][static_cast<size_t>(first + local)],
            &win.vals[at], 4);
      }
    }
  }
  int mismatches = 0;
  for (int r = 0; r < p.m; ++r) {
    auto& scores = all[static_cast<size_t>(r)];
    std::sort(scores.begin(), scores.end(),
              [](const Scored& x, const Scored& y) {
                return ranks_before(x.v, x.id, y.v, y.id);
              });
    for (int j = 0; j < p.top_k; ++j) {
      const size_t at = static_cast<size_t>(r) * p.top_k + j;
      const Scored& want = scores[static_cast<size_t>(j)];
      uint32_t got_bits = 0;
      std::memcpy(&got_bits, &got.vals[at], 4);
      const bool same = got.ids[at] == want.id &&
                        got_bits ==
                            bits[static_cast<size_t>(r)]
                                [static_cast<size_t>(want.id - p.vocab_offset)];
      if (!same) {
        if (mismatches < 4) {
          EXPECT(false,
                 "%s: row %d rank %d: id %d (%.9g), own scores give id %d "
                 "(%.9g)",
                 name, r, j, got.ids[at], got.vals[at], want.id, want.v);
        }
        ++mismatches;
      }
    }
  }
  if (mismatches > 4) g_failures += mismatches - 4;
  uint32_t hash = 2166136261u;  // FNV-1a over the score bits
  for (const auto& row : bits) {
    for (const uint32_t score : row) {
      for (int byte = 0; byte < 4; ++byte) {
        hash = (hash ^ ((score >> (8 * byte)) & 0xffu)) * 16777619u;
      }
    }
  }
  std::printf(
      "[INFO] %s: selection vs own scores: %d of %d entries differ; "
      "hash of all %d x %d scores %08x\n",
      name, mismatches, p.m * p.top_k, p.m, p.n, hash);
  return bits;
}

// Runs the op on `p` and checks every row against the scales the kernel was
// given and against its own scores.
KernelResult run_and_check(const Device& dev, const Problem& p,
                           const char* name, bool strict) {
  KernelResult got;
  const OnCard c = put_on_card(dev, p);
  EXPECT(c.ok, "%s: device buffers", name);
  if (c.ok && run_rows(dev, p, c, 0, p.n, p.top_k, name, &got)) {
    check_result(p, p.scales, got, name, strict, false);
    check_selection(dev, p, c, got, name);
  }
  return got;
}

// The strongest possible row for input row 0 (largest code with the sign of
// x), copied to `copies` spread-out rows; `scale_shift` halves its scale per
// step.
void plant_copies(Problem& p, int copies, int first, int stride,
                  int scale_shift) {
  std::vector<uint8_t> row(static_cast<size_t>(p.k));
  for (int c = 0; c < p.k; ++c) {
    row[static_cast<size_t>(c)] =
        __half2float(p.input[static_cast<size_t>(c)]) >= 0.0f ? 0x7e : 0xfe;
  }
  const int scale_cols = p.k / kScaleBlock;
  for (int i = 0; i < copies; ++i) {
    const int v = (first + i * stride) % p.n;
    std::copy(row.begin(), row.end(),
              p.codes.begin() + static_cast<long>(v) * p.k);
    for (int s = 0; s < scale_cols; ++s) {
      p.scales[static_cast<size_t>(v) * scale_cols + s] =
          static_cast<uint8_t>(127 - 6 - scale_shift);
    }
  }
}

void test_tail(const Device& dev) {
  run_and_check(dev, make_problem(6, 1000, 256, 16, 4096, 11u), "T1 tail",
                false);
}

void test_row_groups(const Device& dev) {
  run_and_check(dev, make_problem(20, 4224, 512, 32, 0, 23u), "T2 row groups",
                false);
  // 41 K slices: a warp ends inside a group of four slices, seven warps have
  // one slice less than the first.
  run_and_check(dev, make_problem(5, 1500, 1312, 16, 0, 31u),
                "T2 partial slice group", true);
  run_and_check(dev, make_problem(7, 3011, 4096, 16, 0, 29u), "T2 wide K",
                false);
}

void test_ties(const Device& dev) {
  for (int top_k : {16, 24}) {
    Problem p = make_problem(1, 2900, 128, top_k, 0, 37u);
    plant_copies(p, 20, 2899, 131, 0);
    plant_copies(p, 10, 17, 257, 1);
    run_and_check(dev, p, top_k == 16 ? "T3 ties top16" : "T3 ties top24",
                  true);
  }
}

// One of the 20 planted strongest rows carries a NaN scale in its last slice:
// its score is NaN, the kernel ranks it last, so the Top-16 is the 16 smallest
// ids of the other 19 copies.
void test_nan_scale(const Device& dev) {
  Problem p = make_problem(1, 2900, 128, 16, 0, 41u);
  plant_copies(p, 20, 2899, 131, 0);
  const int nan_row = (2899 + 3 * 131) % p.n;
  p.scales[static_cast<size_t>(nan_row) * (p.k / kScaleBlock) +
           (p.k / kScaleBlock) - 1] = kE8m0Nan;
  const KernelResult got = run_and_check(dev, p, "T4 nan scale", true);
  EXPECT(std::find(got.ids.begin(), got.ids.end(), nan_row) == got.ids.end(),
         "T4: NaN-scale row %d returned", nan_row);
}

// 1310 tiles: more than the resident CTAs of the stage on any card, so every
// CTA carries its list across several tiles; the ties sit in different tiles.
void test_persistent_tiles(const Device& dev) {
  Problem p = make_problem(9, 83811, 64, 16, 7, 67u);
  plant_copies(p, 12, 83810, 6977, 0);
  run_and_check(dev, p, "T5 persistent tiles", false);
}

void test_limits(const Device& dev) {
  const struct {
    const char* name;
    int m, n, k, top_k;
  } cases[] = {
      {"T6 n=1", 1, 1, 32, 1},
      {"T6 top_k=n=32", 3, 32, 64, 32},
      {"T6 top_k=1 k=32", 8, 64, 32, 1},
      {"T6 m=9 n=65", 9, 65, 96, 5},
      {"T6 m=64 n=200", 64, 200, 64, 32},
      {"T6 n=63 top_k=32", 1, 63, 32, 32},
  };
  uint32_t seed = 101u;
  for (const auto& c : cases) {
    run_and_check(dev, make_problem(c.m, c.n, c.k, c.top_k, 0, seed++), c.name,
                  false);
  }
}

// Row 0 has one +inf activation: a vocabulary row scores +inf, -inf or NaN by
// the sign of its code in that column (a zero code times inf is NaN), so the
// Top-16 is the 16 smallest ids of the +inf rows. Row 1 is all NaN: every score
// is NaN, ranks as -inf, and the first ids win.
void test_non_finite_inputs(const Device& dev) {
  Problem p = make_problem(2, 700, 96, 16, 0, 71u);
  p.input[40] = __float2half_rn(std::numeric_limits<float>::infinity());
  for (int c = 0; c < p.k; ++c) {
    p.input[static_cast<size_t>(p.k) + c] =
        __float2half_rn(std::numeric_limits<float>::quiet_NaN());
  }
  for (int v = 0; v < p.n; v += 9) {
    p.codes[static_cast<size_t>(v) * p.k + 40] = (v & 1) ? 0x80 : 0x00;
  }
  const KernelResult got = run_and_check(dev, p, "T7 non-finite", true);
  if (got.vals.size() != static_cast<size_t>(p.m) * p.top_k) return;
  for (int j = 0; j < p.top_k; ++j) {
    EXPECT(std::isinf(got.vals[static_cast<size_t>(j)]) &&
               got.vals[static_cast<size_t>(j)] > 0.0f,
           "T7: row 0 rank %d is %.9g, expected +inf", j,
           got.vals[static_cast<size_t>(j)]);
    const size_t at = static_cast<size_t>(p.top_k) + j;
    EXPECT(got.ids[at] == j && std::isinf(got.vals[at]) && got.vals[at] < 0.0f,
           "T7: row 1 rank %d is id %d (%.9g), expected id %d at -inf", j,
           got.ids[at], got.vals[at], j);
  }
}

// Vocabulary row v carries the scale byte v % 255 in all its slices, so the
// rows span 2^-127 .. 2^127; the activations are small enough that the largest
// score stays finite in FP32. The Top-K holds only rows of the largest bytes,
// so every score of every row (from the score windows) is compared with the
// reference at the row's own magnitude; the smallest scales give subnormal
// scores, which round to the FP32 quantum 2^-149.
void test_scale_bytes(const Device& dev) {
  const char* name = "T9 scale bytes";
  Problem p = make_problem(3, 2 * 255, 64, 16, 0, 83u);
  const int cols = p.k / kScaleBlock;
  for (int v = 0; v < p.n; ++v) {
    for (int s = 0; s < cols; ++s) {
      p.scales[static_cast<size_t>(v) * cols + s] =
          static_cast<uint8_t>(v % 255);
    }
  }
  for (auto& x : p.input) x = __float2half_rn(__half2float(x) * 0x1p-13f);
  const OnCard c = put_on_card(dev, p);
  KernelResult got;
  EXPECT(c.ok, "%s: device buffers", name);
  if (!c.ok || !run_rows(dev, p, c, 0, p.n, p.top_k, name, &got)) return;
  check_result(p, p.scales, got, name, false, false);
  const auto bits = check_selection(dev, p, c, got, name);
  if (bits.empty()) return;
  int bad = 0;
  for (int r = 0; r < p.m; ++r) {
    for (int v = 0; v < p.n; ++v) {
      double acc = 0.0, mag = 0.0;
      for (int col = 0; col < p.k; ++col) {
        const double w =
            host_fp8::e4m3_to_f64(p.codes[static_cast<size_t>(v) * p.k + col]) *
            host_fp8::e8m0_to_f64(p.scales[static_cast<size_t>(v) * cols]);
        const double x =
            __half2float(p.input[static_cast<size_t>(r) * p.k + col]);
        acc += x * w;
        mag += std::fabs(x * w);
      }
      float score = 0.0f;
      std::memcpy(&score, &bits[static_cast<size_t>(r)][static_cast<size_t>(v)],
                  4);
      const bool ok = std::isfinite(score) &&
                      std::fabs(score - acc) <= 1e-5 * mag + 0x1p-146;
      if (!ok && bad++ < 4) {
        EXPECT(false, "%s: row %d vocabulary row %d (byte %d): %.9g vs %.9g",
               name, r, v, v % 255, score, acc);
      }
    }
  }
  if (bad > 4) g_failures += bad - 4;
  std::printf("[INFO] %s: %d of %d scores over the bytes 0..254 are off\n",
              name, bad, p.m * p.n);
}

// The scale table as a kernel with a misread scale would see it.
std::vector<uint8_t> next_slice_scales(const Problem& p) {
  const int cols = p.k / kScaleBlock;
  std::vector<uint8_t> out(p.scales.size());
  for (int v = 0; v < p.n; ++v) {
    for (int s = 0; s < cols; ++s) {
      out[static_cast<size_t>(v) * cols + s] =
          p.scales[static_cast<size_t>(v) * cols + (s + 1) % cols];
    }
  }
  return out;
}

std::vector<uint8_t> next_row_scales(const Problem& p) {
  const size_t cols = static_cast<size_t>(p.k / kScaleBlock);
  std::vector<uint8_t> out(p.scales.size());
  for (int v = 0; v < p.n; ++v) {
    std::copy_n(p.scales.begin() + static_cast<long>((v + 1) % p.n) * cols,
                cols, out.begin() + static_cast<long>(v) * cols);
  }
  return out;
}

std::vector<uint8_t> constant_scales(const Problem& p) {
  return std::vector<uint8_t>(p.scales.size(), 127);
}

// The kernel result of an unmodified problem must be rejected by a reference
// that reads the scale table wrongly; the same comparison with the right table
// has to accept it.
void test_mutations(const Device& dev) {
  const Problem p = make_problem(6, 1000, 256, 16, 0, 53u);
  const OnCard c = put_on_card(dev, p);
  KernelResult got;
  EXPECT(c.ok, "M0: device buffers");
  if (!c.ok || !run_rows(dev, p, c, 0, p.n, p.top_k, "M0", &got)) return;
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
    EXPECT(violations > 0, "%s: a misread scale table passed the checks",
           m.name);
    std::printf("[INFO] %s: %d violations (rejected)\n", m.name, violations);
  }
}

void test_args(const Device& dev) {
  // Buffers for 65 rows, and a workspace for 64 rows of 32 candidates: each
  // rejected descriptor below fails one bound only, never the workspace size
  // along with it.
  const Problem p = make_problem(kMaxRows + 1, 64, 64, 4, 0, 5u);
  const OnCard c = put_on_card(dev, p);
  EXPECT(c.ok, "T8: device buffers");
  if (!c.ok) return;
  OnecatLmHeadFp8TopkDesc good{};
  good.input = c.x;
  good.weight_codes = c.codes;
  good.weight_scales = static_cast<const uint8_t*>(c.scales);
  good.out_vals = static_cast<float*>(c.vals);
  good.out_ids = static_cast<int32_t*>(c.ids);
  good.workspace = c.ws;
  good.workspace_bytes = c.ws_bytes;
  good.m = 1;
  good.n = 64;
  good.k = 64;
  good.top_k = 4;
  const auto rejected = [&](const OnecatLmHeadFp8TopkDesc& d) {
    return onecat_lm_head_fp8_topk(&d, dev.stream) == ONECAT_ERR_INVALID_ARG;
  };
  EXPECT(onecat_lm_head_fp8_topk(&good, dev.stream) == ONECAT_OK &&
             onecat_stream_sync(dev.stream) == ONECAT_OK,
         "T8: the valid descriptor is rejected: %s", onecat_last_error());
  EXPECT(onecat_lm_head_fp8_topk(nullptr, dev.stream) == ONECAT_ERR_INVALID_ARG,
         "T8: null descriptor accepted");
  OnecatLmHeadFp8TopkDesc d = good;
  d.m = 65;
  EXPECT(rejected(d), "T8: m = 65 accepted");
  d = good;
  d.m = 0;
  EXPECT(rejected(d), "T8: m = 0 accepted");
  d = good;
  d.top_k = 33;
  EXPECT(rejected(d), "T8: top_k = 33 accepted");
  d = good;
  d.n = 3;
  EXPECT(rejected(d), "T8: top_k above n accepted");
  d = good;
  d.k = 48;
  EXPECT(rejected(d), "T8: k = 48 accepted");
  d = good;
  d.workspace_bytes = onecat_lm_head_fp8_topk_workspace_bytes(1, 4) - 1;
  EXPECT(rejected(d), "T8: short workspace accepted");
  d = good;
  d.input = static_cast<const uint8_t*>(c.x) + 2;
  EXPECT(rejected(d), "T8: misaligned input accepted");
  d = good;
  d.weight_codes = static_cast<const uint8_t*>(c.codes) + 8;
  EXPECT(rejected(d), "T8: misaligned codes accepted");
  d = good;
  d.weight_scales = nullptr;
  EXPECT(rejected(d), "T8: null scales accepted");
  EXPECT(onecat_lm_head_fp8_topk_workspace_bytes(kMaxRows, kWindow) > 0,
         "T8: no workspace size for the largest call");
  EXPECT(onecat_lm_head_fp8_topk_workspace_bytes(kMaxRows + 1, 4) == 0 &&
             onecat_lm_head_fp8_topk_workspace_bytes(0, 4) == 0 &&
             onecat_lm_head_fp8_topk_workspace_bytes(1, kWindow + 1) == 0 &&
             onecat_lm_head_fp8_topk_workspace_bytes(1, 0) == 0,
         "T8: a workspace size for a call outside the limits");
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
  test_persistent_tiles(dev);
  test_limits(dev);
  test_non_finite_inputs(dev);
  test_scale_bytes(dev);
  test_mutations(dev);
  test_args(dev);
  onecat_stream_destroy(dev.stream);
  onecat_session_destroy(dev.sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "[FAIL] test_lm_head_fp8_topk: %d failures\n",
                 g_failures);
    return 1;
  }
  std::printf("[PASS] test_lm_head_fp8_topk\n");
  return 0;
}
