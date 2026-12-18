// SPDX-License-Identifier: Apache-2.0
// DFlash2 drafter ops that several streams or sessions may run on one card at the same time:
//   onecat_spec_silu_mul_sm70 (chunk maxima in caller scratch) and onecat_spec_paged_gqa_fp16
//   (split-K arrival counters in caller memory). Neither keeps global state, so two streams that
//   run the same shape concurrently must produce exactly the results of a solo run.
//
// 1. SwiGLU beyond the limits of the former global scratch (more than 1024 rows, more than 16384
//    columns, more than 32 chunks per row) is bit-identical to the one-CTA-per-row reference.
// 1b. The SwiGLU picks one of five variants by shape and SM count of the device
//    (dflash2_silu_dispatch.hpp). Shapes directly at and beside every threshold (the last row
//    count the chunked variant takes and the next one, the widths of the register, shared memory
//    and vec8 limits, aligned and unaligned buffers) select the expected variant, every variant
//    that can run the shape is bit-identical to the reference, and all five variants are hit.
// 2. Two streams run the SwiGLU concurrently with different data (different row scales): every
//    launch matches the solo run bit for bit. A scratch shared by both streams (the former global
//    buffer) corrupts the row scales; the shared run is reported as the sensitivity of this check.
// 3. Two streams run the DFlash2 attention concurrently (split-K h1 and g4 shapes, same head groups
//    in both streams): every launch matches the solo run, and the counters are zero again.
// 4. Contracts: short or missing scratch, missing or too few counters and a non-finite or
//    sub-unit row-scale floor are rejected.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "dflash2_silu_reference.cuh"
#include "kernels/common/device_caps.hpp"
#include "kernels/norm_quant/dflash2_silu_dispatch.hpp"
#include "onecat/ops_attention.h"
#include "onecat/ops_norm_quant.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using onecat::sm70::SiluMulVariant;

int g_failures = 0;

#define CHECK(cond, ...)                                              \
  do {                                                                \
    if (!(cond)) {                                                    \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);     \
      std::fprintf(stderr, __VA_ARGS__);                              \
      std::fprintf(stderr, "\n");                                     \
      ++g_failures;                                                   \
    }                                                                 \
  } while (0)

#define CUDA_OK(expr)                                                         \
  do {                                                                        \
    cudaError_t _e = (expr);                                                  \
    if (_e != cudaSuccess) {                                                  \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %s\n", __FILE__, __LINE__,     \
                   #expr, cudaGetErrorString(_e));                            \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

#define ONECAT_OK_OR_EXIT(expr)                                               \
  do {                                                                        \
    OnecatStatus _st = (expr);                                                \
    if (_st != ONECAT_OK) {                                                   \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %d '%s'\n", __FILE__, __LINE__, \
                   #expr, static_cast<int>(_st), onecat_last_error());        \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

constexpr float kGateUpScale = 32.0f;

template <typename T>
T* device_alloc(size_t count) {
  void* p = nullptr;
  CUDA_OK(cudaMalloc(&p, count * sizeof(T)));
  return static_cast<T*>(p);
}

template <typename T>
std::vector<T> download(const T* dev, size_t count) {
  std::vector<T> host(count);
  CUDA_OK(cudaMemcpy(host.data(), dev, count * sizeof(T), cudaMemcpyDeviceToHost));
  return host;
}

// ---------------------------------------------------------------------------------------------
// SwiGLU
// ---------------------------------------------------------------------------------------------

struct SiluBuffers {
  int rows = 0;
  int n_cols = 0;
  half* gate_up = nullptr;  // `misalign_halves` past gate_up_base
  half* out = nullptr;      // `misalign_halves` past out_base
  half* gate_up_base = nullptr;
  half* out_base = nullptr;
  float* scales = nullptr;
  void* scratch = nullptr;
  size_t scratch_bytes = 0;
};

// `magnitude` scales the data so that the row scales of two buffers differ.
// `misalign_halves` > 0 moves gate_up and out off the 16 byte alignment (no vec8 variants).
// `specials` puts infinities, a NaN and the largest half into the first row.
SiluBuffers make_silu(int rows, int n_cols, int slots, float magnitude, uint32_t seed,
                      int misalign_halves = 0, bool specials = false) {
  SiluBuffers b;
  b.rows = rows;
  b.n_cols = n_cols;
  const size_t gu = static_cast<size_t>(rows) * 2 * n_cols;
  std::vector<half> host(gu);
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  for (size_t i = 0; i < gu; ++i) {
    const size_t row = i / (2 * static_cast<size_t>(n_cols));
    host[i] = __float2half(dist(rng) * magnitude * static_cast<float>(1 + row % 5));
  }
  if (specials) {
    host[3] = __float2half(std::numeric_limits<float>::infinity());
    host[n_cols - 1] = __float2half(-std::numeric_limits<float>::infinity());
    host[n_cols + 2] = __float2half(std::numeric_limits<float>::quiet_NaN());
    host[n_cols + 5] = __float2half(65504.0f);
  }
  b.gate_up_base = device_alloc<half>(gu + 8);
  b.gate_up = b.gate_up_base + misalign_halves;
  CUDA_OK(cudaMemcpy(b.gate_up, host.data(), gu * sizeof(half), cudaMemcpyHostToDevice));
  b.out_base = device_alloc<half>(static_cast<size_t>(rows) * n_cols * slots + 8);
  b.out = b.out_base + misalign_halves;
  b.scales = device_alloc<float>(static_cast<size_t>(rows) * slots);
  b.scratch_bytes = onecat_spec_silu_mul_scratch_bytes(rows, n_cols);
  b.scratch = device_alloc<uint8_t>(b.scratch_bytes);
  // The op streams do not order themselves after the legacy default stream the uploads use.
  CUDA_OK(cudaDeviceSynchronize());
  return b;
}

void free_silu(SiluBuffers& b) {
  CUDA_OK(cudaFree(b.gate_up_base));
  CUDA_OK(cudaFree(b.out_base));
  CUDA_OK(cudaFree(b.scales));
  CUDA_OK(cudaFree(b.scratch));
}

OnecatStatus run_silu(const SiluBuffers& b, int slot, void* scratch, size_t scratch_bytes,
                      float min_row_scale, OnecatStream stream) {
  return onecat_spec_silu_mul_sm70(
      b.gate_up, b.out + static_cast<size_t>(slot) * b.rows * b.n_cols,
      b.scales + static_cast<size_t>(slot) * b.rows, scratch, scratch_bytes, b.rows, b.n_cols,
      kGateUpScale, min_row_scale, stream);
}

// Bits of one launch slot: output halves followed by the row scales.
struct SiluBits {
  std::vector<uint16_t> out;
  std::vector<uint32_t> scales;
};

SiluBits silu_bits(const SiluBuffers& b, int slot) {
  SiluBits bits;
  const size_t n = static_cast<size_t>(b.rows) * b.n_cols;
  bits.out.resize(n);
  bits.scales.resize(b.rows);
  CUDA_OK(cudaMemcpy(bits.out.data(), b.out + static_cast<size_t>(slot) * n, n * 2,
                     cudaMemcpyDeviceToHost));
  CUDA_OK(cudaMemcpy(bits.scales.data(), b.scales + static_cast<size_t>(slot) * b.rows,
                     static_cast<size_t>(b.rows) * 4, cudaMemcpyDeviceToHost));
  return bits;
}

size_t count_differences(const SiluBits& a, const SiluBits& b) {
  size_t bad = 0;
  for (size_t i = 0; i < a.out.size(); ++i) bad += (a.out[i] != b.out[i]);
  for (size_t i = 0; i < a.scales.size(); ++i) bad += (a.scales[i] != b.scales[i]);
  return bad;
}

void test_silu_beyond_former_limits(OnecatStream stream) {
  struct Shape {
    const char* name;
    int rows, n_cols;
    float floor;
  };
  const Shape shapes[] = {
      {"2048 rows x 4096 cols", 2048, 4096, 1.0f},
      {"24 rows x 17408 cols", 24, 17408, 1.0f},
      {"8 rows x 40000 cols (40 chunks)", 8, 40000, 2.0f},
  };
  for (const Shape& s : shapes) {
    SiluBuffers b = make_silu(s.rows, s.n_cols, 2, 3.0f, 7u);
    // Slot 0: library; slot 1: reference.
    CHECK(run_silu(b, 0, b.scratch, b.scratch_bytes, s.floor, stream) == ONECAT_OK,
          "silu %s: %s", s.name, onecat_last_error());
    CHECK(dflash2_silu_reference::launch(
              b.gate_up, b.out + static_cast<size_t>(b.rows) * b.n_cols, b.scales + b.rows,
              b.scratch, b.scratch_bytes, b.rows, b.n_cols, kGateUpScale, s.floor,
              stream) == ONECAT_OK,
          "silu reference %s", s.name);
    ONECAT_OK_OR_EXIT(onecat_stream_sync(stream));
    const size_t bad = count_differences(silu_bits(b, 0), silu_bits(b, 1));
    CHECK(bad == 0, "silu %s: %zu bits differ from the one-CTA-per-row reference", s.name, bad);
    std::printf("[silu] %-34s %zu differing bits\n", s.name, bad);
    free_silu(b);
  }
}

// ---- variant switches -------------------------------------------------------------------------

const char* variant_name(SiluMulVariant v) {
  switch (v) {
    case SiluMulVariant::kVec8: return "vec8";
    case SiluMulVariant::kRowRegisters: return "row-registers";
    case SiluMulVariant::kRowSharedVec8: return "row-shared-vec8";
    case SiluMulVariant::kRowReread: return "row-reread";
    case SiluMulVariant::kChunked: return "chunked";
  }
  return "?";
}

constexpr SiluMulVariant kAllVariants[] = {
    SiluMulVariant::kVec8, SiluMulVariant::kRowRegisters, SiluMulVariant::kRowSharedVec8,
    SiluMulVariant::kRowReread, SiluMulVariant::kChunked};

// Runs the library entry and every variant that can run the shape and compares each with the
// reference. Returns the variant the library entry picked (the selector's answer for the device).
SiluMulVariant check_silu_variants(const char* name, int rows, int n_cols, bool aligned,
                                   int sm_count, OnecatStream stream, bool specials = false) {
  constexpr int kMaxVariants = 5;
  // Slot 0: reference, slot 1: library entry, slots 2..: forced variants.
  SiluBuffers b =
      make_silu(rows, n_cols, 2 + kMaxVariants, 3.0f, 19u, aligned ? 0 : 1, specials);
  const size_t out_stride = static_cast<size_t>(b.rows) * b.n_cols;
  CHECK(dflash2_silu_reference::launch(b.gate_up, b.out, b.scales, b.scratch, b.scratch_bytes,
                                       rows, n_cols, kGateUpScale, 1.0f, stream) == ONECAT_OK,
        "silu reference %s", name);
  CHECK(run_silu(b, 1, b.scratch, b.scratch_bytes, 1.0f, stream) == ONECAT_OK, "silu %s: %s",
        name, onecat_last_error());
  const bool vec8_aligned = onecat::sm70::silu_vec8_aligned(b.gate_up, b.out, n_cols);
  CHECK(vec8_aligned == aligned, "silu %s: test buffers have the wrong alignment", name);
  const SiluMulVariant picked =
      onecat::sm70::select_silu_mul_variant(rows, n_cols, sm_count, vec8_aligned);
  std::vector<SiluMulVariant> forced;
  for (const SiluMulVariant v : kAllVariants) {
    if (!onecat::sm70::silu_variant_applies(v, n_cols, vec8_aligned)) continue;
    const int slot = 2 + static_cast<int>(forced.size());
    CHECK(onecat::sm70::dflash2_silu_mul_launch(
              v, b.gate_up, b.out + slot * out_stride, b.scales + static_cast<size_t>(slot) * rows,
              b.scratch, rows, n_cols, kGateUpScale, 1.0f, stream) == ONECAT_OK,
          "silu %s %s: %s", name, variant_name(v), onecat_last_error());
    forced.push_back(v);
  }
  ONECAT_OK_OR_EXIT(onecat_stream_sync(stream));
  const SiluBits reference = silu_bits(b, 0);
  const size_t bad_entry = count_differences(reference, silu_bits(b, 1));
  CHECK(bad_entry == 0, "silu %s (entry picks %s): %zu bits differ from the reference", name,
        variant_name(picked), bad_entry);
  for (size_t i = 0; i < forced.size(); ++i) {
    const size_t bad = count_differences(reference, silu_bits(b, 2 + static_cast<int>(i)));
    CHECK(bad == 0, "silu %s variant %s: %zu bits differ from the reference", name,
          variant_name(forced[i]), bad);
  }
  std::printf("[silu] %-44s %-15s %zu differing bits (%zu variants checked)\n", name,
              variant_name(picked), bad_entry, forced.size());
  free_silu(b);
  return picked;
}

// Largest row count for which the selector picks the chunked variant (0: none up to the limit).
int last_chunked_rows(int n_cols, bool aligned, int sm_count) {
  int last = 0;
  for (int rows = 1; rows <= 4 * sm_count * 8; ++rows) {
    if (onecat::sm70::select_silu_mul_variant(rows, n_cols, sm_count, aligned) ==
        SiluMulVariant::kChunked) {
      last = rows;
    }
  }
  return last;
}

void test_silu_variant_thresholds(OnecatStream stream) {
  int device = 0;
  CUDA_OK(cudaGetDevice(&device));
  const onecat::sm70::DeviceCaps& caps = onecat::sm70::device_caps(device);
  CHECK(caps.valid && caps.sm_count > 0, "device caps of device %d", device);
  const int sm_count = caps.sm_count;
  std::printf("[silu] device %d: %d SMs\n", device, sm_count);
  bool hit[5] = {false, false, false, false, false};
  auto run = [&](const char* label, int rows, int n_cols, bool aligned) {
    char name[96];
    std::snprintf(name, sizeof(name), "%s %dx%d%s", label, rows, n_cols, aligned ? "" : " unaligned");
    const SiluMulVariant v = check_silu_variants(name, rows, n_cols, aligned, sm_count, stream);
    hit[static_cast<int>(v)] = true;
    return v;
  };
  // Width limits: the register limit, the vec8 alignment, the shared memory limit.
  struct Width {
    int n_cols;
    bool aligned;
  };
  const Width widths[] = {
      {onecat::sm70::kSiluRegisterCols, true},       // vec8 limit
      {onecat::sm70::kSiluRegisterCols, false},      // register limit
      {onecat::sm70::kSiluRegisterCols + 8, true},   // above both
      {onecat::sm70::kSiluRegisterCols + 1, false},
      {onecat::sm70::kSiluChunk * 8, true},          // whole chunks
      {onecat::sm70::kSiluSharedMaxCols, true},      // shared memory limit
      {onecat::sm70::kSiluSharedMaxCols + 8, true},  // above it
      {12288, true},                                 // GLM
      {40000, true},
  };
  for (const Width& w : widths) {
    run("width", 8, w.n_cols, w.aligned);
  }
  // Row-count switch of the chunked variant, per rule: the last row count it takes and the next.
  const int rule_cols[] = {onecat::sm70::kSiluChunkedVsSharedVec8.min_cols - 8,
                           onecat::sm70::kSiluChunkedVsSharedVec8.min_cols, 12288,
                           onecat::sm70::kSiluSharedMaxCols,
                           onecat::sm70::kSiluSharedMaxCols + 8, 40000};
  for (const int n_cols : rule_cols) {
    const int last = last_chunked_rows(n_cols, true, sm_count);
    if (last > 0) {
      CHECK(run("last chunked", last, n_cols, true) == SiluMulVariant::kChunked,
            "%d columns: selector disagrees with its own last chunked row count", n_cols);
    }
    CHECK(run("first row variant", last + 1, n_cols, true) != SiluMulVariant::kChunked,
          "%d columns, %d rows: still chunked", n_cols, last + 1);
  }
  const int unaligned_cols[] = {onecat::sm70::kSiluChunkedVsReread.min_cols - 8,
                                onecat::sm70::kSiluChunkedVsReread.min_cols, 4096, 12288, 40000};
  for (const int n_cols : unaligned_cols) {
    const int last = last_chunked_rows(n_cols, false, sm_count);
    if (last > 0) {
      CHECK(run("last chunked", last, n_cols, false) == SiluMulVariant::kChunked,
            "%d columns unaligned: selector disagrees with its own last chunked row count", n_cols);
    }
    CHECK(run("first row variant", last + 1, n_cols, false) != SiluMulVariant::kChunked,
          "%d columns unaligned, %d rows: still chunked", n_cols, last + 1);
  }
  // Rows around the SM count (waves of the row variants).
  for (const int rows : {sm_count - 1, sm_count, sm_count + 1, 2 * sm_count + 1}) {
    run("waves", rows, 12288, true);
    run("waves", rows, 4096, false);
  }
  // Infinities, NaN and the largest half in a row travel the same way through every variant,
  // vec8 included (it takes the row scale from the same function as the others).
  for (const int n_cols : {2000, 12288, 40000}) {
    for (const bool aligned : {true, false}) {
      for (const int rows : {2, 200}) {
        char name[64];
        std::snprintf(name, sizeof(name), "specials %dx%d%s", rows, n_cols,
                      aligned ? "" : " unaligned");
        check_silu_variants(name, rows, n_cols, aligned, sm_count, stream, true);
      }
    }
  }
  run("narrow vec8", 8, 512, true);
  run("narrow regs", 8, 2000, false);
  for (const SiluMulVariant v : kAllVariants) {
    CHECK(hit[static_cast<int>(v)], "variant %s never selected by the threshold shapes",
          variant_name(v));
  }
}

void test_silu_two_streams(OnecatSession sess, OnecatStream stream) {
  constexpr int kRows = 8;  // few rows: the chunked variant, the only one that uses the scratch
  constexpr int kCols = 12288;
  constexpr int kBursts = 8;
  int device = 0;
  CUDA_OK(cudaGetDevice(&device));
  CHECK(onecat::sm70::select_silu_mul_variant(kRows, kCols, onecat::sm70::device_caps(device).sm_count,
                                              true) == SiluMulVariant::kChunked,
        "the two-stream shape must take the chunked variant, or the scratch is not exercised");
  constexpr int kLaunches = 24;  // per stream and burst, no sync in between
  OnecatStream other = nullptr;
  ONECAT_OK_OR_EXIT(onecat_stream_create(sess, 0, &other));
  SiluBuffers a = make_silu(kRows, kCols, kLaunches, 1.5f, 11u);
  SiluBuffers b = make_silu(kRows, kCols, kLaunches, 24.0f, 12u);
  // Solo results of slot 0.
  CHECK(run_silu(a, 0, a.scratch, a.scratch_bytes, 1.0f, stream) == ONECAT_OK, "solo a");
  CHECK(run_silu(b, 0, b.scratch, b.scratch_bytes, 1.0f, stream) == ONECAT_OK, "solo b");
  ONECAT_OK_OR_EXIT(onecat_stream_sync(stream));
  const SiluBits solo_a = silu_bits(a, 0);
  const SiluBits solo_b = silu_bits(b, 0);
  CHECK(solo_a.scales != solo_b.scales, "the two data sets must have different row scales");

  size_t bad_own = 0, bad_shared = 0;
  for (int burst = 0; burst < kBursts; ++burst) {
    // Own scratch per stream: the contract of the op.
    for (int i = 0; i < kLaunches; ++i) {
      CHECK(run_silu(a, i, a.scratch, a.scratch_bytes, 1.0f, stream) == ONECAT_OK, "a %d", i);
      CHECK(run_silu(b, i, b.scratch, b.scratch_bytes, 1.0f, other) == ONECAT_OK, "b %d", i);
    }
    ONECAT_OK_OR_EXIT(onecat_stream_sync(stream));
    ONECAT_OK_OR_EXIT(onecat_stream_sync(other));
    for (int i = 0; i < kLaunches; ++i) {
      bad_own += count_differences(silu_bits(a, i), solo_a);
      bad_own += count_differences(silu_bits(b, i), solo_b);
    }
    // Sensitivity: both streams on the scratch of stream a (what a global buffer amounts to).
    for (int i = 0; i < kLaunches; ++i) {
      CHECK(run_silu(a, i, a.scratch, a.scratch_bytes, 1.0f, stream) == ONECAT_OK, "a %d", i);
      CHECK(run_silu(b, i, a.scratch, a.scratch_bytes, 1.0f, other) == ONECAT_OK, "b %d", i);
    }
    ONECAT_OK_OR_EXIT(onecat_stream_sync(stream));
    ONECAT_OK_OR_EXIT(onecat_stream_sync(other));
    for (int i = 0; i < kLaunches; ++i) {
      bad_shared += count_differences(silu_bits(a, i), solo_a);
      bad_shared += count_differences(silu_bits(b, i), solo_b);
    }
  }
  CHECK(bad_own == 0, "two streams with own scratch: %zu bits differ from the solo runs", bad_own);
  std::printf("[silu] two streams, own scratch: %zu differing bits; shared scratch (sensitivity "
              "of the check): %zu differing bits\n",
              bad_own, bad_shared);
  free_silu(a);
  free_silu(b);
  onecat_stream_destroy(other);
}

void test_silu_contracts(OnecatStream stream) {
  SiluBuffers b = make_silu(8, 12288, 1, 1.0f, 3u);
  CHECK(run_silu(b, 0, b.scratch, b.scratch_bytes, 1.0f, stream) == ONECAT_OK, "valid call");
  CHECK(run_silu(b, 0, b.scratch, b.scratch_bytes - 1, 1.0f, stream) == ONECAT_ERR_INVALID_ARG,
        "short scratch must be rejected");
  CHECK(run_silu(b, 0, nullptr, b.scratch_bytes, 1.0f, stream) == ONECAT_ERR_INVALID_ARG,
        "missing scratch must be rejected");
  const float bad_floors[] = {0.5f, 0.0f, -1.0f, std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::quiet_NaN()};
  for (const float f : bad_floors) {
    CHECK(run_silu(b, 0, b.scratch, b.scratch_bytes, f, stream) == ONECAT_ERR_INVALID_ARG,
          "min_row_scale %g must be rejected", static_cast<double>(f));
  }
  // The floor takes the row scales: a floor of 16 gives scales >= 16.
  CHECK(run_silu(b, 0, b.scratch, b.scratch_bytes, 16.0f, stream) == ONECAT_OK, "floor 16");
  ONECAT_OK_OR_EXIT(onecat_stream_sync(stream));
  for (const uint32_t bits : silu_bits(b, 0).scales) {
    float v;
    std::memcpy(&v, &bits, 4);
    CHECK(v >= 16.0f, "row scale %g below the floor 16", static_cast<double>(v));
  }
  CHECK(onecat_spec_silu_mul_scratch_bytes(0, 4096) == 0, "empty problem needs no scratch");
  free_silu(b);
}

// ---------------------------------------------------------------------------------------------
// DFlash2 attention
// ---------------------------------------------------------------------------------------------

constexpr int kHeadDim = 128;
constexpr int kBlockSize = 16;
constexpr int kQueryRows = 8;

struct AttnShape {
  const char* name;
  int num_seqs, num_q_heads, num_kv_heads, kv_len;
};

struct AttnBuffers {
  AttnShape shape{};
  int max_blocks = 0;
  half* q = nullptr;
  half* k = nullptr;
  half* v = nullptr;
  int32_t* block_table = nullptr;
  int32_t* seq_lens = nullptr;
  half* out = nullptr;  // `slots` launches
  size_t out_halves = 0;
  void* workspace = nullptr;
  size_t workspace_bytes = 64u << 20;
  uint32_t* counters = nullptr;
  int counter_slots = 0;
};

AttnBuffers make_attention(const AttnShape& s, int slots, uint32_t seed) {
  AttnBuffers b;
  b.shape = s;
  b.max_blocks = (s.kv_len + kBlockSize - 1) / kBlockSize;
  const int num_blocks = s.num_seqs * b.max_blocks;
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  const size_t q_halves = static_cast<size_t>(s.num_seqs) * kQueryRows * s.num_q_heads * kHeadDim;
  const size_t kv_halves =
      static_cast<size_t>(num_blocks) * kBlockSize * s.num_kv_heads * kHeadDim;
  std::vector<half> hq(q_halves), hk(kv_halves), hv(kv_halves);
  for (half& x : hq) x = __float2half(dist(rng));
  for (half& x : hk) x = __float2half(dist(rng));
  for (half& x : hv) x = __float2half(dist(rng));
  std::vector<int32_t> table(static_cast<size_t>(s.num_seqs) * b.max_blocks);
  std::vector<int32_t> perm(num_blocks);
  for (int i = 0; i < num_blocks; ++i) perm[i] = i;
  std::shuffle(perm.begin(), perm.end(), rng);
  for (size_t i = 0; i < table.size(); ++i) table[i] = perm[i];
  std::vector<int32_t> lens(s.num_seqs);
  for (int i = 0; i < s.num_seqs; ++i) lens[i] = s.kv_len - 37 * i;
  b.q = device_alloc<half>(q_halves);
  b.k = device_alloc<half>(kv_halves);
  b.v = device_alloc<half>(kv_halves);
  CUDA_OK(cudaMemcpy(b.q, hq.data(), q_halves * 2, cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(b.k, hk.data(), kv_halves * 2, cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(b.v, hv.data(), kv_halves * 2, cudaMemcpyHostToDevice));
  b.block_table = device_alloc<int32_t>(table.size());
  b.seq_lens = device_alloc<int32_t>(lens.size());
  CUDA_OK(cudaMemcpy(b.block_table, table.data(), table.size() * 4, cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(b.seq_lens, lens.data(), lens.size() * 4, cudaMemcpyHostToDevice));
  b.out_halves = q_halves;
  b.out = device_alloc<half>(q_halves * slots);
  b.workspace = device_alloc<uint8_t>(b.workspace_bytes);
  b.counter_slots = s.num_seqs * s.num_q_heads;
  b.counters = device_alloc<uint32_t>(b.counter_slots);
  CUDA_OK(cudaMemset(b.counters, 0, static_cast<size_t>(b.counter_slots) * 4));
  // The op streams do not order themselves after the legacy default stream the uploads use.
  CUDA_OK(cudaDeviceSynchronize());
  return b;
}

void free_attention(AttnBuffers& b) {
  CUDA_OK(cudaFree(b.q));
  CUDA_OK(cudaFree(b.k));
  CUDA_OK(cudaFree(b.v));
  CUDA_OK(cudaFree(b.block_table));
  CUDA_OK(cudaFree(b.seq_lens));
  CUDA_OK(cudaFree(b.out));
  CUDA_OK(cudaFree(b.workspace));
  CUDA_OK(cudaFree(b.counters));
}

OnecatStatus run_attention(const AttnBuffers& b, int slot, OnecatStream stream) {
  OnecatSpecPagedGqaDesc d{};
  d.q = b.q;
  d.k_cache = b.k;
  d.v_cache = b.v;
  d.block_table = b.block_table;
  d.seq_lens = b.seq_lens;
  d.output = b.out + static_cast<size_t>(slot) * b.out_halves;
  d.workspace = b.workspace;
  d.workspace_bytes = b.workspace_bytes;
  d.split_counters = b.counters;
  d.split_counter_slots = b.counter_slots;
  d.num_seqs = b.shape.num_seqs;
  d.max_blocks_per_seq = b.max_blocks;
  d.num_q_heads = b.shape.num_q_heads;
  d.num_kv_heads = b.shape.num_kv_heads;
  d.block_size = kBlockSize;
  d.sliding_window = 0;
  d.softmax_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
  d.is_causal = true;
  return onecat_spec_paged_gqa_fp16(&d, stream);
}

std::vector<uint16_t> attention_bits(const AttnBuffers& b, int slot) {
  std::vector<uint16_t> bits(b.out_halves);
  CUDA_OK(cudaMemcpy(bits.data(), b.out + static_cast<size_t>(slot) * b.out_halves,
                     b.out_halves * 2, cudaMemcpyDeviceToHost));
  return bits;
}

size_t count_differences(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
  size_t bad = 0;
  for (size_t i = 0; i < a.size(); ++i) bad += (a[i] != b[i]);
  return bad;
}

void test_attention_two_streams(OnecatSession sess, OnecatStream stream) {
  // h1 kernel: at most 2 sequences and a KV span up to 16384; g4 kernel otherwise. Both split the
  // KV range over several CTAs per head group, so the arrival counters decide the merge.
  const AttnShape shapes[] = {
      {"h1: 1 seq x 32 heads, 16000 keys", 1, 32, 8, 16000},
      {"g4: 1 seq x 32 heads, 30000 keys", 1, 32, 8, 30000},
      {"g4: 3 seqs x 32 heads, 12000 keys", 3, 32, 8, 12000},
  };
  constexpr int kBursts = 6;
  constexpr int kLaunches = 40;
  OnecatStream other = nullptr;
  ONECAT_OK_OR_EXIT(onecat_stream_create(sess, 0, &other));
  for (const AttnShape& s : shapes) {
    AttnBuffers a = make_attention(s, kLaunches, 21u);
    AttnBuffers b = make_attention(s, kLaunches, 22u);
    CHECK(run_attention(a, 0, stream) == ONECAT_OK, "solo a: %s", onecat_last_error());
    CHECK(run_attention(b, 0, stream) == ONECAT_OK, "solo b: %s", onecat_last_error());
    ONECAT_OK_OR_EXIT(onecat_stream_sync(stream));
    const std::vector<uint16_t> solo_a = attention_bits(a, 0);
    const std::vector<uint16_t> solo_b = attention_bits(b, 0);
    CHECK(count_differences(solo_a, solo_b) != 0, "the two data sets must differ");
    size_t bad = 0;
    for (int burst = 0; burst < kBursts; ++burst) {
      for (int i = 0; i < kLaunches; ++i) {
        CHECK(run_attention(a, i, stream) == ONECAT_OK, "a %d: %s", i, onecat_last_error());
        CHECK(run_attention(b, i, other) == ONECAT_OK, "b %d: %s", i, onecat_last_error());
      }
      ONECAT_OK_OR_EXIT(onecat_stream_sync(stream));
      ONECAT_OK_OR_EXIT(onecat_stream_sync(other));
      for (int i = 0; i < kLaunches; ++i) {
        bad += count_differences(attention_bits(a, i), solo_a);
        bad += count_differences(attention_bits(b, i), solo_b);
      }
    }
    CHECK(bad == 0, "attention %s: %zu halves differ from the solo runs", s.name, bad);
    for (const AttnBuffers* buf : {&a, &b}) {
      const std::vector<uint32_t> counters = download(buf->counters, buf->counter_slots);
      size_t nonzero = 0;
      for (const uint32_t c : counters) nonzero += (c != 0);
      CHECK(nonzero == 0, "attention %s: %zu split counters not restored to zero", s.name,
            nonzero);
    }
    std::printf("[attention] %-34s two streams: %zu differing halves\n", s.name, bad);
    free_attention(a);
    free_attention(b);
  }
  onecat_stream_destroy(other);
}

void test_attention_contracts(OnecatStream stream) {
  AttnBuffers b = make_attention({"contract", 2, 32, 8, 512}, 1, 5u);
  CHECK(run_attention(b, 0, stream) == ONECAT_OK, "valid call: %s", onecat_last_error());
  ONECAT_OK_OR_EXIT(onecat_stream_sync(stream));
  uint32_t* counters = b.counters;
  b.counters = nullptr;
  CHECK(run_attention(b, 0, stream) == ONECAT_ERR_INVALID_ARG, "missing counters must be rejected");
  b.counters = counters;
  b.counter_slots -= 1;
  CHECK(run_attention(b, 0, stream) == ONECAT_ERR_INVALID_ARG,
        "fewer counters than num_seqs * num_q_heads must be rejected");
  b.counter_slots += 1;
  CHECK(run_attention(b, 0, stream) == ONECAT_OK, "valid call again: %s", onecat_last_error());
  ONECAT_OK_OR_EXIT(onecat_stream_sync(stream));
  free_attention(b);

  // A stream without a device (null stream: device -1, like a device past kMaxCapsDevices) has no
  // capabilities to pick the kernel by; it is rejected, not run as Volta.
  const OnecatSpecPagedGqaDesc no_work{};
  CHECK(onecat_spec_paged_gqa_fp16(&no_work, nullptr) == ONECAT_ERR_INVALID_ARG,
        "a stream without a valid device must be rejected");
}

}  // namespace

int main() {
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::printf("[SKIP] No CUDA GPU detected; skipping test_dflash2_concurrency.\n");
    return 0;
  }
  CUDA_OK(cudaSetDevice(0));
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] onecat_session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  cudaDeviceProp prop{};
  CUDA_OK(cudaGetDeviceProperties(&prop, 0));
  std::printf("[device] %s sm_%d%d\n", prop.name, prop.major, prop.minor);
  OnecatStream stream = onecat_session_compute_stream(sess);
  test_silu_beyond_former_limits(stream);
  test_silu_variant_thresholds(stream);
  test_silu_two_streams(sess, stream);
  test_silu_contracts(stream);
  test_attention_two_streams(sess, stream);
  test_attention_contracts(stream);
  onecat_session_destroy(sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "[FAIL] test_dflash2_concurrency: %d failed checks\n", g_failures);
    return 1;
  }
  std::printf("[PASS] test_dflash2_concurrency\n");
  return 0;
}
