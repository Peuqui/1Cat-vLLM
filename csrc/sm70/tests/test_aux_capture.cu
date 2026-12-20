// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — `onecat_tensor_aux_capture_fp16` tests (SM70/SM75 real silicon).
//
// The kernel writes the mean of the four mHC streams of a token row, times a scale, as one FP16
// row of a strided output. Output bytes must equal the host reference exactly (same operation
// order, round to nearest even):
//
//   T1  GLM tap layout: hidden 4096, contiguous rows, scale 1, odd row counts, values up to the
//       FP16 edge
//   T2  DSpark layout: hidden 5120, three taps per output row at a column offset, scale 2^-6,
//       gathered source rows with skipped (negative) entries; everything else stays untouched
//   T3  argument checks (alignment, row overrun, null pointers, empty count)
//
// `test_aux_capture --bench` prints the per-launch time at decode and prefill row counts.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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
      std::exit(1);                                                    \
    }                                                                  \
  } while (0)

struct Ctx {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
};

struct DevBuf {
  OnecatSession sess;
  void* ptr = nullptr;
  DevBuf(OnecatSession s, size_t nbytes) : sess(s) {
    MUST_OK(onecat_vram_alloc(sess, nbytes, &ptr));
  }
  ~DevBuf() { onecat_vram_free(sess, ptr); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

template <typename T>
void upload(const Ctx& c, void* dst, const std::vector<T>& src) {
  MUST_OK(onecat_memcpy_h2d_async(dst, src.data(), src.size() * sizeof(T),
                                  c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
}

template <typename T>
std::vector<T> download(const Ctx& c, const void* src, size_t count) {
  std::vector<T> out(count);
  MUST_OK(onecat_memcpy_d2h_async(out.data(), src, count * sizeof(T), c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
  return out;
}

struct Rng {
  uint64_t s;
  float next(float amplitude) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    const uint32_t bits = static_cast<uint32_t>(s >> 40);
    return (static_cast<float>(bits) / 8388608.0f - 1.0f) * amplitude;
  }
};

// The kernel's arithmetic: left-to-right sum of the four streams, times (0.25 * scale).
uint16_t reference_half(const float* streams, int hidden, int d, float scale) {
  const float sum = ((streams[d] + streams[hidden + d]) + streams[2 * hidden + d]) +
                    streams[3 * hidden + d];
  const __half h = __float2half_rn(sum * (0.25f * scale));
  uint16_t bits;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

std::vector<float> random_streams(int rows, int hidden, float amplitude, uint64_t seed) {
  Rng rng{seed};
  std::vector<float> v(static_cast<size_t>(rows) * 4 * hidden);
  for (float& x : v) x = rng.next(amplitude);
  return v;
}

constexpr uint16_t kSentinel = 0x7bad;

void launch(const Ctx& c, const OnecatAuxCaptureDesc& desc) {
  MUST_OK(onecat_tensor_aux_capture_fp16(&desc, c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
}

void test_glm_layout(const Ctx& c) {
  constexpr int kHidden = 4096;
  // Stream values up to +-20000: the means stay inside FP16.
  for (int rows : {1, 7, 37, 1024}) {
    std::vector<float> streams = random_streams(rows, kHidden, 20000.0f, 11 + rows);
    DevBuf d_streams(c.sess, streams.size() * 4);
    upload(c, d_streams.ptr, streams);
    const size_t out_elems = static_cast<size_t>(rows) * kHidden;
    DevBuf d_out(c.sess, out_elems * 2);
    upload(c, d_out.ptr, std::vector<uint16_t>(out_elems, kSentinel));

    OnecatAuxCaptureDesc desc{};
    desc.hidden_fp32 = static_cast<const float*>(d_streams.ptr);
    desc.out_fp16 = d_out.ptr;
    desc.count = rows;
    desc.hidden_size = kHidden;
    desc.out_row_stride = kHidden;
    desc.out_col_offset = 0;
    desc.scale = 1.0f;
    launch(c, desc);

    const auto got = download<uint16_t>(c, d_out.ptr, out_elems);
    size_t bad = 0;
    for (int r = 0; r < rows; ++r) {
      for (int d = 0; d < kHidden; ++d) {
        const uint16_t want =
            reference_half(streams.data() + static_cast<size_t>(r) * 4 * kHidden, kHidden, d, 1.0f);
        if (got[static_cast<size_t>(r) * kHidden + d] != want) ++bad;
      }
    }
    EXPECT(bad == 0, "T1 rows=%d: %zu of %zu FP16 values differ", rows, bad, out_elems);
  }
}

void test_dspark_layout(const Ctx& c) {
  constexpr int kHidden = 5120;
  constexpr int kTaps = 3;
  constexpr int kSourceRows = 40;
  constexpr int kCount = 9;
  const std::vector<int32_t> src_idx = {5, 39, -1, 0, 17, -1, 38, 2, 21};
  const float scale = 0.015625f;
  std::vector<float> streams = random_streams(kSourceRows, kHidden, 2000.0f, 99);
  DevBuf d_streams(c.sess, streams.size() * 4);
  upload(c, d_streams.ptr, streams);
  DevBuf d_idx(c.sess, src_idx.size() * 4);
  upload(c, d_idx.ptr, src_idx);
  const size_t out_elems = static_cast<size_t>(kCount) * kTaps * kHidden;
  DevBuf d_out(c.sess, out_elems * 2);

  for (int tap = 0; tap < kTaps; ++tap) {
    upload(c, d_out.ptr, std::vector<uint16_t>(out_elems, kSentinel));
    OnecatAuxCaptureDesc desc{};
    desc.hidden_fp32 = static_cast<const float*>(d_streams.ptr);
    desc.src_tok_indices = static_cast<const int32_t*>(d_idx.ptr);
    desc.out_fp16 = d_out.ptr;
    desc.count = kCount;
    desc.hidden_size = kHidden;
    desc.out_row_stride = kTaps * kHidden;
    desc.out_col_offset = tap * kHidden;
    desc.scale = scale;
    launch(c, desc);

    const auto got = download<uint16_t>(c, d_out.ptr, out_elems);
    size_t bad = 0;
    for (int r = 0; r < kCount; ++r) {
      for (int col = 0; col < kTaps * kHidden; ++col) {
        const bool written = col / kHidden == tap && src_idx[r] >= 0;
        uint16_t want = kSentinel;
        if (written) {
          want = reference_half(streams.data() + static_cast<size_t>(src_idx[r]) * 4 * kHidden,
                                kHidden, col - tap * kHidden, scale);
        }
        if (got[static_cast<size_t>(r) * kTaps * kHidden + col] != want) ++bad;
      }
    }
    EXPECT(bad == 0, "T2 tap=%d: %zu values differ from the reference or touched a foreign column", tap, bad);
  }
}

void test_argument_checks(const Ctx& c) {
  DevBuf d_streams(c.sess, 4 * 4096 * 4);
  DevBuf d_out(c.sess, 4096 * 2);
  OnecatAuxCaptureDesc ok{};
  ok.hidden_fp32 = static_cast<const float*>(d_streams.ptr);
  ok.out_fp16 = d_out.ptr;
  ok.count = 1;
  ok.hidden_size = 4096;
  ok.out_row_stride = 4096;
  ok.scale = 1.0f;
  EXPECT(onecat_tensor_aux_capture_fp16(&ok, c.stream) == ONECAT_OK, "valid desc rejected");
  MUST_OK(onecat_stream_sync(c.stream));

  auto rejects = [&](const char* what, OnecatAuxCaptureDesc d) {
    EXPECT(onecat_tensor_aux_capture_fp16(&d, c.stream) == ONECAT_ERR_INVALID_ARG,
           "T3 %s accepted", what);
  };
  OnecatAuxCaptureDesc d = ok;
  d.hidden_size = 4094;
  rejects("hidden not a multiple of 4", d);
  d = ok;
  d.out_row_stride = 4098;
  rejects("row stride not a multiple of 4", d);
  d = ok;
  d.out_row_stride = 8192;
  d.out_col_offset = 2;
  rejects("column offset not a multiple of 4", d);
  d = ok;
  d.out_row_stride = 8192;
  d.out_col_offset = 4100;
  rejects("row overrun", d);
  d = ok;
  d.out_row_stride = 2048;
  rejects("stride below hidden", d);
  d = ok;
  d.hidden_fp32 = nullptr;
  rejects("null streams", d);
  d = ok;
  d.out_fp16 = nullptr;
  rejects("null output", d);
  for (float scale : {0.0f, -1.0f, std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN()}) {
    d = ok;
    d.scale = scale;
    rejects("scale that is not a finite positive number", d);
  }
  d = ok;
  d.count = 0;
  d.hidden_fp32 = nullptr;
  EXPECT(onecat_tensor_aux_capture_fp16(&d, c.stream) == ONECAT_OK, "empty count is not a no-op");
  EXPECT(onecat_tensor_aux_capture_fp16(nullptr, c.stream) == ONECAT_ERR_INVALID_ARG,
         "null desc accepted");
}

// Back-to-back launches on the compute stream: at decode row counts this is launch bound.
void bench(const Ctx& c) {
  constexpr int kHidden = 4096;
  constexpr int kLaunches = 200;
  for (int rows : {1, 7, 8, 64, 1024}) {
    DevBuf d_streams(c.sess, static_cast<size_t>(rows) * 4 * kHidden * 4);
    DevBuf d_out(c.sess, static_cast<size_t>(rows) * kHidden * 2);
    MUST_OK(onecat_memset_async(d_streams.ptr, 0, static_cast<size_t>(rows) * 4 * kHidden * 4, c.stream));
    OnecatAuxCaptureDesc desc{};
    desc.hidden_fp32 = static_cast<const float*>(d_streams.ptr);
    desc.out_fp16 = d_out.ptr;
    desc.count = rows;
    desc.hidden_size = kHidden;
    desc.out_row_stride = kHidden;
    desc.scale = 1.0f;
    for (int i = 0; i < 10; ++i) MUST_OK(onecat_tensor_aux_capture_fp16(&desc, c.stream));
    MUST_OK(onecat_stream_sync(c.stream));
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventRecord(t0, nullptr);
    for (int i = 0; i < kLaunches; ++i) MUST_OK(onecat_tensor_aux_capture_fp16(&desc, c.stream));
    MUST_OK(onecat_stream_sync(c.stream));
    cudaEventRecord(t1, nullptr);
    cudaEventSynchronize(t1);
    float ms = 0;
    cudaEventElapsedTime(&ms, t0, t1);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    const double us = 1000.0 * ms / kLaunches;
    const double gbs = (static_cast<double>(rows) * 4 * kHidden * 4 + static_cast<double>(rows) * kHidden * 2) / (us * 1e3);
    std::printf("[bench] rows=%-5d %8.2f us/launch  %7.1f GB/s\n", rows, us, gbs);
  }
}

}  // namespace

int main(int argc, char** argv) {
  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) != ONECAT_OK) {
    std::fprintf(stderr, "no CUDA device: %s\n", onecat_last_error());
    return 1;
  }
  std::printf("Device 0: %s (SM%d%d)\n", info.name, info.sm_major, info.sm_minor);
  Ctx c;
  if (onecat_session_create(0, &c.sess) != ONECAT_OK) {
    std::fprintf(stderr, "session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  c.stream = onecat_session_compute_stream(c.sess);
  if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
    bench(c);
    return 0;
  }
  test_glm_layout(c);
  test_dspark_layout(c);
  test_argument_checks(c);
  if (g_failures != 0) {
    std::fprintf(stderr, "test_aux_capture: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_aux_capture: OK\n");
  return 0;
}
