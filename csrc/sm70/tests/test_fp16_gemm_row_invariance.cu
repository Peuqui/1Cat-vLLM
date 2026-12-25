// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — onecat_gemm_fp16: a row of a call has the same bits at any number of rows
// (SM70/SM75 real silicon).
//
// The prefix cache reuses what an earlier prefill chunk computed for a token, so the result of a
// row must not depend on how many rows share its call, nor on where in the call the row stands.
// Each shape is run once with kReferenceRows rows; the calls of fewer rows over the same
// activations, and a call that starts kShiftRows rows into them, are compared with the rows of
// that reference byte for byte.
//  - Calls of nine and more rows must agree wherever the route promises it: the tensor-core GEMM
//    (fp16_tc_decode_served), whose schedules differ with the rows of a call but not its sums, and
//    cuBLASLt with the batch-invariant algo (FP16 output, N and K multiples of 8, outside the
//    tiny-N kernels, which test_prefix_numerics judges with their one-ulp tolerance).
//  - A call of eight rows must agree where the tensor cores serve it as well as the larger calls:
//    both then sum K in one order.
//  - One row is the CUDA-core GEMV (another order of the sum; no call of fewer than nine rows is
//    a prefill chunk the cache keeps): reported, not judged. So is every other pairing.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "kernels/gemm/fp16_dense_tc.h"
#include "runtime/internal.hpp"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define MUST_OK(expr)                                                                  \
  do {                                                                                 \
    const OnecatStatus _st = (expr);                                                   \
    if (_st != ONECAT_OK) {                                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n", __FILE__,       \
                   __LINE__, #expr, static_cast<int>(_st), onecat_last_error());       \
      std::exit(2);                                                                    \
    }                                                                                  \
  } while (0)

struct Ctx {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
};

struct DevBuf {
  void* ptr = nullptr;
  DevBuf(OnecatSession sess, size_t bytes) : sess_(sess) {
    MUST_OK(onecat_vram_alloc(sess, bytes, &ptr));
  }
  ~DevBuf() { onecat_vram_free(sess_, ptr); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

 private:
  OnecatSession sess_;
};

struct Shape {
  const char* name;
  int n, k;
  bool out_fp32;
};

// Shapes of the callers of onecat_gemm_fp16 (model configs) and the edges of the tensor-core
// kernels for more than eight rows: an output tile that is not full, K unsplit with either CTA
// shape and split over slices, one, two and three launches through the scratch (K 9216 at 64
// rows), slices in rounds, full ones (K 6144 at 250 rows) and a last one that is not (K 8192 at
// 100 rows), and FP32 output on every kernel (the rows of 64 x 8192 take the split-K kernel, the
// slices in turn abreast at 100 rows and one at a time at 250, and the tiled kernel). The shape
// of half a tile and the wider shapes stay on the older route at nine and more rows.
const Shape kShapes[] = {
    {"qwen4 b+a", 64, 2048, false},
    {"gdn in_proj_ba (ragged tile)", 24, 5120, false},
    {"N 24, K 6144 (three launches, rounds)", 24, 6144, false},
    {"N 64, K 8192 (16 slices)", 64, 8192, false},
    {"N 40, K 1024 (unsplit K, 4 warps)", 40, 1024, false},
    {"N 48, K 1536 (unsplit K, 16 warps)", 48, 1536, false},
    {"N 56, K 4096, fp32 output", 56, 4096, true},
    {"N 64, K 8192, fp32 output", 64, 8192, true},
    {"N 40, K 1024, fp32 output", 40, 1024, true},
    {"N 48, K 1536, fp32 output", 48, 1536, true},
    {"N 64, K 9216 (three launches)", 64, 9216, false},
    {"N 16, K 2048 (one tile)", 16, 2048, false},
    {"N 8, K 2048 (half a tile)", 8, 2048, false},
    {"27b b+a", 96, 5120, false},
    {"glm indexer wk", 128, 4096, false},
    {"narrow fp32 output", 96, 4096, true},
    {"glm kda bfg_a", 320, 4096, false},
    {"qwen4 shared down", 2048, 512, false},
    {"N 1001, K 320", 1001, 320, false},
};

// The reference is a prefill chunk whose last token group, and the token groups of the last warp
// of the tiled kernel, are not full; the smaller calls end in the middle of a group (9, 17,
// 100, 250, 300, 1001) or with one (8, 64, 1024). On Turing they cover every schedule of the
// tensor-core GEMM (the static_asserts in fp16_dense_tc_sm75.cu name the calls of this list).
constexpr int kReferenceRows = 4001;
constexpr int kRows[] = {1, 8, 9, 17, 64, 100, 250, 300, 1001, 1024};
// Calls of kShiftedRows rows that start kShiftRows rows into the activations and that end with
// the reference: their rows stand in other token groups, and at other places in them, than in
// the reference (the second one covers its ragged end).
constexpr int kShiftRows = 5;
constexpr int kShiftedRows = 17;
// Bytes behind the output of a call that the call must not write: more than a token group of the
// widest shape would need to miss them (a stray token lands in the rows that follow the call).
constexpr size_t kGuardBytes = 4096;
constexpr uint8_t kGuardByte = 0xA5;

OnecatGemmFp16Desc make_desc(const Shape& s, const void* weights, const __half* activations,
                             void* out, int m) {
  OnecatGemmFp16Desc desc{};
  desc.a = activations;
  desc.b = weights;
  desc.c = out;
  desc.m = m;
  desc.n = s.n;
  desc.k = s.k;
  desc.alpha = 1.0f;
  desc.beta = 0.0f;
  desc.out_fp32 = s.out_fp32;
  desc.accumulate_fp32 = true;
  return desc;
}

// Runs the call and returns its output. The kGuardBytes behind the output must come back
// untouched: a kernel that stores a token past the last row of its call writes there.
std::vector<uint8_t> run(const Ctx& c, const OnecatGemmFp16Desc& desc) {
  const size_t bytes = static_cast<size_t>(desc.m) * desc.n *
                       (desc.out_fp32 ? sizeof(float) : sizeof(__half));
  auto* guard = static_cast<uint8_t*>(desc.c) + bytes;
  if (cudaMemset(guard, kGuardByte, kGuardBytes) != cudaSuccess) {
    std::fprintf(stderr, "[FAIL] cudaMemset of the output guard\n");
    std::exit(2);
  }
  MUST_OK(onecat_gemm_fp16(c.sess, &desc, c.stream));
  std::vector<uint8_t> out(bytes + kGuardBytes);
  MUST_OK(onecat_memcpy_d2h_async(out.data(), desc.c, bytes + kGuardBytes, c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
  for (size_t i = bytes; i < bytes + kGuardBytes; ++i) {
    if (out[i] != kGuardByte) {
      std::printf("    M=%-4d wrote behind its output (byte %zu)  FAIL\n", desc.m, i - bytes);
      ++g_failures;
      break;
    }
  }
  out.resize(bytes);
  return out;
}

// Elements of `rows` rows that differ between a call and the rows of the reference from `row0`.
size_t differing_elements(const Shape& s, const std::vector<uint8_t>& call,
                          const std::vector<uint8_t>& reference, int row0, int rows) {
  const size_t elem = s.out_fp32 ? sizeof(float) : sizeof(__half);
  const uint8_t* ref = reference.data() + static_cast<size_t>(row0) * s.n * elem;
  size_t differing = 0;
  for (size_t i = 0; i < static_cast<size_t>(rows) * s.n; ++i) {
    if (std::memcmp(call.data() + i * elem, ref + i * elem, elem) != 0) ++differing;
  }
  return differing;
}

// Returns whether the tensor cores serve the calls of nine and more rows of the shape.
bool check_shape(const Ctx& c, const Shape& s, std::mt19937_64& rng) {
  const size_t weights = static_cast<size_t>(s.n) * s.k;
  const size_t inputs = static_cast<size_t>(kReferenceRows) * s.k;
  std::normal_distribution<float> w_dist(0.0f, 1.0f / std::sqrt(static_cast<float>(s.k)));
  std::normal_distribution<float> x_dist(0.0f, 1.0f);
  std::vector<__half> w(weights), x(inputs);
  for (auto& v : w) v = __float2half_rn(w_dist(rng));
  for (auto& v : x) v = __float2half_rn(x_dist(rng));

  DevBuf d_w(c.sess, weights * sizeof(__half));
  DevBuf d_x(c.sess, inputs * sizeof(__half));
  DevBuf d_out(c.sess, static_cast<size_t>(kReferenceRows) * s.n * sizeof(float) + kGuardBytes);
  MUST_OK(onecat_memcpy_h2d_async(d_w.ptr, w.data(), weights * sizeof(__half), c.stream));
  MUST_OK(onecat_memcpy_h2d_async(d_x.ptr, x.data(), inputs * sizeof(__half), c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
  const auto* activations = static_cast<const __half*>(d_x.ptr);

  using onecat::sm70::fp16_detail::fp16_tc_decode_served;
  using onecat::sm70::fp16_detail::fp16_tiny_n_rows_shape;
  using onecat::sm70::fp16_detail::kTcMaxTokens;
  const OnecatGemmFp16Desc reference_desc =
      make_desc(s, d_w.ptr, activations, d_out.ptr, kReferenceRows);
  const bool rows_on_tensor_cores = fp16_tc_decode_served(&reference_desc);
  const bool rows_invariant =
      rows_on_tensor_cores ||
      (!s.out_fp32 && s.n % 8 == 0 && s.k % 8 == 0 && !fp16_tiny_n_rows_shape(s.n, s.k));
  const std::vector<uint8_t> reference = run(c, reference_desc);

  std::printf("%-40s N=%-5d K=%-5d %s  rows on %s\n", s.name, s.n, s.k, s.out_fp32 ? "f32" : "f16",
              rows_on_tensor_cores ? "tensor cores" : "the older route");
  const auto judge = [&](const char* what, int row0, int m, bool must_agree) {
    const OnecatGemmFp16Desc desc =
        make_desc(s, d_w.ptr, activations + static_cast<size_t>(row0) * s.k, d_out.ptr, m);
    const bool on_tensor_cores = fp16_tc_decode_served(&desc);
    const bool judged = must_agree && (m > kTcMaxTokens || on_tensor_cores);
    const size_t differing = differing_elements(s, run(c, desc), reference, row0, m);
    const bool ok = !judged || differing == 0;
    std::printf("    %-22s M=%-4d %7zu of %7zu elements differ from M=%d  %s\n", what, m, differing,
                static_cast<size_t>(m) * s.n, kReferenceRows,
                !ok ? "FAIL" : (judged ? "ok" : "(not judged)"));
    if (!ok) ++g_failures;
  };
  for (const int m : kRows) {
    // Eight rows are judged against the larger calls only where one route serves both.
    const bool must_agree = m > kTcMaxTokens ? rows_invariant : rows_on_tensor_cores;
    judge("rows from the first", 0, m, m > 1 && must_agree);
  }
  // Rows at another place of their call: promised by the tensor-core GEMM (a row is one MMA
  // column whatever its index).
  judge("rows from the sixth", kShiftRows, kShiftedRows, rows_on_tensor_cores);
  judge("the last rows", kReferenceRows - kShiftedRows, kShiftedRows, rows_on_tensor_cores);
  return rows_on_tensor_cores;
}

#if defined(ONECAT_TARGET_SM75)

// Turing, the band of tc_m8_band_sm75: its calls of 2..8 rows launch the band's kernel in the CTA
// shape of their N, K and SM count (one CTA per 16-row tile, the four partial sums of a fragment
// per warp in shared memory, which the m8 HMMA kernel does not have in this size), and a row has
// the same bits at any of those row counts.
constexpr int kBandRows = 8;
constexpr int kBandParts[] = {2, 3, 5, 7};
struct BandShape {
  const char* name;
  int n, k;
};
// On 72 SMs: two windows per step (with and without a round that is not full), one window and two
// warps (K = 2048).
const BandShape kBandShapes[] = {
    {"m8 band, wq_b", 4096, 1536},
    {"m8 band, K 1792", 4096, 1792},
    {"m8 band, one window", 2368, 1600},
    {"m8 band, K 2048", 4096, 2048},
};

// The one kernel the call launches, read from a graph of the call.
cudaKernelNodeParams launched_kernel(const Ctx& c, const OnecatGemmFp16Desc& desc) {
  const cudaStream_t stream = onecat::detail::unwrap_stream(c.stream);
  cudaGraph_t graph = nullptr;
  cudaGraphNode_t node = nullptr;
  cudaKernelNodeParams params{};
  size_t nodes = 0;
  cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
  if (err == cudaSuccess) {
    MUST_OK(onecat_gemm_fp16(c.sess, &desc, c.stream));
    err = cudaStreamEndCapture(stream, &graph);
  }
  if (err == cudaSuccess) err = cudaGraphGetNodes(graph, nullptr, &nodes);
  if (err == cudaSuccess && nodes == 1) err = cudaGraphGetNodes(graph, &node, &nodes);
  if (err == cudaSuccess && nodes == 1) err = cudaGraphKernelNodeGetParams(node, &params);
  if (err != cudaSuccess || nodes != 1) {
    std::fprintf(stderr, "[FAIL] graph of a call: %s, %zu nodes\n", cudaGetErrorString(err), nodes);
    std::exit(2);
  }
  cudaGraphDestroy(graph);
  return params;
}

void check_m8_band(const Ctx& c, const BandShape& s, int sm_count, std::mt19937_64& rng) {
  using onecat::sm70::fp16_detail::Fp16TcM8BandShapeSm75;
  using onecat::sm70::fp16_detail::kTcRowTile;
  const int tiles = s.n / kTcRowTile;
  if (!onecat::sm70::fp16_detail::tc_m8_band_sm75(tiles, s.k, sm_count)) {
    std::printf("%-40s N=%-5d K=%-5d not in the band of %d SMs: skipped\n", s.name, s.n, s.k,
                sm_count);
    return;
  }
  const size_t weights = static_cast<size_t>(s.n) * s.k;
  const size_t inputs = static_cast<size_t>(kBandRows) * s.k;
  const size_t outputs = static_cast<size_t>(kBandRows) * s.n;
  std::normal_distribution<float> w_dist(0.0f, 1.0f / std::sqrt(static_cast<float>(s.k)));
  std::normal_distribution<float> x_dist(0.0f, 1.0f);
  std::vector<__half> w(weights), x(inputs), c0(outputs);
  for (auto& v : w) v = __float2half_rn(w_dist(rng));
  for (auto& v : x) v = __float2half_rn(x_dist(rng));
  for (auto& v : c0) v = __float2half_rn(x_dist(rng));

  DevBuf d_w(c.sess, weights * sizeof(__half));
  DevBuf d_x(c.sess, inputs * sizeof(__half));
  DevBuf d_out(c.sess, outputs * sizeof(__half) + kGuardBytes);
  MUST_OK(onecat_memcpy_h2d_async(d_w.ptr, w.data(), weights * sizeof(__half), c.stream));
  MUST_OK(onecat_memcpy_h2d_async(d_x.ptr, x.data(), inputs * sizeof(__half), c.stream));
  MUST_OK(onecat_stream_sync(c.stream));
  const Shape shape{s.name, s.n, s.k, false};
  for (const float beta : {0.0f, 1.0f}) {
    OnecatGemmFp16Desc desc =
        make_desc(shape, d_w.ptr, static_cast<const __half*>(d_x.ptr), d_out.ptr, kBandRows);
    desc.beta = beta;
    const Fp16TcM8BandShapeSm75 cta =
        onecat::sm70::fp16_detail::select_fp16_tc_m8_band_shape_sm75(tiles, s.k, sm_count);
    const cudaKernelNodeParams node = launched_kernel(c, desc);
    cudaFuncAttributes attributes{};
    if (cudaFuncGetAttributes(&attributes, node.func) != cudaSuccess) {
      std::fprintf(stderr, "[FAIL] cudaFuncGetAttributes of the launched kernel\n");
      std::exit(2);
    }
    const bool launched = static_cast<int>(node.blockDim.x) == cta.warps * 32 &&
                          static_cast<int>(node.gridDim.x) == tiles &&
                          attributes.sharedSizeBytes == cta.warps * 4 * 32 * sizeof(float);
    std::printf("%-40s N=%-5d K=%-5d beta %.0f  %u CTAs of %u threads, %zu B shared  %s\n", s.name,
                s.n, s.k, beta, node.gridDim.x, node.blockDim.x, attributes.sharedSizeBytes,
                launched ? "ok" : "FAIL");
    if (!launched) ++g_failures;
    // Each call starts from the same c.
    const auto call = [&](int m) {
      MUST_OK(onecat_memcpy_h2d_async(d_out.ptr, c0.data(), outputs * sizeof(__half), c.stream));
      desc.m = m;
      return run(c, desc);
    };
    const std::vector<uint8_t> reference = call(kBandRows);
    for (const int m : kBandParts) {
      const size_t differing = differing_elements(shape, call(m), reference, 0, m);
      std::printf("    rows from the first     M=%-4d %7zu elements differ from M=%d  %s\n", m,
                  differing, kBandRows, differing == 0 ? "ok" : "FAIL");
      if (differing != 0) ++g_failures;
    }
  }
}

#endif  // ONECAT_TARGET_SM75

}  // namespace

int main() {
  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) != ONECAT_OK) {
    std::fprintf(stderr, "no CUDA device: %s\n", onecat_last_error());
    return 1;
  }
  std::printf("Device 0: %s (SM%d%d)\n", info.name, info.sm_major, info.sm_minor);
  if (cudaSetDevice(0) != cudaSuccess) {
    std::fprintf(stderr, "cudaSetDevice(0) failed\n");
    return 1;
  }
  Ctx c;
  MUST_OK(onecat_session_create(0, &c.sess));
  c.stream = onecat_session_compute_stream(c.sess);
  std::mt19937_64 rng(0x5EED);
  int shapes_on_tensor_cores = 0;
  for (const Shape& s : kShapes) shapes_on_tensor_cores += check_shape(c, s, rng) ? 1 : 0;
#if defined(ONECAT_TARGET_SM75)
  cudaError_t err = cudaSuccess;
  const int sm_count = onecat::sm70::fp16_detail::fp16_tc_sm_count_of_current_device(&err);
  if (err != cudaSuccess) {
    std::fprintf(stderr, "SM count of the device: %s\n", cudaGetErrorString(err));
    return 1;
  }
  for (const BandShape& s : kBandShapes) check_m8_band(c, s, sm_count, rng);
#endif
  onecat_session_sync(c.sess);
  onecat_session_destroy(c.sess);
  // Turing serves the narrow shapes of the list with tensor cores at any number of rows; a build
  // that serves none of them no longer runs the kernels this test is for.
  const bool turing = info.sm_major == 7 && info.sm_minor == 5;
  if (turing && shapes_on_tensor_cores == 0) {
    std::fprintf(stderr, "no shape of the list is served by the tensor-core GEMM beyond 8 rows\n");
    ++g_failures;
  }
  if (g_failures != 0) {
    std::fprintf(stderr, "test_fp16_gemm_row_invariance: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_fp16_gemm_row_invariance: PASS (%d shapes on tensor cores beyond 8 rows)\n",
              shapes_on_tensor_cores);
  return 0;
}
