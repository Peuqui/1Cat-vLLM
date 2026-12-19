// SPDX-License-Identifier: Apache-2.0
// Microbenchmark of the dense FP8 decode GEMM at GLM-5.3-Flash shapes and M = 1
// .. 16: the tensor-core kernel (`launch_fp8_tc`, also at M = 1, where the
// library selects the GEMV) against
//   gemv    the CUDA-core GEMV that served the layout before (a copy of its
//   vec8 kernel), qpn8    the V2 FP8-QPN8 tensor-core path (`onecat_gemm_fp8`,
//   FP32 128 x 128 block scales, codes
//           prepacked to the QPN8 fragment order). In the MXFP8 mode it cannot
//           hold 1 x 32 scales, so it shows the reachable time, not an
//           alternative; in the block mode it is the load-time-repack
//           alternative of the direct kernel,
//   stream  a read-only pass over the same bytes (codes + scales): the memory
//   floor.
// Mode "mx32" (default): E8M0 byte scales, one per row and 32 K. Mode "block":
// FP32 128 x 128 block scales (layout FP8_BLOCK32), the format of the GLM
// shared experts and DSA projections. Times are per call in microseconds (lower
// is better) from CUDA graphs that rotate over weight copies (every call reads
// weights that are not in L2), alternating variants over `kRounds` rounds,
// median of `kReplays` replays per round. Numerics: relative L2 error and
// largest absolute error of the sampled output columns against an FP64
// reference of the same quantised weights (E4M3 codes x 2^(e - 127), FP16
// activations).
//
// Usage: bench_fp8_dense_decode [device] [shapes] [m,m,...] [mx32|block]
// [sweep]
//   shapes  comma-separated GLM shape names (substring match), or synthetic
//   shapes nNkK (e.g.
//           n16384k4096); empty = all GLM shapes
//   sweep   times the tensor-core kernel at every CTA shape the architecture
//   instantiates next to
//           the library rule and the stream floor (the data behind
//           select_fp8_tc_shape)

#include "bench_int8_qpn8_common.hpp"
#include "host_fp8.hpp"
#include "kernels/gemm/fp8_dense_tc.h"
#include "runtime/internal.hpp"

namespace {

using onecat::sm70::fp8_detail::block_scale_f32;
using onecat::sm70::fp8_detail::scale_k_block;
using onecat::sm70::fp8_detail::scale_row_block;

// ---------------------------------------------------------------------------
// The previous MXFP8 decode kernel (vec8 GEMV on CUDA cores), kept as the
// baseline.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float dot8(uint4 av, const float (&w)[8]) {
  const float2 a01 = __half22float2(*reinterpret_cast<const half2*>(&av.x));
  const float2 a23 = __half22float2(*reinterpret_cast<const half2*>(&av.y));
  const float2 a45 = __half22float2(*reinterpret_cast<const half2*>(&av.z));
  const float2 a67 = __half22float2(*reinterpret_cast<const half2*>(&av.w));
  float s = fmaf(a01.x, w[0], a01.y * w[1]);
  s = fmaf(a23.x, w[2], s);
  s = fmaf(a23.y, w[3], s);
  s = fmaf(a45.x, w[4], s);
  s = fmaf(a45.y, w[5], s);
  s = fmaf(a67.x, w[6], s);
  return fmaf(a67.y, w[7], s);
}

template <int MaxM, typename ScaleT>
__global__ __launch_bounds__(128, 4) void baseline_gemv_kernel(
    const half* __restrict__ input, const uint8_t* __restrict__ w_codes,
    const ScaleT* __restrict__ w_scales, half* __restrict__ output, int m,
    int n, int k, int block_n, int block_k, int num_kb) {
  const int lane = threadIdx.x & 31;
  const int col = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (col >= n) return;
  const int k_vec = k >> 3;
  const int nb = scale_row_block<ScaleT>(col, block_n);
  const uint2* w_u2 = reinterpret_cast<const uint2*>(w_codes) +
                      static_cast<size_t>(col) * k_vec;
  const ScaleT* sc_row = w_scales + static_cast<size_t>(nb) * num_kb;
  const int row_stride = static_cast<int>(gridDim.y) * MaxM;
  for (int row_base = static_cast<int>(blockIdx.y) * MaxM; row_base < m;
       row_base += row_stride) {
    const int m_rem = m - row_base;
    const uint4* a_u4 = reinterpret_cast<const uint4*>(
        input + static_cast<size_t>(row_base) * k);
    float acc[MaxM];
#pragma unroll
    for (int r = 0; r < MaxM; ++r) acc[r] = 0.0f;
    for (int kv = lane; kv < k_vec; kv += 32) {
      const uint2 q = __ldcs(w_u2 + kv);
      const float sc = block_scale_f32(__ldg(
                           sc_row + scale_k_block<ScaleT>(kv << 3, block_k))) *
                       256.0f;
      half2 h01, h23, h45, h67;
      onecat::sm70::fp8x4_linear_to_half2x2_unscaled(q.x, h01, h23);
      onecat::sm70::fp8x4_linear_to_half2x2_unscaled(q.y, h45, h67);
      const float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
      const float2 f45 = __half22float2(h45), f67 = __half22float2(h67);
      if constexpr (MaxM == 1) {
        const float w[8] = {f01.x, f01.y, f23.x, f23.y,
                            f45.x, f45.y, f67.x, f67.y};
        acc[0] = fmaf(dot8(__ldg(a_u4 + kv), w), sc, acc[0]);
      } else {
        const float w[8] = {f01.x * sc, f01.y * sc, f23.x * sc, f23.y * sc,
                            f45.x * sc, f45.y * sc, f67.x * sc, f67.y * sc};
#pragma unroll
        for (int r = 0; r < MaxM; ++r) {
          if (r < m_rem)
            acc[r] +=
                dot8(__ldg(a_u4 + static_cast<size_t>(r) * k_vec + kv), w);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < MaxM; ++r) {
      if (r < m_rem) acc[r] = onecat::sm70::warp_reduce_sum(acc[r]);
    }
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < MaxM; ++r) {
        if (r < m_rem)
          output[static_cast<size_t>(row_base + r) * n + col] =
              __float2half_rn(acc[r]);
      }
    }
  }
}

template <typename ScaleT>
OnecatStatus launch_baseline_gemv_t(const OnecatGemmFp8Desc* d,
                                    cudaStream_t stream) {
  const int threads = (d->n < 256) ? 32 : 128;
  const int warps = threads >> 5;
  const auto* in = static_cast<const half*>(d->input);
  const auto* codes = static_cast<const uint8_t*>(d->weight_codes);
  const auto* scales = static_cast<const ScaleT*>(d->weight_scales);
  auto* out = static_cast<half*>(d->output);
  const int num_kb = (d->k + d->block_k - 1) / d->block_k;
  if (d->m == 1) {
    baseline_gemv_kernel<1, ScaleT>
        <<<dim3((d->n + warps - 1) / warps, 1), threads, 0, stream>>>(
            in, codes, scales, out, d->m, d->n, d->k, d->block_n, d->block_k,
            num_kb);
  } else if (d->m <= 4) {
    baseline_gemv_kernel<4, ScaleT>
        <<<dim3((d->n + warps - 1) / warps, 1), threads, 0, stream>>>(
            in, codes, scales, out, d->m, d->n, d->k, d->block_n, d->block_k,
            num_kb);
  } else {
    baseline_gemv_kernel<8, ScaleT>
        <<<dim3((d->n + warps - 1) / warps, (d->m + 7) / 8), threads, 0,
           stream>>>(in, codes, scales, out, d->m, d->n, d->k, d->block_n,
                     d->block_k, num_kb);
  }
  return cudaGetLastError() == cudaSuccess ? ONECAT_OK : ONECAT_ERR_INTERNAL;
}

OnecatStatus launch_baseline_gemv(const OnecatGemmFp8Desc* d,
                                  cudaStream_t stream) {
  return d->layout == ONECAT_LAYOUT_FP8_MX32
             ? launch_baseline_gemv_t<uint8_t>(d, stream)
             : launch_baseline_gemv_t<float>(d, stream);
}

// ---------------------------------------------------------------------------
// Memory floor: read every byte of codes and scales once.
// ---------------------------------------------------------------------------

// Reads `code_vec` + `scale_vec` 16-byte vectors with kUnroll independent
// streaming loads per thread in flight; the grid fills the device (SM count
// times the resident CTAs).
constexpr int kStreamThreads = 256;
constexpr int kStreamUnroll = 8;

__global__ void stream_read_kernel(const uint4* __restrict__ codes,
                                   size_t code_vec,
                                   const uint4* __restrict__ scales,
                                   size_t scale_vec, uint32_t* sink) {
  const size_t total = code_vec + scale_vec;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint32_t acc = 0;
  for (size_t base = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       base < total; base += stride * kStreamUnroll) {
    uint4 v[kStreamUnroll];
#pragma unroll
    for (int u = 0; u < kStreamUnroll; ++u) {
      const size_t i = base + u * stride;
      v[u] = i < code_vec ? __ldcs(codes + i)
                          : (i < total ? __ldcs(scales + (i - code_vec))
                                       : uint4{0, 0, 0, 0});
    }
#pragma unroll
    for (int u = 0; u < kStreamUnroll; ++u)
      acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  }
  if (acc == 0x9E3779B9u) sink[0] = acc;
}

int stream_grid() {
  int device = 0, sms = 0, resident = 0;
  CHECK_CU(cudaGetDevice(&device));
  CHECK_CU(
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  CHECK_CU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &resident, stream_read_kernel, kStreamThreads, 0));
  return sms * resident;
}

// ---------------------------------------------------------------------------

struct Shape {
  const char* name;
  int n, k;
};

// Hidden 4096, KDA 64 x 128 value heads, DSA 64 heads x 256, shared experts 2 x
// 2048, dense MLP 12288, vocabulary 154880.
const Shape kShapes[] = {
    {"lm_head", 154880, 4096},   {"kda_qkv", 24576, 4096},
    {"kda_o", 4096, 8192},       {"dsa_o", 4096, 16384},
    {"dsa_q_b", 16384, 1536},    {"dsa_q_a", 1536, 4096},
    {"dsa_kv_a", 512, 4096},     {"shared_gate_up", 4096, 4096},
    {"shared_down", 4096, 2048}, {"mlp_gate_up", 24576, 4096},
    {"mlp_down", 4096, 12288},
};

constexpr int kRounds = 6;
constexpr int kReplays = 12;

struct Rng {
  uint64_t s;
  uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
};

bool g_block_mode = false;  // FP32 128 x 128 block scales instead of E8M0 bytes

struct Weights {
  int n = 0, k = 0, copies = 0;
  std::vector<uint8_t> codes, e8m0;
  std::vector<float> block_scales;  // [ceil(n / 128), ceil(k / 128)]
  std::vector<uint8_t*> d_codes, d_scales;
  std::vector<uint8_t*> d_qpn8_codes;
  std::vector<float*> d_qpn8_scales;
};

Weights make_weights(const Shape& s, OnecatStream stream, uint64_t seed) {
  Weights w;
  w.n = s.n;
  w.k = s.k;
  const size_t bytes = static_cast<size_t>(s.n) * s.k;
  w.copies = static_cast<int>(std::max<size_t>(2, (64u << 20) / bytes + 1));
  w.codes.resize(bytes);
  Rng rng{seed};
  size_t i = 0;
  for (; i + 8 <= bytes; i += 8) {
    const uint64_t r = rng.next();
    std::memcpy(&w.codes[i], &r, 8);
  }
  for (; i < bytes; ++i) w.codes[i] = static_cast<uint8_t>(rng.next());
  for (auto& b : w.codes) {
    if ((b & 0x7F) == 0x7F) b ^= 0x01;
  }
  // Exponents of a real MXFP8 checkpoint cluster in a few binades.
  w.e8m0.resize(static_cast<size_t>(s.n) * (s.k / 32));
  for (auto& e : w.e8m0) e = static_cast<uint8_t>(112 + rng.next() % 9);

  const int nb128 = (s.n + 127) / 128, kb128 = (s.k + 127) / 128;
  std::vector<float> qpn8_scales(static_cast<size_t>(nb128) * kb128);
  for (auto& f : qpn8_scales)
    f = std::ldexp(1.0f, -11 + static_cast<int>(rng.next() % 4));
  w.block_scales = qpn8_scales;
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  for (int c = 0; c < w.copies; ++c) {
    uint8_t *codes = nullptr, *scales = nullptr, *qcodes = nullptr;
    float* qscales = nullptr;
    CHECK_CU(cudaMalloc(&codes, bytes));
    CHECK_CU(cudaMalloc(&scales, w.e8m0.size()));
    CHECK_CU(cudaMemcpy(codes, w.codes.data(), bytes, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(scales, w.e8m0.data(), w.e8m0.size(),
                        cudaMemcpyHostToDevice));
    w.d_codes.push_back(codes);
    w.d_scales.push_back(scales);
    if (s.n % 32 == 0 && s.k % 64 == 0) {
      CHECK_CU(cudaMalloc(&qcodes, bytes));
      CHECK_CU(cudaMalloc(&qscales, qpn8_scales.size() * sizeof(float)));
      CHECK_CU(cudaMemcpy(qscales, qpn8_scales.data(),
                          qpn8_scales.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
      CHECK_OK(onecat_moe_fp8_qpn8_prepack(codes, qcodes, 1, s.n, s.k, stream));
      CHECK_CU(cudaStreamSynchronize(cu));
    }
    w.d_qpn8_codes.push_back(qcodes);
    w.d_qpn8_scales.push_back(qscales);
  }
  // cudaMemcpy from pageable memory can return before the DMA has landed; the
  // kernels run on another stream.
  CHECK_CU(cudaDeviceSynchronize());
  return w;
}

void free_weights(Weights& w) {
  for (auto* p : w.d_codes) cudaFree(p);
  for (auto* p : w.d_scales) cudaFree(p);
  for (auto* p : w.d_qpn8_codes)
    if (p) cudaFree(p);
  for (auto* p : w.d_qpn8_scales)
    if (p) cudaFree(p);
}

struct Case {
  OnecatSession sess;
  OnecatStream stream;
  cudaStream_t cu;
  const Weights& w;
  int m;
  half* input = nullptr;
  half* out = nullptr;
  uint32_t* sink = nullptr;
  OnecatGemmFp8Desc desc(int copy, bool qpn8) const {
    OnecatGemmFp8Desc d{};
    d.input = input;
    d.weight_codes = qpn8 ? w.d_qpn8_codes[copy] : w.d_codes[copy];
    const bool float_scales = qpn8 || g_block_mode;
    d.weight_scales = float_scales
                          ? static_cast<const void*>(w.d_qpn8_scales[copy])
                          : static_cast<const void*>(w.d_scales[copy]);
    d.output = out;
    d.m = m;
    d.n = w.n;
    d.k = w.k;
    d.block_n = float_scales ? 128 : 1;
    d.block_k = float_scales ? 128 : 32;
    d.layout = qpn8 ? ONECAT_LAYOUT_FP8_QPN8
                    : (g_block_mode ? ONECAT_LAYOUT_FP8_BLOCK32
                                    : ONECAT_LAYOUT_FP8_MX32);
    return d;
  }
};

enum Variant { kGemv, kTensorCore, kQpn8, kStream, kVariants };

// CTA shape of the tensor-core variant: {0, 0} = the library rule.
onecat::sm70::fp8_detail::Fp8TcShape g_tc_shape = {0, 0};

OnecatStatus run_variant(const Case& c, Variant v, int copy) {
  switch (v) {
    case kGemv: {
      const OnecatGemmFp8Desc d = c.desc(copy, false);
      return launch_baseline_gemv(&d, c.cu);
    }
    case kTensorCore: {
      const OnecatGemmFp8Desc d = c.desc(copy, false);
      int device = 0;
      CHECK_CU(cudaGetDevice(&device));
      const onecat::sm70::DeviceCaps& caps = onecat::sm70::device_caps(device);
      const onecat::sm70::KernelArch arch = onecat::sm70::kernel_arch(caps);
      const auto path =
          arch == onecat::sm70::KernelArch::kSm75
              ? onecat::sm70::fp8_detail::Fp8DecodePath::kTensorCoreSm75
              : onecat::sm70::fp8_detail::Fp8DecodePath::kTensorCoreSm70;
      const auto shape = g_tc_shape.warps != 0
                             ? g_tc_shape
                             : onecat::sm70::fp8_detail::select_fp8_tc_shape(
                                   arch, &d, caps.sm_count);
      return onecat::sm70::fp8_detail::launch_fp8_tc(&d, path, shape, c.cu);
    }
    case kQpn8: {
      const OnecatGemmFp8Desc d = c.desc(copy, true);
      return onecat_gemm_fp8(c.sess, &d, c.stream);
    }
    case kStream: {
      const size_t codes_vec = static_cast<size_t>(c.w.n) * c.w.k / 16;
      const bool block = g_block_mode;
      const size_t scale_bytes =
          block ? c.w.block_scales.size() * sizeof(float) : c.w.e8m0.size();
      const void* scale_ptr =
          block ? static_cast<const void*>(c.w.d_qpn8_scales[copy])
                : static_cast<const void*>(c.w.d_scales[copy]);
      stream_read_kernel<<<stream_grid(), kStreamThreads, 0, c.cu>>>(
          reinterpret_cast<const uint4*>(c.w.d_codes[copy]), codes_vec,
          reinterpret_cast<const uint4*>(scale_ptr), scale_bytes / 16, c.sink);
      return ONECAT_OK;
    }
    default:
      return ONECAT_ERR_INVALID_ARG;
  }
}

bool qpn8_available(const Weights& w) { return w.d_qpn8_codes[0] != nullptr; }

cudaGraphExec_t capture(const Case& c, Variant v) {
  cudaGraph_t graph = nullptr;
  CHECK_CU(cudaStreamBeginCapture(c.cu, cudaStreamCaptureModeThreadLocal));
  for (int copy = 0; copy < c.w.copies; ++copy)
    CHECK_OK(run_variant(c, v, copy));
  CHECK_CU(cudaStreamEndCapture(c.cu, &graph));
  cudaGraphExec_t exec = nullptr;
  CHECK_CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  CHECK_CU(cudaGraphDestroy(graph));
  return exec;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

double time_replay_us(const Case& c, cudaGraphExec_t exec) {
  cudaEvent_t e0, e1;
  CHECK_CU(cudaEventCreate(&e0));
  CHECK_CU(cudaEventCreate(&e1));
  std::vector<double> us;
  for (int i = 0; i < kReplays; ++i) {
    CHECK_CU(cudaEventRecord(e0, c.cu));
    CHECK_CU(cudaGraphLaunch(exec, c.cu));
    CHECK_CU(cudaEventRecord(e1, c.cu));
    CHECK_CU(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CHECK_CU(cudaEventElapsedTime(&ms, e0, e1));
    us.push_back(ms * 1000.0 / c.w.copies);
  }
  CHECK_CU(cudaEventDestroy(e0));
  CHECK_CU(cudaEventDestroy(e1));
  return median(us);
}

struct ErrorStats {
  double rel_l2 = 0.0, max_abs = 0.0;
};

std::vector<half> read_out(const Case& c) {
  std::vector<half> h(static_cast<size_t>(c.m) * c.w.n);
  CHECK_CU(cudaMemcpy(h.data(), c.out, h.size() * sizeof(half),
                      cudaMemcpyDeviceToHost));
  return h;
}

ErrorStats compare_to_reference(const Weights& w, int m,
                                const std::vector<half>& h_in,
                                const std::vector<half>& got,
                                const std::vector<int>& cols) {
  double num = 0.0, den = 0.0, max_abs = 0.0;
  const int nb = w.k / 32, kb128 = (w.k + 127) / 128;
  for (int r = 0; r < m; ++r) {
    for (int col : cols) {
      double ref = 0.0;
      for (int p = 0; p < w.k; ++p) {
        ref +=
            static_cast<double>(
                __half2float(h_in[static_cast<size_t>(r) * w.k + p])) *
            host_fp8::e4m3_to_f64(w.codes[static_cast<size_t>(col) * w.k + p]) *
            (g_block_mode
                 ? static_cast<double>(
                       w.block_scales[static_cast<size_t>(col / 128) * kb128 +
                                      p / 128])
                 : host_fp8::e8m0_to_f64(
                       w.e8m0[static_cast<size_t>(col) * nb + p / 32]));
      }
      const double diff = static_cast<double>(__half2float(
                              got[static_cast<size_t>(r) * w.n + col])) -
                          ref;
      num += diff * diff;
      den += ref * ref;
      max_abs = std::max(max_abs, std::fabs(diff));
    }
  }
  return {std::sqrt(num / den), max_abs};
}

double max_abs_difference(const std::vector<half>& a,
                          const std::vector<half>& b) {
  double d = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    d = std::max(d, std::fabs(static_cast<double>(__half2float(a[i])) -
                              __half2float(b[i])));
  }
  return d;
}

// The GLM shapes selected by `spec` and the synthetic shapes nNkK it names.
std::vector<Shape> select_shapes(const std::string& spec,
                                 std::vector<std::string>& names) {
  std::vector<Shape> shapes;
  if (spec.empty()) {
    return std::vector<Shape>(std::begin(kShapes), std::end(kShapes));
  }
  size_t begin = 0;
  while (begin <= spec.size()) {
    const size_t end = std::min(spec.find(',', begin), spec.size());
    const std::string item = spec.substr(begin, end - begin);
    begin = end + 1;
    int n = 0, k = 0;
    if (std::sscanf(item.c_str(), "n%dk%d", &n, &k) == 2) {
      names.push_back(item);
      shapes.push_back({names.back().c_str(), n, k});
      continue;
    }
    for (const Shape& s : kShapes) {
      if (std::string(s.name).find(item) != std::string::npos)
        shapes.push_back(s);
    }
  }
  return shapes;
}

// Times `v` (all copies of the weights in one graph) after a warm-up replay.
double time_variant(const Case& c, Variant v) {
  cudaGraphExec_t exec = capture(c, v);
  time_replay_us(c, exec);
  std::vector<double> samples;
  for (int round = 0; round < kRounds; ++round)
    samples.push_back(time_replay_us(c, exec));
  CHECK_CU(cudaGraphExecDestroy(exec));
  return median(samples);
}

void sweep_shape(const Case& c, const Shape& s, int m) {
  using onecat::sm70::fp8_detail::Fp8TcShape;
  const Fp8TcShape candidates[] = {{4, 1}, {4, 2}, {8, 1}, {8, 2}};
  double us[4];
  for (int i = 0; i < 4; ++i) {
    g_tc_shape = candidates[i];
    us[i] = NAN;
    const OnecatGemmFp8Desc d = c.desc(0, false);
    int device = 0;
    CHECK_CU(cudaGetDevice(&device));
    const auto arch =
        onecat::sm70::kernel_arch(onecat::sm70::device_caps(device));
    const auto path =
        arch == onecat::sm70::KernelArch::kSm75
            ? onecat::sm70::fp8_detail::Fp8DecodePath::kTensorCoreSm75
            : onecat::sm70::fp8_detail::Fp8DecodePath::kTensorCoreSm70;
    if (onecat::sm70::fp8_detail::launch_fp8_tc(&d, path, candidates[i],
                                                c.cu) != ONECAT_OK) {
      continue;  // no kernel instantiated for this CTA shape
    }
    us[i] = time_variant(c, kTensorCore);
  }
  g_tc_shape = {0, 0};
  const double rule = time_variant(c, kTensorCore);
  const double qpn8 = qpn8_available(c.w) ? time_variant(c, kQpn8) : NAN;
  const double stream = time_variant(c, kStream);
  int device = 0;
  CHECK_CU(cudaGetDevice(&device));
  const OnecatGemmFp8Desc d = c.desc(0, false);
  const auto arch =
      onecat::sm70::kernel_arch(onecat::sm70::device_caps(device));
  const auto picked = onecat::sm70::fp8_detail::select_fp8_tc_shape(
      arch, &d, onecat::sm70::device_caps(device).sm_count);
  std::printf(
      "%-15s n=%-6d k=%-5d M=%-2d | w4r1 %8.1f w4r2 %8.1f w8r1 %8.1f w8r2 "
      "%8.1f | rule w%dr%d %8.1f | qpn8 %8.1f stream %8.1f\n",
      s.name, s.n, s.k, m, us[0], us[1], us[2], us[3], picked.warps,
      picked.row_tiles, rule, qpn8, stream);
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  const int device = argc > 1 ? std::atoi(argv[1]) : 0;
  const std::string only = argc > 2 ? argv[2] : "";
  std::vector<int> ms = {1, 2, 4, 7, 8};
  if (argc > 3) {
    ms.clear();
    for (char* tok = std::strtok(argv[3], ","); tok != nullptr;
         tok = std::strtok(nullptr, ",")) {
      ms.push_back(std::atoi(tok));
    }
  }
  g_block_mode = argc > 4 && std::string(argv[4]) == "block";
  const bool sweep = argc > 5 && std::string(argv[5]) == "sweep";
  OnecatDeviceInfo info{};
  CHECK_OK(onecat_device_query(device, &info));
  std::printf(
      "Device %d: %s (sm_%d%d); %s scales; us per call, lower is better\n",
      device, info.name, info.sm_major, info.sm_minor,
      g_block_mode ? "FP32 128x128 block" : "E8M0");
  CHECK_CU(cudaSetDevice(device));
  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(device, &sess));
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  const cudaStream_t cu = onecat::detail::unwrap_stream(stream);

  if (!sweep) {
    std::printf(
        "%-15s %3s | %9s %9s %9s %9s | %7s %7s | %9s %9s | %9s %9s | %9s\n",
        "shape", "M", "gemv", "tc", "qpn8", "stream", "tc/gemv", "tc/strm",
        "relL2 gv", "relL2 tc", "maxabs gv", "maxabs tc", "max|tc-gv|");
  }
  Rng pick{12345};
  int shape_index = 0;
  std::vector<std::string> synthetic_names;
  synthetic_names.reserve(64);
  for (const Shape& s : select_shapes(only, synthetic_names)) {
    Weights w = make_weights(s, stream, 1000 + 17 * ++shape_index);
    std::vector<int> cols;
    for (int j = 0; j < 8; ++j) cols.push_back(j);
    for (int j = std::max(0, s.n - 8); j < s.n; ++j) cols.push_back(j);
    for (int j = 0; j < 48; ++j)
      cols.push_back(static_cast<int>(pick.next() % s.n));
    for (int m : ms) {
      Case c{sess, stream, cu, w, m};
      std::vector<half> h_in(static_cast<size_t>(m) * s.k);
      for (auto& h : h_in)
        h = __float2half(static_cast<float>(pick.next() >> 40) / 8388608.0f -
                         1.0f);
      CHECK_CU(cudaMalloc(&c.input, h_in.size() * sizeof(half)));
      CHECK_CU(cudaMemcpy(c.input, h_in.data(), h_in.size() * sizeof(half),
                          cudaMemcpyHostToDevice));
      CHECK_CU(cudaMalloc(&c.out, static_cast<size_t>(m) * s.n * sizeof(half)));
      CHECK_CU(cudaMalloc(&c.sink, 64));
      CHECK_CU(cudaDeviceSynchronize());
      CHECK_CU(
          cudaMemset(c.out, 0, static_cast<size_t>(m) * s.n * sizeof(half)));

      if (sweep) {
        sweep_shape(c, s, m);
        cudaFree(c.input);
        cudaFree(c.out);
        cudaFree(c.sink);
        continue;
      }
      CHECK_OK(run_variant(c, kGemv, 0));
      CHECK_CU(cudaStreamSynchronize(cu));
      const std::vector<half> out_gemv = read_out(c);
      CHECK_CU(
          cudaMemset(c.out, 0, static_cast<size_t>(m) * s.n * sizeof(half)));
      CHECK_OK(run_variant(c, kTensorCore, 0));
      CHECK_CU(cudaStreamSynchronize(cu));
      const std::vector<half> out_tc = read_out(c);
      const ErrorStats e_gemv =
          compare_to_reference(w, m, h_in, out_gemv, cols);
      const ErrorStats e_tc = compare_to_reference(w, m, h_in, out_tc, cols);

      cudaGraphExec_t exec[kVariants] = {};
      std::vector<double> samples[kVariants];
      for (int v = 0; v < kVariants; ++v) {
        if (v == kQpn8 && !qpn8_available(w)) continue;
        exec[v] = capture(c, static_cast<Variant>(v));
        time_replay_us(c, exec[v]);  // warm-up
      }
      for (int round = 0; round < kRounds; ++round) {
        for (int i = 0; i < kVariants; ++i) {
          const int v = (round & 1) ? kVariants - 1 - i : i;
          if (exec[v] != nullptr)
            samples[v].push_back(time_replay_us(c, exec[v]));
        }
      }
      double us[kVariants];
      for (int v = 0; v < kVariants; ++v) {
        us[v] = samples[v].empty() ? NAN : median(samples[v]);
        if (exec[v] != nullptr) cudaGraphExecDestroy(exec[v]);
      }
      std::printf(
          "%-15s %3d | %9.1f %9.1f %9.1f %9.1f | %7.2f %7.2f | %9.2e %9.2e | "
          "%9.2e %9.2e | %9.2e\n",
          s.name, m, us[kGemv], us[kTensorCore], us[kQpn8], us[kStream],
          us[kTensorCore] / us[kGemv], us[kTensorCore] / us[kStream],
          e_gemv.rel_l2, e_tc.rel_l2, e_gemv.max_abs, e_tc.max_abs,
          max_abs_difference(out_gemv, out_tc));
      std::fflush(stdout);
      cudaFree(c.input);
      cudaFree(c.out);
      cudaFree(c.sink);
    }
    free_weights(w);
  }
  return 0;
}
