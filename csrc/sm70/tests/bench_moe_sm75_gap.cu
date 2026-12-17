// SPDX-License-Identifier: Apache-2.0
// Messung (kein Korrektheitstest): MoE-Expertenpfad mit GLM-5.3-Flash-Formen auf
// einer Karte. Vergleicht
//   (a) onecat_moe_nvfp4_grouped_forward (RAW-Rueckfallpfad; Turing: FRAG75;
//       Volta: QPN2 vec4 und ohne),
//   (b) onecat_moe_skinny_fp8_prefill (auf Turing: sm75-Kern, m16n8k8),
//   (c) cuBLAS FP16 Strided-Batched (W13- und W2-GEMM gleicher Rechenmenge,
//       ohne Routing und SwiGLU: Obergrenze).
// Zeiten: CUDA-Graph, Aufwaermen, Median ueber Wiederholungen, ms; TFLOPS aus der
// nutzbaren Rechenmenge S * 6 * H * I (S = Token * top_k).
// Gewichte sind reproduzierbare Zufallsbytes direkt im gepackten Format
// (Zeitmessung haengt nicht von den Werten ab); es wird nicht auf Korrektheit geprueft.
//
// Aufruf: bench_moe_sm75_gap [--shape H I E K] [--only nvfp4|fp8|cublas] [--dump dir] [reps [tokens...]]
// (Standardform: GLM-5.3-Flash config.json). Mit --dump entsteht je Pfad und M eine fp16-Ausgabedatei.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

// GLM-5.3-Flash (config.json): hidden_size, moe_intermediate_size,
// n_routed_experts, num_experts_per_tok.
// Standard-Form; mit `--shape H I E K` ueberschreibbar.
int kHidden = 4096;
int kInter = 2048;
int kExperts = 288;
int kTopK = 8;
const char* g_dump_dir = nullptr;  // `--dump <dir>`: Ausgabe je Form als Datei

#define CHECK_OK(expr)                                                     \
  do {                                                                     \
    OnecatStatus _st = (expr);                                             \
    if (_st != ONECAT_OK) {                                                \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %d '%s'\n", __FILE__,       \
                   __LINE__, #expr, static_cast<int>(_st),                 \
                   onecat_last_error());                                   \
      std::exit(1);                                                        \
    }                                                                      \
  } while (0)

#define CHECK_CU(expr)                                                     \
  do {                                                                     \
    cudaError_t _e = (expr);                                               \
    if (_e != cudaSuccess) {                                               \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %s\n", __FILE__, __LINE__,  \
                   #expr, cudaGetErrorString(_e));                         \
      std::exit(1);                                                        \
    }                                                                      \
  } while (0)

#define CHECK_CUBLAS(expr)                                                 \
  do {                                                                     \
    cublasStatus_t _s = (expr);                                            \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                     \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> cublas %d\n", __FILE__,     \
                   __LINE__, #expr, static_cast<int>(_s));                 \
      std::exit(1);                                                        \
    }                                                                      \
  } while (0)

__device__ uint64_t mix64(uint64_t z) {
  z += 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

enum ByteMode : int { kRaw = 0, kNvfp4Scale = 1, kFp8Code = 2 };

__global__ void fill_bytes_kernel(uint8_t* p, size_t n, uint32_t seed,
                                  int mode) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       i < n; i += stride) {
    const uint64_t h = mix64(i ^ (static_cast<uint64_t>(seed) << 32));
    uint8_t b;
    if (mode == kRaw) {
      b = static_cast<uint8_t>(h);
    } else if (mode == kNvfp4Scale) {  // positive finite E4M3, ~0.5 .. 1.9
      b = static_cast<uint8_t>(0x30u + (h & 15u));
    } else {  // finite E4M3 magnitudes 2^-4 .. ~1, random sign
      b = static_cast<uint8_t>(((h & 1u) << 7) | (24u + ((h >> 1) % 36u)));
    }
    p[i] = b;
  }
}

template <typename T>
__global__ void fill_uniform_kernel(T* p, size_t n, uint32_t seed, float lo,
                                    float hi) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
       i < n; i += stride) {
    const uint64_t h = mix64(i ^ (static_cast<uint64_t>(seed) << 32));
    const float u = static_cast<float>(h >> 40) * (1.0f / 16777216.0f);
    const float v = lo + (hi - lo) * u;
    if constexpr (sizeof(T) == 2) {
      p[i] = __float2half(v);
    } else {
      p[i] = v;
    }
  }
}

struct DevBuf {
  OnecatSession sess;
  void* ptr = nullptr;
  size_t bytes;
  DevBuf(OnecatSession s, size_t n) : sess(s), bytes(n) {
    if (onecat_vram_alloc(sess, n, &ptr) != ONECAT_OK) {
      std::fprintf(stderr, "vram_alloc(%zu) failed: %s\n", n,
                   onecat_last_error());
      std::exit(2);
    }
  }
  ~DevBuf() { onecat_vram_free(sess, ptr); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

uint32_t g_seed = 1;

void fill_bytes(void* p, size_t n, int mode) {
  fill_bytes_kernel<<<4096, 256>>>(static_cast<uint8_t*>(p), n, g_seed++, mode);
  CHECK_CU(cudaGetLastError());
}
template <typename T>
void fill_uniform(void* p, size_t n, float lo, float hi) {
  fill_uniform_kernel<T><<<4096, 256>>>(static_cast<T*>(p), n, g_seed++, lo, hi);
  CHECK_CU(cudaGetLastError());
}

struct Measure {
  double median_ms;
  double min_ms;
  double max_ms;
};

// Erfasst `launch` einmal in einen CUDA-Graphen, wiederholt ihn `warmup`-mal
// ohne Messung und misst danach `reps` Einzelstarts mit Events.
template <typename Fn>
Measure time_graph(OnecatSession sess, OnecatStream stream, uint64_t key,
                   int warmup, int reps, Fn&& launch) {
  launch();  // Erststart ausserhalb des Graphen (Funktionsattribute, Caches)
  CHECK_OK(onecat_stream_sync(stream));
  OnecatGraphCache cache = nullptr;
  CHECK_OK(onecat_graph_cache_create(sess, &cache));
  CHECK_OK(onecat_graph_begin_capture(cache, stream));
  launch();
  CHECK_OK(onecat_graph_end_capture(cache, key, stream));
  for (int i = 0; i < warmup; ++i) CHECK_OK(onecat_graph_launch(cache, key, stream));
  CHECK_OK(onecat_stream_sync(stream));
  OnecatEvent a = nullptr, b = nullptr;
  CHECK_OK(onecat_event_create(sess, true, &a));
  CHECK_OK(onecat_event_create(sess, true, &b));
  std::vector<double> ms;
  for (int i = 0; i < reps; ++i) {
    CHECK_OK(onecat_event_record(a, stream));
    CHECK_OK(onecat_graph_launch(cache, key, stream));
    CHECK_OK(onecat_event_record(b, stream));
    CHECK_OK(onecat_event_sync(b));
    float us = 0;
    CHECK_OK(onecat_event_elapsed_us(a, b, &us));
    ms.push_back(us / 1000.0);
  }
  onecat_event_destroy(a);
  onecat_event_destroy(b);
  onecat_graph_cache_destroy(cache);
  std::sort(ms.begin(), ms.end());
  return {ms[ms.size() / 2], ms.front(), ms.back()};
}

struct Row {
  std::string impl;
  int tokens;
  Measure m;
  double tflops;
};
std::vector<Row> g_rows;

double useful_tflops(int tokens, double ms) {
  const double flops = static_cast<double>(tokens) * kTopK * 6.0 * kHidden *
                       kInter;
  return flops / (ms * 1e-3) / 1e12;
}

void record(const char* impl, int tokens, const Measure& m) {
  g_rows.push_back({impl, tokens, m, useful_tflops(tokens, m.median_ms)});
  std::printf("  %-28s M=%-5d median %9.4f ms  (min %.4f, max %.4f)  %7.2f TFLOPS\n",
              impl, tokens, m.median_ms, m.min_ms, m.max_ms,
              g_rows.back().tflops);
  std::fflush(stdout);
}

// Schreibt die fp16-Ausgabe [tokens, hidden] nach <g_dump_dir>/<name>_M<M>.bin
// (nur im Dump-Modus), fuer byteweise Vergleiche zwischen Bibliotheken.
void dump_output(const char* name, int tokens, const void* d_out) {
  if (g_dump_dir == nullptr) return;
  CHECK_CU(cudaDeviceSynchronize());
  std::vector<uint16_t> host(static_cast<size_t>(tokens) * kHidden);
  CHECK_CU(cudaMemcpy(host.data(), d_out, host.size() * 2, cudaMemcpyDeviceToHost));
  const std::string path =
      std::string(g_dump_dir) + "/" + name + "_M" + std::to_string(tokens) + ".bin";
  FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    std::exit(2);
  }
  std::fwrite(host.data(), 2, host.size(), f);
  std::fclose(f);
}

// Zufaelliges, reproduzierbares Top-k je Token (k verschiedene Experten).
void make_routing(int tokens, std::vector<int32_t>& ids, std::vector<float>& wts) {
  std::mt19937 rng(12345u + static_cast<uint32_t>(tokens));
  ids.resize(static_cast<size_t>(tokens) * kTopK);
  wts.resize(ids.size());
  std::vector<int> pool(kExperts);
  std::uniform_real_distribution<float> wd(0.1f, 1.0f);
  for (int t = 0; t < tokens; ++t) {
    std::iota(pool.begin(), pool.end(), 0);
    for (int k = 0; k < kTopK; ++k) {
      std::swap(pool[k], pool[k + rng() % (kExperts - k)]);
      ids[static_cast<size_t>(t) * kTopK + k] = pool[k];
      wts[static_cast<size_t>(t) * kTopK + k] = wd(rng);
    }
  }
}

struct Routing {
  DevBuf ids, wts;
  Routing(OnecatSession s, OnecatStream st, int tokens)
      : ids(s, static_cast<size_t>(tokens) * kTopK * 4),
        wts(s, static_cast<size_t>(tokens) * kTopK * 4) {
    std::vector<int32_t> h_ids;
    std::vector<float> h_w;
    make_routing(tokens, h_ids, h_w);
    CHECK_OK(onecat_memcpy_h2d_async(ids.ptr, h_ids.data(), ids.bytes, st));
    CHECK_OK(onecat_memcpy_h2d_async(wts.ptr, h_w.data(), wts.bytes, st));
    CHECK_OK(onecat_stream_sync(st));
  }
};

std::vector<int> g_tokens = {1, 4, 8, 256, 1024, 4096};
constexpr size_t kWorkspaceBytes = 3ull << 30;

struct Nvfp4Arm {
  OnecatQuantLayout layout;
  bool vec4;
  const char* label;
  const char* dump;
};

// The weight bytes are random, so every format is a valid input; the device
// decides which formats its kernels read (FRAG75 on Turing, QPN2 on Volta).
void bench_nvfp4(OnecatSession sess, OnecatStream stream, int warmup, int reps) {
  OnecatDeviceInfo info{};
  CHECK_OK(onecat_device_query(0, &info));
  const Nvfp4Arm raw_arm{ONECAT_LAYOUT_NVFP4_RAW, false, "nvfp4_grouped RAW",
                         "nvfp4_raw"};
  const std::vector<Nvfp4Arm> arms =
      info.sm_major * 10 + info.sm_minor >= 75
          ? std::vector<Nvfp4Arm>{raw_arm,
                                  {ONECAT_LAYOUT_NVFP4_FRAG75, false,
                                   "nvfp4_grouped FRAG75", "nvfp4_frag75"}}
          : std::vector<Nvfp4Arm>{raw_arm,
                                  {ONECAT_LAYOUT_NVFP4_QPN2, true,
                                   "nvfp4_grouped QPN2 vec4", "nvfp4_vec4"},
                                  {ONECAT_LAYOUT_NVFP4_QPN2, false,
                                   "nvfp4_grouped QPN2", "nvfp4_qpn2"}};
  const size_t w13_codes = static_cast<size_t>(kExperts) * 2 * kInter * kHidden / 2;
  const size_t w13_scales = static_cast<size_t>(kExperts) * 2 * kInter * kHidden / 16;
  const size_t w2_codes = static_cast<size_t>(kExperts) * kHidden * kInter / 2;
  const size_t w2_scales = static_cast<size_t>(kExperts) * kHidden * kInter / 16;
  DevBuf d_w13(sess, w13_codes), d_s13(sess, w13_scales);
  DevBuf d_w2(sess, w2_codes), d_s2(sess, w2_scales);
  DevBuf d_gs13(sess, kExperts * 4), d_gs2(sess, kExperts * 4);
  DevBuf d_ws(sess, kWorkspaceBytes);
  fill_bytes(d_w13.ptr, w13_codes, kRaw);
  fill_bytes(d_s13.ptr, w13_scales, kNvfp4Scale);
  fill_bytes(d_w2.ptr, w2_codes, kRaw);
  fill_bytes(d_s2.ptr, w2_scales, kNvfp4Scale);
  fill_uniform<float>(d_gs13.ptr, kExperts, 0.02f, 0.15f);
  fill_uniform<float>(d_gs2.ptr, kExperts, 0.02f, 0.15f);
  CHECK_CU(cudaDeviceSynchronize());

  for (int M : g_tokens) {
    DevBuf d_x(sess, static_cast<size_t>(M) * kHidden * 2);
    DevBuf d_out(sess, static_cast<size_t>(M) * kHidden * 2);
    fill_uniform<__half>(d_x.ptr, static_cast<size_t>(M) * kHidden, -1.0f, 1.0f);
    CHECK_CU(cudaDeviceSynchronize());
    Routing r(sess, stream, M);
    for (const Nvfp4Arm& arm : arms) {
      OnecatMoeNvfp4GroupedDesc gd{};
      gd.hidden_states = d_x.ptr;
      gd.w13_codes = d_w13.ptr;
      gd.w13_scales = d_s13.ptr;
      gd.w13_gscales = static_cast<const float*>(d_gs13.ptr);
      gd.w13_global_scale_host = 1.0f;
      gd.w2_codes = d_w2.ptr;
      gd.w2_scales = d_s2.ptr;
      gd.w2_gscales = static_cast<const float*>(d_gs2.ptr);
      gd.w2_global_scale_host = 1.0f;
      gd.expert_ids = static_cast<const int32_t*>(r.ids.ptr);
      gd.expert_weights = static_cast<const float*>(r.wts.ptr);
      gd.output = d_out.ptr;
      gd.workspace = d_ws.ptr;
      gd.workspace_bytes = d_ws.bytes;
      gd.num_tokens = M;
      gd.num_experts = kExperts;
      gd.top_k = kTopK;
      gd.hidden_size = kHidden;
      gd.intermediate_size = kInter;
      gd.swiglu_limit = 0.0f;
      gd.layout = arm.layout;
      gd.vec4_interleaved = arm.vec4;
      const Measure m = time_graph(sess, stream, 1, warmup, reps, [&] {
        CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &gd, stream));
      });
      record(arm.label, M, m);
      dump_output(arm.dump, M, d_out.ptr);
    }
  }
}

void bench_fp8(OnecatSession sess, OnecatStream stream, int warmup, int reps) {
  const int nb13 = (2 * kInter + 127) / 128, kb13 = kHidden / 128;
  const int nb2 = (kHidden + 127) / 128, kb2 = (kInter + 127) / 128;
  const size_t w13_bytes = static_cast<size_t>(kExperts) * 2 * kInter * kHidden;
  const size_t w2_bytes = static_cast<size_t>(kExperts) * kHidden * kInter;
  const size_t s13_n = static_cast<size_t>(kExperts) * nb13 * kb13;
  const size_t s2_n = static_cast<size_t>(kExperts) * nb2 * kb2;
  DevBuf d_w13(sess, w13_bytes), d_w2(sess, w2_bytes);
  DevBuf d_s13_f32(sess, s13_n * 4), d_s2_f32(sess, s2_n * 4);
  DevBuf d_s13(sess, s13_n * 2), d_s2(sess, s2_n * 2);
  DevBuf d_ws(sess, kWorkspaceBytes);
  fill_bytes(d_w13.ptr, w13_bytes, kFp8Code);
  fill_bytes(d_w2.ptr, w2_bytes, kFp8Code);
  fill_uniform<float>(d_s13_f32.ptr, s13_n, 0.25f, 1.0f);
  fill_uniform<float>(d_s2_f32.ptr, s2_n, 0.25f, 1.0f);
  CHECK_CU(cudaDeviceSynchronize());
  CHECK_OK(onecat_moe_fp8_prescale_f32_to_f16(
      static_cast<const float*>(d_s13_f32.ptr), d_s13.ptr,
      static_cast<int32_t>(s13_n), stream));
  CHECK_OK(onecat_moe_fp8_prescale_f32_to_f16(
      static_cast<const float*>(d_s2_f32.ptr), d_s2.ptr,
      static_cast<int32_t>(s2_n), stream));
  CHECK_OK(onecat_stream_sync(stream));

  for (int M : g_tokens) {
    DevBuf d_x(sess, static_cast<size_t>(M) * kHidden * 2);
    DevBuf d_out(sess, static_cast<size_t>(M) * kHidden * 2);
    fill_uniform<__half>(d_x.ptr, static_cast<size_t>(M) * kHidden, -1.0f, 1.0f);
    CHECK_CU(cudaDeviceSynchronize());
    Routing r(sess, stream, M);
    OnecatMoeSkinnyPrefillDesc desc{};
    desc.x = d_x.ptr;
    desc.w13_qcodes = d_w13.ptr;
    desc.w13_scales_f16 = d_s13.ptr;
    desc.w2_qcodes = d_w2.ptr;
    desc.w2_scales_f16 = d_s2.ptr;
    desc.topk_ids = static_cast<const int32_t*>(r.ids.ptr);
    desc.topk_weights = static_cast<const float*>(r.wts.ptr);
    desc.output = d_out.ptr;
    desc.workspace = d_ws.ptr;
    desc.workspace_bytes = d_ws.bytes;
    desc.num_tokens = M;
    desc.num_experts = kExperts;
    desc.top_k = kTopK;
    desc.hidden_size = kHidden;
    desc.inter_size = kInter;
    desc.swiglu_limit = 0.0f;
    const Measure m = time_graph(sess, stream, 2, warmup, reps, [&] {
      CHECK_OK(onecat_moe_skinny_fp8_prefill(&desc, stream));
    });
    record("fp8_prefill (sm75 m16n8k8)", M, m);
    dump_output("fp8_prefill", M, d_out.ptr);
  }
}

// cuBLAS FP16: `active` Experten (= min(S, E)) mit je m_e = ceil(S/active)
// Zeilen, W13-GEMM [m_e x H] x [H x 2I] und W2-GEMM [m_e x I] x [I x H].
// Ohne Routing, SwiGLU und Reduktion: reine GEMM-Zeit als Obergrenze. Bei
// ungleichmaessiger Aufteilung rechnet cuBLAS bis zu active*m_e - S Zeilen mehr.
void bench_cublas(OnecatSession sess, OnecatStream stream, int warmup, int reps) {
  const size_t w13_n = static_cast<size_t>(kExperts) * 2 * kInter * kHidden;
  const size_t w2_n = static_cast<size_t>(kExperts) * kHidden * kInter;
  DevBuf d_w13(sess, w13_n * 2), d_w2(sess, w2_n * 2);
  fill_uniform<__half>(d_w13.ptr, w13_n, -0.05f, 0.05f);
  fill_uniform<__half>(d_w2.ptr, w2_n, -0.05f, 0.05f);
  CHECK_CU(cudaDeviceSynchronize());

  cublasHandle_t handle = onecat::detail::unwrap_cublas(sess);
  CHECK_CUBLAS(cublasSetStream(handle, onecat::detail::unwrap_stream(stream)));
  const float one = 1.0f, zero = 0.0f;

  for (int M : g_tokens) {
    const int S = M * kTopK;
    const int active = std::min(S, kExperts);
    const int m_e = (S + active - 1) / active;
    const size_t rows = static_cast<size_t>(active) * m_e;
    DevBuf d_x(sess, rows * kHidden * 2);
    DevBuf d_mid(sess, rows * 2 * kInter * 2);
    DevBuf d_act(sess, rows * kInter * 2);
    DevBuf d_y(sess, rows * kHidden * 2);
    fill_uniform<__half>(d_x.ptr, rows * kHidden, -1.0f, 1.0f);
    fill_uniform<__half>(d_act.ptr, rows * kInter, -1.0f, 1.0f);
    CHECK_CU(cudaDeviceSynchronize());
    const Measure m = time_graph(sess, stream, 3, warmup, reps, [&] {
      CHECK_CUBLAS(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, 2 * kInter, m_e, kHidden, &one,
          d_w13.ptr, CUDA_R_16F, kHidden,
          static_cast<long long>(2) * kInter * kHidden, d_x.ptr, CUDA_R_16F,
          kHidden, static_cast<long long>(m_e) * kHidden, &zero, d_mid.ptr,
          CUDA_R_16F, 2 * kInter, static_cast<long long>(m_e) * 2 * kInter,
          active, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      CHECK_CUBLAS(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_T, CUBLAS_OP_N, kHidden, m_e, kInter, &one,
          d_w2.ptr, CUDA_R_16F, kInter,
          static_cast<long long>(kHidden) * kInter, d_act.ptr, CUDA_R_16F,
          kInter, static_cast<long long>(m_e) * kInter, &zero, d_y.ptr,
          CUDA_R_16F, kHidden, static_cast<long long>(m_e) * kHidden, active,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    });
    char label[64];
    std::snprintf(label, sizeof(label), "cublas_fp16 (%dx m=%d)", active, m_e);
    record(label, M, m);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string only;  // leer = alles; "nvfp4" | "fp8" | "cublas"
  std::vector<char*> pos;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--dump" && i + 1 < argc) {
      g_dump_dir = argv[++i];
    } else if (a == "--only" && i + 1 < argc) {
      only = argv[++i];
    } else if (a == "--shape" && i + 4 < argc) {
      kHidden = std::atoi(argv[++i]);
      kInter = std::atoi(argv[++i]);
      kExperts = std::atoi(argv[++i]);
      kTopK = std::atoi(argv[++i]);
    } else {
      pos.push_back(argv[i]);
    }
  }
  const int reps = !pos.empty() ? std::atoi(pos[0]) : 31;
  const int warmup = 5;
  if (pos.size() > 1) {
    g_tokens.clear();
    for (size_t i = 1; i < pos.size(); ++i) g_tokens.push_back(std::atoi(pos[i]));
  }
  OnecatDeviceInfo info{};
  CHECK_OK(onecat_device_query(0, &info));
  std::printf("Device 0: %s (sm_%d%d)  H=%d I=%d E=%d top_k=%d reps=%d warmup=%d graph=ja\n",
              info.name, info.sm_major, info.sm_minor, kHidden, kInter,
              kExperts, kTopK, reps, warmup);
  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_stream_create(sess, 0, &stream));

  if (only.empty() || only == "nvfp4") {
    std::printf("[NVFP4]\n");
    bench_nvfp4(sess, stream, warmup, reps);
  }
  if (only.empty() || only == "fp8") {
    std::printf("[FP8]\n");
    bench_fp8(sess, stream, warmup, reps);
  }
  if (only.empty() || only == "cublas") {
    std::printf("[cuBLAS FP16]\n");
    bench_cublas(sess, stream, warmup, reps);
  }

  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  return 0;
}
