// SPDX-License-Identifier: Apache-2.0
// Benchmark and error table: Turing kernel (mma.m16n8k8, ldmatrix) against the Volta kernel
// (mma.m8n8k4) of the DFlash2 attention (onecat_spec_paged_gqa_fp16, M = 8 query rows, FP16 KV,
// h1 and g4 kernels). Both run on the same card (sm_75) with the same inputs
// (spec_paged_gqa_fp16_arch with kSm70 and kSm75). Per shape: error of both against an FP64
// reference, difference new against old, 5 alternating pairs (one CUDA graph of 100 launches over
// 5 KV copies each, mean per launch, median of the pairs).
//
// Usage: bench_dflash2_paged_gqa_sm75 [device index [name filter]]

#include "onecat/ops_attention.h"
#include "onecat/types.h"
#include "kernels/attention/dflash2_ctx_attn_sm75.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

#define CHECK_OK(expr)                                                         \
  do {                                                                         \
    OnecatStatus _st = (expr);                                                 \
    if (_st != ONECAT_OK) {                                                    \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %d '%s'\n", __FILE__, __LINE__, \
                   #expr, static_cast<int>(_st), onecat_last_error());         \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CU(expr)                                                         \
  do {                                                                         \
    cudaError_t _e = (expr);                                                   \
    if (_e != cudaSuccess) {                                                   \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %s\n", __FILE__, __LINE__,      \
                   #expr, cudaGetErrorString(_e));                             \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

using onecat::sm70::KernelArch;
constexpr int kCopies = 5;
constexpr int kLaunches = 100;
constexpr int kPairs = 5;
constexpr int kD = 128;
constexpr int kRows = 8;
int g_device = 0;

struct Shape {
  const char* name;
  int num_seqs, num_kv_heads, num_q_heads, kv_len, block_size, sliding_window;
  bool causal;
};

float to_f(uint16_t b) {
  __half h;
  std::memcpy(&h, &b, 2);
  return __half2float(h);
}
uint16_t to_bits(float f) {
  const __half h = __float2half(f);
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}

struct Case {
  Shape s;
  int max_blocks = 0, num_blocks = 0;
  std::vector<uint16_t> q, k, v;
  std::vector<int32_t> bt, sl;
  void* d_q = nullptr;
  void* d_k[kCopies] = {};
  void* d_v[kCopies] = {};
  int32_t* d_bt = nullptr;
  int32_t* d_sl = nullptr;
  void* d_out = nullptr;
  void* d_ws = nullptr;
  size_t ws_bytes = 64u << 20;
  uint32_t* d_done = nullptr;  // split-K arrival counters, zero between launches
  int done_slots = 0;
};

void build(Case& c, std::mt19937& rng) {
  const Shape& s = c.s;
  std::normal_distribution<float> nd(0.0f, 1.0f);
  c.max_blocks = (s.kv_len + s.block_size - 1) / s.block_size;
  c.num_blocks = s.num_seqs * c.max_blocks + 3;
  c.q.resize(static_cast<size_t>(s.num_seqs) * kRows * s.num_q_heads * kD);
  for (auto& x : c.q) x = to_bits(nd(rng));
  const size_t kv = static_cast<size_t>(c.num_blocks) * s.block_size * s.num_kv_heads * kD;
  c.k.resize(kv);
  c.v.resize(kv);
  for (size_t i = 0; i < kv; ++i) {
    c.k[i] = to_bits(nd(rng));
    c.v[i] = to_bits(nd(rng));
  }
  std::vector<int> perm(c.num_blocks);
  for (int i = 0; i < c.num_blocks; ++i) perm[i] = i;
  std::shuffle(perm.begin(), perm.end(), rng);
  c.bt.assign(static_cast<size_t>(s.num_seqs) * c.max_blocks, 0);
  for (int q = 0; q < s.num_seqs; ++q)
    for (int b = 0; b < c.max_blocks; ++b) c.bt[q * c.max_blocks + b] = perm[q * c.max_blocks + b];
  c.sl.assign(s.num_seqs, s.kv_len);
  // different lengths per sequence, the last one short
  for (int q = 1; q < s.num_seqs; ++q) c.sl[q] = std::max(1, s.kv_len - 37 * q);
}

void upload(Case& c) {
  const Shape& s = c.s;
  CHECK_CU(cudaMalloc(&c.d_q, c.q.size() * 2));
  CHECK_CU(cudaMemcpy(c.d_q, c.q.data(), c.q.size() * 2, cudaMemcpyHostToDevice));
  for (int i = 0; i < kCopies; ++i) {
    CHECK_CU(cudaMalloc(&c.d_k[i], c.k.size() * 2));
    CHECK_CU(cudaMalloc(&c.d_v[i], c.v.size() * 2));
    CHECK_CU(cudaMemcpy(c.d_k[i], c.k.data(), c.k.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(c.d_v[i], c.v.data(), c.v.size() * 2, cudaMemcpyHostToDevice));
  }
  CHECK_CU(cudaMalloc(&c.d_bt, c.bt.size() * 4));
  CHECK_CU(cudaMemcpy(c.d_bt, c.bt.data(), c.bt.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMalloc(&c.d_sl, c.sl.size() * 4));
  CHECK_CU(cudaMemcpy(c.d_sl, c.sl.data(), c.sl.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMalloc(&c.d_out, c.q.size() * 2));
  CHECK_CU(cudaMalloc(&c.d_ws, c.ws_bytes));
  c.done_slots = s.num_seqs * s.num_q_heads;
  CHECK_CU(cudaMalloc(&c.d_done, static_cast<size_t>(c.done_slots) * 4));
  CHECK_CU(cudaMemset(c.d_done, 0, static_cast<size_t>(c.done_slots) * 4));
  // The uploads run on the legacy default stream; the non-blocking benchmark stream does not wait.
  CHECK_CU(cudaDeviceSynchronize());
}

OnecatSpecPagedGqaDesc make_desc(const Case& c, int copy) {
  OnecatSpecPagedGqaDesc d{};
  d.q = c.d_q;
  d.k_cache = c.d_k[copy];
  d.v_cache = c.d_v[copy];
  d.block_table = c.d_bt;
  d.seq_lens = c.d_sl;
  d.output = c.d_out;
  d.workspace = c.d_ws;
  d.workspace_bytes = c.ws_bytes;
  d.split_counters = c.d_done;
  d.split_counter_slots = c.done_slots;
  d.num_seqs = c.s.num_seqs;
  d.max_blocks_per_seq = c.max_blocks;
  d.num_q_heads = c.s.num_q_heads;
  d.num_kv_heads = c.s.num_kv_heads;
  d.block_size = c.s.block_size;
  d.sliding_window = c.s.sliding_window;
  d.softmax_scale = 1.0f / std::sqrt(static_cast<float>(kD));
  d.is_causal = c.s.causal;
  return d;
}

OnecatStatus run(const Case& c, int copy, KernelArch arch, cudaStream_t st) {
  const OnecatSpecPagedGqaDesc d = make_desc(c, copy);
  return onecat::dflash2_detail::spec_paged_gqa_fp16_arch(&d, g_device, st, arch);
}

// FP64 reference: row r of the sequence sits at position max(N-8,0)+r.
void reference(const Case& c, std::vector<double>& out) {
  const Shape& s = c.s;
  const int G = s.num_q_heads / s.num_kv_heads;
  out.assign(c.q.size(), 0.0);
  const double scale = 1.0 / std::sqrt(static_cast<double>(kD));
  for (int req = 0; req < s.num_seqs; ++req) {
    const int N = c.sl[req];
    const int off = std::max(N - 8, 0);
    for (int h = 0; h < s.num_q_heads; ++h) {
      const int kvh = h / G;
      for (int r = 0; r < kRows; ++r) {
        const int qp = off + r;
        const int lo = s.sliding_window > 0 ? std::max(0, qp - (s.sliding_window - 1)) : 0;
        const int hi = s.causal ? std::min(N - 1, qp) : N - 1;
        std::vector<double> sc;
        double mx = -1e300;
        for (int key = lo; key <= hi; ++key) {
          const int blk = c.bt[req * c.max_blocks + key / s.block_size];
          const size_t base =
              ((static_cast<size_t>(blk) * s.block_size + key % s.block_size) * s.num_kv_heads + kvh) * kD;
          const size_t qb = (static_cast<size_t>(req * kRows + r) * s.num_q_heads + h) * kD;
          double dot = 0;
          for (int d = 0; d < kD; ++d) dot += static_cast<double>(to_f(c.q[qb + d])) * to_f(c.k[base + d]);
          sc.push_back(dot * scale);
          mx = std::max(mx, sc.back());
        }
        double den = 0;
        std::vector<double> acc(kD, 0.0);
        for (int key = lo; key <= hi; ++key) {
          const double p = std::exp(sc[key - lo] - mx);
          den += p;
          const int blk = c.bt[req * c.max_blocks + key / s.block_size];
          const size_t base =
              ((static_cast<size_t>(blk) * s.block_size + key % s.block_size) * s.num_kv_heads + kvh) * kD;
          for (int d = 0; d < kD; ++d) acc[d] += p * to_f(c.v[base + d]);
        }
        const size_t ob = (static_cast<size_t>(req * kRows + r) * s.num_q_heads + h) * kD;
        for (int d = 0; d < kD; ++d) out[ob + d] = den > 0 ? acc[d] / den : 0.0;
      }
    }
  }
}

std::vector<uint16_t> fetch(const Case& c) {
  std::vector<uint16_t> o(c.q.size());
  CHECK_CU(cudaMemcpy(o.data(), c.d_out, o.size() * 2, cudaMemcpyDeviceToHost));
  return o;
}

double rms_rel(const std::vector<uint16_t>& a, const std::vector<double>& ref) {
  double e = 0, n = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = to_f(a[i]) - ref[i];
    e += d * d;
    n += ref[i] * ref[i];
  }
  return std::sqrt(e / std::max(n, 1e-30));
}

double time_graph(const Case& c, KernelArch arch, cudaStream_t cs) {
  cudaGraph_t g;
  cudaGraphExec_t ge;
  CHECK_CU(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < kLaunches; ++i) CHECK_OK(run(c, i % kCopies, arch, cs));
  CHECK_CU(cudaStreamEndCapture(cs, &g));
  CHECK_CU(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
  CHECK_CU(cudaGraphLaunch(ge, cs));
  CHECK_CU(cudaStreamSynchronize(cs));
  cudaEvent_t e0, e1;
  CHECK_CU(cudaEventCreate(&e0));
  CHECK_CU(cudaEventCreate(&e1));
  CHECK_CU(cudaEventRecord(e0, cs));
  CHECK_CU(cudaGraphLaunch(ge, cs));
  CHECK_CU(cudaEventRecord(e1, cs));
  CHECK_CU(cudaEventSynchronize(e1));
  float ms = 0;
  CHECK_CU(cudaEventElapsedTime(&ms, e0, e1));
  CHECK_CU(cudaGraphExecDestroy(ge));
  CHECK_CU(cudaGraphDestroy(g));
  CHECK_CU(cudaEventDestroy(e0));
  CHECK_CU(cudaEventDestroy(e1));
  return 1000.0 * ms / kLaunches;
}

}  // namespace

int main(int argc, char** argv) {
  const int device = argc > 1 ? std::atoi(argv[1]) : 0;
  const char* filter = argc > 2 ? argv[2] : nullptr;
  CHECK_CU(cudaSetDevice(device));
  cudaDeviceProp prop;
  CHECK_CU(cudaGetDeviceProperties(&prop, device));
  std::printf("Device %d: %s (sm_%d%d)\n", device, prop.name, prop.major, prop.minor);
  if (prop.major != 7 || prop.minor != 5) {
    std::printf("not an sm_75 device, aborting\n");
    return 2;
  }
  g_device = device;
  cudaStream_t cs;
  CHECK_CU(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));

  const Shape shapes[] = {
      {"h1 drafter ctx300 H16/2", 1, 2, 16, 300, 16, 0, true},
      {"h1 ctx2100 H16/2", 1, 2, 16, 2100, 16, 0, true},
      {"h1 2 seqs ctx1200 H16/2", 2, 2, 16, 1200, 16, 0, true},
      {"h1 block64 ctx3000", 1, 2, 16, 3000, 64, 0, true},
      {"h1 block8 ctx500 (no fast path)", 1, 2, 16, 500, 8, 0, true},
      {"h1 block24 ctx500 (not a power of 2)", 1, 2, 16, 500, 24, 0, true},
      {"h1 window128 ctx1500", 1, 2, 16, 1500, 16, 128, true},
      {"h1 non-causal ctx500", 1, 2, 16, 500, 16, 0, false},
      {"h1 short N=5", 1, 2, 16, 5, 16, 0, true},
      {"h1 short N=21", 1, 2, 16, 21, 16, 0, true},
      {"g4 ctx20000 H16/2", 1, 2, 16, 20000, 16, 0, true},
      {"g4 3 seqs ctx1000 H16/2", 3, 2, 16, 1000, 16, 0, true},
      {"g4 window256 3 seqs ctx2000", 3, 2, 16, 2000, 16, 256, true},
  };
  std::mt19937 rng(12345);
  bool all_ok = true;
  std::printf("%-36s %9s %9s %9s %8s | %8s %8s %7s\n", "shape", "RMS old", "RMS new", "new-old",
              "equal %", "old us", "new us", "diff %");
  for (const Shape& sh : shapes) {
    if (filter != nullptr && std::strstr(sh.name, filter) == nullptr) continue;
    Case c;
    c.s = sh;
    build(c, rng);
    upload(c);
    std::vector<double> ref;
    reference(c, ref);
    CHECK_OK(run(c, 0, KernelArch::kSm70, cs));
    CHECK_CU(cudaStreamSynchronize(cs));
    const std::vector<uint16_t> old_out = fetch(c);
    CHECK_CU(cudaMemset(c.d_out, 0xFF, c.q.size() * 2));
    CHECK_OK(run(c, 0, KernelArch::kSm75, cs));
    CHECK_CU(cudaStreamSynchronize(cs));
    const std::vector<uint16_t> new_out = fetch(c);
    double dd = 0, nn = 0;
    size_t same = 0;
    for (size_t i = 0; i < new_out.size(); ++i) {
      const double d = to_f(new_out[i]) - to_f(old_out[i]);
      dd += d * d;
      nn += static_cast<double>(to_f(old_out[i])) * to_f(old_out[i]);
      same += new_out[i] == old_out[i];
    }
    const double r_old = rms_rel(old_out, ref);
    const double r_new = rms_rel(new_out, ref);
    std::vector<double> t_old, t_new;
    for (int p = 0; p < kPairs; ++p) {
      t_old.push_back(time_graph(c, KernelArch::kSm70, cs));
      t_new.push_back(time_graph(c, KernelArch::kSm75, cs));
    }
    std::sort(t_old.begin(), t_old.end());
    std::sort(t_new.begin(), t_new.end());
    const bool ok = std::isfinite(r_new) && r_new < 2.0 * std::max(r_old, 1e-3);
    all_ok &= ok;
    std::printf("%-36s %9.2e %9.2e %9.2e %8.2f | %8.2f %8.2f %+6.1f%% %s\n", sh.name, r_old, r_new,
                std::sqrt(dd / std::max(nn, 1e-30)), 100.0 * same / new_out.size(), t_old[2],
                t_new[2], 100.0 * (t_new[2] / t_old[2] - 1.0), ok ? "" : "FAIL");
    cudaFree(c.d_q);
    for (int i = 0; i < kCopies; ++i) {
      cudaFree(c.d_k[i]);
      cudaFree(c.d_v[i]);
    }
    cudaFree(c.d_bt);
    cudaFree(c.d_sl);
    cudaFree(c.d_out);
    cudaFree(c.d_ws);
    cudaFree(c.d_done);
  }
  std::printf(all_ok ? "ALL OK\n" : "FAIL\n");
  CHECK_CU(cudaStreamDestroy(cs));
  return all_ok ? 0 : 1;
}
