// SPDX-License-Identifier: Apache-2.0
// Benchmark and error table: Turing kernel (mma.m16n8k8, ldmatrix) against the Volta kernel
// (mma.m8n8k4) of the grouped GQA decode/verify attention (flash_v100_paged_gqa_decode_kernel).
// Both run on the same card (sm_75) with the same inputs over the full path including the split-K
// combine (launch_paged_gqa_decode_arch with kSm70 and kSm75).
//
// Per shape: (1) error of both kernels against an FP64 reference (FP16 and INT8 KV), (2) difference
// new against old (max |delta|, relative RMS, share of bit-identical halves), (3) time: 5
// alternating pairs old/new, each run is a CUDA graph of `kLaunches` launches over 5 rotating
// cache copies (like the five layers of the drafter), mean per launch.
//
// Usage: bench_paged_gqa_decode_sm75 [device index [name filter]]

#include "onecat/ops_attention.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "kernels/attention/paged_attn_common.cuh"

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

struct Shape {
  const char* name;
  int num_seqs, num_kv_heads, num_q_heads, head_dim, q_len, kv_len, block_size;
  int sliding_window;
  bool causal;
  OnecatKvCodec codec;
};

float bits_to_float(uint16_t b) {
  __half h;
  std::memcpy(&h, &b, 2);
  return __half2float(h);
}

uint16_t float_to_bits(float f) {
  const __half h = __float2half(f);
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}

struct Case {
  Shape s;
  int max_blocks = 0, num_blocks = 0, num_tokens = 0;
  std::vector<uint16_t> q;
  std::vector<uint8_t> kv_k, kv_v;   // codec bytes
  std::vector<float> k_scale, v_scale;
  std::vector<int32_t> block_table, seq_lens, qsl;
  void* d_q = nullptr;
  void* d_k[kCopies] = {};
  void* d_v[kCopies] = {};
  void* d_ks = nullptr;
  void* d_vs = nullptr;
  int32_t* d_bt = nullptr;
  int32_t* d_sl = nullptr;
  int32_t* d_qsl = nullptr;
  void* d_out = nullptr;
  void* d_ws = nullptr;
  size_t ws_bytes = 64u << 20;
  size_t elem_bytes() const {
    return s.codec == ONECAT_KV_FP16 ? 2 : 1;
  }
};

float code_value(const Case& c, const std::vector<uint8_t>& cache, int64_t elem,
                 const std::vector<float>& scale, int64_t slot_head) {
  if (c.s.codec == ONECAT_KV_FP16) {
    uint16_t b;
    std::memcpy(&b, cache.data() + elem * 2, 2);
    return bits_to_float(b);
  }
  return static_cast<float>(static_cast<int8_t>(cache[elem])) * scale[slot_head];
}

void build(Case& c, std::mt19937& rng) {
  const Shape& s = c.s;
  std::normal_distribution<float> nd(0.0f, 1.0f);
  c.num_tokens = s.num_seqs * s.q_len;
  c.max_blocks = (s.kv_len + s.block_size - 1) / s.block_size;
  c.num_blocks = s.num_seqs * c.max_blocks + 3;
  const size_t q_elems = static_cast<size_t>(c.num_tokens) * s.num_q_heads * s.head_dim;
  c.q.resize(q_elems);
  for (auto& v : c.q) v = float_to_bits(nd(rng));
  const size_t kv_elems = static_cast<size_t>(c.num_blocks) * s.block_size * s.num_kv_heads * s.head_dim;
  c.kv_k.resize(kv_elems * c.elem_bytes());
  c.kv_v.resize(kv_elems * c.elem_bytes());
  const size_t slots = static_cast<size_t>(c.num_blocks) * s.block_size * s.num_kv_heads;
  c.k_scale.assign(slots, 1.0f);
  c.v_scale.assign(slots, 1.0f);
  if (s.codec == ONECAT_KV_FP16) {
    for (size_t i = 0; i < kv_elems; ++i) {
      const uint16_t kb = float_to_bits(nd(rng));
      const uint16_t vb = float_to_bits(nd(rng));
      std::memcpy(c.kv_k.data() + i * 2, &kb, 2);
      std::memcpy(c.kv_v.data() + i * 2, &vb, 2);
    }
  } else {
    std::uniform_int_distribution<int> ud(-100, 100);
    for (size_t i = 0; i < kv_elems; ++i) {
      c.kv_k[i] = static_cast<uint8_t>(static_cast<int8_t>(ud(rng)));
      c.kv_v[i] = static_cast<uint8_t>(static_cast<int8_t>(ud(rng)));
    }
    std::uniform_real_distribution<float> sd(0.005f, 0.02f);
    for (size_t i = 0; i < slots; ++i) {
      c.k_scale[i] = sd(rng);
      c.v_scale[i] = sd(rng);
    }
  }
  // Physical blocks in reverse order so the page table is not the identity.
  c.block_table.assign(static_cast<size_t>(s.num_seqs) * c.max_blocks, 0);
  for (int q = 0; q < s.num_seqs; ++q)
    for (int b = 0; b < c.max_blocks; ++b)
      c.block_table[static_cast<size_t>(q) * c.max_blocks + b] =
          c.num_blocks - 1 - (q * c.max_blocks + b);
  c.seq_lens.assign(s.num_seqs, s.kv_len);
  c.qsl.resize(s.num_seqs + 1);
  for (int q = 0; q <= s.num_seqs; ++q) c.qsl[q] = q * s.q_len;

  CHECK_CU(cudaMalloc(&c.d_q, c.q.size() * 2));
  CHECK_CU(cudaMemcpy(c.d_q, c.q.data(), c.q.size() * 2, cudaMemcpyHostToDevice));
  for (int i = 0; i < kCopies; ++i) {
    CHECK_CU(cudaMalloc(&c.d_k[i], c.kv_k.size()));
    CHECK_CU(cudaMalloc(&c.d_v[i], c.kv_v.size()));
    CHECK_CU(cudaMemcpy(c.d_k[i], c.kv_k.data(), c.kv_k.size(), cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(c.d_v[i], c.kv_v.data(), c.kv_v.size(), cudaMemcpyHostToDevice));
  }
  CHECK_CU(cudaMalloc(&c.d_ks, slots * 4));
  CHECK_CU(cudaMalloc(&c.d_vs, slots * 4));
  CHECK_CU(cudaMemcpy(c.d_ks, c.k_scale.data(), slots * 4, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(c.d_vs, c.v_scale.data(), slots * 4, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMalloc(&c.d_bt, c.block_table.size() * 4));
  CHECK_CU(cudaMemcpy(c.d_bt, c.block_table.data(), c.block_table.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMalloc(&c.d_sl, c.seq_lens.size() * 4));
  CHECK_CU(cudaMemcpy(c.d_sl, c.seq_lens.data(), c.seq_lens.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMalloc(&c.d_qsl, c.qsl.size() * 4));
  CHECK_CU(cudaMemcpy(c.d_qsl, c.qsl.data(), c.qsl.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMalloc(&c.d_out, q_elems * 2));
  CHECK_CU(cudaMalloc(&c.d_ws, c.ws_bytes));
}

void release(Case& c) {
  cudaFree(c.d_q);
  for (int i = 0; i < kCopies; ++i) {
    cudaFree(c.d_k[i]);
    cudaFree(c.d_v[i]);
  }
  cudaFree(c.d_ks);
  cudaFree(c.d_vs);
  cudaFree(c.d_bt);
  cudaFree(c.d_sl);
  cudaFree(c.d_qsl);
  cudaFree(c.d_out);
  cudaFree(c.d_ws);
}

OnecatPagedAttnDesc desc_of(const Case& c, int copy) {
  OnecatPagedAttnDesc d{};
  d.q = c.d_q;
  d.k_cache = c.d_k[copy];
  d.v_cache = c.d_v[copy];
  d.k_scales = c.d_ks;
  d.v_scales = c.d_vs;
  d.block_table = c.d_bt;
  d.seq_lens = c.d_sl;
  d.query_start_loc = c.d_qsl;
  d.output = c.d_out;
  d.workspace = c.d_ws;
  d.workspace_bytes = c.ws_bytes;
  d.num_seqs = c.s.num_seqs;
  d.num_tokens = c.num_tokens;
  d.max_q_len = c.s.q_len;
  d.max_kv_len = c.s.kv_len;
  d.max_blocks_per_seq = c.max_blocks;
  d.num_q_heads = c.s.num_q_heads;
  d.num_kv_heads = c.s.num_kv_heads;
  d.head_dim = c.s.head_dim;
  d.block_size = c.s.block_size;
  d.sliding_window = c.s.sliding_window;
  d.softmax_scale = 1.0f / std::sqrt(static_cast<float>(c.s.head_dim));
  d.kv_codec = c.s.codec;
  d.is_causal = c.s.causal;
  return d;
}

void launch(const Case& c, int copy, KernelArch arch, cudaStream_t stream = nullptr) {
  const OnecatPagedAttnDesc d = desc_of(c, copy);
  bool gate_applied = false;
  CHECK_OK(onecat::paged_attn_detail::launch_paged_gqa_decode_arch(&d, nullptr, gate_applied, stream, arch));
}

std::vector<uint16_t> run_once(const Case& c, KernelArch arch) {
  CHECK_CU(cudaMemset(c.d_out, 0, c.q.size() * 2));
  launch(c, 0, arch);
  CHECK_CU(cudaDeviceSynchronize());
  std::vector<uint16_t> out(c.q.size());
  CHECK_CU(cudaMemcpy(out.data(), c.d_out, out.size() * 2, cudaMemcpyDeviceToHost));
  return out;
}

// FP64 reference of the attention of every query row over the dequantised cache.
std::vector<double> reference(const Case& c) {
  const Shape& s = c.s;
  const int gqa = s.num_q_heads / s.num_kv_heads;
  std::vector<double> out(c.q.size(), 0.0);
  const double scale = 1.0 / std::sqrt(static_cast<double>(s.head_dim));
  std::vector<double> p(s.kv_len);
  for (int seq = 0; seq < s.num_seqs; ++seq) {
    for (int qi = 0; qi < s.q_len; ++qi) {
      const int q_pos = s.kv_len - s.q_len + qi;
      int lo = 0, hi = s.kv_len;
      if (s.sliding_window > 0) lo = std::max(0, q_pos - s.sliding_window + 1);
      if (s.causal) hi = std::min(hi, q_pos + 1);
      else if (s.sliding_window > 0) hi = std::min(hi, q_pos + s.sliding_window);
      for (int qh = 0; qh < s.num_q_heads; ++qh) {
        const int kvh = qh / gqa;
        const size_t qoff = (static_cast<size_t>(seq * s.q_len + qi) * s.num_q_heads + qh) * s.head_dim;
        double m = -1e300;
        for (int pos = lo; pos < hi; ++pos) {
          const int blk = c.block_table[static_cast<size_t>(seq) * c.max_blocks + pos / s.block_size];
          const int64_t slot_head = (static_cast<int64_t>(blk) * s.block_size + pos % s.block_size) * s.num_kv_heads + kvh;
          double dot = 0;
          for (int d = 0; d < s.head_dim; ++d)
            dot += static_cast<double>(bits_to_float(c.q[qoff + d])) *
                   code_value(c, c.kv_k, slot_head * s.head_dim + d, c.k_scale, slot_head);
          p[pos] = dot * scale;
          m = std::max(m, p[pos]);
        }
        double l = 0;
        for (int pos = lo; pos < hi; ++pos) {
          p[pos] = std::exp(p[pos] - m);
          l += p[pos];
        }
        for (int pos = lo; pos < hi; ++pos) {
          const int blk = c.block_table[static_cast<size_t>(seq) * c.max_blocks + pos / s.block_size];
          const int64_t slot_head = (static_cast<int64_t>(blk) * s.block_size + pos % s.block_size) * s.num_kv_heads + kvh;
          const double w = p[pos] / l;
          for (int d = 0; d < s.head_dim; ++d)
            out[qoff + d] += w * code_value(c, c.kv_v, slot_head * s.head_dim + d, c.v_scale, slot_head);
        }
      }
    }
  }
  return out;
}

struct Err {
  double rel_rms, max_abs;
};

Err err_vs_ref(const std::vector<uint16_t>& got, const std::vector<double>& ref) {
  double se = 0, sr = 0, mx = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double d = static_cast<double>(bits_to_float(got[i])) - ref[i];
    se += d * d;
    sr += ref[i] * ref[i];
    mx = std::max(mx, std::fabs(d));
  }
  return {std::sqrt(se / std::max(sr, 1e-30)), mx};
}

// Mean time per start of a CUDA-graph replay (like the drafter pass): the graph holds `kLaunches`
// starts over the cache copies, replayed after one warm-up replay.
float time_arch(const Case& c, KernelArch arch) {
  cudaStream_t stream;
  CHECK_CU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  cudaGraph_t graph;
  CHECK_CU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < kLaunches; ++i) launch(c, i % kCopies, arch, stream);
  CHECK_CU(cudaStreamEndCapture(stream, &graph));
  cudaGraphExec_t exec;
  CHECK_CU(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  cudaEvent_t e0, e1;
  CHECK_CU(cudaEventCreate(&e0));
  CHECK_CU(cudaEventCreate(&e1));
  CHECK_CU(cudaGraphLaunch(exec, stream));
  CHECK_CU(cudaStreamSynchronize(stream));
  CHECK_CU(cudaEventRecord(e0, stream));
  CHECK_CU(cudaGraphLaunch(exec, stream));
  CHECK_CU(cudaEventRecord(e1, stream));
  CHECK_CU(cudaEventSynchronize(e1));
  float ms = 0;
  CHECK_CU(cudaEventElapsedTime(&ms, e0, e1));
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(graph);
  cudaStreamDestroy(stream);
  return ms * 1000.0f / kLaunches;
}

float median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  const int dev = argc > 1 ? std::atoi(argv[1]) : 0;
  CHECK_CU(cudaSetDevice(dev));
  cudaDeviceProp prop{};
  CHECK_CU(cudaGetDeviceProperties(&prop, dev));
  std::printf("Device %d: %s (sm_%d%d)\n", dev, prop.name, prop.major, prop.minor);
  if (prop.major != 7 || prop.minor != 5) {
    std::fprintf(stderr, "only meaningful on sm_75\n");
    return 1;
  }

  const Shape shapes[] = {
      {"drafter k1=7 ctx300", 1, 8, 32, 128, 7, 300, 16, 0, true, ONECAT_KV_FP16},
      {"drafter k1=7 ctx2100", 1, 8, 32, 128, 7, 2100, 16, 0, true, ONECAT_KV_FP16},
      {"verify q8 ctx2100", 1, 8, 32, 128, 8, 2100, 64, 0, true, ONECAT_KV_FP16},
      {"decode q1 ctx8000", 1, 8, 32, 128, 1, 8000, 16, 0, true, ONECAT_KV_FP16},
      {"q5 (20 rows) ctx700", 1, 8, 32, 128, 5, 700, 16, 0, true, ONECAT_KV_FP16},
      {"4 seqs q7 ctx1000", 4, 8, 32, 128, 7, 1000, 16, 0, true, ONECAT_KV_FP16},
      {"window 128 q8 ctx1500", 1, 8, 32, 128, 8, 1500, 16, 128, true, ONECAT_KV_FP16},
      {"non-causal q4 ctx500", 1, 8, 32, 128, 4, 500, 16, 0, false, ONECAT_KV_FP16},
      {"head_dim 64 q7 ctx900", 1, 4, 16, 64, 7, 900, 16, 0, true, ONECAT_KV_FP16},
      {"INT8-KV q7 ctx900", 1, 8, 32, 128, 7, 900, 16, 0, true, ONECAT_KV_INT8_PER_TOKEN_HEAD},
      {"FP8-KV q7 ctx900 (against old only)", 1, 8, 32, 128, 7, 900, 16, 0, true, ONECAT_KV_FP8_E4M3},
  };

  std::mt19937 rng(1234);
  bool ok = true;
  std::printf("%-34s | RMS/ref old  new | max|d| new-old  RMS d/ref  equal %% | us old -> new (median of 5 pairs)  delta\n", "shape");
  for (const Shape& s : shapes) {
    if (argc > 2 && !std::strstr(s.name, argv[2])) continue;
    Case c;
    c.s = s;
    build(c, rng);
    const std::vector<uint16_t> old_out = run_once(c, KernelArch::kSm70);
    const std::vector<uint16_t> new_out = run_once(c, KernelArch::kSm75);

    double ref_old = -1, ref_new = -1;
    if (s.codec != ONECAT_KV_FP8_E4M3) {
      const std::vector<double> ref = reference(c);
      ref_old = err_vs_ref(old_out, ref).rel_rms;
      ref_new = err_vs_ref(new_out, ref).rel_rms;
      if (!(ref_new < 3e-3) || ref_new > 2.0 * ref_old + 1e-4) {
        std::printf("[FAIL] reference error too large\n");
        ok = false;
      }
    }
    double dmax = 0, d2 = 0, r2 = 0;
    size_t same = 0;
    for (size_t i = 0; i < old_out.size(); ++i) {
      const double a = bits_to_float(old_out[i]), b = bits_to_float(new_out[i]);
      dmax = std::max(dmax, std::fabs(a - b));
      d2 += (a - b) * (a - b);
      r2 += a * a;
      same += (old_out[i] == new_out[i]);
    }
    const double rel = std::sqrt(d2 / std::max(r2, 1e-30));
    if (rel > 3e-3) {
      std::printf("[FAIL] new-old too large\n");
      ok = false;
    }

    std::vector<float> t_old, t_new;
    for (int p = 0; p < kPairs; ++p) {
      t_old.push_back(time_arch(c, KernelArch::kSm70));
      t_new.push_back(time_arch(c, KernelArch::kSm75));
    }
    const float mo = median(t_old), mn = median(t_new);
    std::printf("%-34s | %.2e %.2e | %.3e  %.2e  %6.2f | %7.2f -> %7.2f  %+.1f%%\n", s.name,
                ref_old, ref_new, dmax, rel, 100.0 * same / old_out.size(), mo, mn,
                100.0 * (mn - mo) / mo);
    release(c);
  }
  std::printf(ok ? "ALL OK\n" : "FAIL\n");
  return ok ? 0 : 1;
}
