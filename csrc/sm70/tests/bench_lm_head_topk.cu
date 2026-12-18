// SPDX-License-Identifier: Apache-2.0
// Timing and quality (not a CTest): unary Top-K of the DFlash2 draft head over an FP8 target
// head with real weights (GLM-5.3-Flash: lm_head MXFP8 [154880, 4096], E8M0 scales per 1 x 32).
// Per card it compares
//   (a)  onecat_lm_head_fp8_topk straight on the FP8 codes (no extra memory),
//   (b0) onecat_lm_head_int8_qpn8_topk_sm70 on an INT8-QPN8 copy of the head,
//   (b1) like (b0) with FP16 re-scoring (needs an FP16 copy as well),
//   (c)  onecat_gemm_fp8 (FP16 logits of all rows) + onecat_local_topk_fp16,
//   (c1) like (c), one row per head read (head buffer with a single logit row).
// Timing: one CUDA graph per variant, `pairs` pairs of rounds alternating forward / backward,
// per round the median over `iters` launches; output is the median (min..max) over the rounds
// in us. Quality: exact f64 reference on the CPU (FP16 inputs times E4M3 times 2^(e-127)),
// coverage of the Top-K sets, order, gap between rank k and k+1.
//
// Usage: bench_lm_head_topk <checkpoint-dir> [rows] [pairs] [iters] [--timing-only]
// --timing-only skips the f64 reference and the quality table (it takes minutes for many rows).

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace {

#define CHECK_OK(expr)                                                                 \
  do {                                                                                 \
    OnecatStatus _st = (expr);                                                         \
    if (_st != ONECAT_OK) {                                                            \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %d '%s'\n", __FILE__, __LINE__, #expr, \
                   static_cast<int>(_st), onecat_last_error());                       \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

#define CHECK_CU(expr)                                                                 \
  do {                                                                                 \
    cudaError_t _e = (expr);                                                           \
    if (_e != cudaSuccess) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %s\n", __FILE__, __LINE__, #expr,      \
                   cudaGetErrorString(_e));                                            \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

constexpr int kTopK = 16;

// ---- safetensors: one tensor by name (shard from model.safetensors.index.json) ----
std::string slurp(const std::string& path, size_t max_bytes) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", path.c_str());
    std::exit(2);
  }
  std::string s(max_bytes, '\0');
  f.read(s.data(), static_cast<std::streamsize>(max_bytes));
  s.resize(static_cast<size_t>(f.gcount()));
  return s;
}

std::string json_string_after(const std::string& js, const std::string& key) {
  const size_t p = js.find("\"" + key + "\"");
  const size_t q = js.find('"', js.find(':', p) + 1);
  return js.substr(q + 1, js.find('"', q + 1) - q - 1);
}

struct TensorLoc {
  std::string file;
  size_t begin, end;
};

TensorLoc locate(const std::string& dir, const std::string& name) {
  const std::string index = slurp(dir + "/model.safetensors.index.json", 64u << 20);
  TensorLoc loc{dir + "/" + json_string_after(index, name), 0, 0};
  std::ifstream f(loc.file, std::ios::binary);
  uint64_t header_len = 0;
  f.read(reinterpret_cast<char*>(&header_len), 8);
  std::string header(header_len, '\0');
  f.read(header.data(), static_cast<std::streamsize>(header_len));
  const size_t p = header.find("\"" + name + "\"");
  const size_t off = header.find("data_offsets", p);
  const size_t lb = header.find('[', off);
  loc.begin = 8 + header_len + std::stoull(header.substr(lb + 1));
  loc.end = 8 + header_len + std::stoull(header.substr(header.find(',', lb) + 1));
  return loc;
}

std::vector<uint8_t> read_range(const TensorLoc& loc, size_t offset, size_t len) {
  std::ifstream f(loc.file, std::ios::binary);
  f.seekg(static_cast<std::streamoff>(loc.begin + offset));
  std::vector<uint8_t> out(len);
  f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(len));
  return out;
}

// ---- number formats ----
double e4m3(uint8_t b) {
  const double sign = (b & 0x80) ? -1.0 : 1.0;
  const int exp = (b >> 3) & 15, man = b & 7;
  if (exp == 0) return sign * man / 8.0 * std::ldexp(1.0, -6);
  return sign * (1.0 + man / 8.0) * std::ldexp(1.0, exp - 7);
}

uint16_t to_half(float v) { return static_cast<__half_raw>(__float2half_rn(v)).x; }
float from_half(uint16_t h) {
  __half_raw r;
  r.x = h;
  return __half2float(__half(r));
}
float bf16(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct Head {
  int n = 154880, k = 4096;
  std::vector<uint8_t> codes;
  std::vector<uint8_t> e8m0;  // [n, k / 32] as stored in the checkpoint (what (a) reads)
  std::vector<float> scales;  // [n, k / 32] the same scales as FP32 (reference, (b), (c))
  std::vector<float> norm;
  double deq(int row, int col) const {
    return e4m3(codes[static_cast<size_t>(row) * k + col]) * scales[row * (k / 32) + col / 32];
  }
};

// ---- input rows: three families, normalised like the final norm does ----
std::vector<uint16_t> normed(const std::vector<double>& raw, const Head& h) {
  double ss = 0.0;
  for (double v : raw) ss += v * v;
  const double inv = 1.0 / std::sqrt(ss / raw.size() + 1e-5);
  std::vector<uint16_t> out(raw.size());
  for (size_t i = 0; i < raw.size(); ++i) out[i] = to_half(static_cast<float>(raw[i] * inv * h.norm[i]));
  return out;
}

std::vector<uint16_t> family_rows(int family, int rows, const Head& h,
                                  const std::string& dir) {
  std::vector<uint16_t> x;
  uint64_t st = 0x2545f4914f6cdd1dull + static_cast<uint64_t>(family) * 7919u;
  auto rnd = [&]() {
    st ^= st << 13;
    st ^= st >> 7;
    st ^= st << 17;
    return st;
  };
  const TensorLoc emb = family == 2 ? locate(dir, "model.language_model.embed_tokens.weight")
                                    : TensorLoc{};
  for (int r = 0; r < rows; ++r) {
    std::vector<double> raw(h.k);
    if (family == 0) {  // flat: random magnitudes 2^-4 .. 2, random signs
      for (auto& v : raw) {
        const uint64_t u = rnd();
        v = ((u >> 63) ? -1.0 : 1.0) * std::ldexp(1.0 + ((u >> 40) & 1023) / 1024.0,
                                                   -4 + static_cast<int>((u >> 20) % 6));
      }
    } else if (family == 1) {  // peaked: three head rows plus noise
      const int ids[3] = {static_cast<int>(rnd() % h.n), static_cast<int>(rnd() % h.n),
                          static_cast<int>(rnd() % h.n)};
      for (int c = 0; c < h.k; ++c) {
        const double noise = (static_cast<double>(rnd() % 2000001) / 1e6 - 1.0) * 0.02;
        raw[c] = h.deq(ids[0], c) + 0.5 * h.deq(ids[1], c) + 0.25 * h.deq(ids[2], c) + noise;
      }
    } else {  // real token embeddings
      const int tok = static_cast<int>(rnd() % h.n);
      const auto bytes = read_range(emb, static_cast<size_t>(tok) * h.k * 2, h.k * 2);
      for (int c = 0; c < h.k; ++c) raw[c] = bf16(static_cast<uint16_t>(bytes[2 * c] | (bytes[2 * c + 1] << 8)));
    }
    const auto row = normed(raw, h);
    x.insert(x.end(), row.begin(), row.end());
  }
  return x;
}

struct Cand {
  double v;
  int id;
};

// Exact scores of all rows, sorted best first (ties: smaller id), first kTopK + 1 kept.
std::vector<std::vector<Cand>> reference(const Head& h, const std::vector<uint16_t>& x, int rows) {
  std::vector<std::vector<Cand>> out(rows);
  std::vector<double> lut(256);
  for (int b = 0; b < 256; ++b) lut[b] = e4m3(static_cast<uint8_t>(b));
  for (int r = 0; r < rows; ++r) {
    std::vector<double> xr(h.k);
    for (int c = 0; c < h.k; ++c) xr[c] = from_half(x[static_cast<size_t>(r) * h.k + c]);
    std::vector<double> scores(h.n);
    const int threads = 16;
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
      pool.emplace_back([&, t]() {
        for (int v = t; v < h.n; v += threads) {
          double acc = 0.0;
          const uint8_t* cr = h.codes.data() + static_cast<size_t>(v) * h.k;
          for (int blk = 0; blk < h.k / 32; ++blk) {
            double part = 0.0;
            for (int c = blk * 32; c < blk * 32 + 32; ++c) part += xr[c] * lut[cr[c]];
            acc += part * h.scales[v * (h.k / 32) + blk];
          }
          scores[v] = acc;
        }
      });
    }
    for (auto& th : pool) th.join();
    std::vector<Cand> all(h.n);
    for (int v = 0; v < h.n; ++v) all[v] = {scores[v], v};
    std::partial_sort(all.begin(), all.begin() + kTopK + 1, all.end(), [](const Cand& a, const Cand& b) {
      return a.v > b.v || (a.v == b.v && a.id < b.id);
    });
    out[r].assign(all.begin(), all.begin() + kTopK + 1);
  }
  return out;
}

__global__ void dequant_fp16_kernel(const uint8_t* codes, const float* scales, __half* out,
                                    size_t total, int k) {
  for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < total;
       i += static_cast<size_t>(gridDim.x) * blockDim.x) {
    const uint8_t b = codes[i];
    const int exp = (b >> 3) & 15, man = b & 7;
    float v = exp == 0 ? man / 8.0f * ldexpf(1.0f, -6) : (1.0f + man / 8.0f) * ldexpf(1.0f, exp - 7);
    if (b & 0x80) v = -v;
    const size_t row = i / k;
    out[i] = __float2half_rn(v * scales[row * (k / 32) + (i % k) / 32]);
  }
}

struct Variant {
  std::string name;
  std::function<void()> launch;  // writes kTopK (vals, ids) per row into `vals`/`ids`
  float* vals;
  int32_t* ids;
  OnecatGraphCache cache = nullptr;
  std::vector<double> round_us;
};

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr,
                 "usage: bench_lm_head_topk <checkpoint-dir> [rows] [pairs] [iters] [--timing-only]\n");
    return 2;
  }
  const std::string dir = argv[1];
  const int rows = argc > 2 ? std::atoi(argv[2]) : 6;
  const int pairs = argc > 3 ? std::atoi(argv[3]) : 5;
  const int iters = argc > 4 ? std::atoi(argv[4]) : 20;
  const bool timing_only = argc > 5 && std::strcmp(argv[5], "--timing-only") == 0;

  Head h;
  {
    const TensorLoc w = locate(dir, "lm_head.weight");
    const TensorLoc s = locate(dir, "lm_head.weight_scale");
    const TensorLoc nm = locate(dir, "model.language_model.norm.weight");
    h.codes = read_range(w, 0, w.end - w.begin);
    h.e8m0 = read_range(s, 0, s.end - s.begin);
    h.scales.resize(h.e8m0.size());
    for (size_t i = 0; i < h.e8m0.size(); ++i) {
      h.scales[i] = std::ldexp(1.0f, static_cast<int>(h.e8m0[i]) - 127);
    }
    const auto nb = read_range(nm, 0, nm.end - nm.begin);
    h.norm.resize(h.k);
    std::memcpy(h.norm.data(), nb.data(), nb.size());
  }
  const char* family_names[3] = {"flat", "peaked", "embed"};
  // The timing runs on family 2 (real embeddings); the quality table needs all three and the
  // exact reference.
  const int first_family = timing_only ? 2 : 0;
  std::vector<uint16_t> x_all;
  for (int f = first_family; f < 3; ++f) {
    const auto xf = family_rows(f, rows, h, dir);
    x_all.insert(x_all.end(), xf.begin(), xf.end());
  }
  const int total_rows = (3 - first_family) * rows;
  const auto ref = timing_only ? std::vector<std::vector<Cand>>{} : reference(h, x_all, total_rows);

  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  OnecatStream stream = nullptr;
  CHECK_OK(onecat_stream_create(sess, 0, &stream));
  auto dev_alloc = [&](size_t bytes) {
    void* p = nullptr;
    CHECK_OK(onecat_vram_alloc(sess, bytes, &p));
    return p;
  };
  const size_t nk = static_cast<size_t>(h.n) * h.k;
  void* d_codes = dev_alloc(nk);
  void* d_scales = dev_alloc(h.scales.size() * 4);
  void* d_e8m0 = dev_alloc(h.e8m0.size());
  void* d_x = dev_alloc(x_all.size() * 2);
  CHECK_CU(cudaMemcpy(d_codes, h.codes.data(), nk, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_scales, h.scales.data(), h.scales.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_e8m0, h.e8m0.data(), h.e8m0.size(), cudaMemcpyHostToDevice));
  CHECK_CU(cudaMemcpy(d_x, x_all.data(), x_all.size() * 2, cudaMemcpyHostToDevice));
  auto* d_fp16 = static_cast<__half*>(dev_alloc(nk * 2));
  dequant_fp16_kernel<<<4096, 256>>>(static_cast<uint8_t*>(d_codes), static_cast<float*>(d_scales), d_fp16, nk, h.k);
  CHECK_CU(cudaDeviceSynchronize());
  void* d_q8 = dev_alloc(nk);
  void* d_q8s = dev_alloc(static_cast<size_t>(h.k / 128) * h.n * 2);
  const void* srcs[1] = {d_fp16};
  const int32_t n_list[1] = {h.n};
  CHECK_OK(onecat_int8_qpn8_quant_pack_fp16(srcs, n_list, 1, d_q8, d_q8s, h.k, stream));
  void* d_logits = dev_alloc(static_cast<size_t>(rows) * h.n * 2);
  const size_t ws_bytes = onecat_lm_head_fp8_topk_workspace_bytes(rows, kTopK);
  void* d_ws = dev_alloc(ws_bytes);
  void* d_ws_gemm = dev_alloc(64u << 20);
  CHECK_OK(onecat_stream_sync(stream));

  std::vector<Variant> vars;
  auto out_bufs = [&]() {
    return std::make_pair(static_cast<float*>(dev_alloc(static_cast<size_t>(rows) * kTopK * 4)),
                          static_cast<int32_t*>(dev_alloc(static_cast<size_t>(rows) * kTopK * 4)));
  };
  const __half* x_cur = nullptr;  // rows of the family being run
  auto x_ptr = [&]() { return x_cur; };
  {
    auto [v, i] = out_bufs();
    vars.push_back({"(a)  FP8 Top-K direct", [&, v, i]() {
                      OnecatLmHeadFp8TopkDesc d{};
                      d.input = x_ptr();
                      d.weight_codes = d_codes;
                      d.weight_scales = static_cast<const uint8_t*>(d_e8m0);
                      d.out_vals = v;
                      d.out_ids = i;
                      d.workspace = d_ws;
                      d.workspace_bytes = ws_bytes;
                      d.m = rows;
                      d.n = h.n;
                      d.k = h.k;
                      d.top_k = kTopK;
                      CHECK_OK(onecat_lm_head_fp8_topk(&d, stream));
                    }, v, i});
  }
  for (int certify = 0; certify < 2; ++certify) {
    auto [v, i] = out_bufs();
    vars.push_back({certify ? "(b1) QPN8 copy + FP16 re-scoring" : "(b0) QPN8 copy",
                    [&, v, i, certify]() {
                      OnecatLmHeadQpnDesc d{};
                      d.input = x_ptr();
                      d.codes = d_q8;
                      d.scales_f16 = d_q8s;
                      d.fp16_weight = certify ? d_fp16 : nullptr;
                      d.out_vals = v;
                      d.out_ids = i;
                      d.m = rows;
                      d.n = h.n;
                      d.k = h.k;
                      CHECK_OK(onecat_lm_head_int8_qpn8_topk_sm70(&d, kTopK, stream));
                    }, v, i});
  }
  for (int per_row = 0; per_row < 2; ++per_row) {
    auto [v, i] = out_bufs();
    vars.push_back({per_row ? "(c1) logits per row + local_topk" : "(c)  logits + local_topk",
                    [&, v, i, per_row]() {
                      const int chunk = per_row ? 1 : rows;
                      for (int r0 = 0; r0 < rows; r0 += chunk) {
                        OnecatGemmFp8Desc g{};
                        g.input = x_ptr() + static_cast<size_t>(r0) * h.k;
                        g.weight_codes = d_codes;
                        g.weight_scales = d_scales;
                        g.output = d_logits;
                        g.workspace = d_ws_gemm;
                        g.workspace_bytes = 64u << 20;
                        g.m = chunk;
                        g.n = h.n;
                        g.k = h.k;
                        g.block_n = 1;
                        g.block_k = 32;
                        g.layout = ONECAT_LAYOUT_FP8_BLOCK32;
                        CHECK_OK(onecat_gemm_fp8(sess, &g, stream));
                        OnecatLocalTopkDesc t{};
                        t.logits = d_logits;
                        t.out_topk_vals = v + static_cast<size_t>(r0) * kTopK;
                        t.out_topk_ids = i + static_cast<size_t>(r0) * kTopK;
                        t.num_rows = chunk;
                        t.local_vocab_size = h.n;
                        t.k = kTopK;
                        t.rows_per_seq = 1;
                        CHECK_OK(onecat_local_topk_fp16(&t, stream));
                      }
                    }, v, i});
  }

  // ---- quality: every family, every variant ----
  if (!timing_only) {
    std::printf("Quality against the exact f64 reference, Top-%d, %d rows per family\n", kTopK, rows);
    std::printf("%-40s %-6s %10s %8s %12s\n", "variant", "family", "coverage", "order", "max|dvalue|");
  }
  for (int f = 0; f < 3 && !timing_only; ++f) {
    x_cur = static_cast<const __half*>(d_x) + static_cast<size_t>(f) * rows * h.k;
    for (auto& var : vars) {
      var.launch();
      CHECK_OK(onecat_stream_sync(stream));
      std::vector<float> vals(static_cast<size_t>(rows) * kTopK);
      std::vector<int32_t> ids(vals.size());
      CHECK_CU(cudaMemcpy(vals.data(), var.vals, vals.size() * 4, cudaMemcpyDeviceToHost));
      CHECK_CU(cudaMemcpy(ids.data(), var.ids, ids.size() * 4, cudaMemcpyDeviceToHost));
      int hit = 0, order = 0;
      double max_dv = 0.0;
      for (int r = 0; r < rows; ++r) {
        const auto& want = ref[f * rows + r];
        bool same_order = true;
        for (int j = 0; j < kTopK; ++j) {
          const int id = ids[r * kTopK + j];
          same_order &= (id == want[j].id);
          for (int w = 0; w < kTopK; ++w) {
            if (want[w].id == id) {
              ++hit;
              max_dv = std::max(max_dv, std::fabs(vals[r * kTopK + j] - want[w].v));
            }
          }
        }
        order += same_order;
      }
      std::printf("%-40s %-6s %4d/%-5d %3d/%-4d %12.3e\n", var.name.c_str(), family_names[f], hit,
                  rows * kTopK, order, rows, max_dv);
    }
  }
  if (!timing_only) {
    std::printf("Gap rank %d to %d of the reference (minimum over rows) per family:", kTopK, kTopK + 1);
    for (int f = 0; f < 3; ++f) {
      double gap = 1e30;
      for (int r = 0; r < rows; ++r) gap = std::min(gap, ref[f * rows + r][kTopK - 1].v - ref[f * rows + r][kTopK].v);
      std::printf(" %s %.3e", family_names[f], gap);
    }
    std::printf("\n");
  }

  // ---- time: graphs, alternating rounds, family 2 (real embeddings) ----
  x_cur = static_cast<const __half*>(d_x) + static_cast<size_t>(2 - first_family) * rows * h.k;
  uint64_t key = 1;
  for (auto& var : vars) {
    var.launch();
    CHECK_OK(onecat_stream_sync(stream));
    CHECK_OK(onecat_graph_cache_create(sess, &var.cache));
    CHECK_OK(onecat_graph_begin_capture(var.cache, stream));
    var.launch();
    CHECK_OK(onecat_graph_end_capture(var.cache, key, stream));
    for (int w = 0; w < 5; ++w) CHECK_OK(onecat_graph_launch(var.cache, key, stream));
  }
  CHECK_OK(onecat_stream_sync(stream));
  OnecatEvent ev_a = nullptr, ev_b = nullptr;
  CHECK_OK(onecat_event_create(sess, true, &ev_a));
  CHECK_OK(onecat_event_create(sess, true, &ev_b));
  for (int round = 0; round < 2 * pairs; ++round) {
    for (size_t vi = 0; vi < vars.size(); ++vi) {
      auto& var = vars[(round & 1) ? vars.size() - 1 - vi : vi];
      std::vector<double> us;
      for (int it = 0; it < iters; ++it) {
        CHECK_OK(onecat_event_record(ev_a, stream));
        CHECK_OK(onecat_graph_launch(var.cache, key, stream));
        CHECK_OK(onecat_event_record(ev_b, stream));
        CHECK_OK(onecat_event_sync(ev_b));
        float t_us = 0.0f;
        CHECK_OK(onecat_event_elapsed_us(ev_a, ev_b, &t_us));
        us.push_back(t_us);
      }
      var.round_us.push_back(median(us));
    }
  }
  int dev = 0;
  cudaDeviceProp prop{};
  CHECK_CU(cudaGetDevice(&dev));
  CHECK_CU(cudaGetDeviceProperties(&prop, dev));
  // Reference bandwidth: device-to-device copy of the code bytes (read + write).
  void* d_copy = dev_alloc(nk);
  std::vector<double> copy_us;
  cudaEvent_t c0, c1;
  CHECK_CU(cudaEventCreate(&c0));
  CHECK_CU(cudaEventCreate(&c1));
  for (int it = 0; it < 5; ++it) {
    CHECK_CU(cudaEventRecord(c0, nullptr));
    CHECK_CU(cudaMemcpyAsync(d_copy, d_codes, nk, cudaMemcpyDeviceToDevice, nullptr));
    CHECK_CU(cudaEventRecord(c1, nullptr));
    CHECK_CU(cudaEventSynchronize(c1));
    float ms = 0.0f;
    CHECK_CU(cudaEventElapsedTime(&ms, c0, c1));
    copy_us.push_back(ms * 1000.0);
  }
  std::printf("\nTime per call, %s, M = %d, %d rounds (%d pairs) of %d launches each, us (lower is better)\n",
              prop.name, rows, 2 * pairs, pairs, iters);
  for (auto& var : vars) {
    std::printf("%-40s %9.1f  (%.1f .. %.1f)\n", var.name.c_str(), median(var.round_us),
                *std::min_element(var.round_us.begin(), var.round_us.end()),
                *std::max_element(var.round_us.begin(), var.round_us.end()));
  }
  std::printf("D2D copy of the codes (%.1f MB read + write): %.1f us = %.1f GB/s\n", nk / 1e6,
              median(copy_us), 2.0 * nk / median(copy_us) / 1e3);
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  return 0;
}
