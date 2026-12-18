// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — KDA chunked prefill: oracle, stage tests and micro-benchmark.
//
// 0. Chunk algebra: kda_chunk_ref.h (CPU FP64, chunk 64, WY form) against the recurrent CPU FP64 model for
//    M1..M6 (output and final state). It proves signs, indices, masks and chunk boundaries of the algebra
//    before a GPU kernel implements it; its intermediates (A, Aqk, A_bar, tiles) are the reference of the
//    prep stages below.
// 1. Oracle: the recurrent kernel against a CPU FP64 model (cases M1, M4). The chunk kernel is later
//    judged against the same model.
// 2. Prep stage P1 of onecat_kda_chunk_prefill_forward (g_cum, beta, normalised q/k) against FP64
//    for M1..M4. The workspace is filled with 0xFF (NaN) first, so a kernel that writes nothing fails.
// 3. Prep stage P2a (A and Aqk, FP32) against CPU FP64 for M1..M4 and the gate extremes of M6. The
//    reference takes q_norm/k_norm/g_cum/beta as P1 left them in the workspace, so it judges P2a alone.
// 3b. Prep stage P2b (A_bar, P, K~, Q~, Kg in FP16) against the FP64 intermediates of kda_chunk_ref.h for the
//    same cases.
// 4. Launcher contract: a gate floor below -5.4 and a short workspace are rejected.
// 5. Chunk forward end to end: output and final state of every used slot against the recurrent CPU FP64
//    model AND against the GPU recurrent kernel (the oracle), for M1..M6 (M3 with a skipped slot, M4
//    continuation with state, M5 random state, M6 gate extremes). Slots no sequence uses stay bit-identical,
//    the output rows of a skipped sequence stay untouched.
//
// `--bench` adds the micro-benchmark of the recurrent kernel against the chunk forward (1 sequence, 64 heads).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "kda_chunk_ref.h"
#include "kernels/ssm/kda_chunk_dispatch.hpp"
#include "onecat/ops_ssm.h"
#include "onecat/runtime.h"

namespace {

constexpr int kHeads = 64;
constexpr int kDim = 128;
constexpr int kInner = kHeads * kDim;
constexpr int kQkvStride = 3 * kInner;  // glm5/kda.rs: qkv_row_stride = 3 * inner
constexpr int kBetaStride = kHeads + 2 * kDim;  // glm5 bfg_width: beta | f_a | g_a
constexpr float kLowerBound = -5.0f;
constexpr int kChunk = 64;

int g_failures = 0;

#define CHECK(cond, ...)                                      \
  do {                                                        \
    if (!(cond)) {                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
      std::fprintf(stderr, __VA_ARGS__);                      \
      std::fprintf(stderr, "\n");                             \
      ++g_failures;                                           \
    }                                                         \
  } while (0)

#define CUDA_OK(expr)                                                         \
  do {                                                                        \
    cudaError_t _e = (expr);                                                  \
    if (_e != cudaSuccess) {                                                  \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__,    \
                   #expr, cudaGetErrorString(_e));                            \
      std::exit(1);                                                           \
    }                                                                         \
  } while (0)

template <typename T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  explicit Dev(size_t count) : n(count) { CUDA_OK(cudaMalloc(&p, count * sizeof(T))); }
  explicit Dev(const std::vector<T>& h) : Dev(h.size()) {
    CUDA_OK(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  ~Dev() { cudaFree(p); }
  std::vector<T> get() const {
    std::vector<T> h(n);
    CUDA_OK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
};

// ---- inputs of a whole test sequence of tokens, shared by GPU and CPU ----
struct Inputs {
  int tokens = 0;
  std::vector<__half> qkv;       // [T, kQkvStride]
  std::vector<__half> g_raw;     // [T, kInner]
  std::vector<__half> beta_raw;  // [T, kBetaStride]
  std::vector<float> a_log;      // [H]
  std::vector<float> dt_bias;    // [kInner]
};

Inputs make_inputs(int tokens, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(-1.5f, 1.5f);
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  Inputs in;
  in.tokens = tokens;
  in.qkv.resize(static_cast<size_t>(tokens) * kQkvStride);
  in.g_raw.resize(static_cast<size_t>(tokens) * kInner);
  in.beta_raw.resize(static_cast<size_t>(tokens) * kBetaStride);
  for (auto& v : in.qkv) v = __float2half(u(rng));
  for (auto& v : in.g_raw) v = __float2half(u(rng));
  for (auto& v : in.beta_raw) v = __float2half(u(rng));
  in.a_log.resize(kHeads);
  for (auto& v : in.a_log) v = std::log(1.0f + 15.0f * unit(rng));  // KDA init: log U(1, 16)
  in.dt_bias.resize(kInner);
  for (auto& v : in.dt_bias) v = u(rng) * 0.5f;
  return in;
}

// M6 inputs: extreme gates and near-identical keys. The gate of channel c is
// lower_bound * sigmoid(exp(a_log) * (g_raw + dt_bias)); g_raw = 0 and dt_bias = +-30 saturate it at the
// floor (-5) or at ~0, for every a_log >= 0.
enum class GateKind { kAllFloor, kAllZero, kHalfHalf, kMixedRandom };

Inputs make_m6_inputs(int tokens, uint32_t seed, GateKind gate, bool similar_keys) {
  Inputs in = make_inputs(tokens, seed);
  std::mt19937 rng(seed + 1);
  std::uniform_real_distribution<float> u(-1.0f, 1.0f);
  std::fill(in.g_raw.begin(), in.g_raw.end(), __float2half(0.0f));
  for (int h = 0; h < kHeads; ++h) {
    for (int c = 0; c < kDim; ++c) {
      float bias = 0.0f;
      switch (gate) {
        case GateKind::kAllFloor: bias = 30.0f; break;
        case GateKind::kAllZero: bias = -30.0f; break;
        case GateKind::kHalfHalf: bias = c < kDim / 2 ? 30.0f : -30.0f; break;
        case GateKind::kMixedRandom: bias = 30.0f * u(rng); break;
      }
      in.dt_bias[h * kDim + c] = bias;
    }
  }
  if (similar_keys) {
    // k_i ~ k_j for every pair: one base vector per head, 1e-3 noise; beta ~ 1 (raw +10)
    std::vector<float> base(static_cast<size_t>(kHeads) * kDim);
    for (auto& v : base) v = u(rng);
    for (int t = 0; t < tokens; ++t) {
      __half* row = in.qkv.data() + static_cast<size_t>(t) * kQkvStride;
      for (int i = 0; i < kInner; ++i) row[kInner + i] = __float2half(base[i] + 1e-3f * u(rng));
      for (int h = 0; h < kHeads; ++h) {
        in.beta_raw[static_cast<size_t>(t) * kBetaStride + h] = __float2half(10.0f);
      }
    }
  }
  return in;
}

double h2d(__half h) { return static_cast<double>(__half2float(h)); }
double sigmoid64(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// ---- CPU FP64 model of the recurrent kernel (and of the P1 stage) ----
// state: [H][V = 128][K = 128]; tokens [t0, t1) form one sequence.
void cpu_recurrent(const Inputs& in, int t0, int t1, std::vector<double>& state,
                   std::vector<double>& out) {
  const double scale = std::pow(static_cast<double>(kDim), -0.5);
  auto worker = [&](int head_lo, int head_hi) {
    for (int head = head_lo; head < head_hi; ++head) {
      double* h = state.data() + static_cast<size_t>(head) * kDim * kDim;
      const double gate_scale = std::exp(static_cast<double>(in.a_log[head]));
      for (int t = t0; t < t1; ++t) {
        const __half* row = in.qkv.data() + static_cast<size_t>(t) * kQkvStride;
        double q[kDim], k[kDim], decay[kDim];
        double q_sq = 0, k_sq = 0;
        for (int c = 0; c < kDim; ++c) {
          q[c] = h2d(row[head * kDim + c]);
          k[c] = h2d(row[kInner + head * kDim + c]);
          q_sq += q[c] * q[c];
          k_sq += k[c] * k[c];
        }
        const double qn = scale / std::sqrt(q_sq + 1e-6);
        const double kn = 1.0 / std::sqrt(k_sq + 1e-6);
        for (int c = 0; c < kDim; ++c) {
          q[c] *= qn;
          k[c] *= kn;
          const double g = h2d(in.g_raw[static_cast<size_t>(t) * kInner + head * kDim + c]);
          decay[c] = std::exp(kLowerBound * sigmoid64(gate_scale * (g + in.dt_bias[head * kDim + c])));
        }
        const double beta = sigmoid64(h2d(in.beta_raw[static_cast<size_t>(t) * kBetaStride + head]));
        for (int r = 0; r < kDim; ++r) {
          double hk = 0;
          for (int c = 0; c < kDim; ++c) {
            h[r * kDim + c] *= decay[c];
            hk += h[r * kDim + c] * k[c];
          }
          const double v = h2d(row[2 * kInner + head * kDim + r]);
          const double v_new = beta * (v - hk);
          double o = 0;
          for (int c = 0; c < kDim; ++c) {
            h[r * kDim + c] += v_new * k[c];
            o += h[r * kDim + c] * q[c];
          }
          out[(static_cast<size_t>(t) * kHeads + head) * kDim + r] = o;
        }
      }
    }
  };
  const int n_threads = 8;
  std::vector<std::thread> pool;
  for (int i = 0; i < n_threads; ++i) {
    pool.emplace_back(worker, i * kHeads / n_threads, (i + 1) * kHeads / n_threads);
  }
  for (auto& th : pool) th.join();
}

struct Errors {
  double rel_rms = 0, cosine = 1, max_over_rms = 0;
};

Errors compare(const std::vector<float>& got, const std::vector<double>& ref, size_t lo, size_t hi) {
  double e2 = 0, r2 = 0, dot = 0, g2 = 0, emax = 0;
  for (size_t i = lo; i < hi; ++i) {
    const double g = got[i], r = ref[i], d = g - r;
    e2 += d * d;
    r2 += r * r;
    g2 += g * g;
    dot += g * r;
    emax = std::max(emax, std::fabs(d));
  }
  const double n = static_cast<double>(hi - lo);
  const double rms = std::sqrt(r2 / n);
  Errors e;
  e.rel_rms = std::sqrt(e2 / n) / rms;
  e.cosine = dot / (std::sqrt(g2) * std::sqrt(r2));
  e.max_over_rms = emax / rms;
  return e;
}

// ---- GPU side ----
struct Batch {
  std::vector<int32_t> lens;
  std::vector<int32_t> slots;
};

std::vector<int32_t> query_start(const Batch& b) {
  std::vector<int32_t> q{0};
  for (int32_t l : b.lens) q.push_back(q.back() + l);
  return q;
}

struct GpuInputs {
  Dev<__half> qkv, g_raw, beta_raw;
  Dev<float> a_log, dt_bias;
  explicit GpuInputs(const Inputs& in)
      : qkv(in.qkv), g_raw(in.g_raw), beta_raw(in.beta_raw), a_log(in.a_log), dt_bias(in.dt_bias) {}
};

// Pointers to token `first` of the inputs, as a caller continuing a sequence would pass them.
template <typename Desc>
void bind_inputs(Desc& d, const GpuInputs& g, int first) {
  d.qkv = g.qkv.p + static_cast<size_t>(first) * kQkvStride;
  d.g_raw = g.g_raw.p + static_cast<size_t>(first) * kInner;
  d.beta_raw = g.beta_raw.p + static_cast<size_t>(first) * kBetaStride;
  d.a_log = g.a_log.p;
  d.dt_bias = g.dt_bias.p;
  d.head_dim = kDim;
  d.num_heads = kHeads;
  d.qkv_row_stride = kQkvStride;
  d.beta_row_stride = kBetaStride;
  d.lower_bound = kLowerBound;
  d.scale = static_cast<float>(std::pow(static_cast<double>(kDim), -0.5));
}

OnecatKdaRecurrentDesc recurrent_desc(const GpuInputs& g, int first, const Batch& b, int tokens,
                                      float* state, const int32_t* slots, const int32_t* qsl,
                                      float* out) {
  OnecatKdaRecurrentDesc d{};
  bind_inputs(d, g, first);
  d.ssm_state = state;
  d.state_slots = slots;
  d.query_start_loc = qsl;
  d.output = out;
  d.num_seqs = static_cast<int32_t>(b.lens.size());
  d.num_tokens = tokens;
  return d;
}

// Setup copies run on the legacy stream; the session stream must not start before they are done.
void settle() { CUDA_OK(cudaDeviceSynchronize()); }

size_t state_elems_per_slot() { return static_cast<size_t>(kHeads) * kDim * kDim; }

// ---- CPU FP64 model of the chunked WY form (kda_chunk_ref.h), used per sequence segment ----
// Tokens [t0, t1) form one sequence; chunks restart at t0. state/out layouts as cpu_recurrent.
void cpu_chunked(const Inputs& in, int t0, int t1, std::vector<double>& state, std::vector<double>& out) {
  const double scale = std::pow(static_cast<double>(kDim), -0.5);
  auto worker = [&](int head_lo, int head_hi) {
    for (int head = head_lo; head < head_hi; ++head) {
      const double gate_scale = std::exp(static_cast<double>(in.a_log[head]));
      for (int c0 = t0; c0 < t1; c0 += kChunk) {
        const int len = std::min(kChunk, t1 - c0);
        kda_ref::ChunkOperands op;
        op.len = len;
        op.q.resize(static_cast<size_t>(len) * kDim);
        op.k = op.g = op.q;
        op.beta.resize(len);
        std::vector<double> v(static_cast<size_t>(len) * kDim), running(kDim, 0.0);
        for (int i = 0; i < len; ++i) {
          const int t = c0 + i;
          const __half* row = in.qkv.data() + static_cast<size_t>(t) * kQkvStride;
          double q_sq = 0, k_sq = 0;
          for (int c = 0; c < kDim; ++c) {
            q_sq += h2d(row[head * kDim + c]) * h2d(row[head * kDim + c]);
            k_sq += h2d(row[kInner + head * kDim + c]) * h2d(row[kInner + head * kDim + c]);
          }
          const double qn = scale / std::sqrt(q_sq + 1e-6), kn = 1.0 / std::sqrt(k_sq + 1e-6);
          for (int c = 0; c < kDim; ++c) {
            const size_t at = static_cast<size_t>(i) * kDim + c;
            op.q[at] = h2d(row[head * kDim + c]) * qn;
            op.k[at] = h2d(row[kInner + head * kDim + c]) * kn;
            v[at] = h2d(row[2 * kInner + head * kDim + c]);
            const double g = h2d(in.g_raw[static_cast<size_t>(t) * kInner + head * kDim + c]);
            running[c] += kLowerBound * sigmoid64(gate_scale * (g + in.dt_bias[head * kDim + c]));
            op.g[at] = running[c] / std::log(2.0);
          }
          op.beta[i] = sigmoid64(h2d(in.beta_raw[static_cast<size_t>(t) * kBetaStride + head]));
        }
        const kda_ref::ChunkTerms terms = kda_ref::chunk_terms(op);
        kda_ref::chunk_apply(terms, v.data(), state.data() + static_cast<size_t>(head) * kDim * kDim,
                             out.data() + (static_cast<size_t>(c0) * kHeads + head) * kDim,
                             static_cast<size_t>(kHeads) * kDim);
      }
    }
  };
  const int n_threads = 8;
  std::vector<std::thread> pool;
  for (int i = 0; i < n_threads; ++i) pool.emplace_back(worker, i * kHeads / n_threads, (i + 1) * kHeads / n_threads);
  for (auto& th : pool) th.join();
}

double rel_rms_of(const std::vector<double>& got, const std::vector<double>& ref) {
  double e2 = 0, r2 = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    e2 += (got[i] - ref[i]) * (got[i] - ref[i]);
    r2 += ref[i] * ref[i];
  }
  return std::sqrt(e2 / r2);
}

// One case: `chains` are runs of consecutive segments that share a state (a continuation); the
// recurrent model walks the whole chain in one go, the chunked model segment by segment (chunks restart
// at every segment start). `random_state` seeds every chain with a state of realistic size.
struct Segment {
  int t0, t1;
};
void run_algebra_case(const char* label, const Inputs& in, const std::vector<std::vector<Segment>>& chains,
                      bool random_state) {
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> u(-0.3, 0.3);
  std::vector<double> out_rec(static_cast<size_t>(in.tokens) * kInner, 0.0), out_chunk = out_rec;
  double worst_out = 0, worst_state = 0;
  size_t chunks = 0;
  for (const auto& chain : chains) {
    std::vector<double> state_rec(state_elems_per_slot(), 0.0);
    if (random_state) {
      for (auto& x : state_rec) x = u(rng);
    }
    std::vector<double> state_chunk = state_rec;
    cpu_recurrent(in, chain.front().t0, chain.back().t1, state_rec, out_rec);
    for (const Segment& seg : chain) {
      cpu_chunked(in, seg.t0, seg.t1, state_chunk, out_chunk);
      chunks += static_cast<size_t>((seg.t1 - seg.t0 + kChunk - 1) / kChunk);
    }
    worst_state = std::max(worst_state, rel_rms_of(state_chunk, state_rec));
  }
  worst_out = rel_rms_of(out_chunk, out_rec);
  std::printf("  %-28s chunks=%4zu output rel_rms=%.3e  final state rel_rms=%.3e\n", label, chunks, worst_out,
              worst_state);
  constexpr double kAlgebraTol = 1e-10;  // FP64 rounding only
  CHECK(std::isfinite(worst_out) && worst_out <= kAlgebraTol, "%s: chunk algebra output %.3e > %.0e", label,
        worst_out, kAlgebraTol);
  CHECK(std::isfinite(worst_state) && worst_state <= kAlgebraTol, "%s: chunk algebra state %.3e > %.0e", label,
        worst_state, kAlgebraTol);
}

void test_chunk_algebra() {
  std::printf("[algebra] CPU FP64 chunk form (kda_chunk_ref.h) vs CPU FP64 recurrence\n");
  const Inputs in = make_inputs(1024, 7);
  run_algebra_case("M1 1x1024", in, {{{0, 1024}}}, false);
  for (int len : {63, 64, 65, 127, 1000}) {
    char label[32];
    std::snprintf(label, sizeof(label), "M2 1x%d", len);
    run_algebra_case(label, in, {{{0, len}}}, false);
  }
  run_algebra_case("M3 [200,64,333]", in, {{{0, 200}}, {{200, 264}}, {{264, 597}}}, false);
  const Inputs cont = make_inputs(450, 44);
  run_algebra_case("M4 300 + 150 continuing", cont, {{{0, 300}, {300, 450}}}, false);
  run_algebra_case("M5 random state 1x300", in, {{{0, 300}}}, true);
  run_algebra_case("M5 random state 300+150", cont, {{{0, 300}, {300, 450}}}, true);
  struct M6 {
    const char* label;
    GateKind gate;
    bool similar_keys;
  };
  const M6 m6[] = {{"M6a gates all -5", GateKind::kAllFloor, false},
                   {"M6b gates all ~0", GateKind::kAllZero, false},
                   {"M6c gates half -5/half 0", GateKind::kHalfHalf, false},
                   {"M6d keys equal, gates -5", GateKind::kAllFloor, true},
                   {"M6e keys equal, gates ~0", GateKind::kAllZero, true},
                   {"M6f keys equal, half/half", GateKind::kHalfHalf, true},
                   {"M6g keys equal, mixed", GateKind::kMixedRandom, true},
                   {"M6h random keys, mixed", GateKind::kMixedRandom, false}};
  uint32_t seed = 600;
  for (const M6& c : m6) {
    const Inputs m6_in = make_m6_inputs(200, seed++, c.gate, c.similar_keys);
    run_algebra_case(c.label, m6_in, {{{0, 130}}, {{130, 200}}}, false);
  }
}


void report(const char* what, const Errors& e) {
  std::printf("    %-28s rel_rms=%.3e cosine=%.9f max_err/rms=%.3e\n", what, e.rel_rms, e.cosine,
              e.max_over_rms);
}

void expect_close(const char* what, const Errors& e, double rel_rms_max, double cosine_min) {
  report(what, e);
  CHECK(std::isfinite(e.rel_rms) && e.rel_rms <= rel_rms_max, "%s: rel_rms %.3e > %.1e", what,
        e.rel_rms, rel_rms_max);
  CHECK(e.cosine >= cosine_min, "%s: cosine %.9f < %.6f", what, e.cosine, cosine_min);
}

// ---- 1. oracle: recurrent kernel against CPU FP64 ----
void test_oracle(OnecatStream st) {
  std::printf("[oracle] recurrent kernel vs CPU FP64\n");
  const double kRms = 1e-4, kCos = 0.99999;
  {  // M1: one sequence, 1024 tokens, zero state
    std::printf("  M1: 1 x 1024, state 0\n");
    const Inputs in = make_inputs(1024, 11);
    const GpuInputs g(in);
    Dev<float> state(state_elems_per_slot());
    CUDA_OK(cudaMemset(state.p, 0, state.n * sizeof(float)));
    Dev<float> out(static_cast<size_t>(1024) * kInner);
    const Batch b{{1024}, {0}};
    const Dev<int32_t> slots(b.slots), qsl(query_start(b));
    auto d = recurrent_desc(g, 0, b, 1024, state.p, slots.p, qsl.p, out.p);
    settle();
    CHECK(onecat_kda_recurrent_forward(&d, st) == ONECAT_OK, "recurrent M1: %s", onecat_last_error());
    CHECK(onecat_stream_sync(st) == ONECAT_OK, "sync");
    std::vector<double> ref_state(state_elems_per_slot(), 0.0), ref_out(out.n, 0.0);
    cpu_recurrent(in, 0, 1024, ref_state, ref_out);
    const auto got_out = out.get();
    const auto got_state = state.get();
    expect_close("M1 output", compare(got_out, ref_out, 0, got_out.size()), kRms, kCos);
    expect_close("M1 final state", compare(got_state, ref_state, 0, got_state.size()), kRms, kCos);
  }
  {  // M4: 300 tokens, then 150 more continuing from the slot state
    std::printf("  M4: 300 + 150 continuing\n");
    const Inputs in = make_inputs(450, 44);
    const GpuInputs g(in);
    Dev<float> state(state_elems_per_slot());
    CUDA_OK(cudaMemset(state.p, 0, state.n * sizeof(float)));
    Dev<float> out(static_cast<size_t>(450) * kInner);
    const Batch b1{{300}, {0}}, b2{{150}, {0}};
    const Dev<int32_t> slots(b1.slots), qsl1(query_start(b1)), qsl2(query_start(b2));
    auto d1 = recurrent_desc(g, 0, b1, 300, state.p, slots.p, qsl1.p, out.p);
    auto d2 = recurrent_desc(g, 300, b2, 150, state.p, slots.p, qsl2.p,
                             out.p + static_cast<size_t>(300) * kInner);
    settle();
    CHECK(onecat_kda_recurrent_forward(&d1, st) == ONECAT_OK, "recurrent M4a");
    CHECK(onecat_kda_recurrent_forward(&d2, st) == ONECAT_OK, "recurrent M4b");
    CHECK(onecat_stream_sync(st) == ONECAT_OK, "sync");
    std::vector<double> ref_state(state_elems_per_slot(), 0.0), ref_out(out.n, 0.0);
    cpu_recurrent(in, 0, 450, ref_state, ref_out);
    const auto got_out = out.get();
    const auto got_state = state.get();
    expect_close("M4 output (all 450)", compare(got_out, ref_out, 0, got_out.size()), kRms, kCos);
    expect_close("M4 output (last 150)",
                 compare(got_out, ref_out, static_cast<size_t>(300) * kInner, got_out.size()), kRms, kCos);
    expect_close("M4 final state", compare(got_state, ref_state, 0, got_state.size()), kRms, kCos);
  }
}

// ---- 2. P1 stage of the chunk kernel ----
size_t align256(size_t b) { return (b + 255) / 256 * 256; }

// The documented layout of ops_ssm.h, recomputed independently of the kernel source.
struct Layout {
  size_t g_cum, beta, q_norm, k_norm, a_mat, aqk_mat, a_bar, p_mat, k_tilde, q_tilde, k_gate, total;
};
Layout expected_layout(int tokens) {
  const size_t rows = static_cast<size_t>(tokens) * kHeads;
  Layout l{};
  l.g_cum = 0;
  l.beta = l.g_cum + align256(rows * kDim * 4);
  l.q_norm = l.beta + align256(rows * 4);
  l.k_norm = l.q_norm + align256(rows * kDim * 2);
  l.a_mat = l.k_norm + align256(rows * kDim * 2);
  l.aqk_mat = l.a_mat + align256(rows * kChunk * 4);
  l.a_bar = l.aqk_mat + align256(rows * kChunk * 4);
  l.p_mat = l.a_bar + align256(rows * kChunk * 2);
  l.k_tilde = l.p_mat + align256(rows * kChunk * 2);
  l.q_tilde = l.k_tilde + align256(rows * kDim * 2);
  l.k_gate = l.q_tilde + align256(rows * kDim * 2);
  l.total = l.k_gate + align256(rows * kDim * 2);
  return l;
}

struct ChunkCall {
  Batch b;
  int tokens = 0;
  Dev<int32_t> slots, qsl;
  Dev<float> state, out;
  Dev<uint8_t> ws;
  OnecatKdaChunkDesc d{};
  ChunkCall(const GpuInputs& g, int first, const Batch& batch)
      : b(batch),
        tokens(std::accumulate(batch.lens.begin(), batch.lens.end(), 0)),
        slots(batch.slots),
        qsl(query_start(batch)),
        state(state_elems_per_slot() * (std::max(*std::max_element(batch.slots.begin(), batch.slots.end()), 0) + 1)),
        out(static_cast<size_t>(tokens) * kInner),
        ws(onecat_kda_chunk_workspace_bytes(tokens, kHeads)) {
    CUDA_OK(cudaMemset(state.p, 0, state.n * sizeof(float)));
    CUDA_OK(cudaMemset(out.p, 0, out.n * sizeof(float)));
    CUDA_OK(cudaMemset(ws.p, 0xFF, ws.n));  // 0xFF bytes are NaN as FP32 and as FP16
    bind_inputs(d, g, first);
    d.ssm_state = state.p;
    d.state_slots = slots.p;
    d.query_start_loc = qsl.p;
    d.output = out.p;
    d.workspace = ws.p;
    d.workspace_bytes = ws.n;
    d.num_seqs = static_cast<int32_t>(batch.lens.size());
    d.num_tokens = tokens;
    settle();
  }
};

bool all_bytes_ff(const std::vector<uint8_t>& ws, size_t offset, size_t bytes) {
  for (size_t i = 0; i < bytes; ++i) {
    if (ws[offset + i] != 0xFF) return false;
  }
  return true;
}

// Row `token` of every [H][T][*] section of every head still carries the poison pattern.
bool matrices_untouched(const std::vector<uint8_t>& ws, const Layout& L, int tokens, int token) {
  struct Section {
    size_t offset;
    size_t row_bytes;
  };
  const Section sections[] = {{L.a_mat, kChunk * 4}, {L.aqk_mat, kChunk * 4},  {L.a_bar, kChunk * 2},
                              {L.p_mat, kChunk * 2}, {L.k_tilde, kDim * 2},    {L.q_tilde, kDim * 2},
                              {L.k_gate, kDim * 2}};
  for (int head = 0; head < kHeads; ++head) {
    for (const Section& sec : sections) {
      const size_t at = (static_cast<size_t>(head) * tokens + token) * sec.row_bytes;
      if (!all_bytes_ff(ws, sec.offset + at, sec.row_bytes)) return false;
    }
  }
  return true;
}

// P2a against FP64: for every chunk and head, A and Aqk recomputed from the q_norm / k_norm / g_cum /
// beta that P1 left in the workspace.
// Error measure per matrix row (the one the 1e-4 limit applies to): max_j |got - ref| / max_j S_j, where
// S_j = sum_c |x_i[c]| |k_j[c]| 2^(G_i[c] - G_j[c]) (times beta_i for A) is the sum of the absolute values of
// the terms of the dot product, i.e. the magnitude that FP32 rounding scales with. A dot product that
// cancels to 1e-6 of its terms (e.g. the single entry of row 0 of Aqk) is not resolvable to 1e-4 of its own
// value in FP32 and says nothing about the kernel. The plain max_j |got - ref| / max_j |ref| is printed as
// well ("vs_row_max"); a row whose reference is all zero must be exactly zero in both measures.
struct IntraErrors {
  double max_row_rel = 0, max_vs_row_max = 0;
  size_t non_finite = 0, rows = 0, worst_row_token = 0;
  int worst_head = 0;
  bool is_aqk = false;
};

IntraErrors check_intra(const char* label, const std::vector<uint8_t>& ws, const Layout& L, const Batch& b,
                        int tokens) {
  const __half* q = reinterpret_cast<const __half*>(ws.data() + L.q_norm);
  const __half* k = reinterpret_cast<const __half*>(ws.data() + L.k_norm);
  const float* g = reinterpret_cast<const float*>(ws.data() + L.g_cum);
  const float* beta = reinterpret_cast<const float*>(ws.data() + L.beta);
  const float* a_got = reinterpret_cast<const float*>(ws.data() + L.a_mat);
  const float* aqk_got = reinterpret_cast<const float*>(ws.data() + L.aqk_mat);
  IntraErrors worst_a, worst_q;
  worst_q.is_aqk = true;
  std::vector<IntraErrors> per_head_a(kHeads), per_head_q(kHeads);
  auto worker = [&](int head_lo, int head_hi) {
    for (int head = head_lo; head < head_hi; ++head) {
      IntraErrors& ea = per_head_a[head];
      IntraErrors& eq = per_head_q[head];
      int seq_begin = 0;
      for (size_t s = 0; s < b.lens.size(); ++s) {
        const int len = b.lens[s];
        if (b.slots[s] >= 0) {
          for (int c0 = 0; c0 < len; c0 += kChunk) {
            const int clen = std::min(kChunk, len - c0);
            for (int i = 0; i < clen; ++i) {
              const size_t ti = static_cast<size_t>(seq_begin + c0 + i);
              const size_t row_out = (static_cast<size_t>(head) * tokens + ti) * kChunk;
              double ref_a[kChunk] = {}, ref_q[kChunk] = {}, abs_a[kChunk] = {}, abs_q[kChunk] = {};
              for (int j = 0; j <= i; ++j) {
                const size_t tj = static_cast<size_t>(seq_begin + c0 + j);
                double dot_a = 0, dot_q = 0, abs_dot_a = 0, abs_dot_q = 0;
                for (int c = 0; c < kDim; ++c) {
                  const double decay = std::exp2(static_cast<double>(g[(ti * kHeads + head) * kDim + c]) -
                                                 static_cast<double>(g[(tj * kHeads + head) * kDim + c]));
                  const double kj = h2d(k[(tj * kHeads + head) * kDim + c]);
                  const double term_a = h2d(k[(ti * kHeads + head) * kDim + c]) * kj * decay;
                  const double term_q = h2d(q[(ti * kHeads + head) * kDim + c]) * kj * decay;
                  dot_a += term_a;
                  dot_q += term_q;
                  abs_dot_a += std::fabs(term_a);
                  abs_dot_q += std::fabs(term_q);
                }
                const double beta_i = static_cast<double>(beta[ti * kHeads + head]);
                ref_a[j] = (j < i) ? beta_i * dot_a : 0.0;
                abs_a[j] = (j < i) ? beta_i * abs_dot_a : 0.0;
                ref_q[j] = dot_q;
                abs_q[j] = abs_dot_q;
              }
              for (int pass = 0; pass < 2; ++pass) {
                const double* ref = pass == 0 ? ref_a : ref_q;
                const double* magnitude = pass == 0 ? abs_a : abs_q;
                const float* got = (pass == 0 ? a_got : aqk_got) + row_out;
                IntraErrors& e = pass == 0 ? ea : eq;
                double row_max = 0, diff_max = 0, mag_max = 0;
                for (int j = 0; j < kChunk; ++j) {
                  row_max = std::max(row_max, std::fabs(ref[j]));
                  mag_max = std::max(mag_max, magnitude[j]);
                  diff_max = std::max(diff_max, std::fabs(got[j] - ref[j]));
                  if (!std::isfinite(got[j])) ++e.non_finite;
                }
                const double rel = mag_max > 0 ? diff_max / mag_max : diff_max;
                e.max_vs_row_max = std::max(e.max_vs_row_max, row_max > 0 ? diff_max / row_max : diff_max);
                ++e.rows;
                if (rel > e.max_row_rel) {
                  e.max_row_rel = rel;
                  e.worst_row_token = ti;
                  e.worst_head = head;
                }
              }
            }
          }
        }
        seq_begin += len;
      }
    }
  };
  const int n_threads = 8;
  std::vector<std::thread> pool;
  for (int i = 0; i < n_threads; ++i) pool.emplace_back(worker, i * kHeads / n_threads, (i + 1) * kHeads / n_threads);
  for (auto& th : pool) th.join();
  auto merge = [](IntraErrors& into, const IntraErrors& e) {
    into.non_finite += e.non_finite;
    into.rows += e.rows;
    into.max_vs_row_max = std::max(into.max_vs_row_max, e.max_vs_row_max);
    if (e.max_row_rel > into.max_row_rel) {
      into.max_row_rel = e.max_row_rel;
      into.worst_row_token = e.worst_row_token;
      into.worst_head = e.worst_head;
    }
  };
  for (int head = 0; head < kHeads; ++head) {
    merge(worst_a, per_head_a[head]);
    merge(worst_q, per_head_q[head]);
  }
  std::printf("    %-26s A: err=%.2e (vs_row_max %.2e) nan/inf=%zu | Aqk: err=%.2e (vs_row_max %.2e) nan/inf=%zu (rows=%zu)\n",
              label, worst_a.max_row_rel, worst_a.max_vs_row_max, worst_a.non_finite, worst_q.max_row_rel,
              worst_q.max_vs_row_max, worst_q.non_finite, worst_a.rows);
  constexpr double kIntraTol = 1e-4;
  CHECK(worst_a.non_finite == 0 && worst_q.non_finite == 0, "%s: non-finite entries in A/Aqk", label);
  CHECK(worst_a.max_row_rel <= kIntraTol, "%s: A row error %.3e > %.0e (token %zu head %d)", label,
        worst_a.max_row_rel, kIntraTol, worst_a.worst_row_token, worst_a.worst_head);
  CHECK(worst_q.max_row_rel <= kIntraTol, "%s: Aqk row error %.3e > %.0e (token %zu head %d)", label,
        worst_q.max_row_rel, kIntraTol, worst_q.worst_row_token, worst_q.worst_head);
  return worst_a;
}

// P2b against the FP64 intermediates of kda_chunk_ref.h, computed from the q_norm / k_norm / g_cum / beta
// that P1 left in the workspace (so P2b is judged alone). Error measures:
//   A_bar   per row: max_j |got - ref| / max_j |ref|            (limit 1e-3; FP16 rounding alone is <= 4.9e-4)
//   P       per row: max_j |got - ref| / max_j S_j, S_j = sum of the absolute terms of the dot product
//                    (limit 1e-3; the FP32 matrix error scales with S, FP16 rounding adds <= 4.9e-4 of |ref|)
//   tiles   per element: |got - ref| / (4.9e-4 |ref| + 3e-8), i.e. in half FP16 ulps (limit 1.05; 3e-8 is half the
//           FP16 subnormal spacing)
// Everything the kernel must write as zero (A_bar above the diagonal and beyond the chunk length) must be 0.
struct P2bErrors {
  double abar_row = 0, p_row = 0, tile_ulps = 0;
  size_t non_finite = 0, wrong_zero = 0, rows = 0;
  size_t worst_token = 0;
  int worst_head = 0;
};

void check_p2b(const char* label, const std::vector<uint8_t>& ws, const Layout& L, const Batch& b, int tokens) {
  const __half* q = reinterpret_cast<const __half*>(ws.data() + L.q_norm);
  const __half* k = reinterpret_cast<const __half*>(ws.data() + L.k_norm);
  const float* g = reinterpret_cast<const float*>(ws.data() + L.g_cum);
  const float* beta = reinterpret_cast<const float*>(ws.data() + L.beta);
  const __half* a_bar = reinterpret_cast<const __half*>(ws.data() + L.a_bar);
  const __half* p_mat = reinterpret_cast<const __half*>(ws.data() + L.p_mat);
  const __half* tiles[3] = {reinterpret_cast<const __half*>(ws.data() + L.k_tilde),
                            reinterpret_cast<const __half*>(ws.data() + L.q_tilde),
                            reinterpret_cast<const __half*>(ws.data() + L.k_gate)};
  std::vector<P2bErrors> per_head(kHeads);
  auto worker = [&](int head_lo, int head_hi) {
    for (int head = head_lo; head < head_hi; ++head) {
      P2bErrors& e = per_head[head];
      int seq_begin = 0;
      for (size_t s = 0; s < b.lens.size(); ++s) {
        const int seq_len = b.lens[s];
        if (b.slots[s] >= 0) {
          for (int c0 = 0; c0 < seq_len; c0 += kChunk) {
            const int len = std::min(kChunk, seq_len - c0);
            kda_ref::ChunkOperands op;
            op.len = len;
            op.q.resize(static_cast<size_t>(len) * kDim);
            op.k = op.g = op.q;
            op.beta.resize(len);
            for (int i = 0; i < len; ++i) {
              const size_t ti = static_cast<size_t>(seq_begin + c0 + i);
              op.beta[i] = beta[ti * kHeads + head];
              for (int c = 0; c < kDim; ++c) {
                const size_t src = (ti * kHeads + head) * kDim + c, dst = static_cast<size_t>(i) * kDim + c;
                op.q[dst] = h2d(q[src]);
                op.k[dst] = h2d(k[src]);
                op.g[dst] = static_cast<double>(g[src]);
              }
            }
            const kda_ref::ChunkTerms terms = kda_ref::chunk_terms(op);
            for (int i = 0; i < len; ++i) {
              const size_t ti = static_cast<size_t>(seq_begin + c0 + i);
              const size_t row = (static_cast<size_t>(head) * tokens + ti) * kChunk;
              double ref_max = 0, mag_max = 0, abar_diff = 0, p_diff = 0;
              for (int j = 0; j < kChunk; ++j) {
                const bool inside = j <= i;
                const double ref_ab = inside ? terms.a_bar[static_cast<size_t>(i) * len + j] : 0.0;
                const double ref_p = inside ? terms.aqk[static_cast<size_t>(i) * len + j] : 0.0;
                const double got_ab = h2d(a_bar[row + j]), got_p = h2d(p_mat[row + j]);
                if (!std::isfinite(got_ab) || !std::isfinite(got_p)) ++e.non_finite;
                if (!inside && (got_ab != 0.0 || got_p != 0.0)) ++e.wrong_zero;
                ref_max = std::max(ref_max, std::fabs(ref_ab));
                mag_max = std::max(mag_max, inside ? terms.aqk_abs[static_cast<size_t>(i) * len + j] : 0.0);
                abar_diff = std::max(abar_diff, std::fabs(got_ab - ref_ab));
                p_diff = std::max(p_diff, std::fabs(got_p - ref_p));
              }
              const double abar_err = abar_diff / ref_max, p_err = mag_max > 0 ? p_diff / mag_max : p_diff;
              if (abar_err > e.abar_row) {
                e.worst_token = ti;
                e.worst_head = head;
              }
              e.abar_row = std::max(e.abar_row, abar_err);
              e.p_row = std::max(e.p_row, p_err);
              ++e.rows;
              const std::vector<double>* refs[3] = {&terms.k_tilde, &terms.q_tilde, &terms.k_gate};
              for (int t = 0; t < 3; ++t) {
                const __half* got_row = tiles[t] + row / kChunk * kDim;
                for (int c = 0; c < kDim; ++c) {
                  const double ref = (*refs[t])[static_cast<size_t>(i) * kDim + c], got = h2d(got_row[c]);
                  if (!std::isfinite(got)) ++e.non_finite;
                  e.tile_ulps = std::max(e.tile_ulps, std::fabs(got - ref) / (4.9e-4 * std::fabs(ref) + 3e-8));
                }
              }
            }
          }
        }
        seq_begin += seq_len;
      }
    }
  };
  const int n_threads = 8;
  std::vector<std::thread> pool;
  for (int i = 0; i < n_threads; ++i) pool.emplace_back(worker, i * kHeads / n_threads, (i + 1) * kHeads / n_threads);
  for (auto& th : pool) th.join();
  P2bErrors all;
  for (const P2bErrors& e : per_head) {
    all.non_finite += e.non_finite;
    all.wrong_zero += e.wrong_zero;
    all.rows += e.rows;
    all.tile_ulps = std::max(all.tile_ulps, e.tile_ulps);
    all.p_row = std::max(all.p_row, e.p_row);
    if (e.abar_row > all.abar_row) {
      all.abar_row = e.abar_row;
      all.worst_token = e.worst_token;
      all.worst_head = e.worst_head;
    }
  }
  std::printf("    %-26s A_bar: err=%.2e | P: err=%.2e | tiles: %.2f half-ulps | nan/inf=%zu nonzero_outside=%zu (rows=%zu)\n",
              label, all.abar_row, all.p_row, all.tile_ulps, all.non_finite, all.wrong_zero, all.rows);
  CHECK(all.non_finite == 0, "%s: non-finite entries in A_bar / P / tiles", label);
  CHECK(all.wrong_zero == 0, "%s: A_bar / P not zero above the diagonal", label);
  CHECK(all.abar_row <= 1e-3, "%s: A_bar row error %.3e > 1e-3 (token %zu head %d)", label, all.abar_row,
        all.worst_token, all.worst_head);
  CHECK(all.p_row <= 1e-3, "%s: P row error %.3e > 1e-3", label, all.p_row);
  CHECK(all.tile_ulps <= 1.05, "%s: tile error %.2f half-ulps > 1.05", label, all.tile_ulps);
}

// P1 against FP64 for tokens [first, first + sum(lens)) of `in`, laid out as the call sees them.
void run_p1_case(OnecatStream st, const char* label, const Inputs& in, const GpuInputs& g, int first,
                 const Batch& b) {
  ChunkCall call(g, first, b);
  const Layout L = expected_layout(call.tokens);
  CHECK(onecat_kda_chunk_workspace_bytes(call.tokens, kHeads) == L.total,
        "%s: workspace_bytes %zu, documented formula %zu", label,
        onecat_kda_chunk_workspace_bytes(call.tokens, kHeads), L.total);
  if (onecat_kda_chunk_workspace_bytes(call.tokens, kHeads) != L.total) return;  // the section offsets below would be wrong
  const OnecatStatus status = onecat_kda_chunk_prefill_forward(&call.d, st);
  CHECK(status == ONECAT_OK, "%s: forward returned %d (%s)", label, static_cast<int>(status), onecat_last_error());
  CHECK(onecat_stream_sync(st) == ONECAT_OK, "%s: sync", label);

  const auto ws = call.ws.get();
  std::vector<float> g_cum(call.tokens * static_cast<size_t>(kHeads) * kDim),
      beta(call.tokens * static_cast<size_t>(kHeads));
  std::memcpy(g_cum.data(), ws.data() + L.g_cum, g_cum.size() * 4);
  std::memcpy(beta.data(), ws.data() + L.beta, beta.size() * 4);
  const __half* q_got = reinterpret_cast<const __half*>(ws.data() + L.q_norm);
  const __half* k_got = reinterpret_cast<const __half*>(ws.data() + L.k_norm);

  const double scale = std::pow(static_cast<double>(kDim), -0.5);
  double g_rel_max = 0, beta_rel_max = 0, qk_ratio_max = 0;
  size_t checked = 0, skipped_tokens = 0;
  int rel_begin = 0;
  for (size_t s = 0; s < b.lens.size(); ++s) {
    const int len = b.lens[s];
    if (b.slots[s] < 0) {
      for (int i = 0; i < len; ++i) {
        const size_t row = static_cast<size_t>(rel_begin + i) * kHeads;
        const bool untouched = all_bytes_ff(ws, L.g_cum + row * kDim * 4, kHeads * kDim * 4) &&
                               all_bytes_ff(ws, L.beta + row * 4, kHeads * 4) &&
                               all_bytes_ff(ws, L.q_norm + row * kDim * 2, kHeads * kDim * 2) &&
                               all_bytes_ff(ws, L.k_norm + row * kDim * 2, kHeads * kDim * 2) &&
                               matrices_untouched(ws, L, call.tokens, rel_begin + i);
        CHECK(untouched, "%s: skipped sequence %zu token %d was written", label, s, i);
        ++skipped_tokens;
      }
      rel_begin += len;
      continue;
    }
    for (int head = 0; head < kHeads; ++head) {
      const double gate_scale = std::exp(static_cast<double>(in.a_log[head]));
      std::vector<double> run(kDim, 0.0);
      for (int i = 0; i < len; ++i) {
        if (i % kChunk == 0) std::fill(run.begin(), run.end(), 0.0);
        const size_t t_in = static_cast<size_t>(first + rel_begin + i);
        const size_t row = (static_cast<size_t>(rel_begin + i) * kHeads + head);
        for (int c = 0; c < kDim; ++c) {
          const double gr = h2d(in.g_raw[t_in * kInner + head * kDim + c]);
          run[c] += kLowerBound * sigmoid64(gate_scale * (gr + in.dt_bias[head * kDim + c]));
          const double ref = run[c] / std::log(2.0);
          const double got = g_cum[row * kDim + c];
          g_rel_max = std::max(g_rel_max, std::fabs(got - ref) / (std::fabs(ref) + 1e-30));
          // The absolute floor covers gates so close to 0 that the sum is an FP32 denormal (flushed to 0).
          CHECK(std::isfinite(got) && std::fabs(got - ref) <= 1e-5 * std::fabs(ref) + 1e-30,
                "%s: g_cum seq %zu tok %d head %d ch %d got %.9e ref %.9e", label, s, i, head, c, got, ref);
        }
        const double beta_ref = sigmoid64(h2d(in.beta_raw[t_in * kBetaStride + head]));
        beta_rel_max = std::max(beta_rel_max, std::fabs(beta[row] - beta_ref) / beta_ref);
        CHECK(std::fabs(beta[row] - beta_ref) <= 1e-5 * beta_ref, "%s: beta seq %zu tok %d head %d", label, s, i, head);
        const __half* qkv_row = in.qkv.data() + t_in * kQkvStride;
        double q_sq = 0, k_sq = 0;
        for (int c = 0; c < kDim; ++c) {
          q_sq += h2d(qkv_row[head * kDim + c]) * h2d(qkv_row[head * kDim + c]);
          k_sq += h2d(qkv_row[kInner + head * kDim + c]) * h2d(qkv_row[kInner + head * kDim + c]);
        }
        const double qn = scale / std::sqrt(q_sq + 1e-6), kn = 1.0 / std::sqrt(k_sq + 1e-6);
        for (int c = 0; c < kDim; ++c) {
          const double q_ref = h2d(qkv_row[head * kDim + c]) * qn;
          const double k_ref = h2d(qkv_row[kInner + head * kDim + c]) * kn;
          // FP16 output: error budget is half an ulp plus the FP32 rounding that can flip it
          const double dq = std::fabs(h2d(q_got[row * kDim + c]) - q_ref) / (4.9e-4 * std::fabs(q_ref) + 3e-8);
          const double dk = std::fabs(h2d(k_got[row * kDim + c]) - k_ref) / (4.9e-4 * std::fabs(k_ref) + 3e-8);
          qk_ratio_max = std::max({qk_ratio_max, dq, dk});
          CHECK(dq <= 2.1 && dk <= 2.1, "%s: q/k seq %zu tok %d head %d ch %d (ratios %.2f %.2f)", label, s, i,
                head, c, dq, dk);
        }
        ++checked;
      }
    }
    rel_begin += len;
  }
  check_intra(label, ws, L, b, call.tokens);
  check_p2b(label, ws, L, b, call.tokens);

  std::printf("  %-26s tokens=%4d g_cum max_rel=%.2e beta max_rel=%.2e q/k max_err/halfulp=%.2f skipped_tokens=%zu (rows=%zu)\n",
              label, call.tokens, g_rel_max, beta_rel_max, qk_ratio_max, skipped_tokens, checked);
}

void test_p1(OnecatStream st) {
  std::printf("[P1, P2a, P2b] g_cum / beta / normalised q,k, A / Aqk and A_bar / P / tiles vs CPU FP64\n");
  const Inputs in = make_inputs(1024, 7);
  const GpuInputs g(in);
  run_p1_case(st, "M1 1x1024", in, g, 0, Batch{{1024}, {0}});
  for (int len : {63, 64, 65, 127, 1000}) {
    char label[32];
    std::snprintf(label, sizeof(label), "M2 1x%d", len);
    run_p1_case(st, label, in, g, 0, Batch{{len}, {0}});
  }
  run_p1_case(st, "M3 [200,64,333,70] s5,0,2,-1", in, g, 0, Batch{{200, 64, 333, 70}, {5, 0, 2, -1}});
  run_p1_case(st, "M4a first 300", in, g, 0, Batch{{300}, {0}});
  run_p1_case(st, "M4b continuation 150", in, g, 300, Batch{{150}, {0}});

  struct M6 {
    const char* label;
    GateKind gate;
    bool similar_keys;
  };
  const M6 m6[] = {{"M6a gates all -5", GateKind::kAllFloor, false},
                   {"M6b gates all ~0", GateKind::kAllZero, false},
                   {"M6c gates half -5/half 0", GateKind::kHalfHalf, false},
                   {"M6d keys equal, gates -5", GateKind::kAllFloor, true},
                   {"M6e keys equal, gates ~0", GateKind::kAllZero, true},
                   {"M6f keys equal, half/half", GateKind::kHalfHalf, true},
                   {"M6g keys equal, mixed", GateKind::kMixedRandom, true},
                   {"M6h random keys, mixed", GateKind::kMixedRandom, false}};
  uint32_t seed = 600;
  for (const M6& c : m6) {
    const Inputs m6_in = make_m6_inputs(200, seed++, c.gate, c.similar_keys);
    const GpuInputs m6_g(m6_in);
    run_p1_case(st, c.label, m6_in, m6_g, 0, Batch{{130, 70}, {0, 1}});
  }
}

// ---- 2b. chunk forward end to end ----
// Limits calibrated on the measured errors (V100 and RTX 8000, printed below). Every operand of the HMMA
// recurrence is FP16 (q/k of P1, A_bar, P, the three tiles, vd, the state copy), and the FP64 emulation
// of that rounding (see the report of this change) puts the error of ordinary inputs at 3e-4..6e-4
// relative RMS; the limit is 2e-3, about 3.5x above the worst ordinary case.
// Near-parallel keys (M6e..g: keys equal up to 1e-3, beta ~ 1, hardly any decay) are ill-conditioned: the
// delta rule then works on the DIFFERENCES of keys, which are as small as the FP16 rounding of q/k that
// stage P1 stores (as V1 does). Rounding q and k alone, with everything else in FP64, already gives
// 3.0e-3 / 1.5e-3 for M6e / M6f; their limit 5e-3 sits 1.5x above the measured 3.4e-3. The rounding of the
// state copy (8-column scale versus per-row scale) is not the cause, see the report.
constexpr double kOutRmsMax = 2e-3, kOutCosMin = 0.99999;
constexpr double kNearParallelRmsMax = 5e-3, kNearParallelCosMin = 0.99998;

struct CallSpec {
  int first;
  Batch batch;
};

struct OutputCase {
  std::string label;
  Inputs in;
  std::vector<CallSpec> calls;
  int slot_count;
  float state_sigma;  // 0: zero initial state, else N(0, sigma) per element (M5)
  double rms_max = kOutRmsMax;  // output and state limit
  double cos_min = kOutCosMin;
};

std::vector<double> to_double(const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); }

// FNV-1a over the bytes: the before / after proof that a change leaves the outputs of a kernel bit-identical.
uint64_t fnv1a(const std::vector<float>& v) {
  uint64_t h = 1469598103934665603ull;
  const auto* bytes = reinterpret_cast<const uint8_t*>(v.data());
  for (size_t i = 0; i < v.size() * sizeof(float); ++i) h = (h ^ bytes[i]) * 1099511628211ull;
  return h;
}

void run_output_case(OnecatStream st, const OutputCase& c) {
  std::printf("  %s\n", c.label.c_str());
  const GpuInputs g(c.in);
  const size_t slot_elems = state_elems_per_slot();
  std::vector<float> init(slot_elems * c.slot_count, 0.0f);
  if (c.state_sigma > 0.0f) {
    std::mt19937 rng(1234);
    std::normal_distribution<float> n(0.0f, c.state_sigma);
    for (auto& v : init) v = n(rng);
  }
  Dev<float> state_chunk(init), state_rec(init);
  Dev<float> out_chunk(static_cast<size_t>(c.in.tokens) * kInner), out_rec(out_chunk.n);
  CUDA_OK(cudaMemset(out_chunk.p, 0, out_chunk.n * sizeof(float)));
  CUDA_OK(cudaMemset(out_rec.p, 0, out_rec.n * sizeof(float)));

  std::vector<std::vector<double>> ref_state(c.slot_count);
  for (int s = 0; s < c.slot_count; ++s) {
    ref_state[s].assign(init.begin() + s * slot_elems, init.begin() + (s + 1) * slot_elems);
  }
  std::vector<double> ref_out(out_chunk.n, 0.0);
  std::vector<bool> touched(c.slot_count, false);
  std::vector<bool> skipped_row(c.in.tokens, false);

  for (const CallSpec& call : c.calls) {
    const int tokens = std::accumulate(call.batch.lens.begin(), call.batch.lens.end(), 0);
    const Dev<int32_t> slots(call.batch.slots), qsl(query_start(call.batch));
    const Dev<uint8_t> ws(onecat_kda_chunk_workspace_bytes(tokens, kHeads));
    settle();
    OnecatKdaChunkDesc d{};
    bind_inputs(d, g, call.first);
    d.ssm_state = state_chunk.p;
    d.state_slots = slots.p;
    d.query_start_loc = qsl.p;
    d.output = out_chunk.p + static_cast<size_t>(call.first) * kInner;
    d.workspace = ws.p;
    d.workspace_bytes = ws.n;
    d.num_seqs = static_cast<int32_t>(call.batch.lens.size());
    d.num_tokens = tokens;
    CHECK(onecat_kda_chunk_prefill_forward(&d, st) == ONECAT_OK, "%s: chunk forward: %s", c.label.c_str(),
          onecat_last_error());
    auto r = recurrent_desc(g, call.first, call.batch, tokens, state_rec.p, slots.p, qsl.p,
                            out_rec.p + static_cast<size_t>(call.first) * kInner);
    CHECK(onecat_kda_recurrent_forward(&r, st) == ONECAT_OK, "%s: recurrent forward: %s", c.label.c_str(),
          onecat_last_error());
    CHECK(onecat_stream_sync(st) == ONECAT_OK, "%s: sync", c.label.c_str());
    int offset = 0;
    for (size_t sq = 0; sq < call.batch.lens.size(); ++sq) {
      const int len = call.batch.lens[sq], slot = call.batch.slots[sq];
      if (slot >= 0) {
        touched[slot] = true;
        cpu_recurrent(c.in, call.first + offset, call.first + offset + len, ref_state[slot], ref_out);
      } else {
        for (int i = 0; i < len; ++i) skipped_row[call.first + offset + i] = true;
      }
      offset += len;
    }
  }

  const auto got_out = out_chunk.get(), rec_out = out_rec.get();
  const auto got_state = state_chunk.get(), rec_state = state_rec.get();
  std::printf("    hash chunk output %016llx state %016llx\n", static_cast<unsigned long long>(fnv1a(got_out)),
              static_cast<unsigned long long>(fnv1a(got_state)));
  const auto rec_out_d = to_double(rec_out);
  const auto rec_state_d = to_double(rec_state);
  report("output  chunk vs CPU", compare(got_out, ref_out, 0, got_out.size()));
  report("output  chunk vs GPU rec", compare(got_out, rec_out_d, 0, got_out.size()));
  report("output  GPU rec vs CPU", compare(rec_out, ref_out, 0, rec_out.size()));
  const Errors out_cpu = compare(got_out, ref_out, 0, got_out.size());
  const Errors out_rec_err = compare(got_out, rec_out_d, 0, got_out.size());
  CHECK(std::isfinite(out_cpu.rel_rms) && out_cpu.rel_rms <= c.rms_max && out_cpu.cosine >= c.cos_min,
        "%s: output vs CPU rel_rms %.3e cosine %.9f", c.label.c_str(), out_cpu.rel_rms, out_cpu.cosine);
  CHECK(std::isfinite(out_rec_err.rel_rms) && out_rec_err.rel_rms <= c.rms_max && out_rec_err.cosine >= c.cos_min,
        "%s: output vs recurrent rel_rms %.3e cosine %.9f", c.label.c_str(), out_rec_err.rel_rms, out_rec_err.cosine);

  for (int sl = 0; sl < c.slot_count; ++sl) {
    const size_t lo = sl * slot_elems, hi = lo + slot_elems;
    if (!touched[sl]) {
      CHECK(std::memcmp(got_state.data() + lo, init.data() + lo, slot_elems * sizeof(float)) == 0,
            "%s: unused slot %d was modified", c.label.c_str(), sl);
      continue;
    }
    std::vector<double> ref(ref_state[sl]);
    char what[48];
    std::snprintf(what, sizeof(what), "state slot %d chunk vs CPU", sl);
    const Errors e_cpu = compare(got_state, [&] {
      std::vector<double> full(got_state.size(), 0.0);
      std::copy(ref.begin(), ref.end(), full.begin() + lo);
      return full;
    }(), lo, hi);
    report(what, e_cpu);
    std::snprintf(what, sizeof(what), "state slot %d chunk vs GPU rec", sl);
    const Errors e_rec = compare(got_state, rec_state_d, lo, hi);
    report(what, e_rec);
    CHECK(std::isfinite(e_cpu.rel_rms) && e_cpu.rel_rms <= c.rms_max, "%s: slot %d state vs CPU rel_rms %.3e",
          c.label.c_str(), sl, e_cpu.rel_rms);
    CHECK(std::isfinite(e_rec.rel_rms) && e_rec.rel_rms <= c.rms_max, "%s: slot %d state vs recurrent rel_rms %.3e",
          c.label.c_str(), sl, e_rec.rel_rms);
  }
  for (int t = 0; t < c.in.tokens; ++t) {
    if (!skipped_row[t]) continue;
    for (int i = 0; i < kInner; ++i) {
      if (got_out[static_cast<size_t>(t) * kInner + i] != 0.0f) {
        CHECK(false, "%s: output row %d of a skipped sequence was written", c.label.c_str(), t);
        break;
      }
    }
  }
}

void test_chunk_output(OnecatStream st) {
  std::printf("[chunk forward] output and final state vs CPU FP64 and vs the GPU recurrent kernel\n");
  const Inputs main_in = make_inputs(1024, 7);
  auto one = [](int len, int slot) { return CallSpec{0, Batch{{len}, {slot}}}; };
  run_output_case(st, {"M1 1x1024, state 0", main_in, {one(1024, 0)}, 1, 0.0f});
  for (int len : {63, 64, 65, 127, 1000}) {
    run_output_case(st, {"M2 1x" + std::to_string(len) + ", state 0", main_in, {one(len, 0)}, 1, 0.0f});
  }
  run_output_case(st, {"M3 [200,64,333,70] slots 5,0,2,-1, random state", main_in,
                       {CallSpec{0, Batch{{200, 64, 333, 70}, {5, 0, 2, -1}}}}, 6, 0.1f});
  const Inputs m4_in = make_inputs(450, 44);
  run_output_case(st, {"M4 300 + 150 continuing", m4_in, {one(300, 0), CallSpec{300, Batch{{150}, {0}}}}, 1, 0.0f});
  run_output_case(st, {"M5 1x300, random state 0.1", make_inputs(300, 55), {one(300, 0)}, 1, 0.1f});
  run_output_case(st, {"M5b 1x200, random state 1.0", make_inputs(200, 56), {one(200, 0)}, 1, 1.0f});

  struct M6 {
    const char* label;
    GateKind gate;
    bool similar_keys;
  };
  const M6 m6[] = {{"M6a gates all -5", GateKind::kAllFloor, false},
                   {"M6b gates all ~0", GateKind::kAllZero, false},
                   {"M6c gates half -5/half 0", GateKind::kHalfHalf, false},
                   {"M6d keys equal, gates -5", GateKind::kAllFloor, true},
                   {"M6e keys equal, gates ~0", GateKind::kAllZero, true},
                   {"M6f keys equal, half/half", GateKind::kHalfHalf, true},
                   {"M6g keys equal, mixed", GateKind::kMixedRandom, true},
                   {"M6h random keys, mixed", GateKind::kMixedRandom, false}};
  uint32_t seed = 600;
  for (const M6& c : m6) {
    const bool near_parallel = c.similar_keys && c.gate != GateKind::kAllFloor;  // M6e, M6f, M6g
    run_output_case(st, {c.label, make_m6_inputs(200, seed++, c.gate, c.similar_keys),
                         {CallSpec{0, Batch{{130, 70}, {0, 1}}}}, 2, 0.0f,
                         near_parallel ? kNearParallelRmsMax : kOutRmsMax,
                         near_parallel ? kNearParallelCosMin : kOutCosMin});
  }
  run_output_case(st, {"M6i half/half 1x1024 (long run)", make_m6_inputs(1024, 700, GateKind::kHalfHalf, false),
                       {one(1024, 0)}, 1, 0.0f});
  run_output_case(st, {"M6j half/half 1x300, random state 1.0", make_m6_inputs(300, 701, GateKind::kHalfHalf, false),
                       {one(300, 0)}, 1, 1.0f});
}

// ---- 3. launcher contract ----
void test_launcher_contract(OnecatStream st) {
  std::printf("[contract] launcher rejections\n");
  const Inputs in = make_inputs(70, 3);
  const GpuInputs g(in);
  ChunkCall call(g, 0, Batch{{70}, {0}});
  for (float lb : {-6.0f, -5.41f, 0.5f, std::nanf("")}) {
    OnecatKdaChunkDesc d = call.d;
    d.lower_bound = lb;
    const OnecatStatus s = onecat_kda_chunk_prefill_forward(&d, st);
    CHECK(s == ONECAT_ERR_INVALID_ARG, "lower_bound %g: status %d, expected INVALID_ARG", lb, static_cast<int>(s));
    if (lb == -6.0f) std::printf("  lower_bound -6 -> \"%s\"\n", onecat_last_error());
  }
  OnecatKdaChunkDesc small = call.d;
  small.workspace_bytes = call.ws.n - 1;
  CHECK(onecat_kda_chunk_prefill_forward(&small, st) == ONECAT_ERR_INVALID_ARG, "short workspace accepted");
  CHECK(onecat_kda_chunk_workspace_bytes(0, kHeads) == 0 && onecat_kda_chunk_workspace_bytes(10, 0) == 0,
        "workspace_bytes of an empty call is not 0");
  OnecatKdaChunkDesc edge = call.d;
  edge.lower_bound = -5.4f;
  CHECK(onecat_kda_chunk_prefill_forward(&edge, st) == ONECAT_OK, "lower_bound -5.4 must pass admission");
  CHECK(onecat_stream_sync(st) == ONECAT_OK, "sync");
}

// ---- 4. micro-benchmark: recurrent kernel against the whole chunk forward ----
float median_ms(std::vector<float>& ms) {
  std::sort(ms.begin(), ms.end());
  return ms[ms.size() / 2];
}

template <typename Launch>
float time_median_ms(OnecatEvent e0, OnecatEvent e1, OnecatStream st, Launch&& launch, float* min_ms, float* max_ms) {
  std::vector<float> ms;
  for (int run = 0; run < 120; ++run) {
    CHECK(onecat_event_record(e0, st) == ONECAT_OK, "record");
    launch();
    CHECK(onecat_event_record(e1, st) == ONECAT_OK, "record");
    CHECK(onecat_event_sync(e1) == ONECAT_OK, "event sync");
    float us = 0;
    CHECK(onecat_event_elapsed_us(e0, e1, &us) == ONECAT_OK, "elapsed");
    if (run >= 20) ms.push_back(us / 1000.0f);
  }
  const float med = median_ms(ms);
  *min_ms = ms.front();
  *max_ms = ms.back();
  return med;
}

void bench_forwards(OnecatSession sess, OnecatStream st) {
  std::printf("[bench] recurrent kernel (old) vs chunk forward (new, all stages), 1 sequence, %d heads, median of 100 after 20 warm-up\n",
              kHeads);
  const int kMax = 8687;
  const Inputs in = make_inputs(kMax, 99);
  const GpuInputs g(in);
  Dev<float> state(state_elems_per_slot());
  CUDA_OK(cudaMemset(state.p, 0, state.n * sizeof(float)));
  Dev<float> out(static_cast<size_t>(kMax) * kInner);
  OnecatEvent e0 = nullptr, e1 = nullptr;
  CHECK(onecat_event_create(sess, true, &e0) == ONECAT_OK && onecat_event_create(sess, true, &e1) == ONECAT_OK,
        "event create");
  for (int tokens : {100, 1024, 4096, kMax}) {
    const Batch b{{tokens}, {0}};
    const Dev<int32_t> slots(b.slots), qsl(query_start(b));
    auto rec = recurrent_desc(g, 0, b, tokens, state.p, slots.p, qsl.p, out.p);
    ChunkCall call(g, 0, b);
    float rec_min = 0, rec_max = 0, new_min = 0, new_max = 0;
    const float rec_ms = time_median_ms(e0, e1, st, [&] {
      CHECK(onecat_kda_recurrent_forward(&rec, st) == ONECAT_OK, "bench recurrent launch");
    }, &rec_min, &rec_max);
    const float new_ms = time_median_ms(e0, e1, st, [&] {
      CHECK(onecat_kda_chunk_prefill_forward(&call.d, st) == ONECAT_OK, "bench chunk launch");
    }, &new_min, &new_max);
    std::printf("  tokens=%5d  old=%8.3f ms (min %.3f max %.3f)  new=%8.3f ms (min %.3f max %.3f)  old/new=%.2fx\n",
                tokens, rec_ms, rec_min, rec_max, new_ms, new_min, new_max, rec_ms / new_ms);
  }
  onecat_event_destroy(e0);
  onecat_event_destroy(e1);
}

}  // namespace

int main(int argc, char** argv) {
  const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
  int32_t dev_count = 0;
  if (onecat_device_count(&dev_count) != ONECAT_OK || dev_count <= 0) {
    std::printf("[SKIP] No CUDA GPU detected; skipping test_kda_chunk.\n");
    return 0;
  }
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "[FAIL] onecat_session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream st = onecat_session_compute_stream(sess);
  cudaDeviceProp prop{};
  CUDA_OK(cudaGetDeviceProperties(&prop, 0));
  std::printf("[device] %s sm_%d%d: chunk recurrence kernel = %s\n", prop.name, prop.major, prop.minor,
              onecat::kda_chunk::recurrence_arch(0) == onecat::sm70::KernelArch::kSm75
                  ? "Turing m16n8k8 (kda_chunk_recurrent_sm75_kernel)"
                  : "Volta m8n8k4 (kda_chunk_recurrent_kernel)");
  if (bench) {
    bench_forwards(sess, st);
  } else {
    test_chunk_algebra();
    test_oracle(st);
    test_p1(st);
    test_chunk_output(st);
    test_launcher_contract(st);
  }
  onecat_session_destroy(sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "[FAIL] test_kda_chunk: %d failed checks\n", g_failures);
    return 1;
  }
  std::printf("[PASS] test_kda_chunk%s\n", bench ? " --bench" : "");
  return 0;
}
