// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//
// onecat_gdp_verify against onecat_gdp_forward, which stores the state after
// every token of a round. Both go through the same rounds of drafts, of which a
// random number holds. Every round's outputs, the states of the held tokens and
// the states after a part of them have to be the same bits.
//
//   test_gdp_verify            the test
//   test_gdp_verify time       us a launch of both, for rounds of several sizes

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "onecat/ops_ssm.h"
#include "onecat/runtime.h"
#include "runtime/internal.hpp"

namespace {

constexpr int kDk = 128, kDv = 64, kRank = 3, kHeads = 6;
constexpr int kConv = kHeads * (kDk * (1 + kRank) + kDv * kRank);
constexpr int kOut = kHeads * kDv, kState = kOut * kDk;
constexpr int kStride = kConv + kOut + kHeads * (1 + kRank) + 8;
int g_failures = 0;

void check(bool ok, const char* what, const std::string& name) {
  if (ok) return;
  std::printf("[FAIL] %s: %s\n", what, name.c_str());
  ++g_failures;
}
void must(cudaError_t e, const char* what) {
  if (e == cudaSuccess) return;
  std::printf("[FAIL] %s: %s\n", what, cudaGetErrorString(e));
  std::exit(1);
}
void must(OnecatStatus st, const char* what) {
  if (st == ONECAT_OK) return;
  std::printf("[FAIL] %s: %s\n", what, onecat_last_error());
  std::exit(1);
}

template <typename T>
struct Buf {
  T* p = nullptr;
  size_t n = 0;
  explicit Buf(const std::vector<T>& h) : n(h.size()) {
    must(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)), "malloc");
    write(h);
  }
  Buf(const Buf&) = delete;
  ~Buf() { cudaFree(p); }
  void write(const std::vector<T>& h) {
    must(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice),
         "up");
  }
  std::vector<T> read() const {
    std::vector<T> h(n);
    must(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost),
         "down");
    return h;
  }
};

struct Values {
  std::mt19937 rng;
  explicit Values(uint32_t seed) : rng(seed) {}
  float one(int lo, int hi) {
    const float m = std::uniform_real_distribution<float>(1.0f, 2.0f)(rng);
    const int e = std::uniform_int_distribution<int>(lo, hi)(rng);
    return std::ldexp((rng() & 1) != 0 ? m : -m, e);
  }
  std::vector<__half> halves(size_t n, int lo, int hi) {
    std::vector<__half> v(n);
    for (auto& x : v) x = __float2half_rn(one(lo, hi));
    return v;
  }
  std::vector<float> floats(size_t n, int lo, int hi) {
    std::vector<float> v(n);
    for (auto& x : v) x = one(lo, hi);
    return v;
  }
};

// The weights and `slots` states, the same for both ways.
struct Layer {
  Buf<__half> conv_w, conv_b, norm_w, conv;
  Buf<float> a_log, dt_bias, ssm;
  // The states have seeds of their own: their number must not change the rest.
  Layer(uint32_t seed, size_t slots)
      : conv_w(Values(seed).halves(kConv * 4, -5, -1)),
        conv_b(Values(seed + 100).halves(kConv, -7, -3)),
        norm_w(Values(seed + 200).halves(kOut, -2, 0)),
        conv(Values(seed + 300).halves(slots * kConv * 3, -9, 1)),
        a_log(Values(seed + 400).floats(kHeads, -3, -1)),
        dt_bias(Values(seed + 500).floats(kHeads, -3, 0)),
        ssm(Values(seed + 600).floats(slots * kState, -18, 0)) {}

  OnecatGdpStepDesc desc(const __half* row, const int32_t* slots,
                         const int32_t* starts, int seqs, int tokens,
                         float* gated, __half* scratch, __half* out) const {
    OnecatGdpStepDesc d{};
    if (row != nullptr) {
      d.qkv_raw = row;
      d.gate_z = row + kConv;
      d.decay_raw = row + kConv + kOut;
      d.beta_raw = row + kConv + kOut + kHeads;
    }
    d.conv_weight = conv_w.p;
    d.conv_bias = conv_b.p;
    d.a_log = a_log.p;
    d.dt_bias = dt_bias.p;
    d.o_norm_weight = norm_w.p;
    d.conv_state = conv.p;
    d.ssm_state = ssm.p;
    d.state_slots = slots;
    d.query_start_loc = starts;
    d.qkv_conv_scratch = scratch;
    d.o_f32_scratch = gated;
    d.output = out;
    d.num_seqs = seqs;
    d.num_tokens = tokens;
    d.num_k_heads = d.num_v_heads = kHeads;
    d.k_head_dim = kDk;
    d.v_head_dim = kDv;
    d.householder_rank = kRank;
    d.conv_kernel = 4;
    d.qkv_row_stride = d.z_row_stride = kStride;
    d.decay_row_stride = d.beta_row_stride = kStride;
    d.out_row_stride = kOut;
    d.rms_eps = 1e-5f;
    d.qk_l2_eps = 1e-6f;
    d.dt_bias_fp32 = true;
    d.per_channel_norm_weight = true;
    return d;
  }
};

template <typename T>
bool same(const T* a, const T* b, size_t n) {
  return std::memcmp(a, b, n * sizeof(T)) == 0;
}

bool same_state(const Layer& a, int slot_a, const Layer& b, int slot_b) {
  std::vector<__half> ca(kConv * 3), cb(kConv * 3);
  std::vector<float> sa(kState), sb(kState);
  const size_t c = ca.size() * 2, s = sa.size() * 4;
  const auto down = cudaMemcpyDeviceToHost;
  must(cudaMemcpy(ca.data(), a.conv.p + ca.size() * slot_a, c, down), "conv");
  must(cudaMemcpy(cb.data(), b.conv.p + ca.size() * slot_b, c, down), "conv");
  must(cudaMemcpy(sa.data(), a.ssm.p + sa.size() * slot_a, s, down), "state");
  must(cudaMemcpy(sb.data(), b.ssm.p + sb.size() * slot_b, s, down), "state");
  return same(ca.data(), cb.data(), ca.size()) &&
         same(sa.data(), sb.data(), sa.size());
}

struct Shape {
  std::string name;
  int seqs, most;       // tokens a sequence at most
  bool mixed = false;   // sequences with fewer tokens, and one without a state
  int unused = 0;       // places without a sequence behind them, as in a graph
};

int32_t plan_of(int held, int side, int seat) {
  return held | (side << 4) | ((seat + 1) << 5);
}

// `rounds` rounds of `s`. The reference has a slot for the state after every
// token; it copies the one that holds to the sequence's own.
void run(OnecatSession sess, OnecatStream stream, const Shape& s,
         uint32_t seed) {
  constexpr int kMost = 5;
  const int all = s.seqs + s.unused, seats = all + 2;
  const int own = 2 * all + 3;  // slots of sequences, spare ones
  Layer now(seed, own), then(seed, own + all * kMost);
  std::mt19937 rng(seed * 77 + 5);
  auto up_to = [&](int n) { return static_cast<int>(rng() % n); };

  std::vector<int32_t> slots(all), seat(all), held(all, 0), side(all, 0);
  for (int i = 0; i < all; ++i) {
    slots[i] = (i * 7 + 3) % own;
    seat[i] = seats - 1 - i;
  }
  for (int i = 0; i < all; ++i) {  // no two sequences share a slot
    while (std::count(slots.begin(), slots.end(), slots[i]) > 1) {
      slots[i] = (slots[i] + 1) % own;
    }
  }
  const std::vector<__half> nothing(
      2 * static_cast<size_t>(seats) * (kConv + kHeads * 4) * 8,
      __ushort_as_half(0x7E00));
  Buf<__half> kept(nothing);

  for (int round = 0; round < 6; ++round) {
    std::vector<int32_t> starts(1, 0), given(slots), plan, to;
    for (int i = 0; i < all; ++i) {
      const int n = s.mixed ? 1 + up_to(s.most) : s.most;
      const bool real = i < s.seqs;
      plan.push_back(real ? plan_of(held[i], side[i], seat[i]) : 0);
      for (int t = 0; t < n; ++t) {
        to.push_back(own + starts.back() + t);
      }
      starts.push_back(starts.back() + n);
    }
    const int tokens = starts.back();
    const bool hole = s.mixed && round == 3;  // one sequence sits out
    if (hole) given[0] = -1;

    Values v(seed * 1000 + round);
    Buf<__half> row(v.halves(static_cast<size_t>(tokens) * kStride, -9, 1));
    const std::vector<__half> blank(static_cast<size_t>(tokens) * kOut,
                                    __ushort_as_half(0x5A5A));
    Buf<__half> out(blank), want(blank);
    Buf<__half> scratch(std::vector<__half>(
        static_cast<size_t>(tokens) * kConv, __ushort_as_half(0)));
    Buf<float> gated(std::vector<float>(static_cast<size_t>(tokens) * kOut));
    Buf<int32_t> d_slots(given), d_starts(starts), d_plan(plan), d_to(to);

    OnecatGdpStepDesc a = now.desc(row.p, d_slots.p, d_starts.p, all, tokens,
                                   gated.p, scratch.p, out.p);
    OnecatGdpReplayDesc r{};
    r.kept = kept.p;
    r.plan = d_plan.p;
    r.seats = seats;
    must(cudaDeviceSynchronize(), "sync");
    must(onecat_gdp_verify(&a, &r, stream), "verify");
    OnecatGdpStepDesc b = then.desc(row.p, d_slots.p, d_starts.p, all, tokens,
                                    gated.p, scratch.p, want.p);
    b.out_state_slots = d_to.p;
    must(onecat_stream_sync(stream), "sync");
    must(onecat_gdp_forward(sess, &b, stream), "forward");
    must(onecat_stream_sync(stream), "sync");
    const auto got = out.read(), ref = want.read();
    const std::string at = s.name + ", round " + std::to_string(round);
    check(same(got.data(), ref.data(), got.size()), "outputs", at);
    size_t odd = 0;
    for (__half h : got) odd += !std::isfinite(__half2float(h));
    check(odd == 0, "finite outputs", at);

    // Some of the tokens hold.
    std::vector<int32_t> part_plan, part_from, part_to, part_seq;
    for (int i = 0; i < s.seqs; ++i) {
      if (given[i] < 0) continue;
      const int n = starts[i + 1] - starts[i];
      held[i] = round == 1 ? n : (round == 2 ? 1 : 1 + up_to(n));
      side[i] ^= 1;
      const int from = own + starts[i] + held[i] - 1;
      must(cudaMemcpy(then.conv.p + static_cast<size_t>(slots[i]) * kConv * 3,
                      then.conv.p + static_cast<size_t>(from) * kConv * 3,
                      kConv * 3 * sizeof(__half), cudaMemcpyDeviceToDevice),
           "hold");
      must(cudaMemcpy(then.ssm.p + static_cast<size_t>(slots[i]) * kState,
                      then.ssm.p + static_cast<size_t>(from) * kState,
                      kState * sizeof(float), cudaMemcpyDeviceToDevice),
           "hold");
      // The state after the first few of them, to a spare slot.
      const int some = 1 + up_to(held[i]);
      int spare = 0;
      while (std::count(slots.begin(), slots.end(), spare) +
                 std::count(part_to.begin(), part_to.end(), spare) >
             0) {
        ++spare;
      }
      if (spare >= own) continue;
      part_plan.push_back(plan_of(some, side[i], seat[i]));
      part_from.push_back(slots[i]);
      part_to.push_back(spare);
      part_seq.push_back(own + starts[i] + some - 1);
    }
    auto bring = [&](const std::vector<int32_t>& p,
                     const std::vector<int32_t>& from,
                     const std::vector<int32_t>* dst) {
      Buf<int32_t> dp(p), df(from), dt(dst != nullptr ? *dst : from);
      OnecatGdpStepDesc d =
          now.desc(nullptr, df.p, nullptr, static_cast<int>(p.size()), 0,
                   nullptr, nullptr, nullptr);
      OnecatGdpReplayDesc q = r;
      q.plan = dp.p;
      q.to_slots = dst != nullptr ? dt.p : nullptr;
      must(onecat_gdp_verify(&d, &q, stream), "bring up to date");
      must(onecat_stream_sync(stream), "sync");
    };
    bring(part_plan, part_from, &part_to);
    for (size_t i = 0; i < part_to.size(); ++i) {
      check(same_state(now, part_to[i], then, part_seq[i]),
            "state after some of the held tokens", at);
    }
    // Every other round some sequences are brought up to date in place.
    std::vector<int32_t> p, from;
    for (int i = 0; i < s.seqs; ++i) {
      if (round != 5 && (round % 2 == 0 || i % 2 == 0)) continue;
      p.push_back(plan_of(held[i], side[i], seat[i]));
      from.push_back(slots[i]);
    }
    if (p.empty()) continue;
    bring(p, from, nullptr);
    for (int i = 0; i < s.seqs; ++i) {
      if (std::count(from.begin(), from.end(), slots[i]) == 0) continue;
      held[i] = side[i] = 0;
      check(same_state(now, slots[i], then, slots[i]), "state", at);
    }
  }
}

void refusals(OnecatSession sess, OnecatStream stream) {
  Layer l(9, 2);
  Buf<int32_t> slots(std::vector<int32_t>{0}), starts(std::vector<int32_t>{0, 6});
  Buf<int32_t> plan(std::vector<int32_t>(6, 0));
  Buf<__half> row(std::vector<__half>(6 * kStride)), out(row.read());
  Buf<float> gated(std::vector<float>(6 * kOut));
  Buf<__half> kept(std::vector<__half>(2 * (kConv + kHeads * 4) * 8));
  OnecatGdpReplayDesc r{};
  r.kept = kept.p;
  r.plan = plan.p;
  r.seats = 1;
  auto step = [&](int tokens) {
    return l.desc(row.p, slots.p, starts.p, 1, tokens, gated.p, nullptr, out.p);
  };
  OnecatGdpStepDesc six = step(6), narrow = step(2);
  narrow.num_k_heads = 3;
  const auto unsupported = ONECAT_ERR_UNSUPPORTED;
  check(onecat_gdp_verify(&six, &r, stream) == unsupported, "refused",
        "six tokens");
  check(onecat_gdp_verify(&narrow, &r, stream) == unsupported, "refused",
        "half as many key heads");
  OnecatGdpStepDesc two = step(2);
  r.plan = nullptr;
  check(onecat_gdp_verify(&two, &r, stream) == ONECAT_ERR_INVALID_ARG,
        "refused", "no plan");
  // What the engine asks a backend with: no sequences, nothing set.
  const OnecatGdpStepDesc none{};
  const OnecatGdpReplayDesc nothing{};
  check(onecat_gdp_verify(&none, &nothing, nullptr) == ONECAT_OK, "empty",
        "no sequences");
}

// us a launch, the middle of 5 times 200.
double time_of(OnecatStream stream, const std::vector<OnecatStatus>&,
               void (*launch)(void*), void* arg) {
  cudaEvent_t a, b;
  must(cudaEventCreate(&a), "event");
  must(cudaEventCreate(&b), "event");
  std::vector<float> t;
  for (int rep = 0; rep < 5; ++rep) {
    must(cudaEventRecord(a, stream->stream), "record");
    for (int i = 0; i < 200; ++i) launch(arg);
    must(cudaEventRecord(b, stream->stream), "record");
    must(cudaEventSynchronize(b), "wait");
    float ms = 0.0f;
    must(cudaEventElapsedTime(&ms, a, b), "elapsed");
    t.push_back(ms * 5.0f);
  }
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  std::sort(t.begin(), t.end());
  return t[2];
}

void times(OnecatSession sess, OnecatStream stream) {
  std::printf("%5s %6s %5s  %8s %8s\n", "seqs", "tokens", "held", "slots us",
              "kept us");
  for (int seqs : {1, 2, 4, 8, 16, 24, 32, 48, 64}) {
    for (int n : {2, 3, 4}) {
      for (int held : {1, 2, 3}) {
        if (held > n) continue;
        const int tokens = seqs * n;
        Layer l(3, seqs + tokens);
        std::vector<int32_t> slots, starts(1, 0), plan, to;
        for (int i = 0; i < seqs; ++i) {
          slots.push_back(i);
          plan.push_back(plan_of(held, 0, i));
          for (int t = 0; t < n; ++t) {
            to.push_back(seqs + i * n + t);
          }
          starts.push_back(starts.back() + n);
        }
        Values v(5);
        Buf<__half> row(v.halves(static_cast<size_t>(tokens) * kStride, -9, 1));
        Buf<__half> out(std::vector<__half>(static_cast<size_t>(tokens) * kOut));
        Buf<__half> scratch(
            std::vector<__half>(static_cast<size_t>(tokens) * kConv));
        Buf<__half> kept(v.halves(
            2 * static_cast<size_t>(seqs) * (kConv + kHeads * 4) * 8, -9, 1));
        Buf<float> gated(std::vector<float>(static_cast<size_t>(tokens) * kOut));
        Buf<int32_t> a(slots), b(starts), c(plan), d(to);
        struct Arg {
          OnecatSession sess;
          OnecatStream stream;
          OnecatGdpStepDesc step;
          OnecatGdpReplayDesc replay;
        } arg{sess, stream,
              l.desc(row.p, a.p, b.p, seqs, tokens, gated.p, scratch.p, out.p),
              {}};
        arg.step.out_state_slots = d.p;
        arg.replay.kept = kept.p;
        arg.replay.plan = c.p;
        arg.replay.seats = seqs;
        const double before = time_of(
            stream, {},
            [](void* p) {
              auto* x = static_cast<Arg*>(p);
              must(onecat_gdp_forward(x->sess, &x->step, x->stream), "step");
            },
            &arg);
        const double after = time_of(
            stream, {},
            [](void* p) {
              auto* x = static_cast<Arg*>(p);
              must(onecat_gdp_verify(&x->step, &x->replay, x->stream),
                   "verify");
            },
            &arg);
        std::printf("%5d %6d %5d  %8.1f %8.1f\n", seqs, n, held, before, after);
      }
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  must(cudaSetDevice(0), "device");
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  must(onecat_session_create(0, &sess), "session");
  must(onecat_stream_create(sess, 0, &stream), "stream");
  if (argc > 1 && std::strcmp(argv[1], "time") == 0) {
    times(sess, stream);
    return 0;
  }
  const std::vector<Shape> shapes = {
      {"1 sequence of 2", 1, 2},
      {"1 sequence of 4", 1, 4},
      {"1 sequence of 5", 1, 5},
      {"2 of 4", 2, 4},
      {"3 of 1 to 4", 3, 4, true},
      {"6 of 3 and 2 unused places", 6, 3, false, 2},
      {"13 of 1 to 5", 13, 5, true},
      {"14 of 2", 14, 2},
      {"24 of 1 to 4 and 8 unused places", 24, 4, true, 8},
      {"48 of 3", 48, 3},
      {"64 of 1 to 4", 64, 4, true},
  };
  for (const Shape& s : shapes) {
    for (uint32_t seed = 1; seed <= 3; ++seed) run(sess, stream, s, seed);
  }
  refusals(sess, stream);
  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  std::printf("%s: %d failures over %zu shapes\n",
              g_failures == 0 ? "PASSED" : "FAILED", g_failures, shapes.size());
  return g_failures == 0 ? 0 : 1;
}
