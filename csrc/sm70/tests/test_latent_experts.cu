// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// A decode round of the latent MoE with the router inside the call, against the
// same round with the experts handed over, which runs the kernels that take one
// matrix a launch:
//   - the experts are those of the largest logits, largest first, and they and
//     their weights are the ones a router in a launch of its own finds, with
//     ties and NaN too;
//   - every value has the same bits, one row or 128, whether the rows spread
//     over the experts or crowd into a few, summed per token or not;
//   - nothing is written past the output;
//   - all of it for both 4-bit formats, MXFP4 (Mistral 5) and NVFP4;
//   - rounds of several streams side by side are the rounds of each alone;
//   - streams made and destroyed one after another need no more than the
//     caller's tickets;
//   - a stream with a few of the SMs, fewer than all rows need to be routed at
//     once, gets through with the same values.
#include "tests/moe_nvfp4_fixture.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

#include "runtime/internal.hpp"

namespace {

using namespace moe_fixture;

struct Shape {
  int experts, top_k, hidden, inner;
  bool nvfp4;
};

int g_failures = 0;

void expect(bool ok, const char* what, const Shape& s, int rows, int kind) {
  if (ok || g_failures++ >= 12) return;
  std::fprintf(
      stderr, "[FAIL] %s: %s, E %d, top_k %d, H %d, I %d, %d rows, routes %d\n",
      what, s.nvfp4 ? "NVFP4" : "MXFP4", s.experts, s.top_k, s.hidden, s.inner,
      rows, kind);
}

template <typename T>
std::vector<T> host(const void* p, size_t n) {
  std::vector<T> v(n);
  CHECK_CU(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
  return v;
}

// 0: even, 1: every token likes the same three experts, 2: the same `top_k`, 3:
// a few dozen, 4: only eight different values, 5: all the same but for a NaN.
constexpr int kKinds = 6;
std::vector<float> make_logits(std::mt19937& rng, const Shape& s, int rows,
                               int kind) {
  std::uniform_real_distribution<float> low(-9.0f, -5.0f), high(-3.0f, 1.0f);
  std::vector<int> order(s.experts);
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), rng);
  const int liked = kind == 0 || kind > 3 ? 0
                    : kind == 1           ? 3
                    : kind == 2           ? s.top_k
                                          : 3 * s.top_k;
  std::vector<float> v(static_cast<size_t>(rows) * s.experts);
  for (float& x : v) x = low(rng);
  if (kind == 4) {
    for (float& x : v) x = std::floor(x * 2.0f) / 2.0f;
  }
  if (kind == 5) {
    std::fill(v.begin(), v.end(), -4.0f);
    for (int t = 0; t < rows; ++t) {
      v[static_cast<size_t>(t) * s.experts + order[t % s.experts]] =
          std::numeric_limits<float>::quiet_NaN();
    }
  }
  for (int t = 0; t < rows; ++t) {
    for (int i = 0; i < std::min(liked, s.experts); ++i) {
      v[static_cast<size_t>(t) * s.experts + order[i]] = high(rng);
    }
  }
  return v;
}

// The call `d` in portions of up to 64 rows and 640 choices, the most that the
// router's own launch and the kernels with one matrix a launch take.
OnecatStatus in_portions(const OnecatMoeMxfp4LatentDesc& d,
                         OnecatStream stream) {
  const int most = std::min(64, 640 / d.top_k);
  const auto at = [](auto* p, size_t n) { return p == nullptr ? p : p + n; };
  const size_t out_bytes =
      static_cast<size_t>(d.hidden_size) * (d.defer_route_sum ? d.top_k * 4
                                            : d.out_fp32      ? 4
                                                              : 2);
  for (int first = 0; first < d.num_tokens; first += most) {
    OnecatMoeMxfp4LatentDesc p = d;
    const size_t slot = static_cast<size_t>(first) * d.top_k;
    p.num_tokens = std::min(most, d.num_tokens - first);
    p.hidden_states = static_cast<const half*>(d.hidden_states) +
                      static_cast<size_t>(first) * d.hidden_size;
    p.output = static_cast<char*>(d.output) + first * out_bytes;
    p.router_logits_fp32 =
        at(d.router_logits_fp32, static_cast<size_t>(first) * d.num_experts);
    p.out_expert_ids = at(d.out_expert_ids, slot);
    p.out_expert_weights = at(d.out_expert_weights, slot);
    p.expert_ids = at(d.expert_ids, slot);
    p.expert_weights = at(d.expert_weights, slot);
    const OnecatStatus st = onecat_moe_mxfp4_qpn_latent_forward(&p, stream);
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

void run_shape(OnecatSession sess, OnecatStream stream, const Shape& s,
               std::mt19937& rng) {
  constexpr int kMaxRows = 128;
  constexpr uint32_t kGuard = 0xA5A5A5A5u;
  const size_t codes = static_cast<size_t>(s.experts) * s.hidden * s.inner / 2;
  const size_t slots = static_cast<size_t>(kMaxRows) * s.top_k,
               out_elems = slots * s.hidden;
  DevBuf c1(sess, codes), c2(sess, codes), s1(sess, codes / 8),
      s2(sess, codes / 8);
  DevBuf g1(sess, s.experts * 4), g2(sess, s.experts * 4),
      biases(sess, s.experts * 4);
  DevBuf hidden(sess, static_cast<size_t>(kMaxRows) * s.hidden * 2);
  DevBuf logits(sess, static_cast<size_t>(kMaxRows) * s.experts * 4);
  DevBuf ids(sess, slots * 4), weights(sess, slots * 4);
  DevBuf out(sess, (out_elems + 64) * 4), ws(sess, size_t{32} << 20);
  DevBuf tickets(sess, ONECAT_LATENT_TICKETS_BYTES);
  fill_device(tickets.ptr, 0, tickets.bytes);
  fill_bytes(c1.ptr, codes);
  fill_bytes(c2.ptr, codes);
  if (s.nvfp4) {
    fill_scale_bytes(s1.ptr, codes / 8);
    fill_scale_bytes(s2.ptr, codes / 8);
  } else {  // powers of two: 2^-9 .. 2^-2
    std::vector<uint8_t> powers(codes / 8);
    for (const DevBuf* b : {&s1, &s2}) {
      for (uint8_t& x : powers) x = static_cast<uint8_t>(118 + (rng() & 7));
      CHECK_CU(cudaMemcpy(b->ptr, powers.data(), powers.size(),
                          cudaMemcpyHostToDevice));
    }
    CHECK_CU(cudaStreamSynchronize(nullptr));
  }
  fill_uniform<float>(g1.ptr, s.experts, 0.02f, 0.06f);
  fill_uniform<float>(g2.ptr, s.experts, 0.01f, 0.03f);
  fill_uniform<half>(hidden.ptr, static_cast<size_t>(kMaxRows) * s.hidden,
                     -1.0f, 1.0f);
  fill_device(biases.ptr, 0, s.experts * 4);

  int c = 0;
  for (const int rows : {1,  2,  3,  4,  5,  6,  7,  8,  9,  12,  16,
                         17, 24, 33, 40, 48, 64, 65, 80, 96, 127, 128}) {
    // Beyond 64 rows only in pieces.
    if (rows * s.top_k > (rows > 64 ? 1280 : 640) ||
        (rows > 64 && ((s.hidden | s.inner) & 127) != 0)) {
      continue;
    }
    for (int kind = 0; kind < kKinds; ++kind, ++c) {
      const std::vector<float> l = make_logits(rng, s, rows, kind);
      CHECK_CU(cudaMemcpy(logits.ptr, l.data(), l.size() * 4,
                          cudaMemcpyHostToDevice));
      CHECK_CU(cudaStreamSynchronize(nullptr));
      OnecatMoeMxfp4LatentDesc d{};
      d.hidden_states = hidden.ptr;
      d.w1_qcodes = c1.ptr;
      d.w1_qscales = s1.ptr;
      const bool no_scale = s.nvfp4 && c % 5 == 0;  // MXFP4 always has one
      d.w1_gscales = no_scale ? nullptr : static_cast<const float*>(g1.ptr);
      d.w2_qcodes = c2.ptr;
      d.w2_qscales = s2.ptr;
      d.w2_gscales = no_scale ? nullptr : static_cast<const float*>(g2.ptr);
      d.output = out.ptr;
      d.workspace = ws.ptr;
      d.workspace_bytes = ws.bytes;
      d.num_tokens = rows;
      d.num_experts = s.experts;
      d.top_k = s.top_k;
      d.hidden_size = s.hidden;
      d.intermediate_size = s.inner;
      d.clamp_limit = c % 3 == 0 ? 0.0f : 0.5f;
      d.scale_mode = s.nvfp4 ? 1 : 0;
      for (int form = 0; form < 3;
           ++form) {  // a value per slot, summed in FP32, summed in FP16
        d.defer_route_sum = form == 0;
        d.out_fp32 = form != 2;
        const size_t elems = static_cast<size_t>(rows) *
                             (form == 0 ? s.top_k : 1) * s.hidden /
                             (form == 2 ? 2 : 1);
        d.router_logits_fp32 = static_cast<const float*>(logits.ptr);
        d.router_biases = static_cast<const float*>(biases.ptr);
        d.out_expert_ids = static_cast<int32_t*>(ids.ptr);
        d.out_expert_weights = static_cast<float*>(weights.ptr);
        d.routed_scale = 1.25f;
        d.router_tickets = tickets.ptr;
        d.expert_ids = nullptr;
        d.expert_weights = nullptr;
        fill_device(out.ptr, 0xA5, out.bytes);
        CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&d, stream));
        CHECK_OK(onecat_stream_sync(stream));
        const auto got = host<uint32_t>(out.ptr, elems + 64);

        // Without tickets the router is a launch of its own.
        d.router_tickets = nullptr;
        if (form == 0) {
          const size_t n = static_cast<size_t>(rows) * s.top_k;
          const auto picked = host<uint32_t>(ids.ptr, n);
          const auto weighed = host<uint32_t>(weights.ptr, n);
          CHECK_OK(in_portions(d, stream));
          CHECK_OK(onecat_stream_sync(stream));
          expect(picked == host<uint32_t>(ids.ptr, n), "the router's experts",
                 s, rows, kind);
          expect(weighed == host<uint32_t>(weights.ptr, n),
                 "the router's weights", s, rows, kind);
          fill_device(out.ptr, 0xA5, out.bytes);
        }
        if (form == 0 && kind < 4) {
          const auto picked =
              host<int32_t>(ids.ptr, static_cast<size_t>(rows) * s.top_k);
          bool right = true;
          for (int t = 0; t < rows && right; ++t) {
            const float* row = l.data() + static_cast<size_t>(t) * s.experts;
            std::vector<int32_t> want(s.experts);
            std::iota(want.begin(), want.end(), 0);
            std::partial_sort(want.begin(), want.begin() + s.top_k, want.end(),
                              [&](int a, int b) { return row[a] > row[b]; });
            const int32_t* mine =
                picked.data() + static_cast<size_t>(t) * s.top_k;
            // Two logits a rounding apart have the same sigmoid: compare the
            // logits.
            for (int i = 0; i < s.top_k; ++i)
              right &= std::abs(row[want[i]] - row[mine[i]]) < 1e-3f;
          }
          expect(right, "experts", s, rows, kind);
          const auto* halves = reinterpret_cast<const float*>(got.data());
          size_t used = 0;
          for (size_t i = 0; i < elems; ++i)
            used += std::isfinite(halves[i]) && halves[i] != 0.0f;
          expect(used >= elems * 9 / 10, "values that say something", s, rows,
                 kind);
        }

        d.router_logits_fp32 = nullptr;
        d.expert_ids = static_cast<const int32_t*>(ids.ptr);
        d.expert_weights = static_cast<const float*>(weights.ptr);
        fill_device(out.ptr, 0xA5, out.bytes);
        CHECK_OK(in_portions(d, stream));
        CHECK_OK(onecat_stream_sync(stream));
        const auto want = host<uint32_t>(out.ptr, elems + 64);
        static const char* const kForms[] = {"values per slot", "FP32 sums",
                                             "FP16 sums"};
        expect(std::memcmp(got.data(), want.data(), elems * 4) == 0,
               kForms[form], s, rows, kind);
        bool clean = true;
        for (size_t i = elems; i < elems + 64; ++i) clean &= got[i] == kGuard;
        expect(clean, "written past the output", s, rows, kind);
      }
    }
  }
}

// Rounds of three streams side by side, of 1, 3 and 5 rows with other routes in
// every round, each into a place of its own: the rows and pieces one stream is
// through with must not count for another's. All of them wait until the last is
// launched. Then each stream alone, router apart.
void run_streams(OnecatSession sess, std::mt19937& rng) {
  constexpr int kStreams = 3, kRounds = 300, kRows[kStreams] = {1, 3, 5};
  const Shape s{64, 4, 128, 256, false};
  const size_t codes = static_cast<size_t>(s.experts) * s.hidden * s.inner / 2;
  DevBuf c1(sess, codes), c2(sess, codes), s1(sess, codes / 8),
      s2(sess, codes / 8), g1(sess, s.experts * 4), g2(sess, s.experts * 4);
  fill_bytes(c1.ptr, codes);
  fill_bytes(c2.ptr, codes);
  fill_uniform<float>(g1.ptr, s.experts, 0.02f, 0.06f);
  fill_uniform<float>(g2.ptr, s.experts, 0.01f, 0.03f);
  std::vector<uint8_t> powers(codes / 8);
  for (const DevBuf* b : {&s1, &s2}) {
    for (uint8_t& x : powers) x = static_cast<uint8_t>(118 + (rng() & 7));
    CHECK_CU(cudaMemcpy(b->ptr, powers.data(), powers.size(),
                        cudaMemcpyHostToDevice));
  }
  struct Lane {
    OnecatStream stream = nullptr;
    std::unique_ptr<DevBuf> hidden, logits, ids, weights, ws, tickets, got, want;
  } lanes[kStreams];
  OnecatMoeMxfp4LatentDesc descs[kStreams] = {};
  for (int i = 0; i < kStreams; ++i) {
    Lane& l = lanes[i];
    const size_t rows = kRows[i], slots = rows * s.top_k,
                 all = kRounds * slots * s.hidden * 4;
    CHECK_OK(onecat_stream_create(sess, 0, &l.stream));
    l.hidden = std::make_unique<DevBuf>(sess, rows * s.hidden * 2);
    l.logits = std::make_unique<DevBuf>(sess, kRounds * rows * s.experts * 4);
    l.ids = std::make_unique<DevBuf>(sess, slots * 4);
    l.weights = std::make_unique<DevBuf>(sess, slots * 4);
    l.ws = std::make_unique<DevBuf>(sess, size_t{4} << 20);
    l.tickets = std::make_unique<DevBuf>(sess, ONECAT_LATENT_TICKETS_BYTES);
    fill_device(l.tickets->ptr, 0, l.tickets->bytes);
    l.got = std::make_unique<DevBuf>(sess, all);
    l.want = std::make_unique<DevBuf>(sess, all);
    fill_uniform<half>(l.hidden->ptr, rows * s.hidden, -1.0f, 1.0f);
    std::vector<float> v;
    for (int n = 0; n < kRounds; ++n) {
      const auto one = make_logits(rng, s, kRows[i], n % 4);
      v.insert(v.end(), one.begin(), one.end());
    }
    CHECK_CU(cudaMemcpy(l.logits->ptr, v.data(), v.size() * 4,
                        cudaMemcpyHostToDevice));
    fill_device(l.got->ptr, 0xA5, all);
    fill_device(l.want->ptr, 0x5A, all);
    OnecatMoeMxfp4LatentDesc& d = descs[i];
    d.hidden_states = l.hidden->ptr;
    d.w1_qcodes = c1.ptr;
    d.w1_qscales = s1.ptr;
    d.w1_gscales = static_cast<const float*>(g1.ptr);
    d.w2_qcodes = c2.ptr;
    d.w2_qscales = s2.ptr;
    d.w2_gscales = static_cast<const float*>(g2.ptr);
    d.workspace = l.ws->ptr;
    d.workspace_bytes = l.ws->bytes;
    d.num_tokens = kRows[i];
    d.num_experts = s.experts;
    d.top_k = s.top_k;
    d.hidden_size = s.hidden;
    d.intermediate_size = s.inner;
    d.clamp_limit = 0.5f;
    d.defer_route_sum = true;
    d.out_fp32 = true;
    d.out_expert_ids = static_cast<int32_t*>(l.ids->ptr);
    d.out_expert_weights = static_cast<float*>(l.weights->ptr);
    d.routed_scale = 1.0f;
    d.router_tickets = l.tickets->ptr;
  }
  CHECK_CU(cudaDeviceSynchronize());
  const auto round = [&](int i, int n, const DevBuf& out, OnecatStream on) {
    descs[i].router_logits_fp32 =
        static_cast<const float*>(lanes[i].logits->ptr) +
        static_cast<size_t>(n) * kRows[i] * s.experts;
    descs[i].output = static_cast<float*>(out.ptr) +
                      static_cast<size_t>(n) * kRows[i] * s.top_k * s.hidden;
    CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&descs[i], on));
  };
  std::atomic<bool> go{false};
  for (const Lane& l : lanes) {
    CHECK_CU(cudaLaunchHostFunc(
        l.stream->stream,
        [](void* p) {
          while (!static_cast<std::atomic<bool>*>(p)->load()) {
            std::this_thread::yield();
          }
        },
        &go));
  }
  for (int n = 0; n < kRounds; ++n) {
    for (int i = 0; i < kStreams; ++i)
      round(i, n, *lanes[i].got, lanes[i].stream);
  }
  go = true;
  for (const Lane& l : lanes) CHECK_OK(onecat_stream_sync(l.stream));
  for (int i = 0; i < kStreams; ++i) {
    descs[i].router_tickets = nullptr;
    for (int n = 0; n < kRounds; ++n) {
      round(i, n, *lanes[i].want, lanes[i].stream);
    }
    CHECK_OK(onecat_stream_sync(lanes[i].stream));
    const size_t n = lanes[i].got->bytes / 4;
    expect(host<uint32_t>(lanes[i].got->ptr, n) ==
               host<uint32_t>(lanes[i].want->ptr, n),
           "side by side", s, kRows[i], 0);
    onecat_stream_destroy(lanes[i].stream);
  }
}

// One caller after the other on 70 streams, each destroyed before the next is
// made: 96 rows go in one launch on every one of them, and without tickets, or
// with tickets at an odd place, the call is refused and nothing is launched.
// Then the same rows on a stream that has 8 SMs to itself.
void run_many_streams(OnecatSession sess, std::mt19937& rng) {
  constexpr int kRows = 96, kStreams = 70;
  const Shape s{64, 4, 128, 256, false};
  const size_t codes = static_cast<size_t>(s.experts) * s.hidden * s.inner / 2,
               slots = static_cast<size_t>(kRows) * s.top_k;
  DevBuf c1(sess, codes), c2(sess, codes), s1(sess, codes / 8),
      s2(sess, codes / 8), g1(sess, s.experts * 4), g2(sess, s.experts * 4),
      hidden(sess, static_cast<size_t>(kRows) * s.hidden * 2),
      logits(sess, static_cast<size_t>(kRows) * s.experts * 4),
      ids(sess, slots * 4), weights(sess, slots * 4),
      ws(sess, size_t{16} << 20), out(sess, slots * s.hidden * 4),
      tickets(sess, 2 * ONECAT_LATENT_TICKETS_BYTES);
  fill_bytes(c1.ptr, codes);
  fill_bytes(c2.ptr, codes);
  fill_device(s1.ptr, 122, codes / 8);
  fill_device(s2.ptr, 122, codes / 8);
  fill_uniform<float>(g1.ptr, s.experts, 0.02f, 0.06f);
  fill_uniform<float>(g2.ptr, s.experts, 0.01f, 0.03f);
  fill_uniform<half>(hidden.ptr, static_cast<size_t>(kRows) * s.hidden, -1.0f,
                     1.0f);
  const std::vector<float> l = make_logits(rng, s, kRows, 2);
  CHECK_CU(cudaMemcpy(logits.ptr, l.data(), l.size() * 4,
                      cudaMemcpyHostToDevice));
  fill_device(tickets.ptr, 0, tickets.bytes);
  CHECK_CU(cudaDeviceSynchronize());
  OnecatMoeMxfp4LatentDesc d{};
  d.hidden_states = hidden.ptr;
  d.w1_qcodes = c1.ptr;
  d.w1_qscales = s1.ptr;
  d.w1_gscales = static_cast<const float*>(g1.ptr);
  d.w2_qcodes = c2.ptr;
  d.w2_qscales = s2.ptr;
  d.w2_gscales = static_cast<const float*>(g2.ptr);
  d.output = out.ptr;
  d.workspace = ws.ptr;
  d.workspace_bytes = ws.bytes;
  d.num_tokens = kRows;
  d.num_experts = s.experts;
  d.top_k = s.top_k;
  d.hidden_size = s.hidden;
  d.intermediate_size = s.inner;
  d.clamp_limit = 0.5f;
  d.defer_route_sum = true;
  d.out_fp32 = true;
  d.router_logits_fp32 = static_cast<const float*>(logits.ptr);
  d.out_expert_ids = static_cast<int32_t*>(ids.ptr);
  d.out_expert_weights = static_cast<float*>(weights.ptr);
  d.routed_scale = 1.0f;
  std::vector<uint32_t> want;
  for (int i = 0; i < kStreams; ++i) {
    OnecatStream one = nullptr;
    CHECK_OK(onecat_stream_create(sess, 0, &one));
    fill_device(out.ptr, 0xA5, out.bytes);
    CHECK_CU(cudaDeviceSynchronize());
    d.router_tickets = tickets.ptr;
    CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&d, one));
    CHECK_OK(onecat_stream_sync(one));
    const auto got = host<uint32_t>(out.ptr, out.bytes / 4);
    if (i == 0) want = got;
    expect(got == want, "stream after stream", s, kRows, i);
    d.router_tickets = nullptr;
    expect(onecat_moe_mxfp4_qpn_latent_forward(&d, one) ==
               ONECAT_ERR_INVALID_ARG,
           "refused without tickets", s, kRows, i);
    d.router_tickets = static_cast<char*>(tickets.ptr) + 8;
    expect(onecat_moe_mxfp4_qpn_latent_forward(&d, one) ==
               ONECAT_ERR_INVALID_ARG,
           "refused at an odd place", s, kRows, i);
    onecat_stream_destroy(one);
  }
  d.router_tickets = tickets.ptr;
  bool partitions = false;
  CHECK_OK(onecat_sm_partition_supported(0, nullptr, nullptr, &partitions));
  OnecatSmPartition few = nullptr;
  OnecatSmPartitionInfo info{};
  if (partitions) {
    CHECK_OK(onecat_sm_partition_create(sess, 8, &few));
    CHECK_OK(onecat_sm_partition_query(few, &info));
  }
  if (info.green_ctx_active) {
    const OnecatStream on = onecat_sm_partition_stream(few);
    fill_device(out.ptr, 0xA5, out.bytes);
    CHECK_CU(cudaDeviceSynchronize());
    CHECK_OK(onecat_moe_mxfp4_qpn_latent_forward(&d, on));
    CHECK_OK(onecat_stream_sync(on));
    expect(host<uint32_t>(out.ptr, out.bytes / 4) == want, "a few SMs", s,
           kRows, info.granted_sms);
    std::printf("  %d rows on %d of %d SMs\n", kRows, info.granted_sms,
                info.total_sms);
  } else {
    std::printf("  [SKIP] no stream with a share of the SMs here\n");
  }
  if (few != nullptr) onecat_sm_partition_destroy(few);
  const auto left = host<uint32_t>(tickets.ptr, 33);
  expect(left[0] == 0u && left[32] == 0u, "tickets closed", s, kRows, 0);
}

}  // namespace

int main() {
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::printf("[SKIP] No CUDA GPU detected; skipping test_latent_experts.\n");
    return 0;
  }
  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  OnecatStream stream = onecat_session_compute_stream(sess);
  std::mt19937 rng(11);
  const Shape shapes[] = {
      {512, 10, 768, 1024, false}, {512, 10, 768, 1024, true},
      {64, 4, 128, 256, false},    {64, 4, 128, 256, true},
      {128, 16, 256, 128, false},  {128, 16, 256, 128, true},
      {96, 6, 192, 320, false},    {96, 6, 192, 320, true}};
  for (const Shape& s : shapes) run_shape(sess, stream, s, rng);
  run_streams(sess, rng);
  run_many_streams(sess, rng);
  onecat_session_destroy(sess);
  std::printf("test_latent_experts: %s (%d failures)\n",
              g_failures == 0 ? "PASS" : "FAIL", g_failures);
  return g_failures == 0 ? 0 : 1;
}
