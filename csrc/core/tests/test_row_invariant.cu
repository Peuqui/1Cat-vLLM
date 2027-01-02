// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The `row_invariant` field of the FP8 GEMM, dense linear and NVFP4 MoE calls:
// on Volta and Turing a row of a call of 1 to 8 rows has the bytes of the same
// row alone, on every route, and a call the field cannot serve is refused
// without writing. The other libraries refuse the field. One source for all of
// them.

#include "moe_nvfp4_fixture.cuh"
#include "nvfp4_s6_test_data.hpp"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using namespace moe_fixture;

namespace {

constexpr int kRows = 8;
constexpr size_t kWorkspace = 64ull << 20;

int failures = 0;
OnecatSession g_sess = nullptr;
OnecatStream stream = nullptr;

void report(bool ok, const std::string& what) {
  std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++failures;
}

struct Buf : DevBuf {
  // The base has a member `sess` of its own: name the global one.
  explicit Buf(size_t n) : DevBuf(g_sess, n) {}
  void up(const void* host, size_t n, size_t at = 0) {
    CHECK_CU(cudaMemcpy(static_cast<uint8_t*>(ptr) + at, host, n,
                        cudaMemcpyHostToDevice));
    CHECK_CU(cudaStreamSynchronize(nullptr));
  }
  std::vector<uint8_t> down(size_t n) const {
    std::vector<uint8_t> out(n);
    CHECK_CU(cudaMemcpy(out.data(), ptr, n, cudaMemcpyDeviceToHost));
    return out;
  }
  void* at(size_t offset) const { return static_cast<uint8_t*>(ptr) + offset; }
};

void sync() { CHECK_OK(onecat_stream_sync(stream)); }

std::vector<half> random_halves(size_t n, s6_host::Rng& rng) {
  std::vector<half> out(n);
  for (half& v : out) {
    v = __float2half(static_cast<float>(rng.next() % 2001u) * 0.001f - 1.0f);
  }
  return out;
}

// Relative RMS difference of two FP16 outputs of the same shape.
double rel_rms(const std::vector<uint8_t>& got,
               const std::vector<uint8_t>& want) {
  const auto* g = reinterpret_cast<const half*>(got.data());
  const auto* w = reinterpret_cast<const half*>(want.data());
  double diff = 0.0, norm = 0.0;
  for (size_t i = 0; i < want.size() / 2; ++i) {
    const double v = __half2float(w[i]);
    const double d = static_cast<double>(__half2float(g[i])) - v;
    diff += d * d;
    norm += v * v;
  }
  return std::sqrt(diff / norm);
}

bool comparable(const std::vector<uint8_t>& bytes) {
  return output_is_comparable(reinterpret_cast<const uint16_t*>(bytes.data()),
                              bytes.size() / 2);
}

// ---- FP8 ------------------------------------------------------------------

struct Shape {
  int n, k, bn, bk;
};

enum class Route { kGemm, kGrouped2, kDense, kFused, kPush };

const char* name_of(Route r) {
  switch (r) {
    case Route::kGemm: return "gemm";
    case Route::kGrouped2: return "grouped2";
    case Route::kDense: return "dense";
    case Route::kFused: return "dense silu";
    case Route::kPush: return "dense push";
  }
  return "";
}

// One weight and its buffers. The input of a call is built from the rows of
// `rows`: grouped2 reads [2, M, K].
struct Fp8 {
  Route route;
  Shape s;
  int groups, weight_n;
  std::vector<half> rows;  // [kRows, groups, K]
  std::unique_ptr<Buf> codes, scales, x, out, ws, slot0, slot1, gen;

  Fp8(Route route_, Shape s_, s6_host::Rng& rng)
      : route(route_),
        s(s_),
        groups(route_ == Route::kGrouped2 ? 2 : 1),
        weight_n(route_ == Route::kFused ? 2 * s_.n : s_.n),
        rows(random_halves(static_cast<size_t>(kRows) * groups * s_.k, rng)) {
    std::vector<uint8_t> w(static_cast<size_t>(weight_n) * s.k);
    for (uint8_t& b : w) {
      b = static_cast<uint8_t>((rng.next() & 0x8Fu) | 0x30u);  // no NaN
    }
    // grouped2 holds the scale blocks of each half behind one another.
    std::vector<float> sc(
        static_cast<size_t>(groups) *
        ((weight_n / groups + s.bn - 1) / s.bn) * ((s.k + s.bk - 1) / s.bk));
    for (float& v : sc) {
      v = 0.01f * static_cast<float>(1 + rng.next() % 8u);
    }
    codes = std::make_unique<Buf>(w.size());
    codes->up(w.data(), w.size());
    scales = std::make_unique<Buf>(sc.size() * sizeof(float));
    scales->up(sc.data(), sc.size() * sizeof(float));
    x = std::make_unique<Buf>(rows.size() * sizeof(half));
    out = std::make_unique<Buf>(out_bytes(kRows));
    ws = std::make_unique<Buf>(kWorkspace);
    slot0 = std::make_unique<Buf>(out_bytes(kRows));
    slot1 = std::make_unique<Buf>(out_bytes(kRows));
    gen = std::make_unique<Buf>(sizeof(uint32_t));
    fill_device(gen->ptr, 0, sizeof(uint32_t));
  }

  size_t out_bytes(int m) const {
    return static_cast<size_t>(m) * s.n * sizeof(half);
  }

  OnecatGemmFp8Desc gemm(int m) const {
    OnecatGemmFp8Desc d{};
    d.input = x->ptr;
    d.weight_codes = codes->ptr;
    d.weight_scales = static_cast<const float*>(scales->ptr);
    d.output = out->ptr;
    d.workspace = ws->ptr;
    d.workspace_bytes = kWorkspace;
    d.m = m;
    d.n = s.n;
    d.k = s.k;
    d.block_n = s.bn;
    d.block_k = s.bk;
    d.layout = ONECAT_LAYOUT_FP8_QPN8;
    d.row_invariant = true;
    return d;
  }

  struct Lists {
    const void* codes[1];
    const void* scales[1];
    void* outs[1];
    int32_t w_n[1];
    int32_t out_n[1];
  };

  OnecatDenseLinearExDesc dense(int m, Lists& lists) const {
    lists = {{codes->ptr}, {scales->ptr}, {out->ptr}, {weight_n}, {s.n}};
    OnecatDenseLinearExDesc d{};
    d.a_fp16 = x->ptr;
    d.w_codes = lists.codes;
    d.w_scales = lists.scales;
    d.outputs = lists.outs;
    d.w_n_list = lists.w_n;
    d.out_n_list = lists.out_n;
    d.workspace = ws->ptr;
    d.workspace_bytes = kWorkspace;
    d.num_weights = 1;
    d.num_outs = 1;
    d.m = m;
    d.k = s.k;
    d.block_n = s.bn;
    d.block_k = s.bk;
    d.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
    d.layout = ONECAT_LAYOUT_FP8_QPN8;
    d.fuse_silu_mul = route == Route::kFused;
    if (route == Route::kPush) {
      d.slot0_peer0 = slot0->ptr;
      d.slot1_peer0 = slot1->ptr;
      d.push_gen = static_cast<const uint32_t*>(gen->ptr);
      d.push_world_size = 2;
    }
    d.row_invariant = true;
    return d;
  }

  // The rows `first` .. `first + m - 1` in one call; returns [m, N].
  std::vector<uint8_t> call(int first, int m, bool field = true) {
    for (int g = 0; g < groups; ++g) {
      for (int r = 0; r < m; ++r) {
        x->up(&rows[(static_cast<size_t>(first + r) * groups + g) * s.k],
              s.k * sizeof(half),
              (static_cast<size_t>(g) * m + r) * s.k * sizeof(half));
      }
    }
    fill_device(out->ptr, 0xFF, out->bytes);
    fill_device(slot1->ptr, 0xFF, slot1->bytes);
    if (route == Route::kGemm || route == Route::kGrouped2) {
      OnecatGemmFp8Desc d = gemm(m);
      d.row_invariant = field;
      CHECK_OK(route == Route::kGemm
                   ? onecat_gemm_fp8(g_sess, &d, stream)
                   : onecat_gemm_fp8_grouped2_sm70(g_sess, &d, stream));
    } else {
      Lists lists;
      OnecatDenseLinearExDesc d = dense(m, lists);
      d.row_invariant = field;
      CHECK_OK(onecat_dense_linear_ex(g_sess, &d, stream));
    }
    sync();
    CHECK_CU(cudaDeviceSynchronize());
    std::vector<uint8_t> local = out->down(out_bytes(m));
    if (route == Route::kPush && slot1->down(out_bytes(m)) != local) {
      report(false, "pushed rows differ from the local ones");
    }
    return local;
  }
};

void fp8_rows(Route route, const std::vector<Shape>& shapes) {
  s6_host::Rng rng(20270101u + static_cast<uint32_t>(route));
  for (const Shape& s : shapes) {
    Fp8 f(route, s, rng);
    const size_t row = static_cast<size_t>(s.n) * sizeof(half);
    std::vector<uint8_t> alone;
    for (int r = 0; r < kRows; ++r) {
      const std::vector<uint8_t> one = f.call(r, 1);
      alone.insert(alone.end(), one.begin(), one.end());
    }
    std::string differing;
    for (int m = 2; m <= kRows; ++m) {
      const std::vector<uint8_t> all = f.call(0, m);
      if (std::memcmp(all.data(), alone.data(), m * row) != 0) {
        differing += " " + std::to_string(m);
      }
    }
    // At 8 rows the kernels without the field are the same ones.
    const bool as_without =
        f.call(0, kRows) == f.call(0, kRows, /*field=*/false);
    report(differing.empty() && comparable(alone) && as_without,
           std::string(name_of(route)) + " N " + std::to_string(s.n) + " K " +
               std::to_string(s.k) + " blocks " + std::to_string(s.bn) + "x" +
               std::to_string(s.bk) +
               (differing.empty() ? "" : ": rows differ from alone at M" +
                                             differing) +
               (as_without ? "" : ": 8 rows differ without the field"));
  }
}

void fp8_all() {
  fp8_rows(Route::kGemm,
           {// the shapes of GLM
            {1536, 4096, 128, 128}, {512, 4096, 128, 128},
            {8192, 1536, 128, 128}, {4096, 8192, 128, 128},
            {2048, 4096, 128, 128}, {4096, 1024, 128, 128},
            // one of every kernel choice by K and N
            {1024, 5120, 128, 128}, {4096, 5120, 128, 128},
            {6144, 5120, 128, 128}, {4096, 4096, 128, 128},
            {8192, 4096, 128, 128}, {1024, 1280, 128, 128},
            {4096, 1280, 128, 128}, {6144, 1280, 128, 128},
            {1024, 1024, 128, 128}, {1024, 4352, 128, 128},
            {4096, 4352, 128, 128}, {1024, 2048, 128, 128},
            {8192, 2048, 128, 128}, {1024, 576, 32, 64},
            {512, 128, 128, 128},   {512, 64, 64, 64},
            {32, 192, 32, 16},      {1024, 256, 128, 32}});
  fp8_rows(Route::kGrouped2, {{1024, 4096, 128, 128},
                              {8192, 8192, 128, 128},
                              {1024, 1536, 128, 128},
                              {256, 256, 128, 128}});
  fp8_rows(Route::kDense, {{1536, 4096, 128, 128},
                           {4096, 8192, 128, 128},
                           {1024, 192, 128, 64}});
  fp8_rows(Route::kFused, {{4096, 4096, 128, 128},
                           {1024, 1280, 128, 128},
                           {2048, 5120, 128, 128},
                           {512, 512, 128, 128}});
  fp8_rows(Route::kPush, {{1024, 4096, 128, 128},
                          {4096, 8192, 128, 128},
                          {8192, 1536, 128, 128},
                          {1024, 192, 128, 64}});
}

// ---- NVFP4 MoE ------------------------------------------------------------

struct MoeShape {
  int experts, hidden, inter, top_k;
  bool vec4, planes;
  OnecatMoeActivation activation;
};

// Codes and scales of one projection, repacked by the library.
struct Projection {
  std::unique_ptr<Buf> codes, scales;

  Projection(const MoeShape& s, int n, int k, bool w13, s6_host::Rng& rng) {
    std::vector<uint8_t> raw(static_cast<size_t>(s.experts) * n * k / 2);
    for (uint8_t& b : raw) b = static_cast<uint8_t>(rng.next());
    const std::vector<uint8_t> fp8 =
        s6_host::make_scales(s.experts, n, k / 16, rng);
    const std::vector<uint8_t> in_scales =
        s.planes ? s6_host::encode_raw_planes(fp8, s.experts, n, k / 16) : fp8;
    Buf in_codes(raw.size()), in_sc(in_scales.size());
    in_codes.up(raw.data(), raw.size());
    in_sc.up(in_scales.data(), in_scales.size());
    codes = std::make_unique<Buf>(raw.size());
    scales = std::make_unique<Buf>(in_scales.size());
    OnecatMoeNvfp4PrepackDesc d{};
    d.raw_codes = in_codes.ptr;
    d.raw_scales = in_sc.ptr;
    d.dst_qcodes = codes->ptr;
    d.dst_qscales = scales->ptr;
    d.num_experts = s.experts;
    d.n_rows = n;
    d.k_cols = k;
    d.vec4_interleaved = s.vec4;
    d.is_w13 = w13;
    d.scale_format = s.planes ? ONECAT_NVFP4_SCALES_S6_PLANES
                              : ONECAT_NVFP4_SCALES_FP8;
    CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&d, stream));
    sync();
  }
};

struct Moe {
  MoeShape s;
  std::unique_ptr<Projection> w13, w2;
  std::unique_ptr<Buf> x, shared, gate, ids, weights, gs13, gs2, per_expert,
      out, ws;
  size_t named;  // workspace of 8 tokens, the buffer's size

  Moe(const MoeShape& s_, s6_host::Rng& rng) : s(s_) {
    w13 = std::make_unique<Projection>(s, 2 * s.inter, s.hidden, true, rng);
    w2 = std::make_unique<Projection>(s, s.hidden, s.inter, false, rng);
    const size_t values = static_cast<size_t>(kRows) * s.hidden;
    const auto up = [](const auto& host) {
      auto b = std::make_unique<Buf>(host.size() * sizeof(host[0]));
      b->up(host.data(), b->bytes);
      return b;
    };
    x = up(random_halves(values, rng));
    shared = up(random_halves(values, rng));
    gate = up(random_halves(kRows, rng));
    std::vector<int32_t> routing(kRows * s.top_k), order(s.experts);
    std::iota(order.begin(), order.end(), 0);
    for (int t = 0; t < kRows; ++t) {
      for (int i = 0; i < s.top_k; ++i) {
        std::swap(order[i], order[i + rng.next() % (s.experts - i)]);
        routing[t * s.top_k + i] = order[i];
      }
    }
    ids = up(routing);
    std::vector<float> w(kRows * s.top_k);
    for (float& v : w) v = 0.05f + 0.001f * static_cast<float>(rng.next() % 200u);
    weights = up(w);
    gs13 = up(s6_host::make_global_scales(s.experts, s6_host::kGlobalScaleW13,
                                          rng));
    gs2 = up(s6_host::make_global_scales(s.experts, s6_host::kGlobalScaleW2,
                                         rng));
    per_expert = up(s6_host::make_global_scales(s.experts, 0.5f, rng));
    out = std::make_unique<Buf>(values * sizeof(half));
    named = onecat_moe_nvfp4_grouped_workspace_bytes(kRows, s.experts, s.top_k,
                                                     s.hidden, s.inter);
    ws = std::make_unique<Buf>(named);
  }

  OnecatMoeNvfp4GroupedDesc desc(int first, int tokens) const {
    const size_t row = static_cast<size_t>(s.hidden) * sizeof(half);
    OnecatMoeNvfp4GroupedDesc d{};
    d.hidden_states = x->at(first * row);
    d.w13_codes = w13->codes->ptr;
    d.w13_scales = w13->scales->ptr;
    d.w13_gscales = static_cast<const float*>(gs13->ptr);
    d.w2_codes = w2->codes->ptr;
    d.w2_scales = w2->scales->ptr;
    d.w2_gscales = static_cast<const float*>(gs2->ptr);
    d.expert_ids = static_cast<const int32_t*>(ids->ptr) + first * s.top_k;
    d.expert_weights = static_cast<const float*>(weights->ptr) + first * s.top_k;
    d.shared_out = shared->at(first * row);
    d.shared_gate_logits = gate->at(first * sizeof(half));
    d.output = out->ptr;
    d.workspace = ws->ptr;
    d.workspace_bytes = onecat_moe_nvfp4_grouped_workspace_bytes(
        tokens, s.experts, s.top_k, s.hidden, s.inter);
    d.num_tokens = tokens;
    d.num_experts = s.experts;
    d.top_k = s.top_k;
    d.hidden_size = s.hidden;
    d.intermediate_size = s.inter;
    d.swiglu_limit = 10.0f;
    d.layout = ONECAT_LAYOUT_NVFP4_QPN2;
    d.vec4_interleaved = s.vec4;
    d.per_expert_scale = static_cast<const float*>(per_expert->ptr);
    d.activation = s.activation;
    d.scale_format = s.planes ? ONECAT_NVFP4_SCALES_S6_PLANES
                              : ONECAT_NVFP4_SCALES_FP8;
    d.row_invariant = true;
    return d;
  }

  // The tokens `first` .. `first + tokens - 1`, launched or recorded.
  std::vector<uint8_t> call(int first, int tokens, bool graph,
                            bool field = true) {
    const size_t bytes = static_cast<size_t>(tokens) * s.hidden * sizeof(half);
    fill_device(ws->ptr, 0xFF, named);
    fill_device(out->ptr, 0xFF, out->bytes);
    OnecatMoeNvfp4GroupedDesc d = desc(first, tokens);
    d.row_invariant = field;
    if (!field) d.workspace_bytes = named;
    if (graph) {
      cudaGraph_t g = nullptr;
      cudaGraphExec_t exec = nullptr;
      CHECK_CU(cudaStreamBeginCapture(stream->stream,
                                      cudaStreamCaptureModeThreadLocal));
      const OnecatStatus status =
          onecat_moe_nvfp4_grouped_forward(g_sess, &d, stream);
      CHECK_CU(cudaStreamEndCapture(stream->stream, &g));
      CHECK_OK(status);
      CHECK_CU(cudaGraphInstantiate(&exec, g, 0));
      CHECK_CU(cudaGraphLaunch(exec, stream->stream));
      sync();
      CHECK_CU(cudaGraphExecDestroy(exec));
      CHECK_CU(cudaGraphDestroy(g));
    } else {
      CHECK_OK(onecat_moe_nvfp4_grouped_forward(g_sess, &d, stream));
      sync();
    }
    return out->down(bytes);
  }
};

void moe_all() {
  const auto swiglu = ONECAT_MOE_ACT_SWIGLU;
  const auto geglu = ONECAT_MOE_ACT_GEGLU;
  const MoeShape shapes[] = {
      {96, 4096, 1024, 8, true, true, swiglu},    // GLM, planes
      {96, 4096, 1024, 8, true, false, swiglu},   // GLM, raster
      {40, 2048, 1024, 8, false, false, swiglu},  // not interleaved
      {12, 4096, 1024, 8, true, true, swiglu},    // tokens share experts
      {16, 256, 256, 4, true, false, swiglu},     // small experts
      // Volta reads planes from multiples of 1024 of hidden_size only.
      {16, 1024, 256, 4, true, true, swiglu},
      {24, 768, 512, 2, true, false, geglu},
      {16, 2048, 2048, 8, true, false, swiglu},
  };
  s6_host::Rng rng(7u);
  for (const MoeShape& s : shapes) {
    Moe m(s, rng);
    for (const bool graph : {false, true}) {
      const size_t row = static_cast<size_t>(s.hidden) * sizeof(half);
      std::vector<uint8_t> alone;
      for (int r = 0; r < kRows; ++r) {
        const std::vector<uint8_t> one = m.call(r, 1, graph);
        alone.insert(alone.end(), one.begin(), one.end());
      }
      std::string differing;
      for (int tokens = 2; tokens <= kRows; ++tokens) {
        const std::vector<uint8_t> all = m.call(0, tokens, graph);
        if (std::memcmp(all.data(), alone.data(), tokens * row) != 0) {
          differing += " " + std::to_string(tokens);
        }
      }
      // The call without the field sums in another order, no more.
      const double off = std::max(
          rel_rms(m.call(0, 1, graph), m.call(0, 1, graph, /*field=*/false)),
          rel_rms(m.call(0, kRows, graph),
                  m.call(0, kRows, graph, /*field=*/false)));
      char against[32];
      std::snprintf(against, sizeof(against), ", rel. RMS %.1e", off);
      report(differing.empty() && comparable(alone) && off < 1e-2,
             "moe E " + std::to_string(s.experts) + " H " +
                 std::to_string(s.hidden) + " I " + std::to_string(s.inter) +
                 " top " + std::to_string(s.top_k) +
                 (s.planes ? " planes" : " raster") +
                 (s.vec4 ? "" : " not interleaved") +
                 (graph ? " recorded" : " launched") +
                 against +
                 (differing.empty() ? "" : ": rows differ from alone at M" +
                                               differing));
    }
  }
}

// ---- Refusals -------------------------------------------------------------

// `call` must answer `expected` and leave `out` as it was.
void refused(const std::string& what, const Buf& out, OnecatStatus expected,
             const std::function<OnecatStatus()>& call) {
  fill_device(out.ptr, 0x5A, out.bytes);
  const OnecatStatus status = call();
  sync();
  CHECK_CU(cudaDeviceSynchronize());
  const std::vector<uint8_t> after = out.down(out.bytes);
  const bool untouched = std::all_of(after.begin(), after.end(),
                                     [](uint8_t b) { return b == 0x5A; });
  report(status == expected && untouched,
         "refused: " + what + " (status " + std::to_string(status) +
             (untouched ? ")" : ", output written)"));
}

void fp8_refusals() {
  s6_host::Rng rng(11u);
  const Shape shape{1024, 4096, 128, 128};
  Fp8 plain(Route::kGemm, shape, rng);
  const auto gemm = [&](const std::string& what, OnecatStatus expected,
                        const std::function<void(OnecatGemmFp8Desc&)>& change) {
    refused("gemm " + what, *plain.out, expected, [&] {
      OnecatGemmFp8Desc d = plain.gemm(1);
      change(d);
      return onecat_gemm_fp8(g_sess, &d, stream);
    });
  };
  const auto unsupported = ONECAT_ERR_UNSUPPORTED;
  gemm("9 rows", unsupported, [](auto& d) { d.m = 9; });
  gemm("n 48", unsupported, [](auto& d) { d.n = 48; });
  gemm("k 96", unsupported, [](auto& d) { d.k = 96; });
  gemm("block_n 16", unsupported, [](auto& d) { d.block_n = 16; });
  gemm("block_k 8", unsupported, [](auto& d) { d.block_k = 8; });
  gemm("a bias", unsupported, [&](auto& d) { d.bias = plain.ws->ptr; });
  gemm("the Block32 layout", unsupported,
       [](auto& d) { d.layout = ONECAT_LAYOUT_FP8_BLOCK32; });
  gemm("the row-major layout", unsupported,
       [](auto& d) { d.layout = ONECAT_LAYOUT_ROW_MAJOR; });
  gemm("an input off 16 bytes", ONECAT_ERR_INVALID_ARG,
       [&](auto& d) { d.input = plain.x->at(2); });
  gemm("codes off 16 bytes", ONECAT_ERR_INVALID_ARG,
       [&](auto& d) { d.weight_codes = plain.codes->at(8); });
  {
    OnecatGemmFp8Desc d = plain.gemm(0);
    report(onecat_gemm_fp8(g_sess, &d, stream) == ONECAT_OK, "gemm of no rows");
  }

  Fp8 two(Route::kGrouped2, shape, rng);
  refused("grouped2 9 rows", *two.out, unsupported, [&] {
    OnecatGemmFp8Desc d = two.gemm(1);
    d.m = 9;
    return onecat_gemm_fp8_grouped2_sm70(g_sess, &d, stream);
  });
  refused("grouped2 half n 48", *two.out, unsupported, [&] {
    OnecatGemmFp8Desc d = two.gemm(1);
    d.n = 96;
    return onecat_gemm_fp8_grouped2_sm70(g_sess, &d, stream);
  });

  Fp8 fused(Route::kFused, shape, rng);
  const auto dense = [&](Fp8& f, const std::string& what,
                         const std::function<void(OnecatDenseLinearExDesc&)>&
                             change) {
    refused("dense " + what, *f.out, unsupported, [&] {
      Fp8::Lists lists;
      OnecatDenseLinearExDesc d = f.dense(1, lists);
      change(d);
      return onecat_dense_linear_ex(g_sess, &d, stream);
    });
  };
  dense(plain, "9 rows", [](auto& d) { d.m = 9; });
  dense(plain, "k 96", [](auto& d) { d.k = 96; });
  dense(plain, "two outputs", [](auto& d) { d.num_outs = 2; });
  dense(plain, "two weights", [](auto& d) { d.num_weights = 2; });
  dense(plain, "an FP16 tail", [](auto& d) { d.n_ba = 32; });
  dense(plain, "FP16 weights",
        [](auto& d) { d.weight_dtype = ONECAT_DTYPE_FP16; });
  dense(plain, "NVFP4 weights",
        [](auto& d) { d.weight_dtype = ONECAT_DTYPE_NVFP4_E2M1; });
  dense(fused, "SiLU-Mul with k 192", [](auto& d) { d.k = 192; });
  dense(fused, "SiLU-Mul with block_n 96", [](auto& d) { d.block_n = 96; });
  dense(fused, "SiLU-Mul with DirectPush", [&](auto& d) {
    d.slot0_peer0 = fused.slot0->ptr;
    d.slot1_peer0 = fused.slot1->ptr;
    d.push_gen = static_cast<const uint32_t*>(fused.gen->ptr);
    d.push_world_size = 2;
  });
  // K 5120, which the RMSNorm kernels serve: the field alone refuses the call.
  Fp8 wide(Route::kDense, {1024, 5120, 128, 128}, rng);
  refused("dense with RMSNorm", *wide.out, unsupported, [&] {
    Fp8::Lists lists;
    const OnecatDenseLinearExDesc d = wide.dense(1, lists);
    return onecat_dense_linear_ex_rmsnorm(g_sess, &d, wide.x->ptr, 1e-6f,
                                          stream);
  });
}

void moe_refusals() {
  s6_host::Rng rng(13u);
  Moe m({16, 512, 512, 8, true, false, ONECAT_MOE_ACT_SWIGLU}, rng);
  Moe planes({16, 1024, 512, 8, true, true, ONECAT_MOE_ACT_SWIGLU}, rng);
  const auto moe = [&](Moe& from, const std::string& what, OnecatStatus expected,
                       const std::function<void(OnecatMoeNvfp4GroupedDesc&)>&
                           change) {
    refused("moe " + what, *from.out, expected, [&] {
      OnecatMoeNvfp4GroupedDesc d = from.desc(0, 1);
      change(d);
      return onecat_moe_nvfp4_grouped_forward(g_sess, &d, stream);
    });
  };
  const auto unsupported = ONECAT_ERR_UNSUPPORTED;
  const auto invalid = ONECAT_ERR_INVALID_ARG;
  moe(m, "9 tokens", unsupported, [](auto& d) { d.num_tokens = 9; });
  moe(m, "top_k 9", unsupported, [](auto& d) { d.top_k = 9; });
  moe(m, "hidden_size 288", unsupported, [](auto& d) { d.hidden_size = 288; });
  moe(m, "intermediate_size 128", unsupported,
      [](auto& d) { d.intermediate_size = 128; });
  moe(m, "RAW weights", unsupported,
      [](auto& d) { d.layout = ONECAT_LAYOUT_NVFP4_RAW; });
  moe(m, "hidden_states off 16 bytes", invalid,
      [&](auto& d) { d.hidden_states = m.x->at(8); });
  moe(m, "output off 16 bytes", invalid,
      [&](auto& d) { d.output = m.out->at(8); });
  moe(m, "a workspace off 16 bytes", invalid,
      [&](auto& d) { d.workspace = m.ws->at(8); });
  moe(m, "raster scales off 4 bytes", invalid,
      [&](auto& d) { d.w2_scales = m.w2->scales->at(2); });
  moe(planes, "scale planes off 16 bytes", invalid,
      [&](auto& d) { d.w13_scales = planes.w13->scales->at(8); });
  moe(m, "a workspace too small", ONECAT_ERR_OOM,
      [](auto& d) { d.workspace_bytes = 8 * 512 * sizeof(half); });
  {
    OnecatMoeNvfp4GroupedDesc d = m.desc(0, 1);
    d.num_tokens = 0;
    report(onecat_moe_nvfp4_grouped_forward(g_sess, &d, stream) == ONECAT_OK,
           "moe of no tokens");
  }
}

// The libraries without a route: otherwise valid calls are refused.
void no_route() {
  Buf any(1ull << 20), out(1ull << 20);
  fill_device(any.ptr, 0, any.bytes);
  const auto unsupported = ONECAT_ERR_UNSUPPORTED;
  OnecatGemmFp8Desc g{};
  g.input = g.weight_codes = any.ptr;
  g.weight_scales = static_cast<const float*>(any.ptr);
  g.output = out.ptr;
  g.m = 1;
  g.n = g.k = 128;
  g.block_n = g.block_k = 128;
  g.layout = ONECAT_LAYOUT_FP8_QPN8;
  g.row_invariant = true;
  refused("gemm", out, unsupported,
          [&] { return onecat_gemm_fp8(g_sess, &g, stream); });
  refused("grouped2", out, unsupported,
          [&] { return onecat_gemm_fp8_grouped2_sm70(g_sess, &g, stream); });
  const void* codes[1] = {any.ptr};
  void* outs[1] = {out.ptr};
  const int32_t n[1] = {128};
  OnecatDenseLinearExDesc d{};
  d.a_fp16 = any.ptr;
  d.w_codes = codes;
  d.w_scales = codes;
  d.outputs = outs;
  d.w_n_list = d.out_n_list = n;
  d.num_weights = d.num_outs = 1;
  d.m = 1;
  d.k = 128;
  d.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
  d.layout = ONECAT_LAYOUT_FP8_QPN8;
  d.row_invariant = true;
  refused("dense", out, unsupported,
          [&] { return onecat_dense_linear_ex(g_sess, &d, stream); });
  refused("dense with RMSNorm", out, unsupported, [&] {
    return onecat_dense_linear_ex_rmsnorm(g_sess, &d, any.ptr, 1e-6f, stream);
  });
  OnecatMoeNvfp4GroupedDesc m{};
  m.hidden_states = m.w13_codes = m.w13_scales = m.w2_codes = m.w2_scales =
      any.ptr;
  m.expert_ids = static_cast<const int32_t*>(any.ptr);
  m.expert_weights = static_cast<const float*>(any.ptr);
  m.output = out.ptr;
  m.workspace = any.ptr;
  m.workspace_bytes = any.bytes;
  m.num_tokens = 1;
  m.num_experts = 8;
  m.top_k = 8;
  m.hidden_size = m.intermediate_size = 256;
  m.layout = ONECAT_LAYOUT_NVFP4_QPN2;
  m.row_invariant = true;
  refused("moe", out, unsupported, [&] {
    return onecat_moe_nvfp4_grouped_forward(g_sess, &m, stream);
  });
}

}  // namespace

int main() {
  CHECK_OK(onecat_session_create(0, &g_sess));
  CHECK_OK(onecat_stream_create(g_sess, 0, &stream));
  cudaDeviceProp prop{};
  CHECK_CU(cudaGetDeviceProperties(&prop, 0));
  if (prop.major == 7) {
    fp8_all();
    moe_all();
    fp8_refusals();
    moe_refusals();
  } else {
    no_route();
  }
  onecat_stream_destroy(stream);
  onecat_session_destroy(g_sess);
  std::printf("%s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
  return failures == 0 ? 0 : 1;
}
