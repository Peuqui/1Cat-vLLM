// SPDX-License-Identifier: Apache-2.0
// Six-bit scale planes (`scale_format` 1) of the V100 NVFP4 W13 decode kernel
// against the same kernel on the FP8 raster (`scale_format` 0): the intermediate
// buffer `inter_slots` must be BYTE-identical, because the planes rebuild exactly
// the FP8 bytes the raster holds. The planes are built here on the CPU from the
// raster in the card layout documented in kernels/moe/skinny_moe_nvfp4_s6.cuh
// (the later repack kernel writes the same bytes).
//
// Also checks that every call that cannot read planes rejects them with
// ONECAT_ERR_INVALID_ARG, and that the comparison is sensitive (a corrupted
// plane word changes the output).
//
//   test_moe_nvfp4_s6_scales           byte comparison + rejection checks (CTest)
//   test_moe_nvfp4_s6_scales --bench   W13 alone in a CUDA graph, FP8 vs planes (us)
//
// Runs on Volta cards only (VEC4 kernels); on Turing it reports a skip.

#include "kernels/common/sm70_common.cuh"
#include "kernels/moe/skinny_moe_nvfp4_s6.cuh"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_OK(expr)                                                       \
  do {                                                                       \
    OnecatStatus _st = (expr);                                               \
    if (_st != ONECAT_OK) {                                                  \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n",       \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),         \
                   onecat_last_error());                                     \
      ++g_failures;                                                          \
      return false;                                                          \
    }                                                                        \
  } while (0)

struct DevBuf {
  OnecatSession sess = nullptr;
  void* ptr = nullptr;
  size_t bytes = 0;
  DevBuf(OnecatSession s, size_t nbytes) : sess(s), bytes(nbytes) {
    if (onecat_vram_alloc(sess, nbytes, &ptr) != ONECAT_OK) {
      std::fprintf(stderr, "vram_alloc(%zu) failed: %s\n", nbytes,
                   onecat_last_error());
      std::exit(2);
    }
  }
  ~DevBuf() { onecat_vram_free(sess, ptr); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

template <typename T>
OnecatStatus upload(void* dst, const std::vector<T>& src, OnecatStream s) {
  return onecat_memcpy_h2d_async(dst, src.data(), src.size() * sizeof(T), s);
}

template <typename T>
OnecatStatus download(std::vector<T>& dst, const void* src, OnecatStream s) {
  OnecatStatus st =
      onecat_memcpy_d2h_async(dst.data(), src, dst.size() * sizeof(T), s);
  return st != ONECAT_OK ? st : onecat_stream_sync(s);
}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1u) {}
  uint64_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
  }
};

constexpr int kTopK = 8;

// Raw FP8 scales `[E][2I][G]` of realistic shape: bytes 49..126, every row
// spans 0..63 (a quarter of the rows exactly the limit of 63).
std::vector<uint8_t> make_scales(int E, int rows, int G, Rng& rng) {
  std::vector<uint8_t> out(static_cast<size_t>(E) * rows * G);
  for (size_t row = 0; row < static_cast<size_t>(E) * rows; ++row) {
    uint8_t* r = out.data() + row * G;
    const uint32_t base = 49u + static_cast<uint32_t>(rng.next() % 15u);
    const bool full_span = (rng.next() & 3u) == 0u;
    const uint32_t span_cap = full_span ? 63u : 1u + rng.next() % 62u;
    for (int g = 0; g < G; ++g)
      r[g] = static_cast<uint8_t>(base + rng.next() % (span_cap + 1u));
    if (full_span) {
      r[rng.next() % G] = static_cast<uint8_t>(base);
      r[rng.next() % G] = static_cast<uint8_t>(base + 63u);
    }
  }
  return out;
}

// Card layout of the W13 VEC4 decode planes, see skinny_moe_nvfp4_s6.cuh.
std::vector<uint8_t> build_w13_planes(const std::vector<uint8_t>& raw, int E,
                                      int I, int G) {
  using onecat::sm70::nvfp4_moe_detail::s6_w13_tile_bytes;
  const int tiles = I / 32, chunks = G / 8;
  const size_t tile_bytes = s6_w13_tile_bytes(G);
  std::vector<uint8_t> out(static_cast<size_t>(E) * tiles * tile_bytes, 0);
  auto raw_row = [&](int e, int row) {
    return raw.data() + (static_cast<size_t>(e) * 2 * I + row) * G;
  };
  for (int e = 0; e < E; ++e) {
    for (int t = 0; t < tiles; ++t) {
      uint8_t* tile = out.data() + (static_cast<size_t>(e) * tiles + t) * tile_bytes;
      uint32_t* words = reinterpret_cast<uint32_t*>(tile + 64);
      for (int lane = 0; lane < 32; ++lane) {
        const int row = t * 32 + onecat::sm70::qpn2_col_from_lane(lane);
        const uint8_t* gate = raw_row(e, row);
        const uint8_t* up = raw_row(e, I + row);
        const uint8_t gate_base = *std::min_element(gate, gate + G);
        const uint8_t up_base = *std::min_element(up, up + G);
        tile[2 * lane] = gate_base;
        tile[2 * lane + 1] = up_base;
        for (int c = 0; c < chunks; ++c) {
          uint32_t l0 = 0, l1 = 0, h = 0;
          for (int j = 0; j < 8; ++j) {
            const uint32_t dg = gate[c * 8 + j] - gate_base;
            const uint32_t du = up[c * 8 + j] - up_base;
            uint32_t& l = (j < 4) ? l0 : l1;
            l |= (dg & 15u) << (4 * (j & 3)) | (du & 15u) << (4 * (j & 3) + 16);
            h |= (dg >> 4) << (2 * j) | (du >> 4) << (2 * j + 16);
          }
          words[(c * 3 + 0) * 32 + lane] = l0;
          words[(c * 3 + 1) * 32 + lane] = l1;
          words[(c * 3 + 2) * 32 + lane] = h;
        }
      }
    }
  }
  return out;
}

struct Routing {
  std::vector<int32_t> perm, gids, goff;
  int slots = 0;
};

// Every token picks 8 distinct experts; groups sorted by expert, unused group
// entries empty (goff == slots), as the compact plan kernel leaves them.
Routing make_routing(int M, int E, Rng& rng) {
  Routing r;
  r.slots = M * kTopK;
  std::vector<std::vector<int>> per_expert(E);
  for (int t = 0; t < M; ++t) {
    std::vector<int> pool(E);
    std::iota(pool.begin(), pool.end(), 0);
    for (int k = 0; k < kTopK; ++k) {
      const int pick = k + static_cast<int>(rng.next() % (E - k));
      std::swap(pool[k], pool[pick]);
      per_expert[pool[k]].push_back(t * kTopK + k);
    }
  }
  const int groups = std::min(r.slots, E);
  r.gids.assign(groups, 0);
  r.goff.assign(groups + 1, r.slots);
  int g = 0, pos = 0;
  for (int e = 0; e < E; ++e) {
    if (per_expert[e].empty()) continue;
    r.gids[g] = e;
    r.goff[g] = pos;
    for (int s : per_expert[e]) r.perm.push_back(s);
    pos += static_cast<int>(per_expert[e].size());
    ++g;
  }
  r.goff[g] = pos;
  return r;
}

struct Shape {
  int E, H, I;
};

// Weights of one shape on the device: VEC4 codes, FP8 raster and plane scales.
struct Weights {
  Shape sh;
  int G;
  DevBuf codes, fp8, planes, gscales, x;
  std::vector<uint8_t> raw_scales;
  std::vector<uint8_t> plane_bytes;
  std::vector<half> x_host;
  Weights(OnecatSession sess, const Shape& s, size_t plane_size, int max_tokens)
      : sh(s),
        G(s.H / 16),
        codes(sess, static_cast<size_t>(s.E) * 2 * s.I * (s.H / 2)),
        fp8(sess, static_cast<size_t>(s.E) * 2 * s.I * (s.H / 16)),
        planes(sess, plane_size),
        gscales(sess, static_cast<size_t>(s.E) * sizeof(float)),
        x(sess, static_cast<size_t>(max_tokens) * s.H * sizeof(half)) {}
};

bool setup_weights(OnecatSession sess, OnecatStream stream, Weights& w,
                   uint64_t seed, int max_tokens) {
  const Shape& s = w.sh;
  Rng rng(seed);
  std::vector<uint8_t> raw_codes(static_cast<size_t>(s.E) * 2 * s.I * (s.H / 2));
  for (size_t i = 0; i + 8 <= raw_codes.size(); i += 8) {
    const uint64_t v = rng.next();
    std::memcpy(raw_codes.data() + i, &v, 8);
  }
  w.raw_scales = make_scales(s.E, 2 * s.I, w.G, rng);
  w.plane_bytes = build_w13_planes(w.raw_scales, s.E, s.I, w.G);
  std::vector<float> gs(s.E);
  for (auto& v : gs) v = 0.01f + 0.0001f * static_cast<float>(rng.next() % 100u);
  w.x_host.resize(static_cast<size_t>(max_tokens) * s.H);
  for (auto& v : w.x_host)
    v = __float2half(static_cast<float>(static_cast<int>(rng.next() % 2001u) - 1000) *
                     0.001f);

  DevBuf d_raw_codes(sess, raw_codes.size()), d_raw_scales(sess, w.raw_scales.size());
  CHECK_OK(upload(d_raw_codes.ptr, raw_codes, stream));
  CHECK_OK(upload(d_raw_scales.ptr, w.raw_scales, stream));
  CHECK_OK(upload(w.planes.ptr, w.plane_bytes, stream));
  CHECK_OK(upload(w.gscales.ptr, gs, stream));
  CHECK_OK(upload(w.x.ptr, w.x_host, stream));
  OnecatMoeNvfp4PrepackDesc p13{d_raw_codes.ptr, d_raw_scales.ptr, w.codes.ptr,
                                w.fp8.ptr,       s.E,              2 * s.I,
                                s.H,             true,             true,
                                ONECAT_LAYOUT_NVFP4_QPN2, ONECAT_LAYOUT_NVFP4_RAW};
  CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&p13, stream));
  CHECK_OK(onecat_stream_sync(stream));
  return true;
}

struct RoutingDev {
  DevBuf perm, gids, goff, inter;
  RoutingDev(OnecatSession sess, const Routing& r, int I)
      : perm(sess, r.perm.size() * 4),
        gids(sess, r.gids.size() * 4),
        goff(sess, r.goff.size() * 4),
        inter(sess, static_cast<size_t>(r.slots) * I * sizeof(half)) {}
};

OnecatMoeSkinnyNvfp4W13Desc make_desc(const Weights& w, const Routing& r,
                                      const RoutingDev& rd, int M,
                                      const void* scales, int32_t scale_format) {
  OnecatMoeSkinnyNvfp4W13Desc d{};
  d.x = w.x.ptr;
  d.w13_qcodes = w.codes.ptr;
  d.w13_qscales = scales;
  d.w13_gscales = static_cast<const float*>(w.gscales.ptr);
  d.w13_global_scale_host = 1.0f;
  d.perm = static_cast<const int32_t*>(rd.perm.ptr);
  d.gids = static_cast<const int32_t*>(rd.gids.ptr);
  d.goff = static_cast<const int32_t*>(rd.goff.ptr);
  d.inter_slots = rd.inter.ptr;
  d.num_tokens = M;
  d.num_experts = w.sh.E;
  d.hidden_size = w.sh.H;
  d.inter_size = w.sh.I;
  d.top_k = kTopK;
  d.swiglu_limit = 0.0f;
  d.vec4_interleaved = true;
  d.layout = ONECAT_LAYOUT_NVFP4_QPN2;
  d.scale_format = scale_format;
  (void)r;
  return d;
}

bool upload_routing(const Routing& r, RoutingDev& rd, OnecatStream stream) {
  CHECK_OK(upload(rd.perm.ptr, r.perm, stream));
  CHECK_OK(upload(rd.gids.ptr, r.gids, stream));
  CHECK_OK(upload(rd.goff.ptr, r.goff, stream));
  return true;
}

bool run_w13(OnecatStream stream, const OnecatMoeSkinnyNvfp4W13Desc& d,
             std::vector<half>& out) {
  CHECK_OK(onecat_moe_skinny_nvfp4_w13_swiglu(&d, stream));
  CHECK_OK(download(out, d.inter_slots, stream));
  return true;
}

bool expect_rejected(OnecatStatus st, const char* what) {
  const bool ok = st == ONECAT_ERR_INVALID_ARG &&
                  std::strstr(onecat_last_error(), "scale_format") != nullptr;
  std::printf("[%s] rejected: %s (status %d, '%s')\n", ok ? "PASS" : "FAIL", what,
              static_cast<int>(st), onecat_last_error());
  if (!ok) ++g_failures;
  return ok;
}

bool compare_shape(OnecatSession sess, OnecatStream stream, const Shape& sh,
                   const std::vector<int>& token_counts, uint64_t seed) {
  using onecat::sm70::nvfp4_moe_detail::s6_w13_tile_bytes;
  const int max_tokens = *std::max_element(token_counts.begin(), token_counts.end());
  const size_t plane_size = static_cast<size_t>(sh.E) * (sh.I / 32) *
                            s6_w13_tile_bytes(sh.H / 16);
  // The planes hold exactly the bytes of the raster.
  const size_t raster_size = static_cast<size_t>(sh.E) * sh.I * 2 * (sh.H / 16);
  if (plane_size >= raster_size) {
    std::printf("[FAIL] planes (%zu B) not smaller than the raster (%zu B)\n",
                plane_size, raster_size);
    ++g_failures;
    return false;
  }
  std::printf("shape E=%d H=%d I=%d: raster %zu B, planes %zu B per layer\n", sh.E,
              sh.H, sh.I, raster_size, plane_size);
  Weights w(sess, sh, plane_size, max_tokens);
  if (!setup_weights(sess, stream, w, seed, max_tokens)) return false;

  for (int M : token_counts) {
    Rng rng(seed + 1000u + static_cast<uint64_t>(M));
    const Routing r = make_routing(M, sh.E, rng);
    RoutingDev rd(sess, r, sh.I);
    if (!upload_routing(r, rd, stream)) return false;
    std::vector<half> ref(static_cast<size_t>(r.slots) * sh.I),
        got(ref.size());
    CHECK_OK(onecat_memset_async(rd.inter.ptr, 0x7F, rd.inter.bytes, stream));
    if (!run_w13(stream, make_desc(w, r, rd, M, w.fp8.ptr, ONECAT_NVFP4_SCALES_FP8),
                 ref))
      return false;
    CHECK_OK(onecat_memset_async(rd.inter.ptr, 0x7F, rd.inter.bytes, stream));
    if (!run_w13(stream,
                 make_desc(w, r, rd, M, w.planes.ptr, ONECAT_NVFP4_SCALES_S6_PLANES),
                 got))
      return false;
    const bool same =
        std::memcmp(ref.data(), got.data(), ref.size() * sizeof(half)) == 0;
    size_t nonzero = 0;
    for (const half& v : ref) nonzero += (std::bit_cast<uint16_t>(v) & 0x7FFFu) != 0;
    std::printf("[%s] w13 planes == raster, M=%d slots=%d groups=%zu nonzero=%zu/%zu\n",
                same ? "PASS" : "FAIL", M, r.slots, r.perm.empty() ? 0 : r.gids.size(),
                nonzero, ref.size());
    if (!same || nonzero * 2 < ref.size()) ++g_failures;

    if (M == 8) {
      // Sensitivity: corrupt one plane word of an active expert and the output must move.
      const int e = r.gids[0];
      const size_t tile_bytes = s6_w13_tile_bytes(sh.H / 16);
      const size_t victim = static_cast<size_t>(e) * (sh.I / 32) * tile_bytes + 64 + 5 * 4;
      std::vector<uint8_t> bad = w.plane_bytes;
      bad[victim] ^= 0x0F;
      DevBuf d_bad(sess, plane_size);
      CHECK_OK(upload(d_bad.ptr, bad, stream));
      std::vector<half> broken(ref.size());
      if (!run_w13(stream,
                   make_desc(w, r, rd, M, d_bad.ptr, ONECAT_NVFP4_SCALES_S6_PLANES),
                   broken))
        return false;
      const bool differs =
          std::memcmp(ref.data(), broken.data(), ref.size() * sizeof(half)) != 0;
      std::printf("[%s] corrupted plane word changes the output\n",
                  differs ? "PASS" : "FAIL");
      if (!differs) ++g_failures;
    }
  }
  return true;
}

bool check_rejections(OnecatSession sess, OnecatStream stream) {
  const Shape sh{16, 4096, 2048};
  using onecat::sm70::nvfp4_moe_detail::s6_w13_tile_bytes;
  Weights w(sess, sh,
            static_cast<size_t>(sh.E) * (sh.I / 32) * s6_w13_tile_bytes(sh.H / 16), 8);
  Rng rng(5);
  const Routing r = make_routing(1, sh.E, rng);
  RoutingDev rd(sess, r, sh.I);
  OnecatMoeSkinnyNvfp4W13Desc d =
      make_desc(w, r, rd, 1, w.planes.ptr, ONECAT_NVFP4_SCALES_S6_PLANES);

  OnecatMoeSkinnyNvfp4W13Desc bad = d;
  bad.scale_format = 7;
  expect_rejected(onecat_moe_skinny_nvfp4_w13_swiglu(&bad, stream),
                  "w13 unknown scale_format 7");
  bad = d;
  bad.hidden_size = 2560;
  expect_rejected(onecat_moe_skinny_nvfp4_w13_swiglu(&bad, stream),
                  "w13 planes with H 2560 (no whole chunks per warp)");
  bad = d;
  bad.num_tokens = 513;
  expect_rejected(onecat_moe_skinny_nvfp4_w13_swiglu(&bad, stream),
                  "w13 planes with M 513 (prefill kernel)");
  bad = d;
  bad.vec4_interleaved = false;
  expect_rejected(onecat_moe_skinny_nvfp4_w13_swiglu(&bad, stream),
                  "w13 planes without VEC4");

  OnecatMoeSkinnyNvfp4W2Desc w2{};
  w2.inter_slots = rd.inter.ptr;
  w2.w2_qcodes = w.codes.ptr;
  w2.w2_qscales = w.planes.ptr;
  w2.topk_weights = static_cast<const float*>(w.gscales.ptr);
  w2.perm = static_cast<const int32_t*>(rd.perm.ptr);
  w2.gids = static_cast<const int32_t*>(rd.gids.ptr);
  w2.goff = static_cast<const int32_t*>(rd.goff.ptr);
  w2.output = w.x.ptr;
  w2.num_tokens = 1;
  w2.hidden_size = sh.H;
  w2.inter_size = sh.I;
  w2.top_k = kTopK;
  w2.num_experts = sh.E;
  w2.vec4_packed = true;
  w2.layout = ONECAT_LAYOUT_NVFP4_QPN2;
  w2.scale_format = ONECAT_NVFP4_SCALES_S6_PLANES;
  expect_rejected(onecat_moe_skinny_nvfp4_w2(&w2, stream), "w2 planes (kernel missing)");

  OnecatMoeNvfp4GroupedDesc gd{};
  gd.hidden_states = w.x.ptr;
  gd.w13_codes = w.codes.ptr;
  gd.w13_scales = w.planes.ptr;
  gd.w2_codes = w.codes.ptr;
  gd.w2_scales = w.planes.ptr;
  gd.expert_ids = static_cast<const int32_t*>(rd.perm.ptr);
  gd.expert_weights = static_cast<const float*>(w.gscales.ptr);
  gd.output = w.x.ptr;
  gd.workspace = rd.inter.ptr;
  gd.workspace_bytes = rd.inter.bytes;
  gd.num_tokens = 1;
  gd.num_experts = sh.E;
  gd.top_k = kTopK;
  gd.hidden_size = sh.H;
  gd.intermediate_size = sh.I;
  gd.layout = ONECAT_LAYOUT_NVFP4_QPN2;
  gd.vec4_interleaved = true;
  gd.scale_format = ONECAT_NVFP4_SCALES_S6_PLANES;
  expect_rejected(onecat_moe_nvfp4_grouped_forward(sess, &gd, stream),
                  "grouped planes (W2 kernel missing)");
  return true;
}

// ---- microbenchmark: W13 alone in a CUDA graph --------------------------------

template <typename Fn>
bool time_graph(OnecatSession sess, OnecatStream stream, uint64_t key, int warmup,
                int reps, Fn&& launch, std::vector<double>& us) {
  CHECK_OK(launch());
  CHECK_OK(onecat_stream_sync(stream));
  OnecatGraphCache cache = nullptr;
  CHECK_OK(onecat_graph_cache_create(sess, &cache));
  CHECK_OK(onecat_graph_begin_capture(cache, stream));
  CHECK_OK(launch());
  CHECK_OK(onecat_graph_end_capture(cache, key, stream));
  for (int i = 0; i < warmup; ++i) CHECK_OK(onecat_graph_launch(cache, key, stream));
  CHECK_OK(onecat_stream_sync(stream));
  OnecatEvent a = nullptr, b = nullptr;
  CHECK_OK(onecat_event_create(sess, true, &a));
  CHECK_OK(onecat_event_create(sess, true, &b));
  us.clear();
  for (int i = 0; i < reps; ++i) {
    CHECK_OK(onecat_event_record(a, stream));
    CHECK_OK(onecat_graph_launch(cache, key, stream));
    CHECK_OK(onecat_event_record(b, stream));
    CHECK_OK(onecat_event_sync(b));
    float t = 0;
    CHECK_OK(onecat_event_elapsed_us(a, b, &t));
    us.push_back(t);
  }
  onecat_event_destroy(a);
  onecat_event_destroy(b);
  onecat_graph_cache_destroy(cache);
  std::sort(us.begin(), us.end());
  return true;
}

bool bench(OnecatSession sess, OnecatStream stream) {
  using onecat::sm70::nvfp4_moe_detail::s6_w13_tile_bytes;
  const Shape sh{288, 4096, 2048};
  Weights w(sess, sh,
            static_cast<size_t>(sh.E) * (sh.I / 32) * s6_w13_tile_bytes(sh.H / 16), 8);
  if (!setup_weights(sess, stream, w, 77, 8)) return false;
  uint64_t key = 1;
  for (int M : {1, 2, 8}) {
    Rng rng(900u + static_cast<uint64_t>(M));
    const Routing r = make_routing(M, sh.E, rng);
    RoutingDev rd(sess, r, sh.I);
    if (!upload_routing(r, rd, stream)) return false;
    for (int fmt = 0; fmt < 2; ++fmt) {
      const OnecatMoeSkinnyNvfp4W13Desc d =
          make_desc(w, r, rd, M, fmt ? w.planes.ptr : w.fp8.ptr, fmt);
      std::vector<double> us;
      if (!time_graph(sess, stream, key++, 50, 300,
                      [&] { return onecat_moe_skinny_nvfp4_w13_swiglu(&d, stream); },
                      us))
        return false;
      std::printf("BENCH M=%d %-6s median %.2f us  p10 %.2f  p90 %.2f  min %.2f  max %.2f (n=%zu)\n",
                  M, fmt ? "S6" : "FP8", us[us.size() / 2], us[us.size() / 10],
                  us[us.size() * 9 / 10], us.front(), us.back(), us.size());
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) != ONECAT_OK) return 1;
  std::printf("Device 0: %s (sm_%d%d)\n", info.name, info.sm_major, info.sm_minor);
  if (info.sm_major * 10 + info.sm_minor >= 75) {
    std::printf("SKIP: the plane kernels exist for Volta cards only\n");
    return 0;
  }
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "onecat_session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream stream = onecat_session_compute_stream(sess);
  if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) {
    const bool ok = bench(sess, stream);
    onecat_session_destroy(sess);
    return ok ? 0 : 1;
  }
  // GLM shape (K_ITERS 0 instance), then a Qwen4-like shape (K_ITERS 8 instance).
  compare_shape(sess, stream, {288, 4096, 2048}, {1, 2, 8, 9, 64, 512}, 11);
  compare_shape(sess, stream, {64, 2048, 512}, {1, 8, 9, 64, 512}, 22);
  check_rejections(sess, stream);
  onecat_session_destroy(sess);
  std::printf(g_failures == 0 ? "ALL PASSED\n" : "FAILURES: %d\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
