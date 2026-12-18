// SPDX-License-Identifier: Apache-2.0
// Six-bit scale planes (`scale_format` 1) of the Turing NVFP4 MoE kernels (FRAG75
// layout: skinny W13 / W2 and prefill W13 / W2) against the same kernels on the
// FP8 raster (`scale_format` 0): the layer output must be BYTE-identical, because
// the planes rebuild exactly the FP8 bytes the raster holds.
//
// Both weight formats are made by the device repack (onecat_moe_nvfp4_qpn_prepack
// from RAW codes and raw FP8 scales, the planes from the raw planes of the same
// scales), so the codes of both runs are the same bytes. The grouped forward is
// called for token counts of the skinny path and of the prefill path; a corrupted
// plane word must change the output (the comparison is sensitive).
//
//   test_moe_nvfp4_s6_frag75           byte comparison (CTest), skipped on Volta
//   test_moe_nvfp4_s6_frag75 --bench   grouped forward FP8 vs planes, median of 10 (us)

#include "kernels/common/sm70_common.cuh"
#include "kernels/moe/skinny_moe_nvfp4_s6.cuh"
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "s6_host_planes.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace s6_host;
using onecat::sm70::nvfp4_moe_detail::s6_frag75_tile_bytes;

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
      std::fprintf(stderr, "vram_alloc(%zu) failed: %s\n", nbytes, onecat_last_error());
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
  if (OnecatStatus st = onecat_memcpy_d2h_async(dst.data(), src, dst.size() * sizeof(T), s);
      st != ONECAT_OK)
    return st;
  return onecat_stream_sync(s);
}

struct Shape {
  int E, H, I;
};

// One tensor (W13: N = 2 * I rows of K = H, W2: N = H rows of K = I) in both weight
// formats of the Turing kernels.
struct Tensor {
  DevBuf codes, fp8, planes;
  std::vector<uint8_t> plane_bytes;
  Tensor(OnecatSession sess, int E, int N, int K)
      : codes(sess, static_cast<size_t>(E) * N * (K / 2)),
        fp8(sess, static_cast<size_t>(E) * N * (K / 16)),
        planes(sess, static_cast<size_t>(E) * (N / 32) * s6_frag75_tile_bytes(K / 16)) {}
};

bool prepack(OnecatStream stream, Tensor& t, const DevBuf& raw_codes, const DevBuf& raw_fp8,
             const DevBuf& raw_planes, int E, int N, int K, bool w13) {
  OnecatMoeNvfp4PrepackDesc d{};
  d.raw_codes = raw_codes.ptr;
  d.dst_qcodes = t.codes.ptr;
  d.num_experts = E;
  d.n_rows = N;
  d.k_cols = K;
  d.vec4_interleaved = false;
  d.is_w13 = w13;
  d.layout = ONECAT_LAYOUT_NVFP4_FRAG75;
  d.source_layout = ONECAT_LAYOUT_NVFP4_RAW;
  d.raw_scales = raw_fp8.ptr;
  d.dst_qscales = t.fp8.ptr;
  d.scale_format = ONECAT_NVFP4_SCALES_FP8;
  CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&d, stream));
  d.raw_scales = raw_planes.ptr;
  d.dst_qscales = t.planes.ptr;
  d.scale_format = ONECAT_NVFP4_SCALES_S6_PLANES;
  CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&d, stream));
  CHECK_OK(onecat_stream_sync(stream));
  return true;
}

void random_bytes(std::vector<uint8_t>& v, Rng& rng) {
  for (size_t i = 0; i + 8 <= v.size(); i += 8) {
    const uint64_t x = rng.next();
    std::memcpy(v.data() + i, &x, 8);
  }
}

struct Layer {
  Shape sh;
  Tensor w13, w2;
  DevBuf gs13, gs2, x, topk;
  std::vector<float> topk_host;
  Layer(OnecatSession sess, const Shape& s, int max_tokens)
      : sh(s),
        w13(sess, s.E, 2 * s.I, s.H),
        w2(sess, s.E, s.H, s.I),
        gs13(sess, static_cast<size_t>(s.E) * sizeof(float)),
        gs2(sess, static_cast<size_t>(s.E) * sizeof(float)),
        x(sess, static_cast<size_t>(max_tokens) * s.H * sizeof(half)),
        topk(sess, static_cast<size_t>(max_tokens) * kTopK * sizeof(float)) {}
};

bool setup(OnecatSession sess, OnecatStream stream, Layer& l, uint64_t seed, int max_tokens) {
  const Shape& s = l.sh;
  Rng rng(seed);
  auto make = [&](Tensor& t, int N, int K, bool w13) {
    std::vector<uint8_t> codes(static_cast<size_t>(s.E) * N * (K / 2));
    random_bytes(codes, rng);
    const std::vector<uint8_t> scales = make_scales(s.E, N, K / 16, rng);
    const std::vector<uint8_t> planes = encode_raw_planes(scales, s.E, N, K / 16);
    DevBuf d_codes(sess, codes.size()), d_scales(sess, scales.size()),
        d_planes(sess, planes.size());
    CHECK_OK(onecat_memcpy_h2d_async(d_codes.ptr, codes.data(), codes.size(), stream));
    CHECK_OK(onecat_memcpy_h2d_async(d_scales.ptr, scales.data(), scales.size(), stream));
    CHECK_OK(onecat_memcpy_h2d_async(d_planes.ptr, planes.data(), planes.size(), stream));
    return prepack(stream, t, d_codes, d_scales, d_planes, s.E, N, K, w13);
  };
  if (!make(l.w13, 2 * s.I, s.H, true) || !make(l.w2, s.H, s.I, false)) return false;
  const std::vector<float> gs13 = make_global_scales(s.E, kGlobalScaleW13, rng);
  const std::vector<float> gs2 = make_global_scales(s.E, kGlobalScaleW2, rng);
  std::vector<half> x(static_cast<size_t>(max_tokens) * s.H);
  for (auto& v : x)
    v = __float2half(static_cast<float>(static_cast<int>(rng.next() % 2001u) - 1000) * 0.001f);
  l.topk_host.resize(static_cast<size_t>(max_tokens) * kTopK);
  for (auto& v : l.topk_host) v = 0.05f + 0.001f * static_cast<float>(rng.next() % 200u);
  CHECK_OK(upload(l.gs13.ptr, gs13, stream));
  CHECK_OK(upload(l.gs2.ptr, gs2, stream));
  CHECK_OK(upload(l.x.ptr, x, stream));
  CHECK_OK(upload(l.topk.ptr, l.topk_host, stream));
  CHECK_OK(onecat_stream_sync(stream));
  return true;
}

bool compare(OnecatSession sess, OnecatStream stream, const Shape& sh,
             const std::vector<int>& token_counts, uint64_t seed, bool bench) {
  const int max_tokens = *std::max_element(token_counts.begin(), token_counts.end());
  Layer l(sess, sh, max_tokens);
  if (!setup(sess, stream, l, seed, max_tokens)) return false;
  const size_t fp8_bytes = l.w13.fp8.bytes + l.w2.fp8.bytes;
  const size_t plane_bytes = l.w13.planes.bytes + l.w2.planes.bytes;
  std::printf("shape E=%d H=%d I=%d: scales %zu B as FP8, %zu B as planes\n", sh.E, sh.H,
              sh.I, fp8_bytes, plane_bytes);
  if (plane_bytes >= fp8_bytes) {
    std::printf("[FAIL] planes not smaller than the raster\n");
    ++g_failures;
  }
  DevBuf workspace(sess, size_t{384} << 20), ids(sess, static_cast<size_t>(max_tokens) * kTopK * 4);
  DevBuf out(sess, static_cast<size_t>(max_tokens) * sh.H * sizeof(half));
  for (int M : token_counts) {
    Rng rng(seed + 2000u + static_cast<uint64_t>(M));
    const Routing r = make_routing(M, sh.E, rng);
    std::vector<int32_t> expert_ids(static_cast<size_t>(r.slots));
    for (size_t k = 0; k < r.gids.size(); ++k)
      for (int i = r.goff[k]; i < r.goff[k + 1]; ++i) expert_ids[r.perm[i]] = r.gids[k];
    CHECK_OK(upload(ids.ptr, expert_ids, stream));
    auto launch = [&](const void* s13, const void* s2, int32_t format) {
      OnecatMoeNvfp4GroupedDesc gd{};
      gd.hidden_states = l.x.ptr;
      gd.w13_codes = l.w13.codes.ptr;
      gd.w13_scales = s13;
      gd.w13_gscales = static_cast<const float*>(l.gs13.ptr);
      gd.w13_global_scale_host = 1.0f;
      gd.w2_codes = l.w2.codes.ptr;
      gd.w2_scales = s2;
      gd.w2_gscales = static_cast<const float*>(l.gs2.ptr);
      gd.w2_global_scale_host = 1.0f;
      gd.expert_ids = static_cast<const int32_t*>(ids.ptr);
      gd.expert_weights = static_cast<const float*>(l.topk.ptr);
      gd.output = out.ptr;
      gd.workspace = workspace.ptr;
      gd.workspace_bytes = workspace.bytes;
      gd.num_tokens = M;
      gd.num_experts = sh.E;
      gd.top_k = kTopK;
      gd.hidden_size = sh.H;
      gd.intermediate_size = sh.I;
      gd.layout = ONECAT_LAYOUT_NVFP4_FRAG75;
      gd.vec4_interleaved = false;
      gd.activation = ONECAT_MOE_ACT_SWIGLU;
      gd.scale_format = format;
      CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &gd, stream));
      return true;
    };
    auto run = [&](const void* s13, const void* s2, int32_t format, std::vector<half>& host) {
      CHECK_OK(onecat_memset_async(out.ptr, 0x7F, out.bytes, stream));
      if (!launch(s13, s2, format)) return false;
      host.resize(static_cast<size_t>(M) * sh.H);
      CHECK_OK(download(host, out.ptr, stream));
      return true;
    };
    std::vector<half> ref, got;
    if (!run(l.w13.fp8.ptr, l.w2.fp8.ptr, ONECAT_NVFP4_SCALES_FP8, ref) ||
        !run(l.w13.planes.ptr, l.w2.planes.ptr, ONECAT_NVFP4_SCALES_S6_PLANES, got))
      return false;
    const bool same = std::memcmp(ref.data(), got.data(), ref.size() * sizeof(half)) == 0;
    const size_t informative = count_informative(ref);
    std::printf("[%s] grouped planes == raster, M=%d finite nonzero=%zu/%zu\n",
                same ? "PASS" : "FAIL", M, informative, ref.size());
    if (!same || informative * 2 < ref.size()) ++g_failures;

    if (M == 1 || M == 8 || M == 512) {
      // Sensitivity: change the row bases of every tile of EVERY expert (a scale of
      // every group of every row, W13 and W2), so the active experts are hit whatever
      // the routing is.
      auto corrupt = [&](Tensor& t, int N, int K, bool w13_side) {
        const size_t tile_bytes = s6_frag75_tile_bytes(K / 16);
        const size_t tiles = static_cast<size_t>(N / 32);
        std::vector<uint8_t> all_tiles(static_cast<size_t>(sh.E) * tiles * tile_bytes);
        void* device_planes = t.planes.ptr;
        CHECK_OK(download(all_tiles, device_planes, stream));
        const std::vector<uint8_t> original = all_tiles;
        for (size_t tile = 0; tile < static_cast<size_t>(sh.E) * tiles; ++tile)
          for (int i = 0; i < 32; ++i) all_tiles[tile * tile_bytes + i] ^= 0x08;
        CHECK_OK(upload(device_planes, all_tiles, stream));
        std::vector<half> broken;
        const bool ran = run(w13_side ? t.planes.ptr : l.w13.planes.ptr,
                             w13_side ? l.w2.planes.ptr : t.planes.ptr,
                             ONECAT_NVFP4_SCALES_S6_PLANES, broken);
        CHECK_OK(upload(device_planes, original, stream));
        CHECK_OK(onecat_stream_sync(stream));
        if (!ran) return false;
        const bool differs =
            std::memcmp(ref.data(), broken.data(), ref.size() * sizeof(half)) != 0;
        std::printf("[%s] corrupted %s row bases change the output\n",
                    differs ? "PASS" : "FAIL", w13_side ? "W13" : "W2");
        if (!differs) ++g_failures;
        return true;
      };
      if (!corrupt(l.w13, 2 * sh.I, sh.H, true) || !corrupt(l.w2, sh.H, sh.I, false))
        return false;
    }
    if (bench) {
      OnecatEvent a = nullptr, b = nullptr;
      CHECK_OK(onecat_event_create(sess, true, &a));
      CHECK_OK(onecat_event_create(sess, true, &b));
      std::vector<double> t_fp8, t_s6;
      for (int rep = 0; rep < 11; ++rep)
        for (int planes = 0; planes < 2; ++planes) {
          const bool p = planes != 0;
          CHECK_OK(onecat_event_record(a, stream));
          if (!launch(p ? l.w13.planes.ptr : l.w13.fp8.ptr, p ? l.w2.planes.ptr : l.w2.fp8.ptr,
                      p ? ONECAT_NVFP4_SCALES_S6_PLANES : ONECAT_NVFP4_SCALES_FP8))
            return false;
          CHECK_OK(onecat_event_record(b, stream));
          CHECK_OK(onecat_event_sync(b));
          float us = 0;
          CHECK_OK(onecat_event_elapsed_us(a, b, &us));
          if (rep > 0) (p ? t_s6 : t_fp8).push_back(us);
        }
      std::sort(t_fp8.begin(), t_fp8.end());
      std::sort(t_s6.begin(), t_s6.end());
      std::printf("[bench] grouped M=%d: fp8 %.0f us, planes %.0f us (median of %zu)\n", M,
                  t_fp8[t_fp8.size() / 2], t_s6[t_s6.size() / 2], t_fp8.size());
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) != ONECAT_OK) return 1;
  std::printf("Device 0: %s (sm_%d%d)\n", info.name, info.sm_major, info.sm_minor);
  if (info.sm_major * 10 + info.sm_minor < 75) {
    std::printf("SKIPPED: the FRAG75 kernels run on Turing only\n");
    return 0;
  }
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "onecat_session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream stream = onecat_session_compute_stream(sess);
  const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
  if (bench) {
    compare(sess, stream, {96, 4096, 2048}, {1, 8, 64, 256, 600, 1100, 2048}, 77, true);
  } else {
    // Qwen4-like shape and the GLM hidden / intermediate sizes with fewer experts.
    compare(sess, stream, {64, 2048, 512}, {1, 8, 9, 64, 300, 513, 700}, 66, false);
    compare(sess, stream, {32, 4096, 2048}, {1, 8, 64, 512, 513, 1100}, 55, false);
  }
  onecat_session_destroy(sess);
  std::printf(g_failures == 0 ? "ALL PASSED\n" : "FAILURES: %d\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
