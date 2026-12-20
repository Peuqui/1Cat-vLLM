// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// NVFP4 weight policy (`Src`) and scaling policies (`Act`, `Epi`) of the
// Turing (sm_75) MoE kernels, shared by the 64-row prefill kernels
// (skinny_moe_nvfp4_prefill_sm75.cu) and the skinny decode / mid-batch kernels
// (skinny_moe_nvfp4_skinny_sm75.cu).
//
// Weights are stored in ONECAT_LAYOUT_NVFP4_FRAG75 (prepacked per Turing card,
// see moe_nvfp4_prepack_frag75_kernel). Per 32-column tile and k16 group, lane
// (g = lane >> 2, t = lane & 3) loads one uint2 holding exactly its mma
// fragment codes (columns 8n + g, n = 0..3, k = 2t and 2t + 1 of each k8 half:
// nibble n and n + 4 of word kb) and one uint32 with the four FP8 scales of
// those columns (byte n; the four t lanes of a g share it). No shuffles are
// needed. The E2M1 values are decoded with the same bit trick and
// `fp8 * 2^7` scale as the Volta path (exact products; the accumulator carries
// the 2^-7 factor, applied together with the global scale in the epilogue).
#pragma once

#include "moe_prefill_sm75_core.cuh"
#include "skinny_moe_nvfp4_common.cuh"
#include "skinny_moe_nvfp4_s6.cuh"

namespace onecat::sm75::pf {

using onecat::sm70::nvfp4_moe_detail::decode_fp8_scale_pair_pow7;
using onecat::sm70::nvfp4_moe_detail::nvfp4_load_expert_scale;
using onecat::sm70::nvfp4_moe_detail::nvfp4_load_gscale;
using onecat::sm70::nvfp4_moe_detail::nvfp4_pf_act_pair;

// Two E2M1 values (nibbles `n` and `n + 4` of `word`, selected by
// shift = 12 - 4 * n) as half2 times `sc7`.
__device__ __forceinline__ uint32_t e2m1_pair_scaled(uint32_t word, int shift,
                                                     half2 sc7) {
  const uint32_t u = word << shift;
  const uint32_t v = (u & 0x80008000u) | ((u >> 3) & 0x0E000E00u);
  const half2 r = __hmul2(*reinterpret_cast<const half2*>(&v), sc7);
  return *reinterpret_cast<const uint32_t*>(&r);
}

// Decodes the E2M1 codes of one k16 group with their four FP8 scale bytes
// (byte n = column 8n + g) into the mma B fragment.
__device__ __forceinline__ void dequant_scaled(const uint2& q, uint32_t scale,
                                               BFrag& b) {
  half2 sc7[4];
  decode_fp8_scale_pair_pow7(scale, 0, sc7[0], sc7[1]);
  decode_fp8_scale_pair_pow7(scale, 1, sc7[2], sc7[3]);
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    b.v[n][0] = e2m1_pair_scaled(q.x, 12 - 4 * n, sc7[n]);
    b.v[n][1] = e2m1_pair_scaled(q.y, 12 - 4 * n, sc7[n]);
  }
}

struct Nvfp4Src {
  struct Raw {
    uint2 q;
    uint32_t scale;  // four FP8 E4M3 bytes, byte n = column 8n + g
  };

  const uint2* codes = nullptr;
  const uint32_t* scales = nullptr;

  // Tile `tile` of expert `expert` (`n_tiles` tiles per expert); for W13 `up`
  // selects the up half (`half_tiles` tiles further), W2 passes 0 and 0.
  __device__ Nvfp4Src(const WeightArgs& w, int expert, int n_tiles, int tile,
                      int up, int half_tiles, int K, int lane, bool valid) {
    if (!valid) return;
    const size_t groups = static_cast<size_t>(K >> 4);
    const size_t tb =
        static_cast<size_t>(expert) * n_tiles + tile + up * half_tiles;
    codes = reinterpret_cast<const uint2*>(w.qcodes) + tb * groups * 32 + lane;
    scales = reinterpret_cast<const uint32_t*>(w.qscales) + tb * groups * 8 +
             (lane >> 2);
  }

  __device__ bool active() const { return codes != nullptr; }

  __device__ Raw load(int group) const {
    return {__ldg(codes + static_cast<size_t>(group) * 32),
            __ldg(scales + static_cast<size_t>(group) * 8)};
  }

  // The weight codes of the skinny kernels are read once per step and never
  // reused by another tile: streaming loads keep them from evicting the
  // activations (the `mid` rows of W2) that the next tiles read from L2. The
  // scales stay cached: four consecutive k16 groups share a 128-byte line, and
  // streaming them as well was 2 % slower from 32 tokens on.
  __device__ Raw load_streaming(int group) const {
    return {__ldcs(codes + static_cast<size_t>(group) * 32),
            __ldg(scales + static_cast<size_t>(group) * 8)};
  }

  __device__ void dequant(const Raw& raw, int, int, BFrag& b) const {
    dequant_scaled(raw.q, raw.scale, b);
  }

  __device__ void end_stage(int) {}
};

// Same weights with the scales as six-bit planes (scale_format 1, FRAG75 layout of
// skinny_moe_nvfp4_s6.cuh): the four FP8 bytes of a group are rebuilt as
// `row base + delta`, so the result is bit-identical to `Nvfp4Src`. A tile of 32
// rows holds the bases of its 8 lane groups and then, per chunk of 4 groups, the
// words L0 (groups 0, 1), L1 (groups 2, 3) and H (all four, bit pair 2j).
struct Nvfp4PlanesSrc {
  struct Raw {
    uint2 q;
    uint32_t lo;  // L0 or L1 of the chunk: the nibbles of this group and its pair
    uint32_t hi;  // H of the chunk
  };

  const uint2* codes = nullptr;
  const uint32_t* words = nullptr;  // chunk 0, word L0, lane group g
  uint32_t bases = 0;               // byte n = base of column 8n + g

  __device__ Nvfp4PlanesSrc(const WeightArgs& w, int expert, int n_tiles,
                            int tile, int up, int half_tiles, int K, int lane,
                            bool valid) {
    if (!valid) return;
    const size_t groups = static_cast<size_t>(K >> 4);
    const size_t tb =
        static_cast<size_t>(expert) * n_tiles + tile + up * half_tiles;
    codes = reinterpret_cast<const uint2*>(w.qcodes) + tb * groups * 32 + lane;
    const uint32_t* tile_base = reinterpret_cast<const uint32_t*>(
        w.qscales + tb * onecat::sm70::nvfp4_moe_detail::s6_frag75_tile_bytes(
                              static_cast<int>(groups)));
    bases = __ldg(tile_base + (lane >> 2));
    words = tile_base + onecat::sm70::nvfp4_moe_detail::kS6Frag75BaseWords +
            (lane >> 2);
  }

  __device__ bool active() const { return codes != nullptr; }

  __device__ Raw load(int group) const {
    const int chunk = group >> 2;
    const uint32_t j = static_cast<uint32_t>(group) & 3u;
    const uint32_t* chunk_words = words + static_cast<size_t>(chunk) * 24;
    return {__ldg(codes + static_cast<size_t>(group) * 32),
            __ldg(chunk_words + (j >> 1) * 8), __ldg(chunk_words + 16)};
  }

  // Streaming codes as in `Nvfp4Src::load_streaming`; the plane words stay cached.
  __device__ Raw load_streaming(int group) const {
    const int chunk = group >> 2;
    const uint32_t j = static_cast<uint32_t>(group) & 3u;
    const uint32_t* chunk_words = words + static_cast<size_t>(chunk) * 24;
    return {__ldcs(codes + static_cast<size_t>(group) * 32),
            __ldg(chunk_words + (j >> 1) * 8), __ldg(chunk_words + 16)};
  }

  // `group` selects the nibble half of `lo` and the bit pair of `hi`.
  __device__ void dequant(const Raw& raw, int, int group, BFrag& b) const {
    const uint32_t j = static_cast<uint32_t>(group) & 3u;
    const uint32_t nibbles = (raw.lo >> (4 * (j & 1))) & 0x0F0F0F0Fu;
    const uint32_t high = ((raw.hi >> (2 * j)) & 0x03030303u) << 4;
    dequant_scaled(raw.q, bases + nibbles + high, b);
  }

  __device__ void end_stage(int) {}
};

template <bool IsGeglu>
struct Nvfp4Act {
  static constexpr bool kGeglu = IsGeglu;
  const float* gscales;
  float gscale_host;
  float swiglu_limit;
  __device__ float scale(int expert) const {
    return nvfp4_load_gscale(gscales, expert, gscale_host) * 128.0f;
  }
  __device__ half2 pair(float s, float g0, float g1, float u0, float u1) const {
    return nvfp4_pf_act_pair<IsGeglu>(g0, g1, u0, u1, s, swiglu_limit);
  }
};

struct Nvfp4Epi {
  const float* gscales;
  float gscale_host;
  const float* per_expert_scale;
  __device__ float scale(int expert) const {
    return nvfp4_load_gscale(gscales, expert, gscale_host) * 128.0f *
           nvfp4_load_expert_scale(per_expert_scale, expert);
  }
};

}  // namespace onecat::sm75::pf
