// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) NVFP4 MoE prefill: W13 + SwiGLU/GeGLU and W2 grouped GEMMs.
//
// Kernels and main loop are the shared Turing prefill core
// (moe_prefill_sm75_core.cuh); this file supplies the NVFP4 weight policy for
// the two prepacked layouts of the Volta kernels:
//   QPN2 : per 32-column tile and k16 group, 32 lanes x uint2 codes (two
//          words, k 0..7 and k 8..15; nibble order 0,2,4,6,1,3,5,7) and one
//          FP8 scale byte per lane.
//   VEC4 : the same data interleaved so one 16-byte load serves two tiles
//          (W13: gate + up) or two k16 groups (W2), scales packed per K=32.
// The lane of a tile holding column 8 * n + g is found with a warp shuffle;
// B fragments (column g, k = 2t, 2t + 1) are then decoded from nibbles t and
// t + 4 of the shuffled words with the same E2M1 bit trick and `fp8 * 2^7`
// scale as the Volta path (exact products; the accumulator carries the 2^-7
// factor, applied together with the global scale in the epilogue).
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "skinny_moe_nvfp4_prefill_sm75.h"

#include "moe_prefill_sm75_core.cuh"
#include "skinny_moe_nvfp4_common.cuh"

namespace onecat::sm75 {
namespace {

using onecat::sm70::check_kernel_launch;
using onecat::sm70::fp8_e4m3_to_half_pow7;
using onecat::sm70::nvfp4_moe_detail::nvfp4_load_expert_scale;
using onecat::sm70::nvfp4_moe_detail::nvfp4_load_gscale;
using onecat::sm70::nvfp4_moe_detail::nvfp4_pf_act_pair;
using namespace pf;

// Two E2M1 values (nibbles `t` and `t + 4` of `word`, selected by
// shift = 12 - 4 * t) as half2 times `sc7`.
__device__ __forceinline__ uint32_t e2m1_pair_scaled(uint32_t word, int shift,
                                                     half2 sc7) {
  const uint32_t u = word << shift;
  const uint32_t v = (u & 0x80008000u) | ((u >> 3) & 0x0E000E00u);
  const half2 r = __hmul2(*reinterpret_cast<const half2*>(&v), sc7);
  return *reinterpret_cast<const uint32_t*>(&r);
}

template <bool Vec4, bool IsW13>
struct Nvfp4Src {
  struct Raw {
    uint2 q;
    uint32_t scale;  // FP8 E4M3 byte
  };

  const uint4* codes4 = nullptr;
  const uint2* codes2 = nullptr;
  const uint32_t* scales4 = nullptr;
  const uint16_t* scales2 = nullptr;
  const uint8_t* scales1 = nullptr;
  int is_up = 0;

  __device__ Nvfp4Src(const WeightArgs& w, int expert, int n_tiles, int tile,
                      int up, int half_tiles, int K, int lane, bool valid) {
    if (!valid) return;
    is_up = up;
    const size_t groups = static_cast<size_t>(K >> 4);
    const size_t ksteps = static_cast<size_t>(K >> 5);
    if constexpr (Vec4) {
      const size_t tb = IsW13 ? static_cast<size_t>(expert) * half_tiles + tile
                              : static_cast<size_t>(expert) * n_tiles + tile;
      codes4 = reinterpret_cast<const uint4*>(w.qcodes) +
               tb * (IsW13 ? groups : ksteps) * 32 + lane;
      if constexpr (IsW13) {
        scales4 = reinterpret_cast<const uint32_t*>(w.qscales) +
                  tb * ksteps * 32 + lane;
      } else {
        scales2 = reinterpret_cast<const uint16_t*>(w.qscales) +
                  tb * ksteps * 32 + lane;
      }
    } else {
      const size_t tb =
          static_cast<size_t>(expert) * n_tiles + tile + up * half_tiles;
      codes2 = reinterpret_cast<const uint2*>(w.qcodes) + tb * groups * 32 + lane;
      scales1 = w.qscales + tb * groups * 32 + lane;
    }
  }

  __device__ bool active() const {
    return codes4 != nullptr || codes2 != nullptr;
  }

  __device__ Raw load(int group) const {
    Raw r;
    if constexpr (Vec4 && IsW13) {
      const uint4 q = __ldg(codes4 + static_cast<size_t>(group) * 32);
      r.q = is_up ? make_uint2(q.z, q.w) : make_uint2(q.x, q.y);
      const uint32_t s = __ldg(scales4 + static_cast<size_t>(group >> 1) * 32);
      r.scale = (s >> (((group & 1) * 2 + is_up) * 8)) & 0xFFu;
    } else if constexpr (Vec4) {
      const uint4 q = __ldg(codes4 + static_cast<size_t>(group >> 1) * 32);
      r.q = (group & 1) ? make_uint2(q.z, q.w) : make_uint2(q.x, q.y);
      const uint32_t s = __ldg(scales2 + static_cast<size_t>(group >> 1) * 32);
      r.scale = (s >> ((group & 1) * 8)) & 0xFFu;
    } else {
      r.q = __ldg(codes2 + static_cast<size_t>(group) * 32);
      r.scale = __ldg(scales1 + static_cast<size_t>(group) * 32);
    }
    return r;
  }

  __device__ void dequant(const Raw& raw, int lane, BFrag& b) const {
    const int shift = 12 - 4 * (lane & 3);
    const int src_base = qpn_source_lane(lane);
    // Convert the own scale once, then shuffle the half bits.
    const uint32_t own_scale = __half_as_ushort(
        fp8_e4m3_to_half_pow7(static_cast<uint8_t>(raw.scale)));
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int src = src_base + 4 * n;
      const uint32_t w0 = __shfl_sync(0xffffffffu, raw.q.x, src);
      const uint32_t w1 = __shfl_sync(0xffffffffu, raw.q.y, src);
      const uint32_t sb = __shfl_sync(0xffffffffu, own_scale, src);
      const half2 sc7 = __half2half2(__ushort_as_half(static_cast<uint16_t>(sb)));
      b.v[n][0] = e2m1_pair_scaled(w0, shift, sc7);
      b.v[n][1] = e2m1_pair_scaled(w1, shift, sc7);
    }
  }

  __device__ void end_stage(int) {}
};

template <bool IsGeglu>
struct Nvfp4Act {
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

template <bool Vec4, bool IsGeglu>
OnecatStatus launch_w13(const OnecatMoeNvfp4GroupedDesc& d, half* act_sorted,
                        const int32_t* sorted_tok, const MoeTileSchedule& plan,
                        cudaStream_t stream) {
  const int half_tiles = d.intermediate_size >> 5;
  const int n_y = (half_tiles + kTilesPerCta - 1) / kTilesPerCta;
  const dim3 grid(static_cast<unsigned>(plan.max_tiles) *
                  static_cast<unsigned>(n_y));
  w13_act_kernel<Nvfp4Src<Vec4, true>, Nvfp4Act<IsGeglu>>
      <<<grid, kThreads, 0, stream>>>(
          WeightArgs{static_cast<const uint8_t*>(d.w13_codes),
                     static_cast<const uint8_t*>(d.w13_scales)},
          Nvfp4Act<IsGeglu>{d.w13_gscales, d.w13_global_scale_host,
                            d.swiglu_limit},
          static_cast<const half*>(d.hidden_states), act_sorted, sorted_tok,
          plan.tile_exp, plan.tile_start, plan.tile_count, plan.num_tiles,
          2 * d.intermediate_size, d.hidden_size);
  return check_kernel_launch("nvfp4_prefill_w13_act_kernel(sm75)");
}

template <bool Vec4>
OnecatStatus launch_w2(const OnecatMoeNvfp4GroupedDesc& d, const half* act_sorted,
                       half* y_slots, const MoeTileSchedule& plan,
                       int n_blk_base, int y_stride, cudaStream_t stream) {
  const int slices = (y_stride + 127) >> 7;
  const dim3 grid(static_cast<unsigned>(plan.max_tiles) *
                  static_cast<unsigned>(slices));
  w2_kernel<Nvfp4Src<Vec4, false>, Nvfp4Epi><<<grid, kThreads, 0, stream>>>(
      WeightArgs{static_cast<const uint8_t*>(d.w2_codes),
                 static_cast<const uint8_t*>(d.w2_scales)},
      Nvfp4Epi{d.w2_gscales, d.w2_global_scale_host, d.per_expert_scale},
      act_sorted, y_slots, plan.tile_exp, plan.tile_start, plan.tile_count,
      plan.num_tiles, d.hidden_size, d.intermediate_size, n_blk_base, y_stride);
  return check_kernel_launch("nvfp4_prefill_w2_kernel(sm75)");
}

}  // namespace

OnecatStatus moe_nvfp4_prefill_w13_act(const OnecatMoeNvfp4GroupedDesc& d,
                                       half* act_sorted,
                                       const int32_t* sorted_tok,
                                       const MoeTileSchedule& plan,
                                       cudaStream_t stream) {
  const bool geglu = d.activation == ONECAT_MOE_ACT_GEGLU;
  if (d.vec4_interleaved) {
    return geglu ? launch_w13<true, true>(d, act_sorted, sorted_tok, plan, stream)
                 : launch_w13<true, false>(d, act_sorted, sorted_tok, plan, stream);
  }
  return geglu ? launch_w13<false, true>(d, act_sorted, sorted_tok, plan, stream)
               : launch_w13<false, false>(d, act_sorted, sorted_tok, plan, stream);
}

OnecatStatus moe_nvfp4_prefill_w2(const OnecatMoeNvfp4GroupedDesc& d,
                                  const half* act_sorted, half* y_slots,
                                  const MoeTileSchedule& plan, int n_blk_base,
                                  int y_stride, cudaStream_t stream) {
  return d.vec4_interleaved
             ? launch_w2<true>(d, act_sorted, y_slots, plan, n_blk_base,
                               y_stride, stream)
             : launch_w2<false>(d, act_sorted, y_slots, plan, n_blk_base,
                                y_stride, stream);
}

}  // namespace onecat::sm75
