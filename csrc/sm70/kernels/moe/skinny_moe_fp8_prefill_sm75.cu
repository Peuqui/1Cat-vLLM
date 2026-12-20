// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) FP8 block-128 MoE prefill: W13 + SwiGLU and W2 grouped GEMMs.
//
// Mathematically identical to skinny_moe_pf_w13_swiglu_kernel and
// skinny_moe_pf_w2_noatomic_kernel (skinny_moe_fp8.cu): 64-row expert tiles over
// the existing QPN8 weight pre-pack. Kernels and main loop are the shared
// Turing prefill core (moe_prefill_sm75_core.cuh); this file only supplies the
// FP8 weight policy: one 16-byte QPN8 load per lane and k16 group, redistributed
// with warp shuffles into the m16n8k8 B fragment layout and dequantized in
// registers.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "skinny_moe_fp8_prefill_sm75.h"

#include "moe_prefill_sm75_core.cuh"
#include "skinny_moe_common.cuh"

namespace onecat::sm75 {
namespace {

using onecat::sm70::check_kernel_launch;
using onecat::sm70::skinny_moe_detail::apply_swiglu_limit;
using namespace pf;

// Lane `lane` of a QPN8 tile holds column
//   ((lane >> 2) & 3) * 8 + ((lane & 16) ? 4 : 0) + (lane & 3)
// of the 32-column tile, 16 k values in a 16-byte vector whose bytes are
// interleaved: x = k 0,2,4,6  y = k 1,3,5,7  z = k 8,10,12,14  w = k 9,11,13,15.
// B fragments of m16n8k8 (lane (g, t) holds k = 2t, 2t+1 of column g) are
// therefore byte t of x/y (k block 0) and z/w (k block 1) of the lane that
// holds column 8 * n + g.

// fp8 e4m3 -> half bits, scaled by 2^-8 (cancelled by the x256 pre-scaled
// block scale), for the two fp8 values in bytes 0 and 2 of `p`.
__device__ __forceinline__ uint32_t fp8_pair_to_half2_bits(uint32_t p) {
  constexpr uint32_t kSign = 0x80008000u;
  constexpr uint32_t kExponentMantissa = 0x3f803f80u;
  return ((p << 8) & kSign) | ((p << 7) & kExponentMantissa);
}

__device__ __forceinline__ uint32_t scale_half2(uint32_t bits, half2 scale) {
  const half2 h = __hmul2(*reinterpret_cast<const half2*>(&bits), scale);
  return *reinterpret_cast<const uint32_t*>(&h);
}

struct Fp8Src {
  using Raw = uint4;

  const uint4* codes = nullptr;
  const half* scale_row = nullptr;
  int k_blocks = 0;
  half scale_cur = __float2half(0.f);
  half scale_next = __float2half(0.f);

  __device__ Fp8Src(const WeightArgs& w, int expert, int n_tiles, int tile,
                    int is_up, int half_tiles, int K, int lane, bool valid) {
    if (!valid) return;
    const int phys_tile = tile + is_up * half_tiles;
    const int n_blocks = ((n_tiles << 5) + 127) >> 7;
    k_blocks = (K + 127) >> 7;
    codes = reinterpret_cast<const uint4*>(w.qcodes) +
            (static_cast<size_t>(expert) * n_tiles + phys_tile) * (K >> 4) *
                32 +
            lane;
    scale_row = reinterpret_cast<const half*>(w.qscales) +
                (static_cast<size_t>(expert) * n_blocks + (phys_tile >> 2)) *
                    k_blocks;
    scale_cur = load_scale(0);
    scale_next = load_scale(1);
  }

  __device__ bool active() const { return codes != nullptr; }

  __device__ Raw load(int group) const {
    return __ldg(codes + static_cast<size_t>(group) * 32);
  }

  __device__ void dequant(const Raw& q, int lane, int, BFrag& b) const {
    const half2 scale = __halves2half2(scale_cur, scale_cur);
    const int t = lane & 3;
    const int src_base = qpn_source_lane(lane);
    const uint32_t select = static_cast<uint32_t>(
        t | (t << 4) | ((4 + t) << 8) | ((4 + t) << 12));
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int src = src_base + 4 * n;
      const uint32_t sx = __shfl_sync(0xffffffffu, q.x, src);
      const uint32_t sy = __shfl_sync(0xffffffffu, q.y, src);
      const uint32_t sz = __shfl_sync(0xffffffffu, q.z, src);
      const uint32_t sw = __shfl_sync(0xffffffffu, q.w, src);
      b.v[n][0] = scale_half2(
          fp8_pair_to_half2_bits(__byte_perm(sx, sy, select)), scale);
      b.v[n][1] = scale_half2(
          fp8_pair_to_half2_bits(__byte_perm(sz, sw, select)), scale);
    }
  }

  // The block scale changes every second K=64 stage (block = 128 k).
  __device__ void end_stage(int stage) {
    if (stage & 1) {
      scale_cur = scale_next;
      scale_next = load_scale((stage >> 1) + 2);
    }
  }

 private:
  __device__ half load_scale(int block) const {
    return (codes != nullptr && block < k_blocks) ? __ldg(scale_row + block)
                                                  : __float2half(0.f);
  }
};

struct Fp8Act {
  float swiglu_limit;
  __device__ float scale(int) const { return 1.0f; }
  __device__ half2 pair(float, float gate0, float gate1, float up0,
                        float up1) const {
    apply_swiglu_limit(gate0, up0, swiglu_limit);
    apply_swiglu_limit(gate1, up1, swiglu_limit);
    return __floats2half2_rn((gate0 / (1.f + __expf(-gate0))) * up0,
                             (gate1 / (1.f + __expf(-gate1))) * up1);
  }
};

struct Fp8Epi {
  __device__ float scale(int) const { return 1.0f; }
};

}  // namespace

OnecatStatus moe_fp8_prefill_w13_swiglu(
    const uint8_t* w13_qcodes, const uint8_t* w13_scales_f16, const half* x,
    half* act_sorted, const int32_t* sorted_tok, const MoeTileSchedule& plan,
    int n13, int hidden_size, float swiglu_limit, cudaStream_t stream) {
  const int half_tiles = (n13 >> 1) >> 5;
  const int n_y = (half_tiles + pf::kTilesPerCta - 1) / pf::kTilesPerCta;
  const dim3 grid(static_cast<unsigned>(plan.max_tiles) *
                  static_cast<unsigned>(n_y));
  pf::w13_act_kernel<Fp8Src, Fp8Act><<<grid, pf::kThreads, 0, stream>>>(
      WeightArgs{w13_qcodes, w13_scales_f16}, Fp8Act{swiglu_limit}, x,
      act_sorted, sorted_tok, plan.tile_exp, plan.tile_start, plan.tile_count,
      plan.num_tiles, n13, hidden_size);
  return check_kernel_launch("moe_fp8_prefill_w13_swiglu_kernel(sm75)");
}

OnecatStatus moe_fp8_prefill_w2(
    const uint8_t* w2_qcodes, const uint8_t* w2_scales_f16,
    const half* act_sorted, half* y_slots, const MoeTileSchedule& plan,
    int hidden_size, int inter_size, int n_blk_base, int y_stride,
    cudaStream_t stream) {
  const int slices = (y_stride + 127) >> 7;
  const dim3 grid(static_cast<unsigned>(plan.max_tiles) *
                  static_cast<unsigned>(slices));
  pf::w2_kernel<Fp8Src, Fp8Epi><<<grid, pf::kThreads, 0, stream>>>(
      WeightArgs{w2_qcodes, w2_scales_f16}, Fp8Epi{}, act_sorted, y_slots,
      plan.tile_exp, plan.tile_start, plan.tile_count, plan.num_tiles,
      hidden_size, inter_size, n_blk_base, y_stride);
  return check_kernel_launch("moe_fp8_prefill_w2_kernel(sm75)");
}

}  // namespace onecat::sm75
