// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) NVFP4 MoE skinny kernels: W13 + SwiGLU/GeGLU and W2 for the
// decode and mid-batch routes (a few tokens per expert group).
//
// Main loop and weight policy are shared with the prefill kernels
// (moe_skinny_sm75_core.cuh, moe_nvfp4_src_sm75.cuh); the tokens of one
// expert group are the n8 side of mma.m16n8k8.
//   W13: CTA = one gate/up tile pair (32 intermediate columns) of one expert
//        group; 8 warps = {gate, up} x 4 interleaved K slices, partial sums
//        meet in shared memory, then the gated activation is applied.
//   W2 : CTA = four 32-column output tiles of one expert group, one warp
//        each, full K; results leave through a per-warp shared tile.
// Groups with more tokens than one chunk repeat the weight pass per chunk.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "skinny_moe_nvfp4_skinny_sm75.h"

#include "moe_nvfp4_src_sm75.cuh"
#include "moe_skinny_sm75_core.cuh"

#include <type_traits>

namespace onecat::sm75 {
namespace {

using onecat::sm70::check_kernel_launch;
using namespace pf;

constexpr int kW13Split = 4;           // K slices (warps) per tile pair
constexpr int kW13Threads = kW13Split * 32;
constexpr int kW2Warps = 4;            // 32-column tiles per CTA
// n8 token blocks per weight pass. One block keeps the register footprint
// small (more warps in flight, decode and sparse batches are DRAM bound);
// two blocks win once the average expert group holds several tokens.
// Measured crossover: GLM-5.3 shapes (E = 288, top-k 8, RTX 8000), one block
// is faster up to M = 160 and two blocks from M = 224 (about 4.4 .. 6.2
// slots per expert), hence the slot-per-expert rule below.
constexpr int kMaxTokenBlocks = 2;
constexpr int kSlotsPerExpertForTwoBlocks = 5;

inline bool single_token_block(int num_tokens, int top_k, int num_experts) {
  return num_tokens * top_k < kSlotsPerExpertForTwoBlocks * num_experts;
}
constexpr int kW2TileStride = 40;      // halves per staged row (16-byte aligned)

template <int kTokenBlocks>
__device__ __forceinline__ void row_pointers(
    const half* (&x_row)[kTokenBlocks], const half* base, const int* slots,
    int rows, int row_stride, int slot_divisor, int lane) {
#pragma unroll
  for (int b = 0; b < kTokenBlocks; ++b) {
    const int token = min(b * 8 + (lane >> 2), rows - 1);  // padding repeats a row
    x_row[b] = base + static_cast<size_t>(__ldg(slots + token) / slot_divisor) *
                          row_stride;
  }
}

template <int kTokenBlocks, class Src, class Act>
__global__ __launch_bounds__(kW13Threads, 3) void skinny_w13_act_kernel(
    WeightArgs weights, Act act, const half* __restrict__ x,
    half* __restrict__ inter_slots, const int* __restrict__ perm,
    const int* __restrict__ gids, const int* __restrict__ goff, int half_tiles,
    int K, int top_k) {
  constexpr int kTokens = 8 * kTokenBlocks;
  __shared__ float red[kW13Split][2][32][kTokens + 1];

  const int tile = blockIdx.x;
  const int group = blockIdx.y;
  const int begin = __ldg(goff + group);
  const int count = __ldg(goff + group + 1) - begin;
  if (count <= 0) return;
  const int expert = __ldg(gids + group);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int k_slice = tid >> 5;
  const int inter = half_tiles * 32;

  Src src[2] = {Src(weights, expert, 2 * half_tiles, tile, 0, half_tiles, K,
                    lane, true),
                Src(weights, expert, 2 * half_tiles, tile, 1, half_tiles, K,
                    lane, true)};
  const float scale = act.scale(expert);

  for (int base = 0; base < count; base += kTokens) {
    const int rows = min(kTokens, count - base);
    const int* slots = perm + begin + base;
    const half* x_row[kTokenBlocks];
    row_pointers(x_row, x, slots, rows, K, top_k, lane);

    sk::Acc<2, kTokenBlocks> acc = {};
    sk::mainloop<kW13Split>(src, x_row, K, k_slice, rows, lane, acc);

    __syncthreads();  // red of the previous chunk has been consumed
#pragma unroll
    for (int s = 0; s < 2; ++s) {
#pragma unroll
      for (int m = 0; m < sk::kColBlocks; ++m) {
#pragma unroll
        for (int b = 0; b < kTokenBlocks; ++b) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            red[k_slice][s][sk::acc_col(m, i, lane)]
               [sk::acc_token(b, i, lane)] = acc[s][m][b][i];
          }
        }
      }
    }
    __syncthreads();

    for (int p = tid; p < rows * 16; p += kW13Threads) {
      const int token = p >> 4;
      const int col = (p & 15) * 2;
      float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
#pragma unroll
      for (int s = 0; s < kW13Split; ++s) {
        g0 += red[s][0][col][token];
        g1 += red[s][0][col + 1][token];
        u0 += red[s][1][col][token];
        u1 += red[s][1][col + 1][token];
      }
      *reinterpret_cast<half2*>(
          inter_slots + static_cast<size_t>(__ldg(slots + token)) * inter +
          tile * 32 + col) = act.pair(scale, g0, g1, u0, u1);
    }
  }
}

template <int kTokenBlocks, class Src, class Epi>
__global__ __launch_bounds__(kW2Warps * 32, 4) void skinny_w2_kernel(
    WeightArgs weights, Epi epi, const half* __restrict__ inter_slots,
    half* __restrict__ ws_y, const int* __restrict__ perm,
    const int* __restrict__ gids, const int* __restrict__ goff, int n_tiles,
    int K, int strip_cols, int tile_offset, int strip_tiles) {
  constexpr int kTokens = 8 * kTokenBlocks;
  __shared__ __align__(16) half staged[kW2Warps][kTokens][kW2TileStride];

  const int group = blockIdx.x;
  const int begin = __ldg(goff + group);
  const int count = __ldg(goff + group + 1) - begin;
  if (count <= 0) return;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int local_tile = blockIdx.y * kW2Warps + warp;
  if (local_tile >= strip_tiles) return;
  const int expert = __ldg(gids + group);

  Src src[1] = {Src(weights, expert, n_tiles, tile_offset + local_tile, 0, 0, K,
                    lane, true)};
  const float scale = epi.scale(expert);

  for (int base = 0; base < count; base += kTokens) {
    const int rows = min(kTokens, count - base);
    const int* slots = perm + begin + base;
    const half* x_row[kTokenBlocks];
    row_pointers(x_row, inter_slots, slots, rows, K, 1, lane);

    sk::Acc<1, kTokenBlocks> acc = {};
    sk::mainloop<1>(src, x_row, K, 0, rows, lane, acc);

    __syncwarp();  // staged tile of the previous chunk has been copied out
#pragma unroll
    for (int m = 0; m < sk::kColBlocks; ++m) {
#pragma unroll
      for (int b = 0; b < kTokenBlocks; ++b) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          staged[warp][sk::acc_token(b, i, lane)][sk::acc_col(m, i, lane)] =
              __float2half_rn(acc[0][m][b][i] * scale);
        }
      }
    }
    __syncwarp();
    for (int c = lane; c < rows * 4; c += 32) {
      const int token = c >> 2;
      const int chunk = c & 3;
      *reinterpret_cast<uint4*>(
          ws_y + static_cast<size_t>(__ldg(slots + token)) * strip_cols +
          local_tile * 32 + chunk * 8) =
          *reinterpret_cast<const uint4*>(&staged[warp][token][chunk * 8]);
    }
  }
}

template <int kTokenBlocks, bool IsGeglu, class Src>
OnecatStatus launch_w13(const OnecatMoeSkinnyNvfp4W13Desc& d, float swiglu_limit,
                        cudaStream_t stream) {
  const int half_tiles = d.inter_size >> 5;
  const int groups = min(d.num_tokens * d.top_k, d.num_experts);
  skinny_w13_act_kernel<kTokenBlocks, Src, Nvfp4Act<IsGeglu>>
      <<<dim3(half_tiles, groups), kW13Threads, 0, stream>>>(
          WeightArgs{static_cast<const uint8_t*>(d.w13_qcodes),
                     static_cast<const uint8_t*>(d.w13_qscales)},
          Nvfp4Act<IsGeglu>{d.w13_gscales, d.w13_global_scale_host,
                            swiglu_limit},
          static_cast<const half*>(d.x), static_cast<half*>(d.inter_slots),
          d.perm, d.gids, d.goff, half_tiles, d.hidden_size, d.top_k);
  return check_kernel_launch("skinny_w13_act_kernel(sm75)");
}

template <int kTokenBlocks, class Src>
OnecatStatus launch_w2(const OnecatMoeSkinnyNvfp4W2Desc& d,
                       const float* per_expert_scale, half* ws_y,
                       int max_groups, int tile_offset, int strip_tiles,
                       cudaStream_t stream) {
  skinny_w2_kernel<kTokenBlocks, Src, Nvfp4Epi>
      <<<dim3(max_groups, (strip_tiles + kW2Warps - 1) / kW2Warps),
         kW2Warps * 32, 0, stream>>>(
          WeightArgs{static_cast<const uint8_t*>(d.w2_qcodes),
                     static_cast<const uint8_t*>(d.w2_qscales)},
          Nvfp4Epi{d.w2_gscales, d.w2_global_scale_host, per_expert_scale},
          static_cast<const half*>(d.inter_slots), ws_y, d.perm, d.gids, d.goff,
          d.hidden_size >> 5, d.inter_size, strip_tiles * 32, tile_offset,
          strip_tiles);
  return check_kernel_launch("skinny_w2_kernel(sm75)");
}

}  // namespace

OnecatStatus moe_nvfp4_skinny_w13_act(const OnecatMoeSkinnyNvfp4W13Desc& d,
                                      int32_t activation, cudaStream_t stream) {
  const bool geglu = activation == ONECAT_MOE_ACT_GEGLU;
  const bool single = single_token_block(d.num_tokens, d.top_k, d.num_experts);
  const float limit = d.swiglu_limit;
  const bool planes = d.scale_format == ONECAT_NVFP4_SCALES_S6_PLANES;
  auto launch = [&](auto blocks) {
    constexpr int kBlocks = decltype(blocks)::value;
    if (planes) {
      return geglu ? launch_w13<kBlocks, true, Nvfp4PlanesSrc>(d, limit, stream)
                   : launch_w13<kBlocks, false, Nvfp4PlanesSrc>(d, limit, stream);
    }
    return geglu ? launch_w13<kBlocks, true, Nvfp4Src>(d, limit, stream)
                 : launch_w13<kBlocks, false, Nvfp4Src>(d, limit, stream);
  };
  return single ? launch(std::integral_constant<int, 1>{})
                : launch(std::integral_constant<int, kMaxTokenBlocks>{});
}

OnecatStatus moe_nvfp4_skinny_w2(const OnecatMoeSkinnyNvfp4W2Desc& d,
                                 const float* per_expert_scale, half* ws_y,
                                 int max_groups, int tile_offset,
                                 int strip_tiles, cudaStream_t stream) {
  const bool single = single_token_block(d.num_tokens, d.top_k, d.num_experts);
  const bool planes = d.scale_format == ONECAT_NVFP4_SCALES_S6_PLANES;
  auto launch = [&](auto blocks) {
    constexpr int kBlocks = decltype(blocks)::value;
    return planes ? launch_w2<kBlocks, Nvfp4PlanesSrc>(
                        d, per_expert_scale, ws_y, max_groups, tile_offset,
                        strip_tiles, stream)
                  : launch_w2<kBlocks, Nvfp4Src>(d, per_expert_scale, ws_y,
                                                 max_groups, tile_offset,
                                                 strip_tiles, stream);
  };
  return single ? launch(std::integral_constant<int, 1>{})
                : launch(std::integral_constant<int, kMaxTokenBlocks>{});
}

}  // namespace onecat::sm75
