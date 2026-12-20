// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) NVFP4 MoE skinny kernels: W13 + SwiGLU/GeGLU and W2 for the
// decode and mid-batch routes (a few tokens per expert group).
//
// Main loop and weight policy are shared with the prefill kernels
// (moe_skinny_sm75_core.cuh, moe_nvfp4_src_sm75.cuh); the tokens of one
// expert group are the n8 side of mma.m16n8k8.
//   W13: CTA = one gate/up tile pair (32 intermediate columns) of one expert
//        group; 4 warps = 4 interleaved K slices, each with the gate and the up
//        tile; partial sums meet in shared memory, then the gated activation
//        is applied.
//   W2 : CTA = four 32-column output tiles of one expert group, one warp
//        each, full K; results leave through a per-warp shared tile.
// Groups with more tokens than one chunk repeat the weight pass per chunk.
// Which instance a launch takes and how many expert groups a CTA gets are
// the pure rules of moe_skinny_sm75_grid.h.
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
// Weight groups in flight per warp and resident CTAs per SM of the W13 kernel.
// The ring depth sets the register count, which sets the CTAs per SM: with 4
// groups the kernel needs 154 to 164 registers and three CTAs fit, with 3
// groups it stays at 128 registers (no spill, lmem 0) and four fit. Measured
// on the RTX 8000 (GLM-5.3 shape, one token, ncu, five rounds): the W13 kernel
// takes 145.6 us with 4 groups and 140.3 us with 3, the #1972 kernel 141.0 us;
// the result is bit-identical (only the register allocation differs). The
// weight stream is DRAM bound, so deeper rings do not help, and `prefetch.L2`
// of further groups was 5 to 22 % slower.
// The instance with two token blocks holds three CTAs per SM whatever its
// registers: its reduction tile takes 17 KiB of shared memory.
constexpr int kW13Ring = 3;
constexpr int kW13RingPlanesGeglu = 2;
constexpr int kW2Ring = 4;
constexpr int kW2Warps = 4;            // 32-column tiles per CTA
constexpr int kW2TileStride = 40;      // halves per staged row (16-byte aligned)

inline OnecatStatus current_sm_count(int32_t* sm_count) {
  int device = 0;
  const OnecatStatus st =
      onecat::detail::check_cuda(cudaGetDevice(&device), "nvfp4 skinny (sm75)");
  return st != ONECAT_OK ? st : onecat::detail::device_sm_count(device, sm_count);
}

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

// kItems: expert groups per CTA. With two, a CTA of grid row y also takes the
// group y + gridDim.y (skinny_grid_rows).
template <int kTokenBlocks, int kItems, class Src, class Act>
__global__ __launch_bounds__(kW13Threads, kSkinnyW13CtasPerSm) void skinny_w13_act_kernel(
    WeightArgs weights, Act act, const half* __restrict__ x,
    half* __restrict__ inter_slots, const int* __restrict__ perm,
    const int* __restrict__ gids, const int* __restrict__ goff, int half_tiles,
    int K, int top_k, int groups) {
  constexpr int kTokens = 8 * kTokenBlocks;
  // The plane source carries one more value per ring entry; with the GeGLU epilogue and two token
  // blocks three groups in flight spill 40 bytes at 128 registers, two do not.
  constexpr int kRing = (std::is_same_v<Src, Nvfp4PlanesSrc> && Act::kGeglu && kTokenBlocks == 2)
                            ? kW13RingPlanesGeglu
                            : kW13Ring;
  __shared__ float red[kW13Split][2][32][kTokens + 1];

  const int tile = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int k_slice = tid >> 5;
  const int inter = half_tiles * 32;

  for (int item = 0; item < kItems; ++item) {
    // The tiles of one group are adjacent CTAs (x), as the strips of the W2 kernel: the input
    // rows of the group are read from L2 while they are fresh.
    const int group = blockIdx.y + item * gridDim.y;
    if (item > 0 && group >= groups) return;
    const int begin = __ldg(goff + group);
    const int count = __ldg(goff + group + 1) - begin;
    if (count <= 0) continue;
    const int expert = __ldg(gids + group);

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
      sk::mainloop<kW13Split, kRing>(src, x_row, K, k_slice, rows, lane, acc);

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
}

template <int kTokenBlocks, int kCtasPerSm, int kItems, class Src, class Epi>
__global__ __launch_bounds__(kW2Warps * 32, kCtasPerSm) void skinny_w2_kernel(
    WeightArgs weights, Epi epi, const half* __restrict__ inter_slots,
    half* __restrict__ ws_y, const int* __restrict__ perm,
    const int* __restrict__ gids, const int* __restrict__ goff, int n_tiles,
    int K, int strip_cols, int tile_offset, int strip_tiles, int groups) {
  constexpr int kTokens = 8 * kTokenBlocks;
  __shared__ __align__(16) half staged[kW2Warps][kTokens][kW2TileStride];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int local_tile = blockIdx.x * kW2Warps + warp;
  if (local_tile >= strip_tiles) return;

  for (int item = 0; item < kItems; ++item) {
    // The strips of one group are adjacent CTAs (x), so the activation rows of the group are
    // read from L2 while they are fresh; with the group in x they were re-read from DRAM
    // (10 % more DRAM traffic in this kernel at 128 tokens on GLM shapes, ncu).
    const int group = blockIdx.y + item * gridDim.y;
    if (item > 0 && group >= groups) return;
    const int begin = __ldg(goff + group);
    const int count = __ldg(goff + group + 1) - begin;
    if (count <= 0) continue;
    const int expert = __ldg(gids + group);

    Src src[1] = {Src(weights, expert, n_tiles, tile_offset + local_tile, 0, 0,
                      K, lane, true)};
    const float scale = epi.scale(expert);

    for (int base = 0; base < count; base += kTokens) {
      const int rows = min(kTokens, count - base);
      const int* slots = perm + begin + base;
      const half* x_row[kTokenBlocks];
      row_pointers(x_row, inter_slots, slots, rows, K, 1, lane);

      sk::Acc<1, kTokenBlocks> acc = {};
      sk::mainloop<1, kW2Ring>(src, x_row, K, 0, rows, lane, acc);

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
}

template <int kTokenBlocks, int kItems, bool IsGeglu, class Src>
OnecatStatus launch_w13_act(const OnecatMoeSkinnyNvfp4W13Desc& d,
                            const SkinnyDims& g, cudaStream_t stream) {
  const int half_tiles = g.inter_size >> 5;
  skinny_w13_act_kernel<kTokenBlocks, kItems, Src, Nvfp4Act<IsGeglu>>
      <<<dim3(half_tiles, skinny_grid_rows(g.groups, kItems)), kW13Threads, 0,
         stream>>>(
          WeightArgs{static_cast<const uint8_t*>(d.w13_qcodes),
                     static_cast<const uint8_t*>(d.w13_qscales)},
          Nvfp4Act<IsGeglu>{d.w13_gscales, d.w13_global_scale_host,
                            d.swiglu_limit},
          static_cast<const half*>(d.x), static_cast<half*>(d.inter_slots),
          d.perm, d.gids, d.goff, half_tiles, g.hidden_size, g.top_k, g.groups);
  return check_kernel_launch("skinny_w13_act_kernel(sm75)");
}

template <int kTokenBlocks, int kItems>
OnecatStatus launch_w13(const OnecatMoeSkinnyNvfp4W13Desc& d, const SkinnyDims& g,
                        int32_t activation, cudaStream_t stream) {
  const bool geglu = activation == ONECAT_MOE_ACT_GEGLU;
  if (d.scale_format == ONECAT_NVFP4_SCALES_S6_PLANES) {
    return geglu ? launch_w13_act<kTokenBlocks, kItems, true, Nvfp4PlanesSrc>(d, g, stream)
                 : launch_w13_act<kTokenBlocks, kItems, false, Nvfp4PlanesSrc>(d, g, stream);
  }
  return geglu ? launch_w13_act<kTokenBlocks, kItems, true, Nvfp4Src>(d, g, stream)
               : launch_w13_act<kTokenBlocks, kItems, false, Nvfp4Src>(d, g, stream);
}

struct W2Strip {
  const float* per_expert_scale;
  half* ws_y;
  int tile_offset;
  int tiles;
  int ctas() const { return (tiles + kW2Warps - 1) / kW2Warps; }
};

template <int kTokenBlocks, int kCtasPerSm, int kItems, class Src>
OnecatStatus launch_w2_src(const OnecatMoeSkinnyNvfp4W2Desc& d, const SkinnyDims& g,
                           const W2Strip& strip, cudaStream_t stream) {
  skinny_w2_kernel<kTokenBlocks, kCtasPerSm, kItems, Src, Nvfp4Epi>
      <<<dim3(strip.ctas(), skinny_grid_rows(g.groups, kItems)), kW2Warps * 32,
         0, stream>>>(
          WeightArgs{static_cast<const uint8_t*>(d.w2_qcodes),
                     static_cast<const uint8_t*>(d.w2_qscales)},
          Nvfp4Epi{d.w2_gscales, d.w2_global_scale_host, strip.per_expert_scale},
          static_cast<const half*>(d.inter_slots), strip.ws_y, d.perm, d.gids,
          d.goff, g.hidden_size >> 5, g.inter_size, strip.tiles * 32,
          strip.tile_offset, strip.tiles, g.groups);
  return check_kernel_launch("skinny_w2_kernel(sm75)");
}

template <int kTokenBlocks, int kCtasPerSm, int kItems>
OnecatStatus launch_w2(const OnecatMoeSkinnyNvfp4W2Desc& d, const SkinnyDims& g,
                       const W2Strip& strip, cudaStream_t stream) {
  return d.scale_format == ONECAT_NVFP4_SCALES_S6_PLANES
             ? launch_w2_src<kTokenBlocks, kCtasPerSm, kItems, Nvfp4PlanesSrc>(d, g, strip,
                                                                              stream)
             : launch_w2_src<kTokenBlocks, kCtasPerSm, kItems, Nvfp4Src>(d, g, strip, stream);
}

}  // namespace

OnecatStatus moe_nvfp4_skinny_w13_act(const OnecatMoeSkinnyNvfp4W13Desc& d,
                                      const SkinnyDims& g, int32_t activation,
                                      cudaStream_t stream) {
  int32_t sms = 0;
  if (const OnecatStatus st = current_sm_count(&sms); st != ONECAT_OK) return st;
  const SkinnyLaunch launch = skinny_w13_launch(g, sms);
  if (launch.token_blocks != 1) {
    return launch_w13<kSkinnyMaxTokenBlocks, 1>(d, g, activation, stream);
  }
  return launch.items_per_cta == 2 ? launch_w13<1, 2>(d, g, activation, stream)
                                   : launch_w13<1, 1>(d, g, activation, stream);
}

OnecatStatus moe_nvfp4_skinny_w2(const OnecatMoeSkinnyNvfp4W2Desc& d,
                                 const SkinnyDims& g,
                                 const float* per_expert_scale, half* ws_y,
                                 int tile_offset, int strip_tiles,
                                 cudaStream_t stream) {
  const W2Strip strip{per_expert_scale, ws_y, tile_offset, strip_tiles};
  int32_t sms = 0;
  if (const OnecatStatus st = current_sm_count(&sms); st != ONECAT_OK) return st;
  const SkinnyLaunch launch = skinny_w2_launch(g, strip.ctas(), sms);
  if (launch.token_blocks != 1) {
    return launch_w2<kSkinnyMaxTokenBlocks, kSkinnyW2CtasPerSmTwoBlocks, 1>(
        d, g, strip, stream);
  }
  if (launch.ctas_per_sm == kSkinnyW2CtasPerSmLean) {
    return launch_w2<1, kSkinnyW2CtasPerSmLean, 1>(d, g, strip, stream);
  }
  return launch.items_per_cta == 2
             ? launch_w2<1, kSkinnyW2CtasPerSm, 2>(d, g, strip, stream)
             : launch_w2<1, kSkinnyW2CtasPerSm, 1>(d, g, strip, stream);
}

}  // namespace onecat::sm75
