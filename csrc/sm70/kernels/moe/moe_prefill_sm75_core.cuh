// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) MoE prefill core shared by the FP8 block-128 and NVFP4
// grouped GEMM kernels: W13 + gated activation and W2 over 64-row expert tiles.
//
//   * Tensor cores: mma.sync.m16n8k8 (native on Turing) + ldmatrix.
//   * Weights never touch shared memory. Every warp owns one 32-column weight
//     tile and all 64 rows; it streams the tile's codes straight from global
//     memory (a register ring, one group of 16 k per entry), redistributes
//     them with warp shuffles into the m16n8k8 B fragment layout and
//     dequantizes in registers.
//   * Only the activations (A) are staged in shared memory, in K=64 stages
//     with an XOR-swizzled layout (conflict-free stores and ldmatrix).
//
// The weight format is a policy (`Src`), the activation / output scaling is a
// policy (`Act`, `Epi`); kernels and main loop are format independent.
//
//   struct Src {
//     struct Raw;                          // register-resident group payload
//     Src(const WeightArgs&, int expert, int n_tiles, int tile, int is_up,
//         int half_tiles, int K, int lane, bool valid);
//     bool active() const;                 // false: warp without weight tile
//     Raw load(int group) const;           // group = k16 index, in range
//     void dequant(const Raw&, int lane, int group, BFrag&) const;
//     void end_stage(int stage);           // after every K=64 stage
//   };
//   struct Act { float scale(int expert) const;
//                half2 pair(float s, float g0, float g1, float u0, float u1) const; };
//   struct Epi { float scale(int expert) const; };
//
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.
#pragma once

#include "../common/mma_sm75.cuh"
#include "skinny_moe_fp8_prefill_sm75.h"

#include <cuda_fp16.h>
#include <cstdint>

namespace onecat::sm75 {

namespace pf {

constexpr int kRows = kPrefillTileRows;
constexpr int kStageK = 64;                    // K per A stage
constexpr int kStageGroups = kStageK / 16;     // k16 groups per A stage
constexpr int kThreads = 256;
constexpr int kChunkHalves = 8;                // one 16-byte shared-memory chunk
constexpr int kTilesPerCta = 4;                // 32-column weight tiles per CTA row

struct WeightArgs {
  const uint8_t* qcodes;
  const uint8_t* qscales;
};

// Dense 128-byte A rows (eight 16-byte chunks); chunk c of row r is stored at
// c ^ (r & 7): ldmatrix (eight consecutive rows, one chunk) and the staging
// stores (two rows x four chunks per quarter warp) are both conflict-free.
struct ASmem {
  half a[2][kRows][kStageK];  // 16,384 B
};

__device__ __forceinline__ int a_offset(int row, int chunk) {
  return (chunk ^ (row & 7)) * kChunkHalves;
}

// B fragments of m16n8k8 (lane (g, t) holds k = 2t, 2t+1 of column g):
// [8-column sub-tile][k8 block] as half2 (k even, k odd).
struct BFrag {
  uint32_t v[4][2];
};

// Lane L of a 32-column weight tile holds column
//   ((L >> 2) & 3) * 8 + ((L & 16) ? 4 : 0) + (L & 3).
// The B fragment of column 8 * n + g therefore comes from lane
// qpn_source_lane(lane) + 4 * n.
__device__ __forceinline__ int qpn_source_lane(int lane) {
  const int g = lane >> 2;
  return 16 * (g >> 2) + (g & 3);
}

__device__ __forceinline__ void load_a_fragment(
    uint32_t (&fa)[4], const half (&a)[kRows][kStageK], int row0, int group,
    int lane) {
  const int row = row0 + (lane & 7) + ((lane >> 3) & 1) * 8;
  ldmatrix_x4(fa, &a[row][a_offset(row, group * 2 + (lane >> 4))]);
}

// Shared K loop of both kernels. Every warp accumulates 64 rows x 32 columns
// of one weight tile. With kSplitK = 2 the two warps sharing a tile take
// alternate halves of every K stage (their partial sums are added afterwards).
template <int kSplitK, class Src>
__device__ __forceinline__ void mainloop(
    ASmem& smem, const half* __restrict__ a_row_ptr, int a_row, int a_chunk0,
    int K, Src& src, int ksplit, int rows, int lane, float (&acc)[4][4][4]) {
  using Raw = typename Src::Raw;
  constexpr int kGroupsPerWarp = kStageGroups / kSplitK;
  const int n_groups = K >> 4;
  const int n_stages = (K + kStageK - 1) / kStageK;
  const bool b_active = src.active();

  uint4 a_reg[2];
  auto load_a = [&](int stage) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int col = stage * kStageK + (a_chunk0 + c) * kChunkHalves;
      a_reg[c] = (a_row_ptr != nullptr && col < K)
                     ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr + col))
                     : make_uint4(0, 0, 0, 0);
    }
  };
  auto store_a = [&](int buf) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      *reinterpret_cast<uint4*>(
          &smem.a[buf][a_row][a_offset(a_row, a_chunk0 + c)]) = a_reg[c];
    }
  };
  auto group_of = [&](int stage, int j) {
    return stage * kStageGroups + ksplit * kGroupsPerWarp + j;
  };
  auto load_b = [&](int group) {
    return (b_active && group < n_groups) ? src.load(group) : Raw{};
  };

  Raw ring[kGroupsPerWarp];
  load_a(0);
#pragma unroll
  for (int j = 0; j < kGroupsPerWarp; ++j) ring[j] = load_b(group_of(0, j));
  store_a(0);
  __syncthreads();

  for (int stage = 0; stage < n_stages; ++stage) {
    const int cur = stage & 1;
    const bool has_next = stage + 1 < n_stages;
    if (has_next) load_a(stage + 1);
    if (b_active) {
#pragma unroll
      for (int j = 0; j < kGroupsPerWarp; ++j) {
        if (group_of(stage, j) < n_groups) {
          const Raw q = ring[j];
          BFrag b;
          src.dequant(q, lane, group_of(stage, j), b);
          ring[j] = load_b(group_of(stage + 1, j));
          const int slot = ksplit * kGroupsPerWarp + j;
#pragma unroll
          for (int mblk = 0; mblk < 4; ++mblk) {
            if (mblk * 16 < rows) {
              uint32_t fa[4];
              load_a_fragment(fa, smem.a[cur], mblk * 16, slot, lane);
#pragma unroll
              for (int n = 0; n < 4; ++n) {
                mma_m16n8k8_f16_f32(acc[mblk][n], fa[0], fa[1], b.v[n][0]);
                mma_m16n8k8_f16_f32(acc[mblk][n], fa[2], fa[3], b.v[n][1]);
              }
            }
          }
        }
      }
    }
    if (has_next) {
      store_a(cur ^ 1);
      __syncthreads();
    }
    src.end_stage(stage);
  }
}

// Accumulator exchange buffer: per (tile warp, 16-row block pair, n sub-tile)
// one float4 per lane, laid out so each lane reads back what its partner warp
// wrote at the same fragment position.
using ExchangeBuffer = float4[4][2][4][32];  // 16,384 B

union StageOrExchange {
  ASmem stage;
  ExchangeBuffer exchange;
};

// ---------------------------------------------------------------------------
// W13 + gated activation. Warps 0..3 accumulate gate, warps 4..7 up of the same
// four 32-column tiles (128 intermediate columns per CTA).
// ---------------------------------------------------------------------------
template <class Src, class Act>
__global__ __launch_bounds__(kThreads, 2) void w13_act_kernel(
    WeightArgs weights, Act act, const half* __restrict__ x,
    half* __restrict__ act_sorted, const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ tile_exp, const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles, int N, int K) {
  const int n_tiles = N >> 5;
  const int half_tiles = n_tiles >> 1;
  const int inter = N >> 1;
  const int n_y = (half_tiles + kTilesPerCta - 1) / kTilesPerCta;

  const int bid = static_cast<int>(blockIdx.x);
  const int t_idx = bid / n_y;
  if (t_idx >= *num_tiles) return;
  const int ny_idx = bid - t_idx * n_y;
  const int rows = tile_count[t_idx];
  if (rows <= 0) return;
  const int expert = tile_exp[t_idx];
  const int m_start = tile_start[t_idx];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const bool is_up = wid >= kTilesPerCta;
  const int tile_in_cta = wid & (kTilesPerCta - 1);
  const int gate_tile = ny_idx * kTilesPerCta + tile_in_cta;
  const bool valid = gate_tile < half_tiles;

  __shared__ __align__(16) StageOrExchange smem;

  const int a_row = tid >> 2;
  const int a_chunk0 = (tid & 3) * 2;
  const half* a_ptr =
      (a_row < rows) ? x + static_cast<size_t>(sorted_tok[m_start + a_row]) * K
                     : nullptr;
  Src src(weights, expert, n_tiles, gate_tile, is_up ? 1 : 0, half_tiles, K,
          lane, valid);

  float acc[4][4][4] = {};
  mainloop<1>(smem.stage, a_ptr, a_row, a_chunk0, K, src, 0, rows, lane, acc);

  const float s = act.scale(expert);
  const int g = lane >> 2;
  const int t = lane & 3;
  half* const out_base = act_sorted + static_cast<size_t>(m_start) * inter +
                         gate_tile * 32 + t * 2;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    __syncthreads();
    if (!is_up) {
#pragma unroll
      for (int mm = 0; mm < 2; ++mm) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const float(&c)[4] = acc[pass * 2 + mm][n];
          smem.exchange[tile_in_cta][mm][n][lane] =
              make_float4(c[0], c[1], c[2], c[3]);
        }
      }
    }
    __syncthreads();
    if (is_up && valid) {
#pragma unroll
      for (int mm = 0; mm < 2; ++mm) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const float4 gate4 = smem.exchange[tile_in_cta][mm][n][lane];
          const float(&up)[4] = acc[pass * 2 + mm][n];
          const float gate[4] = {gate4.x, gate4.y, gate4.z, gate4.w};
#pragma unroll
          for (int half_row = 0; half_row < 2; ++half_row) {
            const int row = (pass * 2 + mm) * 16 + g + half_row * 8;
            if (row < rows) {
              *reinterpret_cast<half2*>(out_base +
                                        static_cast<size_t>(row) * inter +
                                        n * 8) =
                  act.pair(s, gate[half_row * 2], gate[half_row * 2 + 1],
                           up[half_row * 2], up[half_row * 2 + 1]);
            }
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// W2 (one 128-column output strip per CTA, no atomics). Warps w and w + 4
// share the weight tile of column tile w and split K between them.
// ---------------------------------------------------------------------------
template <class Src, class Epi>
__global__ __launch_bounds__(kThreads, 2) void w2_kernel(
    WeightArgs weights, Epi epi, const half* __restrict__ act_sorted,
    half* __restrict__ y_slots, const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles, int N, int K, int n_blk_base,
    int y_stride) {
  const int num_slices = (y_stride + 127) >> 7;
  const int bid = static_cast<int>(blockIdx.x);
  const int t_idx = bid / num_slices;
  if (t_idx >= *num_tiles) return;
  const int local_n_blk = bid - t_idx * num_slices;
  const int n_blk = n_blk_base + local_n_blk;
  const int rows = tile_count[t_idx];
  if (rows <= 0) return;
  const int expert = tile_exp[t_idx];
  const int m_start = tile_start[t_idx];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int n_tiles = N >> 5;
  const int tile_in_cta = wid & (kTilesPerCta - 1);
  const int ksplit = wid >> 2;
  const int tile = n_blk * kTilesPerCta + tile_in_cta;
  const bool valid = tile < n_tiles;

  __shared__ __align__(16) StageOrExchange smem;

  const int a_row = tid >> 2;
  const int a_chunk0 = (tid & 3) * 2;
  const half* a_ptr =
      (a_row < rows) ? act_sorted + static_cast<size_t>(m_start + a_row) * K
                     : nullptr;
  Src src(weights, expert, n_tiles, tile, 0, 0, K, lane, valid);

  float acc[4][4][4] = {};
  mainloop<2>(smem.stage, a_ptr, a_row, a_chunk0, K, src, ksplit, rows, lane,
              acc);

  const float s = epi.scale(expert);
  const int g = lane >> 2;
  const int t = lane & 3;
  half* const out_base = y_slots + static_cast<size_t>(m_start) * y_stride +
                         local_n_blk * 128 + tile_in_cta * 32 + t * 2;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    __syncthreads();
    if (ksplit == 1) {
#pragma unroll
      for (int mm = 0; mm < 2; ++mm) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const float(&c)[4] = acc[pass * 2 + mm][n];
          smem.exchange[tile_in_cta][mm][n][lane] =
              make_float4(c[0], c[1], c[2], c[3]);
        }
      }
    }
    __syncthreads();
    if (ksplit == 0 && valid) {
#pragma unroll
      for (int mm = 0; mm < 2; ++mm) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const float4 other = smem.exchange[tile_in_cta][mm][n][lane];
          const float(&c)[4] = acc[pass * 2 + mm][n];
          const float partner[4] = {other.x, other.y, other.z, other.w};
#pragma unroll
          for (int half_row = 0; half_row < 2; ++half_row) {
            const int row = (pass * 2 + mm) * 16 + g + half_row * 8;
            if (row < rows) {
              *reinterpret_cast<half2*>(out_base +
                                        static_cast<size_t>(row) * y_stride +
                                        n * 8) =
                  __floats2half2_rn(
                      (c[half_row * 2] + partner[half_row * 2]) * s,
                      (c[half_row * 2 + 1] + partner[half_row * 2 + 1]) * s);
            }
          }
        }
      }
    }
  }
}

}  // namespace pf
}  // namespace onecat::sm75
