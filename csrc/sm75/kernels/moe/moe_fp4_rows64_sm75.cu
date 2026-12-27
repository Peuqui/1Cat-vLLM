// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) grouped NVFP4 MoE over 64-row expert tiles: W13 + gated
// activation and W2, for the QPN2 weight layout.
//
//   * Tensor cores: mma.sync.m16n8k8 + ldmatrix.
//   * Weights never touch shared memory. Every warp owns one 32-column weight
//     tile and all 64 rows; it streams the tile's codes from global memory (a
//     register ring, one group of 16 k per entry), brings them into the
//     m16n8k8 B fragment order with warp shuffles and dequantizes them in
//     registers, so each weight is read once per 64 tokens.
//   * One accumulator per output value, summed in ascending K like the 16-row
//     kernels of moe_fp4_prefill_sm75.cu: a row has the same bits whichever of
//     the two paths its chunk size selects.
//   * Only the activations (A) are staged in shared memory, in K=64 stages
//     with an XOR-swizzled layout (conflict-free stores and ldmatrix).
//
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "kernels/moe/moe_fp4_rows64_sm75.h"

#include "kernels/common/sm75_mma.cuh"
#include "kernels/gemm/nvfp4_common.cuh"
#include "kernels/moe/moe_gated_act_sm75.cuh"

#include <cuda_fp16.h>

namespace onecat::sm75::moe_detail {
namespace {

using onecat::sm70::fp8_e4m3_to_half2_pow7_dup;
using onecat::sm70::qpn2_lane_from_col;
using onecat::sm75::ceil_div;
using onecat::sm75::check_kernel_launch;
using onecat::sm75::ldmatrix_x4;
using onecat::sm75::mma_m16n8k8_f16_f32;
using onecat::sm75::smem_u32_addr;

constexpr int kRows = kRows64TileRows;
constexpr int kStageK = 64;                    // K per A stage
constexpr int kStageGroups = kStageK / 16;     // k16 groups per A stage
constexpr int kThreads = 256;
constexpr int kChunkHalves = 8;                // one 16-byte shared-memory chunk
constexpr int kTilesPerHalf = 4;               // W13: tiles of gate (and of up)
constexpr int kTilesPerCta = kThreads / 32;    // one 32-column tile per warp
constexpr int kW2Strip = kTilesPerCta * 32;    // W2 output columns per CTA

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

struct WeightArgs {
  const uint8_t* qcodes;
  const uint8_t* qscales;
};

__device__ __forceinline__ void load_a_fragment(
    uint32_t (&fa)[4], const half (&a)[kRows][kStageK], int row0, int group,
    int lane) {
  const int row = row0 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const uint4 r = ldmatrix_x4<false>(
      smem_u32_addr(&a[row][a_offset(row, group * 2 + (lane >> 4))]));
  fa[0] = r.x;
  fa[1] = r.y;
  fa[2] = r.z;
  fa[3] = r.w;
}

// Two E2M1 values (nibbles `n` and `n + 4` of `word`, selected by
// shift = 12 - 4 * n) as half2 times `sc7`.
__device__ __forceinline__ uint32_t e2m1_pair_scaled(uint32_t word, int shift,
                                                     half2 sc7) {
  const uint32_t u = word << shift;
  const uint32_t v = (u & 0x80008000u) | ((u >> 3) & 0x0E000E00u);
  const half2 r = __hmul2(*reinterpret_cast<const half2*>(&v), sc7);
  return *reinterpret_cast<const uint32_t*>(&r);
}

// Codes with nibble n = k 2t and nibble n + 4 = k 2t + 1 of column 8n + g, and
// the four FP8 scales of those columns (byte n), into the mma B fragment.
__device__ __forceinline__ void dequant_scaled(const uint2& q, uint32_t scale,
                                               BFrag& b) {
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(
        static_cast<uint8_t>(scale >> (8 * n)));
    b.v[n][0] = e2m1_pair_scaled(q.x, 12 - 4 * n, sc7);
    b.v[n][1] = e2m1_pair_scaled(q.y, 12 - 4 * n, sc7);
  }
}

// Weight loading. Lane (g = lane >> 2, t = lane & 3) loads the 16 k of column
// 8t + g and its scale; the four lanes of one g then exchange nibbles, so lane
// (g, t) ends up with k = 2t, 2t+1 of the columns 8n + g, n = 0..3.
struct Raw {
  uint2 q;
  uint32_t scale;
};

// QPN2 [tile, group, lane]: the nibbles of a word are k = 0,2,4,6,1,3,5,7.
struct Qpn2Src {
  const uint2* codes = nullptr;
  const uint8_t* scales = nullptr;

  __device__ Qpn2Src(const WeightArgs& w, int expert, int n_tiles, int tile,
                     int K, int lane, bool valid) {
    if (!valid) return;
    const size_t groups = static_cast<size_t>(K >> 4);
    const size_t tb = static_cast<size_t>(expert) * n_tiles + tile;
    const size_t off =
        tb * groups * 32 + qpn2_lane_from_col(8 * (lane & 3) + (lane >> 2));
    codes = reinterpret_cast<const uint2*>(w.qcodes) + off;
    scales = w.qscales + off;
  }

  __device__ bool active() const { return codes != nullptr; }

  __device__ Raw load(int group) const {
    return {__ldg(codes + static_cast<size_t>(group) * 32),
            __ldg(scales + static_cast<size_t>(group) * 32)};
  }

  // Warp-collective.
  __device__ void dequant(const Raw& raw, int lane, BFrag& b) const {
    const int shift = 4 * (lane & 3);
    uint2 q = make_uint2(0u, 0u);
    uint32_t scale = 0u;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int src = (lane & ~3) | n;
      const uint32_t x = __shfl_sync(0xffffffffu, raw.q.x, src);
      const uint32_t y = __shfl_sync(0xffffffffu, raw.q.y, src);
      q.x |= ((x >> shift) & 0x000F000Fu) << (4 * n);
      q.y |= ((y >> shift) & 0x000F000Fu) << (4 * n);
      scale |= __shfl_sync(0xffffffffu, raw.scale, src) << (8 * n);
    }
    dequant_scaled(q, scale, b);
  }
};

__device__ __forceinline__ float load_gscale(const float* gs, int e,
                                             float fallback) {
  return (gs != nullptr) ? __ldg(gs + e) : fallback;
}

template <bool IsGeglu>
struct Nvfp4Act {
  const float* gscales;
  float gscale_host;
  float swiglu_limit;
  __device__ float scale(int expert) const {
    return load_gscale(gscales, expert, gscale_host) * 128.0f;
  }
  __device__ float act(float g, float u) const {
    return apply_gated_act(g, u, swiglu_limit,
                           IsGeglu ? ONECAT_MOE_ACT_GEGLU
                                   : ONECAT_MOE_ACT_SWIGLU);
  }
  __device__ half2 pair(float s, float g0, float g1, float u0, float u1) const {
    return __floats2half2_rn(act(g0 * s, u0 * s), act(g1 * s, u1 * s));
  }
};

// Shared K loop of both kernels. Every warp accumulates 64 rows x 32 columns
// of its weight tile over all of K.
__device__ __forceinline__ void mainloop(
    ASmem& smem, const half* __restrict__ a_row_ptr, int a_row, int a_chunk0,
    int K, const Qpn2Src& src, int rows, int lane, float (&acc)[4][4][4]) {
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
  auto group_of = [&](int stage, int j) { return stage * kStageGroups + j; };
  auto load_b = [&](int group) {
    return (b_active && group < n_groups) ? src.load(group) : Raw{};
  };

  Raw ring[kStageGroups];
  load_a(0);
#pragma unroll
  for (int j = 0; j < kStageGroups; ++j) ring[j] = load_b(group_of(0, j));
  store_a(0);
  __syncthreads();

  for (int stage = 0; stage < n_stages; ++stage) {
    const int cur = stage & 1;
    const bool has_next = stage + 1 < n_stages;
    if (has_next) load_a(stage + 1);
    if (b_active) {
#pragma unroll
      for (int j = 0; j < kStageGroups; ++j) {
        if (group_of(stage, j) < n_groups) {
          BFrag b;
          src.dequant(ring[j], lane, b);
          ring[j] = load_b(group_of(stage + 1, j));
#pragma unroll
          for (int mblk = 0; mblk < 4; ++mblk) {
            if (mblk * 16 < rows) {
              uint32_t fa[4];
              load_a_fragment(fa, smem.a[cur], mblk * 16, j, lane);
#pragma unroll
              for (int n = 0; n < 4; ++n) {
                mma_m16n8k8_f16_f32(acc[mblk][n][0], acc[mblk][n][1],
                                    acc[mblk][n][2], acc[mblk][n][3], fa[0],
                                    fa[1], b.v[n][0]);
                mma_m16n8k8_f16_f32(acc[mblk][n][0], acc[mblk][n][1],
                                    acc[mblk][n][2], acc[mblk][n][3], fa[2],
                                    fa[3], b.v[n][1]);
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
  }
}

// W13 gate exchange: per (tile warp, 16-row block pair, n sub-tile) one float4
// per lane, laid out so each lane reads back what its partner warp wrote at the
// same fragment position.
using ExchangeBuffer = float4[kTilesPerHalf][2][4][32];  // 16,384 B

union StageOrExchange {
  ASmem stage;
  ExchangeBuffer exchange;
};

// W13 + gated activation. Warps 0..3 accumulate gate, warps 4..7 up of the same
// four 32-column tiles (128 intermediate columns per CTA).
template <class Act>
__global__ __launch_bounds__(kThreads, 2) void nvfp4_rows64_w13_sm75_kernel(
    WeightArgs weights, Act act, const half* __restrict__ x,
    half* __restrict__ act_sorted, const int32_t* __restrict__ perm,
    const MoeFp4TileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles, int N, int K, int top_k) {
  const int n_tiles = N >> 5;
  const int half_tiles = n_tiles >> 1;
  const int inter = N >> 1;
  const int n_y = (half_tiles + kTilesPerHalf - 1) / kTilesPerHalf;

  const int bid = static_cast<int>(blockIdx.x);
  const int t_idx = bid / n_y;
  if (t_idx >= *num_tiles) return;
  const int ny_idx = bid - t_idx * n_y;
  const MoeFp4TileDesc td = tiles[t_idx];
  const int rows = td.cnt;
  const int m_start = td.beg;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const bool is_up = wid >= kTilesPerHalf;
  const int tile_in_cta = wid & (kTilesPerHalf - 1);
  const int gate_tile = ny_idx * kTilesPerHalf + tile_in_cta;
  const bool valid = gate_tile < half_tiles;

  __shared__ __align__(16) StageOrExchange smem;

  const int a_row = tid >> 2;
  const int a_chunk0 = (tid & 3) * 2;
  const half* a_ptr =
      (a_row < rows)
          ? x + static_cast<size_t>(__ldg(perm + m_start + a_row) / top_k) * K
          : nullptr;
  const Qpn2Src src(weights, td.expert, n_tiles,
                gate_tile + (is_up ? half_tiles : 0), K, lane, valid);

  float acc[4][4][4] = {};
  mainloop(smem.stage, a_ptr, a_row, a_chunk0, K, src, rows, lane, acc);

  const float s = act.scale(td.expert);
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

// W2 (one 256-column output strip per CTA, no atomics).
__global__ __launch_bounds__(kThreads, 2) void nvfp4_rows64_w2_sm75_kernel(
    WeightArgs weights, const float* __restrict__ gscales, float gscale_host,
    const half* __restrict__ act_sorted, half* __restrict__ out_slots,
    const int32_t* __restrict__ perm,
    const MoeFp4TileDesc* __restrict__ tiles,
    const int32_t* __restrict__ num_tiles, int N, int K) {
  const int num_slices = (N + kW2Strip - 1) / kW2Strip;
  const int bid = static_cast<int>(blockIdx.x);
  const int t_idx = bid / num_slices;
  if (t_idx >= *num_tiles) return;
  const int n_blk = bid - t_idx * num_slices;
  const MoeFp4TileDesc td = tiles[t_idx];
  const int rows = td.cnt;
  const int m_start = td.beg;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int n_tiles = N >> 5;
  const int tile = n_blk * kTilesPerCta + wid;
  const bool valid = tile < n_tiles;

  __shared__ __align__(16) ASmem smem;

  const int a_row = tid >> 2;
  const int a_chunk0 = (tid & 3) * 2;
  const half* a_ptr =
      (a_row < rows) ? act_sorted + static_cast<size_t>(m_start + a_row) * K
                     : nullptr;
  const Qpn2Src src(weights, td.expert, n_tiles, tile, K, lane, valid);

  float acc[4][4][4] = {};
  mainloop(smem, a_ptr, a_row, a_chunk0, K, src, rows, lane, acc);
  if (!valid) return;

  // The expert weights and per_expert_scale are applied by the reduction.
  const float s = load_gscale(gscales, td.expert, gscale_host) * 128.0f;
  const int g = lane >> 2;
  const int t = lane & 3;
#pragma unroll
  for (int mblk = 0; mblk < 4; ++mblk) {
#pragma unroll
    for (int half_row = 0; half_row < 2; ++half_row) {
      const int row = mblk * 16 + g + half_row * 8;
      if (row >= rows) continue;
      half* const out_row =
          out_slots + static_cast<size_t>(__ldg(perm + m_start + row)) * N +
          tile * 32 + t * 2;
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const float(&c)[4] = acc[mblk][n];
        *reinterpret_cast<half2*>(out_row + n * 8) = __floats2half2_rn(
            c[half_row * 2] * s, c[half_row * 2 + 1] * s);
      }
    }
  }
}

WeightArgs weight_args(const void* codes, const void* scales) {
  return {static_cast<const uint8_t*>(codes),
          static_cast<const uint8_t*>(scales)};
}

template <bool IsGeglu>
void launch_w13(const OnecatMoeNvfp4GroupedDesc& d, dim3 grid, const half* x,
                half* act_sorted, const int32_t* perm,
                const MoeFp4TileDesc* tiles, const int32_t* num_tiles,
                cudaStream_t stream) {
  nvfp4_rows64_w13_sm75_kernel<Nvfp4Act<IsGeglu>>
      <<<grid, kThreads, 0, stream>>>(
          weight_args(d.w13_codes, d.w13_scales),
          Nvfp4Act<IsGeglu>{d.w13_gscales, d.w13_global_scale_host,
                            d.swiglu_limit},
          x, act_sorted, perm, tiles, num_tiles, 2 * d.intermediate_size,
          d.hidden_size, d.top_k);
}

}  // namespace

OnecatStatus launch_nvfp4_rows64_w13(const OnecatMoeNvfp4GroupedDesc& d,
                                     const half* x, half* act_sorted,
                                     const int32_t* perm,
                                     const MoeFp4TileDesc* tiles,
                                     const int32_t* num_tiles,
                                     int32_t max_tiles, cudaStream_t stream) {
  const int n_y = ceil_div(d.intermediate_size >> 5, kTilesPerHalf);
  const dim3 grid(static_cast<unsigned>(max_tiles) * n_y);
  const bool geglu = d.activation == ONECAT_MOE_ACT_GEGLU;
  geglu ? launch_w13<true>(d, grid, x, act_sorted, perm, tiles, num_tiles,
                           stream)
        : launch_w13<false>(d, grid, x, act_sorted, perm, tiles, num_tiles,
                            stream);
  return check_kernel_launch("moe_nvfp4_grouped_w13_rows64_sm75");
}

OnecatStatus launch_nvfp4_rows64_w2(const OnecatMoeNvfp4GroupedDesc& d,
                                    const half* act_sorted, half* out_slots,
                                    const int32_t* perm,
                                    const MoeFp4TileDesc* tiles,
                                    const int32_t* num_tiles, int32_t max_tiles,
                                    cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>(max_tiles) *
                  ceil_div(d.hidden_size, kW2Strip));
  nvfp4_rows64_w2_sm75_kernel<<<grid, kThreads, 0, stream>>>(
      weight_args(d.w2_codes, d.w2_scales), d.w2_gscales,
      d.w2_global_scale_host, act_sorted, out_slots, perm, tiles, num_tiles,
      d.hidden_size, d.intermediate_size);
  return check_kernel_launch("moe_nvfp4_grouped_w2_rows64_sm75");
}

}  // namespace onecat::sm75::moe_detail
