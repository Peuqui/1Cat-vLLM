// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) FP8 block-128 MoE prefill: W13 + SwiGLU and W2 grouped GEMMs.
//
// Mathematically identical to skinny_moe_pf_w13_swiglu_kernel and
// skinny_moe_pf_w2_noatomic_kernel (skinny_moe_fp8.cu): 64-row expert tiles over
// the existing QPN8 weight pre-pack. Differences:
//   * Tensor cores: mma.sync.m16n8k8 (native on Turing) instead of m8n8k4.
//   * Weights never touch shared memory. Every warp owns one 32-column weight
//     tile and all 64 rows; it streams the tile's QPN8 codes straight from
//     global memory (one 16-byte load per lane and k16 group, kept in a
//     register ring), redistributes them with warp shuffles into the m16n8k8 B
//     fragment layout and dequantizes in registers.
//   * Only the activations (A) are staged in shared memory, in K=64 stages
//     with an XOR-swizzled layout (conflict-free stores and ldmatrix).
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "skinny_moe_fp8_prefill_sm75.h"

#include "../common/mma_sm75.cuh"
#include "skinny_moe_common.cuh"

namespace onecat::sm75 {
namespace {

using onecat::sm70::check_kernel_launch;
using onecat::sm70::skinny_moe_detail::apply_swiglu_limit;

constexpr int kRows = 64;                      // tokens per tile
constexpr int kStageK = 64;                    // K per A stage
constexpr int kStageGroups = kStageK / 16;     // k16 groups per A stage
constexpr int kThreads = 256;
constexpr int kChunkHalves = 8;                // one 16-byte shared-memory chunk
constexpr int kTilesPerCta = 4;                // 32-column weight tiles per CTA row

// Dense 128-byte A rows (eight 16-byte chunks); chunk c of row r is stored at
// c ^ (r & 7): ldmatrix (eight consecutive rows, one chunk) and the staging
// stores (two rows x four chunks per quarter warp) are both conflict-free.
struct ASmem {
  half a[2][kRows][kStageK];  // 16,384 B
};

__device__ __forceinline__ int a_offset(int row, int chunk) {
  return (chunk ^ (row & 7)) * kChunkHalves;
}

// Lane `lane` of a QPN8 tile holds column
//   ((lane >> 2) & 3) * 8 + ((lane & 16) ? 4 : 0) + (lane & 3)
// of the 32-column tile, 16 k values in a 16-byte vector whose bytes are
// interleaved: x = k 0,2,4,6  y = k 1,3,5,7  z = k 8,10,12,14  w = k 9,11,13,15.
// B fragments of m16n8k8 (lane (g, t) holds k = 2t, 2t+1 of column g) are
// therefore byte t of x/y (k block 0) and z/w (k block 1) of the lane that
// holds column 8 * n + g.
struct BFrag {
  uint32_t v[4][2];  // [8-column sub-tile][k8 block] as half2 (k even, k odd)
};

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

__device__ __forceinline__ void shuffle_dequant(uint4 q, half2 scale, int lane,
                                                BFrag& b) {
  const int g = lane >> 2;
  const int t = lane & 3;
  const int src_base = 16 * (g >> 2) + (g & 3);
  const uint32_t select = static_cast<uint32_t>(t | (t << 4) | ((4 + t) << 8) |
                                                ((4 + t) << 12));
#pragma unroll
  for (int n = 0; n < 4; ++n) {
    const int src = src_base + 4 * n;
    const uint32_t sx = __shfl_sync(0xffffffffu, q.x, src);
    const uint32_t sy = __shfl_sync(0xffffffffu, q.y, src);
    const uint32_t sz = __shfl_sync(0xffffffffu, q.z, src);
    const uint32_t sw = __shfl_sync(0xffffffffu, q.w, src);
    b.v[n][0] = scale_half2(fp8_pair_to_half2_bits(__byte_perm(sx, sy, select)),
                            scale);
    b.v[n][1] = scale_half2(fp8_pair_to_half2_bits(__byte_perm(sz, sw, select)),
                            scale);
  }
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
template <int kSplitK>
__device__ __forceinline__ void mainloop(
    ASmem& smem, const half* __restrict__ a_row_ptr, int a_row, int a_chunk0,
    int K, const uint4* __restrict__ codes, const half* __restrict__ scale_row,
    int k_blocks, int ksplit, int rows, int lane, float (&acc)[4][4][4]) {
  constexpr int kGroupsPerWarp = kStageGroups / kSplitK;
  const int n_groups = K >> 4;
  const int n_stages = (K + kStageK - 1) / kStageK;
  const bool b_active = codes != nullptr;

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
    return (b_active && group < n_groups)
               ? __ldg(codes + static_cast<size_t>(group) * 32)
               : make_uint4(0, 0, 0, 0);
  };
  auto load_scale = [&](int block) {
    return (b_active && block < k_blocks) ? __ldg(scale_row + block)
                                          : __float2half(0.f);
  };

  uint4 ring[kGroupsPerWarp];
  load_a(0);
#pragma unroll
  for (int j = 0; j < kGroupsPerWarp; ++j) ring[j] = load_b(group_of(0, j));
  half scale_cur = load_scale(0);
  half scale_next = load_scale(1);
  store_a(0);
  __syncthreads();

  for (int stage = 0; stage < n_stages; ++stage) {
    const int cur = stage & 1;
    const bool has_next = stage + 1 < n_stages;
    if (has_next) load_a(stage + 1);
    if (b_active) {
      const half2 scale = __halves2half2(scale_cur, scale_cur);
#pragma unroll
      for (int j = 0; j < kGroupsPerWarp; ++j) {
        if (group_of(stage, j) < n_groups) {
          const uint4 q = ring[j];
          ring[j] = load_b(group_of(stage + 1, j));
          BFrag b;
          shuffle_dequant(q, scale, lane, b);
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
    if (stage & 1) {
      scale_cur = scale_next;
      scale_next = load_scale((stage >> 1) + 2);
    }
  }
}

// Weight-tile addressing shared by both kernels. `tile` is the physical
// 32-column tile of the expert, or -1 for a warp without work.
struct WeightTile {
  const uint4* codes;
  const half* scale_row;
};

__device__ __forceinline__ WeightTile weight_tile(
    const uint8_t* qcodes, const uint8_t* qscales, int expert, int n_tiles,
    int n_blocks, int K, int tile, int lane) {
  WeightTile w{nullptr, nullptr};
  if (tile >= 0) {
    const int k_blocks = (K + 127) >> 7;
    w.codes = reinterpret_cast<const uint4*>(qcodes) +
              (static_cast<size_t>(expert) * n_tiles + tile) * (K >> 4) * 32 +
              lane;
    w.scale_row = reinterpret_cast<const half*>(qscales) +
                  (static_cast<size_t>(expert) * n_blocks + (tile >> 2)) *
                      k_blocks;
  }
  return w;
}

// Accumulator exchange buffer: per (tile warp, 16-row block pair, n sub-tile)
// one float4 per lane, laid out so each lane reads back what its partner warp
// wrote at the same fragment position.
using ExchangeBuffer = float4[4][2][4][32];  // 16,384 B

// ---------------------------------------------------------------------------
// W13 + SwiGLU. Warps 0..3 accumulate gate, warps 4..7 up of the same four
// 32-column tiles (128 intermediate columns per CTA).
// ---------------------------------------------------------------------------
union W13Smem {
  ASmem stage;
  ExchangeBuffer exchange;
};

__global__ __launch_bounds__(kThreads, 2) void moe_fp8_prefill_w13_swiglu_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const half* __restrict__ x, half* __restrict__ act_sorted,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles, int N, int K, float swiglu_limit) {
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

  __shared__ __align__(16) W13Smem smem;

  const int a_row = tid >> 2;
  const int a_chunk0 = (tid & 3) * 2;
  const half* a_ptr =
      (a_row < rows) ? x + static_cast<size_t>(sorted_tok[m_start + a_row]) * K
                     : nullptr;
  const WeightTile w = weight_tile(
      qcodes, qscales, expert, n_tiles, (N + 127) >> 7, K,
      valid ? gate_tile + (is_up ? half_tiles : 0) : -1, lane);

  float acc[4][4][4] = {};
  mainloop<1>(smem.stage, a_ptr, a_row, a_chunk0, K, w.codes, w.scale_row,
              (K + 127) >> 7, 0, rows, lane, acc);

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
              float gate0 = gate[half_row * 2];
              float gate1 = gate[half_row * 2 + 1];
              float up0 = up[half_row * 2];
              float up1 = up[half_row * 2 + 1];
              apply_swiglu_limit(gate0, up0, swiglu_limit);
              apply_swiglu_limit(gate1, up1, swiglu_limit);
              *reinterpret_cast<half2*>(out_base +
                                        static_cast<size_t>(row) * inter +
                                        n * 8) =
                  __floats2half2_rn((gate0 / (1.f + __expf(-gate0))) * up0,
                                    (gate1 / (1.f + __expf(-gate1))) * up1);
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
union W2Smem {
  ASmem stage;
  ExchangeBuffer exchange;
};

__global__ __launch_bounds__(kThreads, 2) void moe_fp8_prefill_w2_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const half* __restrict__ act_sorted, half* __restrict__ y_slots,
    const int32_t* __restrict__ tile_exp, const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count, const int32_t* __restrict__ num_tiles,
    int N, int K, int n_blk_base, int y_stride) {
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

  __shared__ __align__(16) W2Smem smem;

  const int a_row = tid >> 2;
  const int a_chunk0 = (tid & 3) * 2;
  const half* a_ptr =
      (a_row < rows) ? act_sorted + static_cast<size_t>(m_start + a_row) * K
                     : nullptr;
  const WeightTile w = weight_tile(qcodes, qscales, expert, n_tiles,
                                   (N + 127) >> 7, K, valid ? tile : -1, lane);

  float acc[4][4][4] = {};
  mainloop<2>(smem.stage, a_ptr, a_row, a_chunk0, K, w.codes, w.scale_row,
              (K + 127) >> 7, ksplit, rows, lane, acc);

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
                  __floats2half2_rn(c[half_row * 2] + partner[half_row * 2],
                                    c[half_row * 2 + 1] +
                                        partner[half_row * 2 + 1]);
            }
          }
        }
      }
    }
  }
}

}  // namespace

OnecatStatus moe_fp8_prefill_w13_swiglu(
    const uint8_t* w13_qcodes, const uint8_t* w13_scales_f16, const half* x,
    half* act_sorted, const int32_t* sorted_tok, const MoeFp8TileSchedule& plan,
    int n13, int hidden_size, float swiglu_limit, cudaStream_t stream) {
  const int half_tiles = (n13 >> 1) >> 5;
  const int n_y = (half_tiles + kTilesPerCta - 1) / kTilesPerCta;
  const dim3 grid(static_cast<unsigned>(plan.max_tiles) *
                  static_cast<unsigned>(n_y));
  moe_fp8_prefill_w13_swiglu_kernel<<<grid, kThreads, 0, stream>>>(
      w13_qcodes, w13_scales_f16, x, act_sorted, sorted_tok, plan.tile_exp,
      plan.tile_start, plan.tile_count, plan.num_tiles, n13, hidden_size,
      swiglu_limit);
  return check_kernel_launch("moe_fp8_prefill_w13_swiglu_kernel(sm75)");
}

OnecatStatus moe_fp8_prefill_w2(
    const uint8_t* w2_qcodes, const uint8_t* w2_scales_f16,
    const half* act_sorted, half* y_slots, const MoeFp8TileSchedule& plan,
    int hidden_size, int inter_size, int n_blk_base, int y_stride,
    cudaStream_t stream) {
  const int slices = (y_stride + 127) >> 7;
  const dim3 grid(static_cast<unsigned>(plan.max_tiles) *
                  static_cast<unsigned>(slices));
  moe_fp8_prefill_w2_kernel<<<grid, kThreads, 0, stream>>>(
      w2_qcodes, w2_scales_f16, act_sorted, y_slots, plan.tile_exp,
      plan.tile_start, plan.tile_count, plan.num_tiles, hidden_size, inter_size,
      n_blk_base, y_stride);
  return check_kernel_launch("moe_fp8_prefill_w2_kernel(sm75)");
}

}  // namespace onecat::sm75
