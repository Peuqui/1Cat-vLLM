// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) FP8 block-128 MoE prefill: W13 + SwiGLU and W2 grouped GEMMs.
//
// Mathematically identical to skinny_moe_pf_w13_swiglu_kernel and
// skinny_moe_pf_w2_noatomic_kernel (skinny_moe_fp8.cu): 64-row expert tiles, four
// 32-column weight tiles per CTA, K staged in steps of 32 with a double buffer.
// Differences:
//   * Tensor cores: mma.sync.m16n8k8 (native on Turing) instead of m8n8k4.
//   * Weights are dequantized from the existing QPN8 pre-pack into shared memory
//     as a plain [n][k] matrix (the lane -> column map of the pre-pack is undone
//     while storing), so fragments come from ldmatrix.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "skinny_moe_fp8_prefill_sm75.h"

#include "../common/mma_sm75.cuh"
#include "skinny_moe_common.cuh"

namespace onecat::sm75 {
namespace {

using onecat::sm70::check_kernel_launch;
using onecat::sm70::skinny_moe_detail::apply_swiglu_limit;
using onecat::sm70::skinny_moe_detail::fp8x8_to_half2x4_scaled;

constexpr int kRows = 64;          // tokens per tile
constexpr int kStageK = 32;        // K per pipeline stage
constexpr int kChunkHalves = 8;    // one 16-byte smem chunk
constexpr int kThreads = 256;
constexpr int kBTiles = 4;         // 32-column weight tiles per CTA

// Staged tiles keep a dense 64-byte row (four 16-byte chunks per row, no
// padding). Chunk c of row r is stored at position c ^ swizzle(r), which makes
// both access patterns conflict-free:
//   * ldmatrix: the 8 rows of one 8x8 matrix are consecutive,
//   * weight stores: 8 lanes write rows {0..3, 8..11} (+ a multiple of 4)
//     of the pre-pack column map.
__device__ __forceinline__ int swizzle(int row) {
  return ((row >> 1) & 3) ^ (((row >> 3) & 1) << 1);
}
__device__ __forceinline__ int chunk_offset(int row, int chunk) {
  return (chunk ^ swizzle(row)) * kChunkHalves;
}

struct StageSmem {
  half a[2][kRows][kStageK];         // 8,192 B
  half b[2][kBTiles * 32][kStageK];  // 16,384 B
};

// Column of the 32-column weight tile that `lane` holds in the QPN8 pre-pack.
__device__ __forceinline__ int prepack_column(int lane) {
  return ((lane >> 2) & 3) * 8 + ((lane & 16) ? 4 : 0) + (lane & 3);
}

// Dequantizes this lane's 16 weights (k = 0..15 of one 16-wide group) and
// stores them as row (tile * 32 + column), halves [group * 16, group * 16 + 16).
__device__ __forceinline__ void store_weight_group(
    half (&b)[kBTiles * 32][kStageK], int tile, int group, int lane, uint4 q,
    half scale) {
  const half2 sc2 = __halves2half2(scale, scale);
  half2 d0[4], d1[4];
  fp8x8_to_half2x4_scaled(make_uint2(q.x, q.y), sc2, d0);
  fp8x8_to_half2x4_scaled(make_uint2(q.z, q.w), sc2, d1);
  const int row = tile * 32 + prepack_column(lane);
  *reinterpret_cast<uint4*>(&b[row][chunk_offset(row, group * 2)]) =
      *reinterpret_cast<const uint4*>(d0);
  *reinterpret_cast<uint4*>(&b[row][chunk_offset(row, group * 2 + 1)]) =
      *reinterpret_cast<const uint4*>(d1);
}

// One K stage: acc0/acc1 += A[16 rows of this warp][32] * B^T for the warp's
// two 32-column weight tiles (smem tiles 2 * wn and 2 * wn + 1).
__device__ __forceinline__ void mma_stage(const half (&a)[kRows][kStageK],
                                          const half (&b)[kBTiles * 32][kStageK],
                                          int m_off, int wn, int lane,
                                          float (&acc0)[4][4],
                                          float (&acc1)[4][4]) {
  uint32_t fa[2][4];
  const int a_row = m_off + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int a_chunk = lane >> 4;
  ldmatrix_x4(fa[0], &a[a_row][chunk_offset(a_row, a_chunk)]);
  ldmatrix_x4(fa[1], &a[a_row][chunk_offset(a_row, 2 + a_chunk)]);
#pragma unroll
  for (int ct = 0; ct < 2; ++ct) {
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      uint32_t fb[4];
      const int b_row = (wn * 2 + ct) * 32 + nt * 8 + (lane & 7);
      ldmatrix_x4(fb, &b[b_row][chunk_offset(b_row, lane >> 3)]);
      float(&acc)[4] = ct == 0 ? acc0[nt] : acc1[nt];
      mma_m16n8k8_f16_f32(acc, fa[0][0], fa[0][1], fb[0]);
      mma_m16n8k8_f16_f32(acc, fa[0][2], fa[0][3], fb[1]);
      mma_m16n8k8_f16_f32(acc, fa[1][0], fa[1][1], fb[2]);
      mma_m16n8k8_f16_f32(acc, fa[1][2], fa[1][3], fb[3]);
    }
  }
}

// Weight-staging state of one thread: tile (wid >> 1), 16-wide k group (wid & 1).
struct WeightStager {
  const uint4* codes;      // this lane's column, group 0 of the tile
  const half* scale_row;   // block-128 scale row of the tile
  int tile;
  int group;
  bool valid;
  uint4 q;
  half scale;

  __device__ __forceinline__ void load(int ks) {
    if (!valid) return;
    q = __ldg(codes + static_cast<size_t>(ks * 2 + group) * 32);
    if ((ks & 3) == 0) scale = __ldg(scale_row + (ks >> 2));
  }
  __device__ __forceinline__ void store(half (&b)[kBTiles * 32][kStageK],
                                        int lane) const {
    if (valid) store_weight_group(b, tile, group, lane, q, scale);
  }
};

// Common CTA state for both kernels.
struct CtaTile {
  int expert;
  int row_start;
  int rows;
};

__device__ __forceinline__ WeightStager make_stager(
    const uint8_t* qcodes, const uint8_t* qscales, int expert, int n_tiles,
    int n_blocks, int k_blocks, int k, int phys_tile, bool valid, int tile,
    int group, int lane) {
  WeightStager s;
  const int groups_k16 = k >> 4;
  const int pt = valid ? phys_tile : 0;
  s.codes = reinterpret_cast<const uint4*>(qcodes) +
            (static_cast<size_t>(expert) * n_tiles + pt) * groups_k16 * 32 + lane;
  s.scale_row = reinterpret_cast<const half*>(qscales) +
                (static_cast<size_t>(expert) * n_blocks + (pt >> 2)) * k_blocks;
  s.tile = tile;
  s.group = group;
  s.valid = valid;
  s.q = make_uint4(0, 0, 0, 0);
  s.scale = __float2half(0.f);
  return s;
}

// ---------------------------------------------------------------------------
// W13 + SwiGLU
// ---------------------------------------------------------------------------
union W13Smem {
  StageSmem stage;
  half out[kRows][72];  // 9,216 B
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
  const int n_y = (half_tiles + 1) >> 1;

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
  const int wm = wid >> 1;
  const int wn = wid & 1;
  const int m_off = wm * 16;
  const bool warp_active = ((ny_idx * 2 + wn) < half_tiles) && (m_off < rows);

  __shared__ __align__(16) W13Smem smem;

  const int a_r = tid >> 2;
  const int a_c = (tid & 3) * kChunkHalves;
  const half* a_ptr =
      (a_r < rows) ? (x + static_cast<size_t>(sorted_tok[m_start + a_r]) * K + a_c)
                   : nullptr;

  // Weight tiles of this CTA: 0/2 = gate, 1/3 = up of column tiles (2 * ny + wn).
  const int b_tile = wid >> 1;
  const int b_wn = b_tile >> 1;
  const int b_tg = ny_idx * 2 + b_wn;
  const bool b_valid = b_tg < half_tiles;
  WeightStager stage = make_stager(
      qcodes, qscales, expert, n_tiles, (N + 127) >> 7, (K + 127) >> 7, K,
      b_tg + (b_tile & 1) * half_tiles, b_valid, b_tile, wid & 1, lane);

  uint4 a_reg = a_ptr ? __ldg(reinterpret_cast<const uint4*>(a_ptr))
                      : make_uint4(0, 0, 0, 0);
  stage.load(0);
  *reinterpret_cast<uint4*>(&smem.stage.a[0][a_r][chunk_offset(a_r, tid & 3)]) =
      a_reg;
  stage.store(smem.stage.b[0], lane);
  __syncthreads();

  float acc_gate[4][4] = {};
  float acc_up[4][4] = {};
  const int n_ksteps = K >> 5;
  int cur = 0;
  for (int ks = 0; ks < n_ksteps; ++ks) {
    const int nxt = cur ^ 1;
    if (ks + 1 < n_ksteps) {
      a_reg = a_ptr ? __ldg(reinterpret_cast<const uint4*>(a_ptr + (ks + 1) * kStageK))
                    : make_uint4(0, 0, 0, 0);
      stage.load(ks + 1);
    }
    if (warp_active) {
      mma_stage(smem.stage.a[cur], smem.stage.b[cur], m_off, wn, lane, acc_gate,
                acc_up);
    }
    if (ks + 1 < n_ksteps) {
      *reinterpret_cast<uint4*>(
          &smem.stage.a[nxt][a_r][chunk_offset(a_r, tid & 3)]) = a_reg;
      stage.store(smem.stage.b[nxt], lane);
      __syncthreads();
      cur = nxt;
    }
  }

  __syncthreads();
  if (warp_active) {
    const int g = lane >> 2;
    const int t = lane & 3;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
      for (int half_row = 0; half_row < 2; ++half_row) {
        const int row = m_off + g + half_row * 8;
        if (row < rows) {
          float gate0 = acc_gate[nt][half_row * 2];
          float gate1 = acc_gate[nt][half_row * 2 + 1];
          float up0 = acc_up[nt][half_row * 2];
          float up1 = acc_up[nt][half_row * 2 + 1];
          apply_swiglu_limit(gate0, up0, swiglu_limit);
          apply_swiglu_limit(gate1, up1, swiglu_limit);
          *reinterpret_cast<half2*>(&smem.out[row][wn * 32 + nt * 8 + t * 2]) =
              __floats2half2_rn((gate0 / (1.f + __expf(-gate0))) * up0,
                                (gate1 / (1.f + __expf(-gate1))) * up1);
        }
      }
    }
  }
  __syncthreads();

  const int base_col = ny_idx * 64;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int vid = tid + i * kThreads;
    const int orow = vid >> 3;
    const int ocol8 = (vid & 7) * 8;
    if (orow < rows && base_col + ocol8 < inter) {
      *reinterpret_cast<uint4*>(act_sorted +
                                static_cast<size_t>(m_start + orow) * inter +
                                base_col + ocol8) =
          *reinterpret_cast<const uint4*>(&smem.out[orow][ocol8]);
    }
  }
}

// ---------------------------------------------------------------------------
// W2 (one 128-column output strip per CTA, no atomics)
// ---------------------------------------------------------------------------
union W2Smem {
  StageSmem stage;
  half out[kRows][136];  // 17,408 B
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
  const int wm = wid >> 1;
  const int wn = wid & 1;
  const int n_tiles = N >> 5;
  const int m_off = wm * 16;
  const bool active0 = ((n_blk * 4 + wn * 2) < n_tiles) && (m_off < rows);
  const bool active1 = ((n_blk * 4 + wn * 2 + 1) < n_tiles) && (m_off < rows);

  __shared__ __align__(16) W2Smem smem;

  const int a_r = tid >> 2;
  const int a_c = (tid & 3) * kChunkHalves;
  const half* a_ptr =
      (a_r < rows) ? (act_sorted + static_cast<size_t>(m_start + a_r) * K + a_c)
                   : nullptr;

  const int b_tile = wid >> 1;
  const int b_tn = n_blk * 4 + b_tile;
  WeightStager stage = make_stager(
      qcodes, qscales, expert, n_tiles, (N + 127) >> 7, (K + 127) >> 7, K, b_tn,
      b_tn < n_tiles, b_tile, wid & 1, lane);

  uint4 a_reg = a_ptr ? __ldg(reinterpret_cast<const uint4*>(a_ptr))
                      : make_uint4(0, 0, 0, 0);
  stage.load(0);
  *reinterpret_cast<uint4*>(&smem.stage.a[0][a_r][chunk_offset(a_r, tid & 3)]) =
      a_reg;
  stage.store(smem.stage.b[0], lane);
  __syncthreads();

  float acc0[4][4] = {};
  float acc1[4][4] = {};
  const int n_ksteps = K >> 5;
  int cur = 0;
  for (int ks = 0; ks < n_ksteps; ++ks) {
    const int nxt = cur ^ 1;
    if (ks + 1 < n_ksteps) {
      a_reg = a_ptr ? __ldg(reinterpret_cast<const uint4*>(a_ptr + (ks + 1) * kStageK))
                    : make_uint4(0, 0, 0, 0);
      stage.load(ks + 1);
    }
    if (active0 || active1) {
      mma_stage(smem.stage.a[cur], smem.stage.b[cur], m_off, wn, lane, acc0, acc1);
    }
    if (ks + 1 < n_ksteps) {
      *reinterpret_cast<uint4*>(
          &smem.stage.a[nxt][a_r][chunk_offset(a_r, tid & 3)]) = a_reg;
      stage.store(smem.stage.b[nxt], lane);
      __syncthreads();
      cur = nxt;
    }
  }

  __syncthreads();
  const int g = lane >> 2;
  const int t = lane & 3;
#pragma unroll
  for (int ct = 0; ct < 2; ++ct) {
    if (!(ct == 0 ? active0 : active1)) continue;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
      for (int half_row = 0; half_row < 2; ++half_row) {
        const int row = m_off + g + half_row * 8;
        if (row < rows) {
          const float(&acc)[4] = ct == 0 ? acc0[nt] : acc1[nt];
          *reinterpret_cast<half2*>(
              &smem.out[row][(wn * 2 + ct) * 32 + nt * 8 + t * 2]) =
              __floats2half2_rn(acc[half_row * 2], acc[half_row * 2 + 1]);
        }
      }
    }
  }
  __syncthreads();

  const int base_col = n_blk * 128;
  const int y_base_col = local_n_blk * 128;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int vid = tid + i * kThreads;
    const int orow = vid >> 4;
    const int ocol8 = (vid & 15) * 8;
    if (orow < rows && base_col + ocol8 < N) {
      *reinterpret_cast<uint4*>(y_slots +
                                static_cast<size_t>(m_start + orow) * y_stride +
                                y_base_col + ocol8) =
          *reinterpret_cast<const uint4*>(&smem.out[orow][ocol8]);
    }
  }
}

}  // namespace

OnecatStatus moe_fp8_prefill_w13_swiglu(
    const uint8_t* w13_qcodes, const uint8_t* w13_scales_f16, const half* x,
    half* act_sorted, const int32_t* sorted_tok, const MoeFp8TileSchedule& plan,
    int n13, int hidden_size, float swiglu_limit, cudaStream_t stream) {
  const int w13_ny = (((n13 >> 1) >> 5) + 1) / 2;
  const dim3 grid(static_cast<unsigned>(plan.max_tiles) *
                  static_cast<unsigned>(w13_ny));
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
