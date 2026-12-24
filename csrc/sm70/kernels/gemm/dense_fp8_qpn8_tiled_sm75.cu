// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) tiled dense FP8-QPN8 GEMM, the counterpart of
// dense_tiled_hmma_sm70_kernel<Fp8Qpn8Tag>.
//
// Staging is the Volta kernel's: BN = 128 (four 32-column QPN8 tiles), BK = 64 (two 32-halves),
// A tile and dequantised B tile in swizzled shared memory, B through TileBLoader<Fp8Qpn8Tag>. The
// products change: every warp owns 32 tokens x 32 columns (one weight tile) and runs mma.m16n8k8
// with A (activations) and B (weights) fragments from ldmatrix instead of the emulated m8n8k4. A CTA
// has two groups of four warps (64 tokens x 128 columns); warps whose m16 token blocks lie beyond M
// skip the products. fp8_qpn8_tile_takes picks the GEMMs this kernel takes.
//
// The fp32 accumulation inside mma.m16n8k8 truncates, so over a long K its error would grow beyond
// the Volta kernel's: every k step (64 K) runs into zeroed partial sums, which are added to the
// accumulators with rounded fp32 adds.
//
// Epilogues (the Volta tile's set, same arithmetic on the FP32 accumulators):
//   kEpiMultiOut         half2 stores into 1..4 outputs (also a single output)
//   kEpiSiluMul          fused gate+up: the gate and the up warp of a CTA swap half of their scaled
//                        accumulators through shared memory, each stages silu(g) * u of half the rows,
//                        and all threads store the staged tile in 16-byte pieces (+ K16 twin)
//   kEpiDirectPush       output staged in shared memory, coalesced 16-byte stores + volatile pushes
//   kEpiWritePartials(Silu)  FP32 split-K partials for the shared reduce kernel
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "dense_fp8_qpn8_tiled_sm75.h"

#include "../common/mma_sm75.cuh"
#include "runtime/internal.hpp"

namespace onecat::sm75 {
namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::dense_detail::dp_escape_u4;
using onecat::sm70::dense_detail::kEpiDirectPush;
using onecat::sm70::dense_detail::kEpiMultiOut;
using onecat::sm70::dense_detail::kEpiSiluMul;
using onecat::sm70::dense_detail::kEpiWritePartials;
using onecat::sm70::dense_detail::kEpiWritePartialsSilu;
using onecat::sm70::dense_detail::launch_dense_splitk_reduce;
using onecat::sm70::dense_detail::MultiOutPod;
using onecat::sm70::dense_detail::MultiWeightPod;
using onecat::sm70::dense_detail::ResolvedWeightTile;
using onecat::sm70::dense_detail::resolve_out_tile;
using onecat::sm70::dense_detail::resolve_weight_tile;
using onecat::sm70::dense_detail::swiz32;
using onecat::sm70::dense_detail::TileBLoader;
using onecat::sm70::nvfp4_detail::DirectPushMailbox;
using onecat::sm70::nvfp4_detail::dp_ld_cv_u32;
using onecat::sm70::nvfp4_detail::dp_st_vol_v4;
using onecat::sm70::nvfp4_detail::k16_half_index;
using onecat::sm70::silu_f32;
namespace wload = onecat::sm70::wload;
using Loader = TileBLoader<wload::Fp8Qpn8Tag>;

constexpr int kLoaderThreads = 256;  // thread count TileBLoader is laid out for
// The kernel's `tid < kLoaderThreads` and `wr < kRowGroups` checks are always true for this launch.
// They stay because nvcc 12.8.93 generates faster code with them: without them an earlier version of
// this kernel was 3.3 % (std), 3.4 % (silu) and 1.4 % (push2) slower in the geometric mean of 1044
// GEMMs on a Quadro RTX 8000.
constexpr int kOutPad = 8;           // halves of padding per staged output row (bank conflicts)
constexpr int kMB = 2;               // m16 token blocks per warp

constexpr int kRowGroups = 2;        // groups of four warps along the tokens
constexpr int kTokens = 16 * kMB * kRowGroups;  // tokens per CTA
static_assert(kTokens == kFp8TileTokens);

// SM count of the current device (the public entry has made the stream's device current).
OnecatStatus current_sm_count(const char* who, int32_t* sms) {
  int device = 0;
  const OnecatStatus dev_status = onecat::detail::check_cuda(cudaGetDevice(&device), who);
  if (dev_status != ONECAT_OK) return dev_status;
  return onecat::detail::device_sm_count(device, sms);
}

constexpr bool is_silu_epi(int epi) { return epi == kEpiSiluMul || epi == kEpiWritePartialsSilu; }
constexpr bool is_partials_epi(int epi) {
  return epi == kEpiWritePartials || epi == kEpiWritePartialsSilu;
}

// Shared memory of one CTA. The tile buffers are dead after the last k step, so the epilogue stages
// (output rows, swapped accumulators) reuse them.
union SmemBuf {
  struct {
    alignas(16) half sA[2][kTokens][32];
    alignas(16) half sB[2][128][32];
  } tile;
  // DirectPush: the CTA's output tile, rows padded against bank conflicts of the half2 staging.
  alignas(16) half sOut[kTokens][128 + kOutPad];
  struct {
    // [row group][weight tile][m16 block x 8-column tile x column x lane] of FP32: the rows a warp
    // hands to its gate/up partner.
    alignas(16) float sSwap[kRowGroups][4][kMB * 4 * 2 * 32];
    // The CTA's fused output tile, rows padded like sOut.
    alignas(16) half sFused[kTokens][64 + kOutPad];
  } silu;
};

template <int kEpi, int kPushWorld>
__global__ __launch_bounds__(kLoaderThreads, kFp8TileCtasPerSm) void
fp8_qpn8_tiled_sm75_kernel(const half* __restrict__ a_fp16, MultiWeightPod mw, MultiOutPod mo,
                       float* __restrict__ partials, half* __restrict__ out_k16,
                       DirectPushMailbox mb, int32_t m, int32_t n_out, int32_t k,
                       int32_t split_k) {
  constexpr int kThreads = kLoaderThreads;
  constexpr int kAStep = kThreads / 8;          // activation rows staged per round
  constexpr int kARounds = kTokens / kAStep;
  constexpr bool kSilu = is_silu_epi(kEpi);
  constexpr bool kPartials = is_partials_epi(kEpi);

  __shared__ SmemBuf smem;
  __shared__ uint32_t s_dp_slot;
  __shared__ float s_epi_sc[4];
  __shared__ uint8_t s_epi_valid[4];
  __shared__ half* s_out_ptr[4];
  __shared__ int32_t s_out_stride[4];
  __shared__ int32_t s_out_col0[4];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t bx = static_cast<int32_t>(blockIdx.x);

  // Global column of weight tile `wt` (0..3) of this CTA; -1 past the end. A fused gate+up CTA covers
  // 64 output columns: tiles 0 and 2 are gate columns, tiles 1 and 3 the matching up columns.
  auto tile_global_col = [&](int32_t wt) -> int32_t {
    if constexpr (kSilu) {
      const int32_t half_col = bx * 64 + (wt >> 1) * 32;
      if (half_col >= n_out) return -1;
      return (wt & 1) ? (n_out + half_col) : half_col;
    } else {
      return bx * 128 + wt * 32;
    }
  };

  // k range of this CTA (split-K slices of the 64-wide steps; the whole range otherwise).
  int32_t k64_begin = 0;
  int32_t num_k64 = k >> 6;
  if constexpr (kPartials) {
    const int32_t total_k64 = k >> 6;
    const int32_t kz = static_cast<int32_t>(blockIdx.z);
    k64_begin = (kz * total_k64) / split_k;
    num_k64 = (((kz + 1) * total_k64) / split_k) - k64_begin;
  }

  Loader b_loader;
  if (tid < 4) {
    const ResolvedWeightTile wt = resolve_weight_tile(mw, tile_global_col(tid));
    s_epi_sc[tid] = Loader::epilogue_scale(wt.global_scale);
    s_epi_valid[tid] = wt.valid ? 1u : 0u;
    if constexpr (kEpi == kEpiMultiOut) {
      half* dp = nullptr;
      int32_t ds = 0, dc = 0;
      resolve_out_tile(mo, tile_global_col(tid), dp, ds, dc);
      s_out_ptr[tid] = dp;
      s_out_stride[tid] = ds;
      s_out_col0[tid] = dc;
    }
  }
  if constexpr (kEpi == kEpiDirectPush) {
    if (tid == 0) s_dp_slot = (dp_ld_cv_u32(mb.push_gen) + 1u) & 1u;
  }
  if (tid < kLoaderThreads) {
    const int32_t w0 = tid >> 5;
    const ResolvedWeightTile wt_b = resolve_weight_tile(mw, tile_global_col(w0 >> 1));
    b_loader.init(wt_b, w0 >> 1, w0 & 1, tid & 31, k, k64_begin, mw.block_n, mw.block_k,
                  mw.zp_mode);
  }

  // A rows this thread stages: tid / 8 + r * kAStep, 16-byte chunk tid % 8.
  const int32_t k_u4 = k >> 3;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * kTokens;
  const int32_t ar0 = tid >> 3;
  const uint4* ap = reinterpret_cast<const uint4*>(a_fp16) +
                    static_cast<size_t>(m_base + ar0) * k_u4 + (tid & 7) +
                    static_cast<size_t>(k64_begin) * 8u;
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const int32_t xc = tid & 7;
  const int32_t kh_a = xc >> 2;
  const int32_t k8_a = xc & 3;
#pragma unroll
  for (int r = 0; r < kARounds; ++r) {
    const int32_t row = ar0 + r * kAStep;
    const uint4 av = ((m_base + row) < m) ? __ldg(ap + r * kAStep * k_u4) : z4;
    *reinterpret_cast<uint4*>(&smem.tile.sA[kh_a][row][(k8_a ^ swiz32(row)) * 8]) = av;
  }
  if (tid < kLoaderThreads) {
    b_loader.prefetch(0, k64_begin, (tid >> 5) & 1, mw.block_k);
    b_loader.store_smem(smem.tile.sB, k64_begin, tid, mw.block_k);
  }
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wc = warp & 3;   // 32-column weight tile
  const int32_t wr = warp >> 2;  // 32-token group
  // The warp's tokens start at m_base + wr * 16 * kMB; whole m16 blocks beyond M are skipped.
  const int32_t tok0 = m_base + wr * 16 * kMB;
  const bool mb0_active = (wr < kRowGroups) && tok0 < m;
  const bool mb1_active = mb0_active && tok0 + 16 < m;
  // ldmatrix row of this lane: A = 16 tokens (matrix = lane / 8: rows +0, +8), B = two 8-column tiles.
  const int32_t a_row0 = wr * 16 * kMB + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int32_t a_chunk_add = lane >> 4;
  const int32_t b_row = wc * 32 + (lane & 7) + ((lane >> 4) & 1) * 8;
  const int32_t b_chunk_add = (lane >> 3) & 1;

  float acc[kMB][4][4];
#pragma unroll
  for (int mb_i = 0; mb_i < kMB; ++mb_i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mb_i][j][c] = 0.0f;
    }
  }

  uint4 a_pf[kARounds];
#pragma unroll
  for (int r = 0; r < kARounds; ++r) a_pf[r] = z4;

  // Step ks: the A rows and B codes of step ks + 1 are fetched while ks is computed, then stored.
#pragma unroll 1
  for (int32_t ks = 0; ks < num_k64; ++ks) {
    const int32_t nks = ks + 1;
    const bool has_next = (nks < num_k64);
    if (has_next) {
      const size_t a_off = static_cast<size_t>(nks) * 8u;
#pragma unroll
      for (int r = 0; r < kARounds; ++r) {
        a_pf[r] = ((m_base + ar0 + r * kAStep) < m)
                      ? __ldg(ap + r * kAStep * k_u4 + a_off)
                      : z4;
      }
      if (tid < kLoaderThreads) {
        b_loader.prefetch(nks, k64_begin + nks, (tid >> 5) & 1, mw.block_k);
      }
    }

    if (mb0_active) {
      float part[kMB][4][4];
#pragma unroll
      for (int mb_i = 0; mb_i < kMB; ++mb_i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
          for (int c = 0; c < 4; ++c) part[mb_i][j][c] = 0.0f;
        }
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) {
          uint32_t a[2][4];
          ldmatrix_x4(a[0], &smem.tile.sA[h][a_row0][((2 * c2 + a_chunk_add) ^ swiz32(a_row0)) * 8]);
          if (mb1_active) {
            ldmatrix_x4(a[1], &smem.tile.sA[h][a_row0 + 16]
                                           [((2 * c2 + a_chunk_add) ^ swiz32(a_row0 + 16)) * 8]);
          }
#pragma unroll
          for (int np = 0; np < 2; ++np) {
            const int32_t row = b_row + np * 16;
            uint32_t b[4];
            ldmatrix_x4(b, &smem.tile.sB[h][row][((2 * c2 + b_chunk_add) ^ swiz32(row)) * 8]);
            mma_m16n8k8_f16_f32(part[0][2 * np], a[0][0], a[0][1], b[0]);
            mma_m16n8k8_f16_f32(part[0][2 * np], a[0][2], a[0][3], b[1]);
            mma_m16n8k8_f16_f32(part[0][2 * np + 1], a[0][0], a[0][1], b[2]);
            mma_m16n8k8_f16_f32(part[0][2 * np + 1], a[0][2], a[0][3], b[3]);
            if (mb1_active) {
              mma_m16n8k8_f16_f32(part[1][2 * np], a[1][0], a[1][1], b[0]);
              mma_m16n8k8_f16_f32(part[1][2 * np], a[1][2], a[1][3], b[1]);
              mma_m16n8k8_f16_f32(part[1][2 * np + 1], a[1][0], a[1][1], b[2]);
              mma_m16n8k8_f16_f32(part[1][2 * np + 1], a[1][2], a[1][3], b[3]);
            }
          }
        }
      }
#pragma unroll
      for (int mb_i = 0; mb_i < kMB; ++mb_i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[mb_i][j][c] += part[mb_i][j][c];
        }
      }
    }

    if (has_next) {
      __syncthreads();
#pragma unroll
      for (int r = 0; r < kARounds; ++r) {
        const int32_t row = ar0 + r * kAStep;
        *reinterpret_cast<uint4*>(&smem.tile.sA[kh_a][row][(k8_a ^ swiz32(row)) * 8]) = a_pf[r];
      }
      if (tid < kLoaderThreads) b_loader.store_smem(smem.tile.sB, k64_begin + nks, tid, mw.block_k);
      __syncthreads();
    }
  }

  // ---- epilogue: the C fragment of lane (g, t) holds rows g / g + 8, columns 2t, 2t + 1 of every
  // 8-column tile. No early returns: the staged epilogues synchronise the whole CTA.
  const bool tile_valid = (s_epi_valid[wc] != 0u);
  const float sc = s_epi_sc[wc];
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;

  if constexpr (kEpi == kEpiMultiOut) {
    half* dst = s_out_ptr[wc];
    if (mb0_active && tile_valid && dst != nullptr) {
      const int32_t stride = s_out_stride[wc];
#pragma unroll
      for (int mb_i = 0; mb_i < kMB; ++mb_i) {
        const int32_t row_e = tok0 + mb_i * 16 + g;
        const int32_t row_o = row_e + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int32_t col = s_out_col0[wc] + nt * 8 + 2 * t;
          if (row_e < m) {
            *reinterpret_cast<half2*>(dst + static_cast<size_t>(row_e) * stride + col) =
                __floats2half2_rn(acc[mb_i][nt][0] * sc, acc[mb_i][nt][1] * sc);
          }
          if (row_o < m) {
            *reinterpret_cast<half2*>(dst + static_cast<size_t>(row_o) * stride + col) =
                __floats2half2_rn(acc[mb_i][nt][2] * sc, acc[mb_i][nt][3] * sc);
          }
        }
      }
    }
  } else if constexpr (kPartials) {
    if (tile_valid) {
      const int32_t n_part = kSilu ? n_out * 2 : n_out;
      float* const pbase = partials + static_cast<size_t>(blockIdx.z) *
                                          static_cast<size_t>(m) * static_cast<size_t>(n_part);
      const int32_t pcol0 = tile_global_col(wc);
#pragma unroll
      for (int mb_i = 0; mb_i < kMB; ++mb_i) {
        const int32_t row_e = tok0 + mb_i * 16 + g;
        const int32_t row_o = row_e + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int32_t col = pcol0 + nt * 8 + 2 * t;
          if (row_e < m) {
            *reinterpret_cast<float2*>(pbase + static_cast<size_t>(row_e) * n_part + col) =
                make_float2(acc[mb_i][nt][0] * sc, acc[mb_i][nt][1] * sc);
          }
          if (row_o < m) {
            *reinterpret_cast<float2*>(pbase + static_cast<size_t>(row_o) * n_part + col) =
                make_float2(acc[mb_i][nt][2] * sc, acc[mb_i][nt][3] * sc);
          }
        }
      }
    }
  } else if constexpr (kEpi == kEpiSiluMul) {
    // Gate tile wc = 2p and up tile wc = 2p + 1 of the same row group share their lane layout, so each
    // lane finds its partner's values at its own slot. The two warps share the work: the gate warp
    // finishes the rows g, the up warp the rows g + 8, each after handing the other rows over.
    // Both tiles must be valid (they sit at the same output column, inside n_out or not).
    const bool pair_valid = (s_epi_valid[wc & 2] != 0u) && (s_epi_valid[(wc & 2) | 1] != 0u);
    const bool is_up = (wc & 1) != 0;
    __syncthreads();  // every warp is done with the tile buffers
    if (pair_valid) {
      float* const give = smem.silu.sSwap[wr][wc];
#pragma unroll
      for (int mb_i = 0; mb_i < kMB; ++mb_i) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            give[((mb_i * 4 + nt) * 2 + c) * 32 + lane] =
                (is_up ? acc[mb_i][nt][c] : acc[mb_i][nt][2 + c]) * sc;
          }
        }
      }
    }
    __syncthreads();
    if (pair_valid) {
      const float* const take = smem.silu.sSwap[wr][wc ^ 1];
#pragma unroll
      for (int mb_i = 0; mb_i < kMB; ++mb_i) {
        const int32_t r = wr * 16 * kMB + mb_i * 16 + g + (is_up ? 8 : 0);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          float fused[2];
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const float own = (is_up ? acc[mb_i][nt][2 + c] : acc[mb_i][nt][c]) * sc;
            const float other = take[((mb_i * 4 + nt) * 2 + c) * 32 + lane];
            fused[c] = silu_f32(is_up ? other : own) * (is_up ? own : other);
          }
          *reinterpret_cast<half2*>(&smem.silu.sFused[r][(wc >> 1) * 32 + nt * 8 + 2 * t]) =
              __floats2half2_rn(fused[0], fused[1]);
        }
      }
    }
    __syncthreads();
    uint4* const out_u4 = reinterpret_cast<uint4*>(mo.outs[0]);
    const int32_t n_u4 = n_out >> 3;
    const int32_t base_col_u4 = bx * 8;
    const int32_t valid_u4 = ((bx * 64 + 64) <= n_out) ? 8 : ((n_out - bx * 64) >> 3);
    for (int32_t idx = tid; idx < kTokens * 8; idx += kThreads) {
      const int32_t r = idx >> 3, c8 = idx & 7, gr = m_base + r;
      if (gr < m && c8 < valid_u4) {
        const uint4 v = *reinterpret_cast<const uint4*>(&smem.silu.sFused[r][c8 * 8]);
        out_u4[static_cast<size_t>(gr) * n_u4 + base_col_u4 + c8] = v;
        if (out_k16 != nullptr) {
          *reinterpret_cast<uint4*>(out_k16 + k16_half_index(gr, (base_col_u4 + c8) * 8, m)) = v;
        }
      }
    }
  } else {
    static_assert(kEpi == kEpiDirectPush);
    __syncthreads();  // every warp is done with the tile buffers
#pragma unroll
    for (int mb_i = 0; mb_i < kMB; ++mb_i) {
      const int32_t r_e = wr * 16 * kMB + mb_i * 16 + g;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int32_t col = wc * 32 + nt * 8 + 2 * t;
        *reinterpret_cast<half2*>(&smem.sOut[r_e][col]) =
            __floats2half2_rn(acc[mb_i][nt][0] * sc, acc[mb_i][nt][1] * sc);
        *reinterpret_cast<half2*>(&smem.sOut[r_e + 8][col]) =
            __floats2half2_rn(acc[mb_i][nt][2] * sc, acc[mb_i][nt][3] * sc);
      }
    }
    __syncthreads();
    uint4* const out_u4 = reinterpret_cast<uint4*>(mo.outs[0]);
    const int32_t n_u4 = n_out >> 3;
    const int32_t base_col_u4 = bx * 16;
    const int32_t valid_u4 = ((bx * 128 + 128) <= n_out) ? 16 : ((n_out - bx * 128) >> 3);
    const uint32_t slot = s_dp_slot;
    uint4* const tx0 = (slot == 0u) ? mb.slot0[0] : mb.slot1[0];
    uint4* tx1 = nullptr;
    uint4* tx2 = nullptr;
    if constexpr (kPushWorld == 4) {
      tx1 = (slot == 0u) ? mb.slot0[1] : mb.slot1[1];
      tx2 = (slot == 0u) ? mb.slot0[2] : mb.slot1[2];
    }
    for (int32_t idx = tid; idx < kTokens * 16; idx += kThreads) {
      const int32_t r = idx >> 4, c8 = idx & 15, gr = m_base + r;
      if (gr < m && c8 < valid_u4) {
        const uint4 v = *reinterpret_cast<const uint4*>(&smem.sOut[r][c8 * 8]);
        const size_t pack = static_cast<size_t>(gr) * n_u4 + base_col_u4 + c8;
        out_u4[pack] = v;
        const uint4 esc = dp_escape_u4(v);
        dp_st_vol_v4(tx0 + pack, esc);
        if constexpr (kPushWorld == 4) {
          dp_st_vol_v4(tx1 + pack, esc);
          dp_st_vol_v4(tx2 + pack, esc);
        }
      }
    }
  }
}

template <int kEpi, int kPushWorld>
void launch_tile(const dim3& grid, cudaStream_t cu_stream, const half* a_fp16,
                 const MultiWeightPod& mw, const MultiOutPod& mo, float* partials, half* out_k16,
                 const DirectPushMailbox& mb, int32_t m, int32_t n_out, int32_t k,
                 int32_t split_k) {
  fp8_qpn8_tiled_sm75_kernel<kEpi, kPushWorld><<<grid, kLoaderThreads, 0, cu_stream>>>(
      a_fp16, mw, mo, partials, out_k16, mb, m, n_out, k, split_k);
}

}  // namespace

OnecatStatus fp8_qpn8_tile_choice(int32_t m, int32_t n_out, bool fuse_silu_mul, int32_t k,
                                  const void* workspace, size_t workspace_bytes, bool* use_tile) {
  int32_t sms = 0;
  const OnecatStatus status = current_sm_count("fp8_qpn8_tile_choice", &sms);
  if (status != ONECAT_OK) return status;
  *use_tile = fp8_qpn8_tile_takes(m, n_out, fuse_silu_mul, k, workspace, workspace_bytes, sms);
  return ONECAT_OK;
}

OnecatStatus launch_fp8_qpn8_tile(const half* a_fp16, const MultiWeightPod& mw,
                                  const MultiOutPod& mo, half* out_k16, void* workspace,
                                  size_t workspace_bytes, DirectPushMailbox mb, int32_t push_world,
                                  bool fuse_silu_mul, int32_t m, int32_t n_out, int32_t k,
                                  cudaStream_t cu_stream) {
  if (!fp8_qpn8_tile_eligible(a_fp16, m, k, mw.block_k)) {
    return ONECAT_ERR_UNSUPPORTED;
  }

  int32_t sms = 0;
  const OnecatStatus sms_status = current_sm_count("launch_fp8_qpn8_tile", &sms);
  if (sms_status != ONECAT_OK) return sms_status;
  const int32_t column_ctas = fp8_qpn8_column_ctas(n_out, fuse_silu_mul);
  const int32_t gy = ceil_div(m, kTokens);
  int32_t sk = fp8_qpn8_tile_split(m, column_ctas, fuse_silu_mul, k, sms);
  if (!fp8_qpn8_partials_fit(sk, m, n_out, fuse_silu_mul, workspace, workspace_bytes)) sk = 1;
  const dim3 grid(static_cast<unsigned>(column_ctas), static_cast<unsigned>(gy),
                  static_cast<unsigned>(sk));
  auto* part_f32 = static_cast<float*>(workspace);

  if (sk > 1) {
    if (fuse_silu_mul) {
      launch_tile<kEpiWritePartialsSilu, 4>(grid, cu_stream, a_fp16, mw, mo,
                                            part_f32, out_k16, mb, m, n_out, k, sk);
    } else {
      launch_tile<kEpiWritePartials, 4>(grid, cu_stream, a_fp16, mw, mo,
                                        part_f32, out_k16, mb, m, n_out, k, sk);
    }
    const OnecatStatus st = check_kernel_launch("fp8_qpn8_tiled_sm75_kernel(partials)");
    if (st != ONECAT_OK) return st;
    return launch_dense_splitk_reduce(part_f32, mo, out_k16, mb, push_world, fuse_silu_mul, sk, m,
                                      n_out, cu_stream);
  }
  if (fuse_silu_mul) {
    launch_tile<kEpiSiluMul, 4>(grid, cu_stream, a_fp16, mw, mo, part_f32,
                                out_k16, mb, m, n_out, k, 1);
  } else if (push_world == 4) {
    launch_tile<kEpiDirectPush, 4>(grid, cu_stream, a_fp16, mw, mo, part_f32,
                                   out_k16, mb, m, n_out, k, 1);
  } else if (push_world == 2) {
    launch_tile<kEpiDirectPush, 2>(grid, cu_stream, a_fp16, mw, mo, part_f32,
                                   out_k16, mb, m, n_out, k, 1);
  } else {
    launch_tile<kEpiMultiOut, 4>(grid, cu_stream, a_fp16, mw, mo, part_f32,
                                 out_k16, mb, m, n_out, k, 1);
  }
  return check_kernel_launch("fp8_qpn8_tiled_sm75_kernel");
}

}  // namespace onecat::sm75
