// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) tiled dense GEMM kernel, M up to 512, shared by the weight formats whose
// TileBLoader runs on 256 threads: the counterpart of dense_tiled_hmma_sm70_kernel<Tag> with the
// epilogue of kEpiStandard / kEpiMultiOut, or of kEpiWritePartials (SplitK).
//
// Staging is the Volta kernel's: BN = 128 (four 32-column QPN8 tiles), BK = 64 (two 32-halves),
// A tile and dequantised B tile in swizzled shared memory, B through TileBLoader<Tag> with its 256
// threads. The products change: every warp owns 32 tokens x 32 columns (one weight tile) and
// runs mma.m16n8k8 with A (activations) and B (weights) fragments from ldmatrix instead of the
// emulated m8n8k4. A CTA covers BM = 64 tokens (eight computing warps) or BM = 32
// tokens (warps 4..7 only stage). Warps whose m16 token blocks lie beyond M skip the products.
// The fp32 accumulation inside mma.m16n8k8 truncates, so over a long K its error would grow beyond
// the Volta kernel's: every k step (64 K) runs into zeroed partial sums, which are added to the
// accumulators with rounded fp32 adds. The epilogue writes the same half2 stores as kEpiMultiOut
// (also for a single output).
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.
#pragma once

#include "dense_int8_qpn8_tiled_sm75.h"  // kCtasPerSm
#include "dense_tiled_hmma.cuh"

#include "../common/mma_sm75.cuh"

namespace onecat::sm75 {

namespace {

using onecat::sm70::dense_detail::MultiOutPod;
using onecat::sm70::dense_detail::MultiWeightPod;
using onecat::sm70::dense_detail::ResolvedWeightTile;
using onecat::sm70::dense_detail::resolve_out_tile;
using onecat::sm70::dense_detail::resolve_weight_tile;
using onecat::sm70::dense_detail::swiz32;
using onecat::sm70::dense_detail::TileBLoader;
namespace wload = onecat::sm70::wload;

constexpr int kThreads = 256;  // the thread count of the 256-thread TileBLoaders

// Tag: weight format of the TileBLoader; BM: tokens per CTA; SplitK: the CTA covers slice
// blockIdx.z of gridDim.z along K and writes FP32 partial sums [slice][m][mw.total_n] for
// launch_dense_splitk_reduce instead of the FP16 outputs.
template <class Tag, int BM, bool SplitK, class... Partials>
__global__ __launch_bounds__(kThreads, kCtasPerSm) void dense_tiled_sm75_kernel(
    const half* __restrict__ a_fp16, MultiWeightPod mw, MultiOutPod mo, int32_t m, int32_t k,
    Partials... partials) {
  using Loader = TileBLoader<Tag>;
  static_assert(sizeof...(Partials) == (SplitK ? 1 : 0), "split K writes to a partials buffer");
  static_assert(BM == 32 || BM == 64, "32-token groups, at most one per warp row");
  constexpr int kAStep = kThreads / 8;   // activation rows staged per round
  constexpr int kARounds = BM / kAStep;  // 1 or 2

  __shared__ alignas(16) half sA[2][BM][32];
  __shared__ alignas(16) half sB[2][128][32];
  __shared__ float s_epi_sc[4];
  __shared__ uint8_t s_epi_valid[4];
  __shared__ half* s_out_ptr[4];
  __shared__ int32_t s_out_stride[4];
  __shared__ int32_t s_out_col0[4];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  // The 64-k steps of this CTA: [k64_begin, k64_begin + num_k64).
  int32_t k64_begin = 0;
  int32_t num_k64 = k >> 6;
  if constexpr (SplitK) {
    const int32_t slice = static_cast<int32_t>(blockIdx.z);
    const int32_t slices = static_cast<int32_t>(gridDim.z);
    k64_begin = slice * (k >> 6) / slices;
    num_k64 = (slice + 1) * (k >> 6) / slices - k64_begin;
  }

  Loader b_loader;
  if (tid < 4) {
    const int32_t gcol = bx * 128 + tid * 32;
    const ResolvedWeightTile wt = resolve_weight_tile(mw, gcol);
    s_epi_sc[tid] = Loader::epilogue_scale(wt.global_scale);
    s_epi_valid[tid] = wt.valid ? 1u : 0u;
    half* dp = nullptr;
    int32_t ds = 0, dc = 0;
    resolve_out_tile(mo, gcol, dp, ds, dc);
    s_out_ptr[tid] = dp;
    s_out_stride[tid] = ds;
    s_out_col0[tid] = dc;
  }
  {
    const int32_t w0 = tid >> 5;
    const ResolvedWeightTile wt_b = resolve_weight_tile(mw, bx * 128 + (w0 >> 1) * 32);
    b_loader.init(wt_b, w0 >> 1, w0 & 1, tid & 31, k, k64_begin, mw.block_n, mw.block_k,
                  mw.zp_mode);
  }

  // A rows this thread stages: tid / 8 + r * kAStep, 16-byte chunk tid % 8.
  const int32_t k_u4 = k >> 3;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * BM;
  const int32_t ar0 = tid >> 3;
  const uint4* ap =
      reinterpret_cast<const uint4*>(a_fp16) + static_cast<size_t>(m_base + ar0) * k_u4 +
      static_cast<size_t>(k64_begin) * 8u + (tid & 7);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const int32_t xc = tid & 7;
  const int32_t kh_a = xc >> 2;
  const int32_t k8_a = xc & 3;
#pragma unroll
  for (int r = 0; r < kARounds; ++r) {
    const int32_t row = ar0 + r * kAStep;
    const uint4 av = ((m_base + row) < m) ? __ldg(ap + r * kAStep * k_u4) : z4;
    *reinterpret_cast<uint4*>(&sA[kh_a][row][(k8_a ^ swiz32(row)) * 8]) = av;
  }
  b_loader.prefetch(0, k64_begin, (tid >> 5) & 1, mw.block_k);
  b_loader.store_smem(sB, k64_begin, tid, mw.block_k);
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wc = warp & 3;   // 32-column weight tile
  const int32_t wr = warp >> 2;  // 32-token group
  // The warp's tokens start at m_base + wr * 32; whole m16 blocks beyond M (or beyond the CTA's
  // BM tokens) are skipped.
  const int32_t tok0 = m_base + wr * 32;
  const bool mb0_active = (wr * 32 < BM) && tok0 < m;
  const bool mb1_active = mb0_active && tok0 + 16 < m;
  // ldmatrix row of this lane: A = 16 tokens (matrix lane / 8: rows +0, +8), B = two 8-column
  // tiles.
  const int32_t a_row0 = wr * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int32_t a_chunk_add = lane >> 4;
  const int32_t b_row = wc * 32 + (lane & 7) + ((lane >> 4) & 1) * 8;
  const int32_t b_chunk_add = (lane >> 3) & 1;

  float acc[2][4][4];
#pragma unroll
  for (int mb = 0; mb < 2; ++mb) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mb][j][c] = 0.0f;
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
        a_pf[r] = ((m_base + ar0 + r * kAStep) < m) ? __ldg(ap + r * kAStep * k_u4 + a_off) : z4;
      }
      b_loader.prefetch(nks, k64_begin + nks, (tid >> 5) & 1, mw.block_k);
    }

    if (mb0_active) {
      float part[2][4][4];
#pragma unroll
      for (int mb = 0; mb < 2; ++mb) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
          for (int c = 0; c < 4; ++c) part[mb][j][c] = 0.0f;
        }
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) {
          uint32_t a[2][4];
          ldmatrix_x4(a[0], &sA[h][a_row0][((2 * c2 + a_chunk_add) ^ swiz32(a_row0)) * 8]);
          if (mb1_active) {
            ldmatrix_x4(a[1],
                        &sA[h][a_row0 + 16][((2 * c2 + a_chunk_add) ^ swiz32(a_row0 + 16)) * 8]);
          }
#pragma unroll
          for (int np = 0; np < 2; ++np) {
            const int32_t row = b_row + np * 16;
            uint32_t b[4];
            ldmatrix_x4(b, &sB[h][row][((2 * c2 + b_chunk_add) ^ swiz32(row)) * 8]);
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
      for (int mb = 0; mb < 2; ++mb) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[mb][j][c] += part[mb][j][c];
        }
      }
    }

    if (has_next) {
      __syncthreads();
#pragma unroll
      for (int r = 0; r < kARounds; ++r) {
        const int32_t row = ar0 + r * kAStep;
        *reinterpret_cast<uint4*>(&sA[kh_a][row][(k8_a ^ swiz32(row)) * 8]) = a_pf[r];
      }
      b_loader.store_smem(sB, k64_begin + nks, tid, mw.block_k);
      __syncthreads();
    }
  }

  // Epilogue: four 8-column tiles per warp, all inside weight tile wc.
  if constexpr (SplitK) {
    if (!mb0_active || s_epi_valid[wc] == 0u) return;
    const int32_t n_out = mw.total_n;
    float* const slice_sums = (partials, ...) + static_cast<size_t>(blockIdx.z) *
                                                    static_cast<size_t>(m) *
                                                    static_cast<size_t>(n_out);
    const float scale = s_epi_sc[wc];
#pragma unroll
    for (int mb = 0; mb < 2; ++mb) {
      const int32_t row_e = tok0 + mb * 16 + (lane >> 2);
      const int32_t row_o = row_e + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int32_t col = bx * 128 + wc * 32 + nt * 8 + 2 * (lane & 3);
        if (row_e < m) {
          *reinterpret_cast<float2*>(slice_sums + static_cast<size_t>(row_e) * n_out + col) =
              make_float2(acc[mb][nt][0] * scale, acc[mb][nt][1] * scale);
        }
        if (row_o < m) {
          *reinterpret_cast<float2*>(slice_sums + static_cast<size_t>(row_o) * n_out + col) =
              make_float2(acc[mb][nt][2] * scale, acc[mb][nt][3] * scale);
        }
      }
    }
    return;
  }
  half* dst = s_out_ptr[wc];
  if (!mb0_active || s_epi_valid[wc] == 0u || dst == nullptr) return;
  const float sc = s_epi_sc[wc];
  const int32_t stride = s_out_stride[wc];
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
#pragma unroll
  for (int mb = 0; mb < 2; ++mb) {
    const int32_t row_e = tok0 + mb * 16 + g;
    const int32_t row_o = row_e + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int32_t col = s_out_col0[wc] + nt * 8 + 2 * t;
      if (row_e < m) {
        *reinterpret_cast<half2*>(dst + static_cast<size_t>(row_e) * stride + col) =
            __floats2half2_rn(acc[mb][nt][0] * sc, acc[mb][nt][1] * sc);
      }
      if (row_o < m) {
        *reinterpret_cast<half2*>(dst + static_cast<size_t>(row_o) * stride + col) =
            __floats2half2_rn(acc[mb][nt][2] * sc, acc[mb][nt][3] * sc);
      }
    }
  }
}

}  // namespace
}  // namespace onecat::sm75
