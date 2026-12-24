// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) tensor-core step of the fused MoE router kernels (moe_router.cu and the headers it
// includes). Those kernels keep their split of the hidden dimension over warps, their load order and
// their reductions; the tensor-core step is mma.sync.m16n8k8 instead of the emulated m8n8k4.
//
// A lane is (g, t) = (lane >> 2, lane & 3). One instruction covers 8 consecutive values of k (a
// "chunk"), and a lane takes the pair t of them: the 32-bit word t of the chunk. In the Volta kernels
// the four lane quadruples of a warp's octet (q) cover four quarters of a k range; here the warp covers
// all four. A warp therefore holds the whole 8x8 output tile and needs no shuffle reduction over q. It
// keeps one partial sum per quarter and adds them pairwise, as that reduction does: one running sum over
// all four rounds more often and moves more logits off the correctly rounded value. The eight chunks
// (q, hi) of one k group of 16 are read into one array.
#pragma once

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750

#include <cmath>
#include <cstdint>

#include <cuda_fp16.h>

#include "../common/mma_sm75.cuh"

namespace {

using onecat::sm75::mma_m16n8k8_f16_f32;

// Chunks j = (q = j >> 1, hi = j & 1) of one k group.
constexpr int kRspChunks = 8;

// Adds the partial sums of the four k quarters.
__device__ __forceinline__ void rsp_sm75_add_quarters(float (&c)[4], const float (&cq)[4][4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) c[i] = (cq[0][i] + cq[1][i]) + (cq[2][i] + cq[3][i]);
}

// Start of the mirrored half of a partial sum. Measured on Turing, a step of m16n8k8 leaves the magnitude of
// the FP32 sum it adds to too small on average when the products have both signs: a sum that grows from
// zero ends too low in magnitude, and the largest logits, which the selection is about, lose most. A sum
// is therefore taken in two halves. The second one starts from minus the first and comes back towards
// zero; its steps lose magnitude as well, which now raises the total by about as much as the first half
// lowered it. The result is 2 * first + second. The first half is the rounded sum of two partial sums, and
// each partial sum of the second half starts from minus one half of it: halving is exact, so the rounding
// of that sum cancels. An infinite first half restarts from zero, else the total would be NaN.
__device__ __forceinline__ float rsp_sm75_mirror(float first) {
  return fabsf(first) < INFINITY ? -0.5f * first : 0.f;
}

// The loaders below fill Step words, the chunks first .. first + Step - 1 of a k group.

// Weight words of the packed layouts: chunk (q, hi) lies at base + q * QuadStride + hi * 32 (uint4),
// and the 8 output columns of a tile lie side by side, so base already carries the column g.
// QuadStride is 8 for the router tile and 4 * 64 for the shared gate/up (q selects the k group there).
template <int QuadStride, bool Streaming, int Step>
__device__ __forceinline__ void rsp_sm75_weights(uint32_t (&w)[Step], const uint4* base, int t,
                                                 int first = 0) {
#pragma unroll
  for (int i = 0; i < Step; ++i) {
    const int j = first + i;
    const unsigned* p = reinterpret_cast<const unsigned*>(base + (j >> 1) * QuadStride + (j & 1) * 32) + t;
    w[i] = Streaming ? __ldcs(p) : __ldg(p);
  }
}

// x words of one token row: chunk (q, hi) starts at row_k + q * QuadK + hi * 8 (half). A row beyond
// the batch passes nullptr and reads as zero.
template <int QuadK, int Step>
__device__ __forceinline__ void rsp_sm75_x(uint32_t (&x)[Step], const half* row_k, int t,
                                           int first = 0) {
#pragma unroll
  for (int i = 0; i < Step; ++i) {
    const int j = first + i;
    x[i] = row_k != nullptr
               ? __ldg(reinterpret_cast<const unsigned*>(row_k + (j >> 1) * QuadK + (j & 1) * 8) + t)
               : 0u;
  }
}

// ---- Flagship packed layouts (H = 2048, E = 256) ----------------------------------------------

constexpr int kRspHidden = 2048;

__device__ __forceinline__ const half* rsp_sm75_row(const half* x, int row, int m) {
  return row < m ? x + static_cast<size_t>(row) * kRspHidden : nullptr;
}

// Adds the partial sums of two mirrored halves: cq[0], cq[1] the first, cq[2], cq[3] the second.
__device__ __forceinline__ void rsp_sm75_add_halves(float (&c)[4], const float (&cq)[4][4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) c[i] = __fmaf_rn(2.f, cq[0][i] + cq[1][i], cq[2][i] + cq[3][i]);
}

// Router logits of the 16 rows from row_base and the 8 experts of one packed tile, over KGroups k
// groups from g_begin in each of the four k quarters: A = x rows, B = router weights.
// c[0], c[1] = row row_base + g, experts 2t and 2t + 1; c[2], c[3] the same for row row_base + 8 + g.
// The first half of the k groups goes into two partial sums, the second half into their mirrored
// continuations. Step 4 reads a k group in two parts: fewer registers, the same sums.
template <int KGroups, bool Streaming, int Step = kRspChunks>
__device__ __forceinline__ void rsp_sm75_router_rows(float (&c)[4], const half* x, const half* rw,
                                                     int col_tile, int g_begin, int row_base, int m,
                                                     int g, int t) {
  const half* row0 = rsp_sm75_row(x, row_base + g, m);
  const half* row1 = rsp_sm75_row(x, row_base + 8 + g, m);
  const uint4* tile = reinterpret_cast<const uint4*>(rw) +
                      (static_cast<size_t>(col_tile) * 32 + g_begin) * 64 + g;
  static_assert(KGroups % 2 == 0, "two halves of equal length");
  float cq[4][4] = {};
#pragma unroll
  for (int kg = 0; kg < KGroups; ++kg) {
    const int k = (g_begin + kg) * 16;
    const int half_sums = kg < KGroups / 2 ? 0 : 2;
    if (kg == KGroups / 2) {
#pragma unroll
      for (int i = 0; i < 4; ++i) cq[2][i] = cq[3][i] = rsp_sm75_mirror(cq[0][i] + cq[1][i]);
    }
#pragma unroll
    for (int first = 0; first < kRspChunks; first += Step) {
      uint32_t w[Step], x0[Step], x1[Step];
      rsp_sm75_weights<8, Streaming>(w, tile + kg * 64, t, first);
      rsp_sm75_x<512>(x0, row0 != nullptr ? row0 + k : nullptr, t, first);
      rsp_sm75_x<512>(x1, row1 != nullptr ? row1 + k : nullptr, t, first);
#pragma unroll
      for (int i = 0; i < Step; ++i) {
        mma_m16n8k8_f16_f32(cq[half_sums + ((first + i) & 1)], x0[i], x1[i], w[i]);
      }
    }
  }
  rsp_sm75_add_halves(c, cq);
}

// Shared gate and up of the 8 columns `gate`/`up` point at, for Blocks blocks of 8 rows from
// row_base: A = [gate column g | up column g] of the weights, B = x of row g of the block.
// c[p][0], c[p][1] = gate column g, rows 2t and 2t + 1 of block p; c[p][2], c[p][3] = up column g.
// `gate` and `up` point at k group g_first of their packed tile, at column g.
template <int Blocks, bool Streaming, int Step = kRspChunks>
__device__ __forceinline__ void rsp_sm75_shared_rows(float (&c)[Blocks][4], const half* x,
                                                     const uint4* gate, const uint4* up,
                                                     int g_first, int row_base, int m, int g,
                                                     int t) {
  const half* rows[Blocks];
#pragma unroll
  for (int p = 0; p < Blocks; ++p) rows[p] = rsp_sm75_row(x, row_base + p * 8 + g, m);
  float cq[Blocks][4][4] = {};
#pragma unroll
  for (int kg = 0; kg < 4; ++kg) {
#pragma unroll
    for (int first = 0; first < kRspChunks; first += Step) {
      uint32_t wg[Step], wu[Step];
      rsp_sm75_weights<256, Streaming>(wg, gate + kg * 64, t, first);
      rsp_sm75_weights<256, Streaming>(wu, up + kg * 64, t, first);
#pragma unroll
      for (int p = 0; p < Blocks; ++p) {
        uint32_t xw[Step];
        rsp_sm75_x<64>(xw, rows[p] != nullptr ? rows[p] + (g_first + kg) * 16 : nullptr, t, first);
#pragma unroll
        for (int i = 0; i < Step; ++i)
          mma_m16n8k8_f16_f32(cq[p][(first + i) >> 1], wg[i], wu[i], xw[i]);
      }
    }
  }
#pragma unroll
  for (int p = 0; p < Blocks; ++p) rsp_sm75_add_quarters(c[p], cq[p]);
}

// The same for the one block of up to 8 rows, with the weights loaded two k groups ahead as in the
// Volta kernel.
__device__ __forceinline__ void rsp_sm75_shared_m8(float (&c)[4], const half* x, const uint4* gate,
                                                   const uint4* up, int g_first, int m, int g,
                                                   int t) {
  const half* row = rsp_sm75_row(x, g, m);
  uint32_t g0[kRspChunks], u0[kRspChunks], g1[kRspChunks], u1[kRspChunks];
  rsp_sm75_weights<256, true>(g0, gate, t);
  rsp_sm75_weights<256, true>(u0, up, t);
  rsp_sm75_weights<256, true>(g1, gate + 64, t);
  rsp_sm75_weights<256, true>(u1, up + 64, t);
  float cq[4][4] = {};
#pragma unroll
  for (int kg = 0; kg < 4; ++kg) {
    uint32_t g2[kRspChunks], u2[kRspChunks], xw[kRspChunks];
    if (kg + 2 < 4) {
      rsp_sm75_weights<256, true>(g2, gate + (kg + 2) * 64, t);
      rsp_sm75_weights<256, true>(u2, up + (kg + 2) * 64, t);
    }
    rsp_sm75_x<64>(xw, row != nullptr ? row + (g_first + kg) * 16 : nullptr, t);
#pragma unroll
    for (int j = 0; j < kRspChunks; ++j) mma_m16n8k8_f16_f32(cq[j >> 1], g0[j], u0[j], xw[j]);
    if (kg + 1 < 4) {
#pragma unroll
      for (int j = 0; j < kRspChunks; ++j) {
        g0[j] = g1[j];
        u0[j] = u1[j];
        if (kg + 2 < 4) {
          g1[j] = g2[j];
          u1[j] = u2[j];
        }
      }
    }
  }
  rsp_sm75_add_quarters(c, cq);
}

// ---- Results into the 8x8 tiles of the Volta epilogues (row stride 8) --------------------------

// A = x: the pair (a, b) holds row g, columns 2t and 2t + 1.
__device__ __forceinline__ void rsp_sm75_put_cols(float* tile, float a, float b, int g, int t) {
  tile[g * 8 + 2 * t] = a;
  tile[g * 8 + 2 * t + 1] = b;
}

// A = weights: the pair (a, b) holds column g of rows 2t and 2t + 1.
__device__ __forceinline__ void rsp_sm75_put_rows(float* tile, float a, float b, int g, int t) {
  tile[(2 * t) * 8 + g] = a;
  tile[(2 * t + 1) * 8 + g] = b;
}

// ---- Raw weight rows of the generic kernel (any H % 16 == 0) -----------------------------------
//
// The generic kernel keeps its Volta load: a lane reads 16 values of one row per load, and the four
// lanes t of a row read four different k groups of 16. mma.m16n8k8 needs the lanes t of a row to hold
// the pairs t of one chunk of 8, in both operands alike. The chunks are therefore formed by the word
// position w in the load: chunk w is word w of the four lanes' loads, i.e. values 2w, 2w+1 of four
// k groups. A dot product does not depend on the order of its terms, so no data moves between lanes.
// Here lane = 4 g + t: g is the row or column of the 8x8 tile, t takes the place of qp. A lane keeps
// two partial sums, for the even and the odd word positions; two instead of one per word position
// keeps both loops free of local memory.
//
// The hidden dimension is summed in two mirrored halves (rsp_sm75_mirror). Halfway a lane parks the sum
// of its two partial sums in its own two places of its warp's tile (park), which nothing else touches
// before the final barrier, and continues both partial sums mirrored; store adds twice the parked value.
// No register is added.

// Column g, rows 2t and 2t + 1: twice the parked first half plus the mirrored second half (a, b).
__device__ __forceinline__ void rsp_sm75_add_rows(float* tile, float a, float b, int g, int t) {
  float* const p0 = tile + (2 * t) * 8 + g;
  float* const p1 = tile + (2 * t + 1) * 8 + g;
  *p0 = __fmaf_rn(2.f, *p0, a);
  *p1 = __fmaf_rn(2.f, *p1, b);
}

__device__ __forceinline__ void rsp_sm75_mma_words(float (&cq)[2][4], const uint4& x,
                                                   const uint4& w0, const uint4& w1) {
  mma_m16n8k8_f16_f32(cq[0], w0.x, w1.x, x.x);
  mma_m16n8k8_f16_f32(cq[1], w0.y, w1.y, x.y);
  mma_m16n8k8_f16_f32(cq[0], w0.z, w1.z, x.z);
  mma_m16n8k8_f16_f32(cq[1], w0.w, w1.w, x.w);
}

// The two 8x8 tiles of a dual CTA: A = [rows of w0 | rows of w1], B = x.
struct RouterGenDual {
  float cq[2][4] = {};

  __device__ __forceinline__ void add(const uint4& x, const uint4& w0, const uint4& w1) {
    rsp_sm75_mma_words(cq, x, w0, w1);
  }
  __device__ __forceinline__ void park(float* tile0, float* tile1, int lane, int t) {
    rsp_sm75_put_rows(tile0, cq[0][0] + cq[1][0], cq[0][1] + cq[1][1], lane >> 2, t);
    rsp_sm75_put_rows(tile1, cq[0][2] + cq[1][2], cq[0][3] + cq[1][3], lane >> 2, t);
#pragma unroll
    for (int i = 0; i < 4; ++i) cq[0][i] = cq[1][i] = rsp_sm75_mirror(cq[0][i] + cq[1][i]);
  }
  __device__ __forceinline__ void store(float* tile0, float* tile1, int lane, int t) {
    rsp_sm75_add_rows(tile0, cq[0][0] + cq[1][0], cq[0][1] + cq[1][1], lane >> 2, t);
    rsp_sm75_add_rows(tile1, cq[0][2] + cq[1][2], cq[0][3] + cq[1][3], lane >> 2, t);
  }
};

// The one tile of a single CTA: the second half of A is zero.
struct RouterGenSingle {
  float cq[2][4] = {};

  __device__ __forceinline__ void add(const uint4& x, const uint4& w) {
    rsp_sm75_mma_words(cq, x, w, make_uint4(0u, 0u, 0u, 0u));
  }
  __device__ __forceinline__ void park(float* tile, int lane, int t) {
    rsp_sm75_put_rows(tile, cq[0][0] + cq[1][0], cq[0][1] + cq[1][1], lane >> 2, t);
#pragma unroll
    for (int i = 0; i < 4; ++i) cq[0][i] = cq[1][i] = rsp_sm75_mirror(cq[0][i] + cq[1][i]);
  }
  __device__ __forceinline__ void store(float* tile, int lane, int t) {
    rsp_sm75_add_rows(tile, cq[0][0] + cq[1][0], cq[0][1] + cq[1][1], lane >> 2, t);
  }
};

}  // namespace

#endif  // __CUDA_ARCH__ >= 750
