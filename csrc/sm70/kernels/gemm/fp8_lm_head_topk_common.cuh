// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Shared pieces of the exact Top-K over an MXFP8 LM head
// (onecat_lm_head_fp8_topk): launch arguments, the warp-held sorted candidate
// list and the per-tile epilogue. The weight is row-major E4M3 codes [n, k]
// with one E8M0 scale byte per 32 K of a row, so every K slice of a split-K
// step has exactly one scale.
//
// Work split: a persistent CTA of 8 warps walks tiles of kTileN vocabulary
// rows; within a tile warp w owns the 32-wide K slices w, w + 8, ... (split-K),
// so x is read once per CTA tile. Each group of kRows input rows (grid.y) walks
// all tiles itself, so every code byte is read ceil(m / kRows) times in total:
// one read for m <= 8, which is what the kernel is built for. The partial
// scores of the 8 warps meet in shared memory; warp r then sums row r of the
// tile and offers it to its sorted list of the best `top_k` rows seen by this
// CTA. Equal scores order by the smaller id, so the union of the CTA lists
// holds the exact global Top-K, which the merge kernel extracts.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.
// lmem == 0.
#pragma once

#include "kernels/common/sm70_common.cuh"

#include <cstdint>

namespace onecat::lm_topk {

constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kRows = 8;    // input rows per CTA (grid.y covers the rest)
constexpr int kTileN = 64;  // vocabulary rows per CTA tile
// Shared-memory padding of a partial-score row: the lanes of a warp store their
// scores without a bank conflict (Volta: 4 rows x 8 columns per store, Turing:
// lane (g, t) stores column g of row 2 t, bank g + 8 t).
#if defined(ONECAT_TARGET_SM75)
constexpr int kTilePad = 4;
#else
constexpr int kTilePad = 1;
#endif
constexpr int kKSlice = 32;   // K per E8M0 scale byte and per split-K step
constexpr int kMaxTopK = 32;  // one list entry per lane
constexpr int kMaxM = 64;
// Stage-1 CTAs per SM: the launch bound of the stage kernel and the size of
// the persistent grid. The stage is memory-bound; each CTA keeps two K slices
// in flight per pass.
constexpr int kCtasPerSm = 2;
// Bound of the persistent grid; sizes the workspace.
constexpr int kMaxCtas = 1024;
constexpr uint32_t kFull = 0xffffffffu;

struct Stage1Args {
  const half* input;
  const uint8_t* codes;
  const uint8_t* scales;  // E8M0 [n][k / kKSlice]
  float* part_vals;       // [m][num_ctas][top_k]
  int32_t* part_ids;
  int32_t m;
  int32_t n;
  int32_t k;
  int32_t vocab_offset;
  int32_t top_k;
  int32_t num_ctas;  // gridDim.x; the list slot of CTA x is x
};

using PartialTile = float[kWarps][kRows][kTileN + kTilePad];

// Word `i` (0..3, a compile-time constant after unrolling) of a 16-byte vector.
__device__ __forceinline__ uint32_t word(const uint4& v, int i) {
  return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}

// Scale of one K slice. Byte 255 is NaN; it reaches the epilogue as a NaN
// score and is read as -inf there.
__device__ __forceinline__ float slice_scale(uint8_t e8m0) {
  return onecat::sm70::e8m0_to_f32(e8m0);
}

// The unscaled FP8 -> FP16 conversion divides the codes by 256.
constexpr float kCodeUnscale = 256.0f;

// `total` plus the FP32 sum `blk` of one K slice at its scale. The 256 goes
// onto the sum, where the product is exact (a power of two; a slice sum is far
// from the FP32 range limits), and not onto the scale: 256 * 2^(b - 127) is
// infinite from byte 247 on.
__device__ __forceinline__ float add_slice(float total, float blk,
                                           float scale) {
  return fmaf(blk * kCodeUnscale, scale, total);
}

__device__ __forceinline__ bool better(float va, int32_t ia, float vb,
                                       int32_t ib) {
  return va > vb || (va == vb && ia < ib);
}

// Sorted list of the best `top_k` (score, id) pairs, lane i holding the i-th
// best; lanes from `top_k` on keep (-inf, INT32_MAX). All 32 lanes call every
// member.
struct WarpTopk {
  float v;
  int32_t id;

  __device__ __forceinline__ void init() {
    v = -INFINITY;
    id = INT32_MAX;
  }

  // Offers one candidate per lane; only candidates that beat the current last
  // entry are inserted, one at a time in lane order.
  __device__ __forceinline__ void offer(float cv, int32_t cid, int top_k,
                                        int lane) {
    float last_v = __shfl_sync(kFull, v, top_k - 1);
    int32_t last_id = __shfl_sync(kFull, id, top_k - 1);
    uint32_t pending = __ballot_sync(kFull, better(cv, cid, last_v, last_id));
    while (pending != 0u) {
      const int src = __ffs(static_cast<int>(pending)) - 1;
      const float nv = __shfl_sync(kFull, cv, src);
      const int32_t nid = __shfl_sync(kFull, cid, src);
      const int pos =
          __popc(__ballot_sync(kFull, lane < top_k && better(v, id, nv, nid)));
      const float up_v = __shfl_up_sync(kFull, v, 1);
      const int32_t up_id = __shfl_up_sync(kFull, id, 1);
      if (lane == pos) {
        v = nv;
        id = nid;
      } else if (lane > pos && lane < top_k) {
        v = up_v;
        id = up_id;
      }
      last_v = __shfl_sync(kFull, v, top_k - 1);
      last_id = __shfl_sync(kFull, id, top_k - 1);
      pending &= pending - 1u;
      pending &= __ballot_sync(kFull, better(cv, cid, last_v, last_id));
    }
  }
};

// Sums the 8 split-K partials of row `row` of the tile at `tile_base` and
// offers its kTileN scores (NaN as -inf, rows past n never).
__device__ __forceinline__ void offer_tile_row(const PartialTile& part, int row,
                                               int tile_base,
                                               const Stage1Args& a,
                                               WarpTopk& list, int lane) {
#pragma unroll
  for (int half_tile = 0; half_tile < kTileN / 32; ++half_tile) {
    const int col = half_tile * 32 + lane;
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      s += part[w][row][col];
    }
    const int vocab_row = tile_base + col;
    const bool valid = vocab_row < a.n;
    const float cv = (!valid) ? -INFINITY : (isnan(s) ? -INFINITY : s);
    const int32_t cid = valid ? a.vocab_offset + vocab_row : INT32_MAX;
    list.offer(cv, cid, a.top_k, lane);
  }
}

// The persistent tile loop of a stage. `fill(part, tile_base)` writes the
// partial scores of the calling warp into part[warp]; afterwards warp r owns
// input row r.
template <typename FillTile>
__device__ __forceinline__ void run_stage1(const Stage1Args& a,
                                           PartialTile& part, FillTile&& fill) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row_base = static_cast<int>(blockIdx.y) * kRows;
  const int rows = min(kRows, a.m - row_base);
  const int num_tiles = (a.n + kTileN - 1) / kTileN;

  WarpTopk list;
  list.init();
  for (int tile = static_cast<int>(blockIdx.x); tile < num_tiles;
       tile += a.num_ctas) {
    const int tile_base = tile * kTileN;
    fill(part, tile_base);
    __syncthreads();
    if (warp < rows) {
      offer_tile_row(part, warp, tile_base, a, list, lane);
    }
    __syncthreads();
  }
  if (warp < rows && lane < a.top_k) {
    const size_t slot =
        (static_cast<size_t>(row_base + warp) * a.num_ctas + blockIdx.x) *
            static_cast<size_t>(a.top_k) +
        static_cast<size_t>(lane);
    a.part_vals[slot] = list.v;
    a.part_ids[slot] = list.id;
  }
}

}  // namespace onecat::lm_topk
