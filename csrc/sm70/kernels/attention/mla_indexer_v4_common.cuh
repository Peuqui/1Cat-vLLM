// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Attention: parts of the INT8 MLA indexer scorer that the Volta kernels
// (`mla_indexer_v4.cu`, m8n8k4) and the Turing kernels (`mla_indexer_v4_sm75.cu`, m16n8k8) share:
// the DCP block filter, the Q/W head layouts and the key-tile walk and visibility rules of Mode A.
// The Mode A kernels differ in their tensor-core fragments only; what decides which scores are
// written, and where, lives here once.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0.
#pragma once

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

namespace onecat::mla_index {

constexpr int kHeadDim = 128;
constexpr int kKeyTile = 128;  // Mode A: key columns per tile = threads of a team
// Mode A steps of up to this many rows are decode steps: the launcher splits their rows by
// sequence and gives the columns more CTAs, and the Volta scorer runs its one-team kernel.
constexpr int32_t kModeADecodeMaxRows = 64;

__host__ __device__ __forceinline__ int32_t idx_dcp_pow2_shift(int32_t x) {
  int32_t s = 0;
  while ((1 << s) < x && s < 16) {
    ++s;
  }
  return s;
}

// Physical block of virtual block `vb` on this DCP rank, or -1 when another rank owns it (or `vb`
// is unmapped). A positive `virtual_dummy_block` maps to `phys_dummy_block`.
__device__ __forceinline__ int32_t idx_dcp_filter_block(
    int32_t vb, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  if (vb < 0) return -1;
  if (virtual_dummy_block > 0 && vb == virtual_dummy_block) {
    return phys_dummy_block;
  }
  if (dcp_mask == 0) return vb;
  if ((vb & dcp_mask) == dcp_rank) return vb >> dcp_shift;
  return -1;
}

__device__ __forceinline__ __half idx_neg_inf_half() {
  return __ushort_as_half(0xFC00u);
}

// Block index and in-block offset of a compressed column; the compiler sees a shift for the usual
// power-of-two page sizes.
struct PageSplit {
  int32_t page, shift, mask;
  __device__ explicit PageSplit(int32_t page_size)
      : page(page_size),
        shift(((page_size & (page_size - 1)) == 0) ? idx_dcp_pow2_shift(page_size) : -1),
        mask(page_size - 1) {}
  __device__ int32_t block(int32_t col) const { return shift >= 0 ? (col >> shift) : (col / page); }
  __device__ int32_t offset(int32_t col, int32_t blk) const {
    return shift >= 0 ? (col & mask) : (col - blk * page);
  }
};

// Visible compressed keys of a row: none for an invalid row, else (pos + 1) / ratio.
__device__ __forceinline__ int32_t visible_keys(int32_t seq, int32_t pos, int32_t ratio) {
  return (seq >= 0 && pos >= 0) ? ((pos + 1) / ratio) : 0;
}

// Addresses of the heads in the three Q/W layouts of the descriptor: flat [row, H, 128], separate
// all-gathered Q/W [dcp, row, H/dcp, ...] and the packed Q+W one (every rank block carries Q rows
// of 130 halves-worth of storage and the weights behind them). A head h lives in rank block
// h / local_h; local_h is a power of two (H and dcp_size are).
template <int kH>
struct QwLayout {
  int32_t shift, mask;
  int64_t q_tok_stride, q_rank_stride, w_rank_stride, w_in_rank_off;
  int32_t w_tok_stride;

  __device__ QwLayout(int32_t num_rows, int32_t dcp_size, int32_t q_layout) {
    const bool is_ag = (q_layout != 0 && dcp_size > 1);
    const bool is_packed = (q_layout == 2 && dcp_size > 1);
    const int32_t local_h = is_ag ? (kH / dcp_size) : kH;
    const int64_t rows_local = static_cast<int64_t>(num_rows) * local_h;
    shift = __ffs(local_h) - 1;
    mask = local_h - 1;
    q_tok_stride = static_cast<int64_t>(local_h) * kHeadDim;
    w_tok_stride = local_h;
    q_rank_stride = is_packed ? rows_local * (kHeadDim + 2) : rows_local * kHeadDim;
    w_rank_stride = is_packed ? rows_local * (kHeadDim / 2 + 1) : rows_local;
    w_in_rank_off = is_packed ? rows_local * (kHeadDim / 2) : 0;
  }
  __device__ int64_t q_head(int h) const {
    return static_cast<int64_t>(h >> shift) * q_rank_stride +
           static_cast<int64_t>(h & mask) * kHeadDim;
  }
  __device__ int64_t w_head(int h) const {
    return static_cast<int64_t>(h >> shift) * w_rank_stride + w_in_rank_off + (h & mask);
  }
};

// ============================================================================
// Mode A: walk over (128-key column tile, rows of a sequence)
// ============================================================================

// What the tile walk needs of a launch (the kernels build it from their own parameters).
struct ModeAView {
  const int32_t* token_to_seq;
  const int32_t* positions;
  const int32_t* block_table;
  const int32_t* owned_lb;
  const int32_t* owned_counts;
  __half* out_scores;
  __half* out_blk_max;
  int32_t num_rows, score_stride, page_size_comp, max_blocks_per_seq, max_owned_blocks, ratio;
  int32_t dcp_mask, dcp_shift, dcp_rank, virtual_dummy_block, phys_dummy_block, t_tile;
};

// Column `gcol` (global compressed key) and cache row `ridx` of tile slot `slot` (column
// col0 + slot); -1 / -1 where the slot is beyond the owned keys, ridx -1 where the block belongs
// to another DCP rank.
struct TileKey {
  int32_t gcol;
  int64_t ridx;
};

__device__ __forceinline__ TileKey resolve_tile_key(const ModeAView& v, const PageSplit& pg,
                                                    int32_t seq, int32_t col0, int slot,
                                                    int32_t valid_cols) {
  TileKey key{-1, -1};
  if (seq >= 0 && slot < valid_cols) {
    const int32_t lc = col0 + slot;
    const int32_t loc_blk = pg.block(lc);
    const int32_t off = pg.offset(lc, loc_blk);
    const int32_t lb =
        __ldg(v.owned_lb + static_cast<int64_t>(seq) * v.max_owned_blocks + loc_blk);
    key.gcol = lb * pg.page + off;
    const int32_t pb = idx_dcp_filter_block(
        __ldg(v.block_table + static_cast<int64_t>(seq) * v.max_blocks_per_seq + lb), v.dcp_mask,
        v.dcp_shift, v.dcp_rank, v.virtual_dummy_block, v.phys_dummy_block);
    if (pb >= 0) key.ridx = static_cast<int64_t>(pb) * pg.page + off;
  }
  return key;
}

// Visits the (column tile, row) pairs of the CTA: a CTA column walks the tiles col_start,
// col_start + col_step, ...; a CTA row takes the rows [t_beg, t_beg + t_tile) with t_beg stepping by
// gridDim.y * t_tile. Rows of one sequence share the key tile. `kTeams` teams of kKeyTile threads
// each score one row of a pair of neighbouring rows of the same sequence at a time (team 0 the
// first, team 1 the second).
//   on_tile(key)  : every thread, when the tile changes (new column tile or sequence); `key` is the
//                   thread's slot (threadIdx.x % kKeyTile) of the tile.
//   on_token(row, vis, col0, team, next_row): the team's threads, for a row that sees at least the
//                   first key of the tile; `vis` is its visible-key count. `next_row` is the row the
//                   team scores next with the same tile if it exists (-1 otherwise), so a kernel can
//                   fetch its operands early; the next call may still be for a later row when that
//                   one sees nothing.
// A row that sees none of the tile gets -inf over the tile here (also in `out_blk_max`); tiles
// without owned keys leave the scores untouched.
template <int kTeams, bool kEmitBlkMax, class OnTile, class OnToken>
__device__ __forceinline__ void mode_a_tile_loop(const ModeAView& v, OnTile&& on_tile,
                                                 OnToken&& on_token) {
  static_assert(kTeams == 1 || kTeams == 2, "one or two teams");
  const int32_t col_start = static_cast<int32_t>(blockIdx.x) * kKeyTile;
  if (col_start >= v.score_stride) return;
  const int32_t col_step = static_cast<int32_t>(gridDim.x) * kKeyTile;
  const int team = (kTeams == 1) ? 0 : static_cast<int>(threadIdx.x) / kKeyTile;
  const int slot = static_cast<int>(threadIdx.x) % kKeyTile;
  const PageSplit pg(v.page_size_comp);
  const __half neg_inf = idx_neg_inf_half();
  const int32_t t_stride = static_cast<int32_t>(gridDim.y) * v.t_tile;

  for (int32_t col0 = col_start; col0 < v.score_stride; col0 += col_step) {
    int32_t loaded_seq = -2, valid_cols = 0, first_gcol = -1;
    bool any_active = false;
    for (int32_t t_beg = static_cast<int32_t>(blockIdx.y) * v.t_tile; t_beg < v.num_rows;
         t_beg += t_stride) {
      const int32_t t_end = min(v.num_rows, t_beg + v.t_tile);
      for (int32_t tok = t_beg; tok < t_end;) {
        const int32_t cur_seq = __ldg(v.token_to_seq + tok);
        if (cur_seq != loaded_seq) {
          const int32_t ocnt = (cur_seq >= 0) ? __ldg(v.owned_counts + cur_seq) : 0;
          const int32_t total_local = min(ocnt * v.page_size_comp, v.score_stride);
          loaded_seq = cur_seq;
          valid_cols = max(0, min(kKeyTile, total_local - col0));
          if (valid_cols <= 0) {
            do {
              ++tok;
            } while (tok < t_end && __ldg(v.token_to_seq + tok) == cur_seq);
            continue;
          }
          any_active = true;
          first_gcol = resolve_tile_key(v, pg, cur_seq, col0, 0, valid_cols).gcol;
          on_tile(resolve_tile_key(v, pg, cur_seq, col0, slot, valid_cols));
        }
        if (valid_cols <= 0) {
          ++tok;
          continue;
        }

        const int n_rows = (kTeams == 2 && (tok + 1) < t_end &&
                            __ldg(v.token_to_seq + tok + 1) == cur_seq)
                               ? 2
                               : 1;
        if (team < n_rows) {
          const int32_t row = tok + team;
          const int32_t vis = visible_keys(cur_seq, __ldg(v.positions + row), v.ratio);
          if (first_gcol < 0 || first_gcol >= vis) {
            if (col0 + slot < v.score_stride) {
              v.out_scores[static_cast<int64_t>(row) * v.score_stride + col0 + slot] = neg_inf;
            }
            if constexpr (kEmitBlkMax) {
              if (slot < (kKeyTile >> 3) && ((col0 >> 3) + slot) < (v.score_stride >> 3)) {
                v.out_blk_max[static_cast<int64_t>(row) * (v.score_stride >> 3) + (col0 >> 3) +
                              slot] = neg_inf;
              }
            }
          } else {
            const int32_t next = tok + n_rows + team;
            const bool has_next = (next < t_end) && (__ldg(v.token_to_seq + next) == cur_seq);
            on_token(row, vis, col0, team, has_next ? next : -1);
          }
        }
        tok += n_rows;
      }
    }
    if (!any_active) break;
  }
}

// `out_blk_max` holds the maximum score of every 8-key block, with the newest (possibly partially
// filled) block a row sees pinned to +inf, so candidate-pruned layers never drop the row's newest
// compressed context; a block nothing is visible in holds -inf. `blk_max_seed` is a key's share
// (its score, +inf or -inf), `blk_max_half` stores the maximum of the 8 shares of a block.
__device__ __forceinline__ float blk_max_seed(bool ok, int32_t gcol, int32_t vis, __half hv) {
  const bool is_last_blk = ok && (vis > 0) && ((gcol >> 3) == ((vis - 1) >> 3));
  return is_last_blk ? INFINITY : (ok ? __half2float(hv) : -INFINITY);
}
__device__ __forceinline__ __half blk_max_half(float bm) {
  return (isinf(bm) && (bm > 0.0f)) ? __ushort_as_half(0x7C00u)
                                    : (isfinite(bm) ? __float2half_rn(bm) : idx_neg_inf_half());
}

}  // namespace onecat::mla_index
