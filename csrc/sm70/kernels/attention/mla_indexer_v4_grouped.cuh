// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Attention: the regrouped Mode A scorer of the INT8 MLA indexer, included by
// `mla_indexer_v4.cu` alone, after its dequantization helpers and the m8n8k4 macro.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.

#pragma once

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

namespace {

constexpr int kHeadDim = 128;
constexpr int kKeyTile = 128;  // Mode A: key columns per tile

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

// What the tile walk needs of a launch (the kernel builds it from its own parameters).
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
// gridDim.y * t_tile. Rows of one sequence share the key tile.
//   on_tile(key)  : every thread, when the tile changes (new column tile or sequence); `key` is the
//                   thread's slot of the tile.
//   on_token(row, vis, col0, next_row): every thread, for a row that sees at least the first key of
//                   the tile; `vis` is its visible-key count. `next_row` is the row that follows with
//                   the same tile if it exists (-1 otherwise), so a kernel can fetch its operands
//                   early; the next call may still be for a later row when that one sees nothing.
// A row that sees none of the tile gets -inf over the tile here (also in `out_blk_max`); tiles
// without owned keys leave the scores untouched.
template <bool kEmitBlkMax, class OnTile, class OnToken>
__device__ __forceinline__ void mode_a_tile_loop(const ModeAView& v, OnTile&& on_tile,
                                                 OnToken&& on_token) {
  const int32_t col_start = static_cast<int32_t>(blockIdx.x) * kKeyTile;
  if (col_start >= v.score_stride) return;
  const int32_t col_step = static_cast<int32_t>(gridDim.x) * kKeyTile;
  const int slot = static_cast<int>(threadIdx.x);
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

        const int32_t vis = visible_keys(cur_seq, __ldg(v.positions + tok), v.ratio);
        if (first_gcol < 0 || first_gcol >= vis) {
          if (col0 + slot < v.score_stride) {
            v.out_scores[static_cast<int64_t>(tok) * v.score_stride + col0 + slot] = neg_inf;
          }
          if constexpr (kEmitBlkMax) {
            if (slot < (kKeyTile >> 3) && ((col0 >> 3) + slot) < (v.score_stride >> 3)) {
              v.out_blk_max[static_cast<int64_t>(tok) * (v.score_stride >> 3) + (col0 >> 3) +
                            slot] = neg_inf;
            }
          }
        } else {
          const int32_t next = tok + 1;
          const bool has_next =
              (next < t_end) && (__ldg(v.token_to_seq + next) == cur_seq);
          on_token(tok, vis, col0, has_next ? next : -1);
        }
        ++tok;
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

// The m8n8k4 fragment layout of the regrouped scorer. A warp is four quad pairs (lanes
// {0-3, 16-19}, {4-7, 20-23}, ...); inside a quad pair a lane has a fragment index
//   r     = (lane & 3) + 4 (lane >> 4 & 1)   row of A (a head) and column of B (a key)
//   row_a = (lane & 1) + 4 (lane >> 4 & 1)   rows of C: row_a and row_a + 2 (c[0..3], c[4..7])
//   col_a = lane & 2                          columns of C: col_a + {0, 1} and + {4, 5}
// so a lane's B column r of quad pair qp is key qp * 8 + r of the warp's 32-key slice.
struct VoltaLane {
  int qp, r, row_a, e0, p;
  __device__ explicit VoltaLane(int lane)
      : qp((lane >> 2) & 3),
        r((lane & 3) + ((lane & 16) ? 4 : 0)),
        row_a((lane & 1) + ((lane & 16) ? 4 : 0)),
        e0(lane & 1),
        p((lane >> 4) & 1) {}
  // The lane's key: its B column, and the key whose score it ends up with in `head_sum_scatter`
  // (col_a + e0 + 4 p == r).
  __device__ int key_slot() const { return qp * 8 + r; }
};

// Head sum of one 8-head tile for one key per lane: relu(c) * w over the lane's two head rows, then
// the sum over the quad pair's other head rows (lane bits 0 and 4). The sums of the four keys
// col_a + {0, 1, 4, 5} are exchanged so that every lane finishes one of them (3 shuffles instead
// of an all-reduce of 4 values with 8). The additions are the ones of the all-reduce, in the same
// order: (x_l + x_{l^1}) + (x_{l^16} + x_{l^17}). With 4 heads the rows of lane bit 4 are padding
// and the sum stops after lane bit 0, as before: those lanes take the finished sum of their
// partner instead of adding a zero to it.
template <int kH>
__device__ __forceinline__ float head_sum_scatter(const float (&c)[8], float w0, float w2,
                                                  const VoltaLane& geo) {
  const float s0 = fmaxf(c[0], 0.0f) * w0 + fmaxf(c[2], 0.0f) * w2;
  const float s1 = fmaxf(c[1], 0.0f) * w0 + fmaxf(c[3], 0.0f) * w2;
  const float s4 = fmaxf(c[4], 0.0f) * w0 + fmaxf(c[6], 0.0f) * w2;
  const float s5 = fmaxf(c[5], 0.0f) * w0 + fmaxf(c[7], 0.0f) * w2;
  const bool odd = (geo.e0 != 0);
  // Over lane bit 0 the lane keeps the column pair of its own parity and sends the other one.
  float keep_lo = odd ? s1 : s0, keep_hi = odd ? s5 : s4;
  const float send_lo = odd ? s0 : s1, send_hi = odd ? s4 : s5;
  keep_lo += __shfl_xor_sync(0xFFFFFFFFu, send_lo, 1);
  keep_hi += __shfl_xor_sync(0xFFFFFFFFu, send_hi, 1);
  // Over lane bit 4 the lane keeps one of the two remaining columns.
  const bool high = (geo.p != 0);
  const float other = __shfl_xor_sync(0xFFFFFFFFu, high ? keep_lo : keep_hi, 16);
  if constexpr (kH < 8) {
    return high ? other : keep_lo;
  } else {
    return (high ? keep_hi : keep_lo) + other;
  }
}

// ============================================================================
// Mode A, regrouped. It writes the same bytes as the general kernel of `mla_indexer_v4.cu`; the
// entry there says which shapes go to which.
//    A CTA of 4 warps scores rows of a sequence against the same 128-key tile. The keys of the
//    tile stay in registers (one key per lane, B operand of m8n8k4, dequantised straight from
//    the INT8 cache) for all rows of the tile; Q of a row is staged once per CTA in shared memory
//    (A operand).
//    The CTAs resident per SM bound the registers of a thread (mode_a_grouped_ctas_per_sm): with 4
//    and 8 heads four CTAs fit (at most 128 registers), with 32 heads three (at most 168), whose 64
//    key and 32 accumulator registers are fixed. The Q staging and the A fragments are addressed
//    from one register each to leave the rest for fragments loaded ahead of their MMA.
//    Supports q_is_ag_layout: 0=flat, 1=separate AG Q/W, 2=packed Q+W AG.
// ============================================================================

constexpr int mode_a_grouped_ctas_per_sm(int heads) { return heads == 32 ? 3 : 4; }

template <int kH, bool EmitBlkMax>
__global__ __launch_bounds__(kKeyTile, mode_a_grouped_ctas_per_sm(kH)) void
mla_index_score_int8_mode_a_grouped_kernel(
    const __half* __restrict__ q_idx_fp16,
    const int8_t* __restrict__ k_idx_cache_i8,
    const float* __restrict__ k_idx_scales_fp32,
    const float* __restrict__ q_weights_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ owned_lb,
    const int32_t* __restrict__ owned_counts, __half* __restrict__ out_scores,
    __half* __restrict__ out_blk_max, int32_t num_rows, int32_t page_size_comp,
    int32_t max_blocks_per_seq, int32_t max_owned_blocks, int32_t ratio,
    int32_t score_stride, int32_t dcp_size, int32_t dcp_mask, int32_t dcp_shift,
    int32_t dcp_rank, int32_t virtual_dummy_block, int32_t phys_dummy_block,
    int32_t q_layout, int32_t t_tile) {
  static_assert(kH == 32 || kH == 8 || kH == 4, "kH must be 32, 8, or 4");
  constexpr int kNT = (kH + 7) / 8;                // 8-head tiles
  constexpr int kQRows = kNT * 8;                  // staged head rows (4 heads: 4 zero rows)
  constexpr int kChunks = kHeadDim / 8;            // 16-byte chunks (8 halves) of a Q row
  constexpr int kStage = (kH >= 8) ? kH * kChunks / kKeyTile : 1;  // Q chunks a thread stages
  // Chunks between the staged rows of two heads: one more than a row holds, so that the same chunk
  // of the 8 head rows a lane group reads per k-step falls on 8 different bank groups (272 bytes
  // apart, 16 modulo the 128 bytes of the banks) and a lane reads all of it at constant offsets
  // from one address.
  constexpr int kRowChunks = kChunks + 1;

  // Q and the head weights of a row, two buffers: staging row n + 1 needs no barrier against the
  // reads of row n (the barrier of row n + 1 already follows them).
  __shared__ alignas(16) uint4 qs[2][kQRows * kRowChunks];
  __shared__ float ws[2][kQRows];

  const ModeAView view{token_to_seq,  positions,        block_table,
                       owned_lb,      owned_counts,     out_scores,
                       out_blk_max,   num_rows,         score_stride,
                       page_size_comp, max_blocks_per_seq, max_owned_blocks,
                       ratio,         dcp_mask,         dcp_shift,
                       dcp_rank,      virtual_dummy_block, phys_dummy_block,
                       t_tile};

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const VoltaLane geo(lane);
  const QwLayout<kH> lay(num_rows, dcp_size, q_layout);
  const __half neg_inf = idx_neg_inf_half();

  // Q staging: the thread stages chunk c0 of the heads h0 + 8 u (u < kStage). h0 < 8 and the heads
  // of a rank block are a power of two, so head h0 + 8 u lies q_head(8 u) behind head h0 in the
  // source and 8 u rows behind it in the buffer: the thread keeps one source and one destination
  // offset in registers, not kStage of each. With 4 heads only the threads of heads 0..3 stage.
  static_assert(kKeyTile == 8 * kChunks, "a thread stages one chunk of every eighth head");
  const int h0 = tid / kChunks, c0 = tid % kChunks;
  const bool stages_q = (h0 < kH);
  const int64_t q_src0 = stages_q ? lay.q_head(h0) + 8 * c0 : 0;
  const int q_dst0 = h0 * kRowChunks + c0;
  // The weight of head tid is staged by thread tid (kH <= kKeyTile).
  const int64_t w_src = (tid < kH) ? lay.w_head(tid) : 0;
  // A fragments of the lane: chunk m of head row nt * 8 + r.
  const int a_base = geo.r * kRowChunks;
  if constexpr (kH < 8) {
    // The padding head rows 4..7 of both buffers are zero Q with zero weight for the whole launch.
    for (int i = tid; i < 2 * (kQRows - kH) * kRowChunks; i += kKeyTile) {
      const int buf = i / ((kQRows - kH) * kRowChunks);
      qs[buf][kH * kRowChunks + i % ((kQRows - kH) * kRowChunks)] =
          make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 2 * (kQRows - kH)) {
      ws[tid / (kQRows - kH)][kH + tid % (kQRows - kH)] = 0.0f;
    }
  }

  uint4 kb[kChunks];  // B fragments of the lane's key: dims 8 m .. 8 m + 7
  int32_t gcol_out = -1;
  int q_buf = 0;

  auto on_tile = [&](const TileKey& key) {
    gcol_out = __shfl_sync(0xFFFFFFFFu, key.gcol, geo.key_slot());
    const int64_t ridx = __shfl_sync(0xFFFFFFFFu, key.ridx, geo.key_slot());
    if (ridx < 0) {
#pragma unroll
      for (int m = 0; m < kChunks; ++m) kb[m] = make_uint4(0u, 0u, 0u, 0u);
      return;
    }
    const uint4* row = reinterpret_cast<const uint4*>(k_idx_cache_i8 + ridx * kHeadDim);
    uint4 raw[kChunks / 2];
#pragma unroll
    for (int i = 0; i < kChunks / 2; ++i) raw[i] = __ldg(row + i);
    const float sc0 = __ldg(k_idx_scales_fp32 + ridx * 2);
    const float sc1 = __ldg(k_idx_scales_fp32 + ridx * 2 + 1);
#pragma unroll
    for (int i = 0; i < kChunks / 2; ++i) {
      const float sc = (i < kChunks / 4) ? sc0 : sc1;
      kb[2 * i] = idx_dequant_i8x8_fast(make_uint2(raw[i].x, raw[i].y), sc);
      kb[2 * i + 1] = idx_dequant_i8x8_fast(make_uint2(raw[i].z, raw[i].w), sc);
    }
  };

  // The staged Q chunks and weight of the next row are fetched while the tensor cores work on this
  // one.
  uint4 q_pre[kStage];
  float w_pre = 0.0f;
  int32_t q_pre_row = -1;
  auto fetch_row = [&](int32_t row) {
    const __half* q_tok = q_idx_fp16 + static_cast<int64_t>(row) * lay.q_tok_stride;
    if (stages_q) {
#pragma unroll
      for (int u = 0; u < kStage; ++u) {
        q_pre[u] = __ldg(reinterpret_cast<const uint4*>(q_tok + q_src0 + lay.q_head(8 * u)));
      }
    }
    if (tid < kH) {
      w_pre = __ldg(q_weights_fp32 + static_cast<int64_t>(row) * lay.w_tok_stride + w_src);
    }
    q_pre_row = row;
  };

  auto on_token = [&](int32_t row, int32_t vis, int32_t col0, int32_t next_row) {
    uint4* qb = qs[q_buf];
    float* wb = ws[q_buf];
    if (q_pre_row != row) fetch_row(row);
    if (stages_q) {
#pragma unroll
      for (int u = 0; u < kStage; ++u) qb[q_dst0 + u * 8 * kRowChunks] = q_pre[u];
    }
    if (tid < kH) wb[tid] = w_pre;
    __syncthreads();
    if (next_row >= 0) fetch_row(next_row);

    float acc[kNT][8];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[nt][e] = 0.0f;
#pragma unroll
    for (int m = 0; m < kChunks; ++m) {
#pragma unroll
      for (int nt = 0; nt < kNT; ++nt) {
        const uint4 a = qb[a_base + m + nt * 8 * kRowChunks];
        MLA_IDX4_MMA_8N8K4(acc[nt], a.x, a.y, kb[m].x, kb[m].y);
        MLA_IDX4_MMA_8N8K4(acc[nt], a.z, a.w, kb[m].z, kb[m].w);
      }
    }
    q_buf ^= 1;

    float part[kNT];
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
      part[nt] = head_sum_scatter<kH>(acc[nt], wb[nt * 8 + geo.row_a],
                                      wb[nt * 8 + geo.row_a + 2], geo);
    }
    float tot = part[0];
    if constexpr (kNT == 4) tot += part[1] + part[2] + part[3];

    const bool ok = (gcol_out >= 0) && (gcol_out < vis);
    const __half hv = ok ? __float2half_rn(tot) : neg_inf;
    const int32_t j = warp * 32 + geo.key_slot();
    if ((col0 + j) < score_stride) {
      out_scores[static_cast<int64_t>(row) * score_stride + col0 + j] = hv;
    }
    if constexpr (EmitBlkMax) {
      // The 8 keys of a quad pair's block sit on the 8 lanes that differ in bits 0, 1 and 4.
      float bm = blk_max_seed(ok, gcol_out, vis, hv);
      bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1));
      bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2));
      bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 16));
      if ((lane & 19) == 0) {
        const int32_t b_idx = (col0 >> 3) + (j >> 3);
        if (b_idx < (score_stride >> 3)) {
          out_blk_max[static_cast<int64_t>(row) * (score_stride >> 3) + b_idx] = blk_max_half(bm);
        }
      }
    }
  };

  mode_a_tile_loop<EmitBlkMax>(view, on_tile, on_token);
}

// Grid: at most 64 rows take a CTA column per 128 keys (512 beyond 656), longer steps at most 640.
// A CTA row takes about one sequence (the mean number of rows), so that it loads one key tile per
// column tile and batches of equal short sequences leave no CTA row partly empty. Longer sequences
// are cut into several CTA rows: more CTAs even out the SMs better than the extra key loads cost,
// with 32 heads (more work per row) at fewer rows than with 8 and 4.
inline void launch_mla_index_mode_a_grouped(const OnecatMlaIndexInt8Desc* desc, int32_t dcp_size,
                                            int32_t dcp_mask, int32_t dcp_shift, int32_t q_layout,
                                            cudaStream_t stream) {
  const int32_t rows_per_seq = (desc->num_rows + desc->num_seqs - 1) / desc->num_seqs;
  const int32_t t_tile = std::min<int32_t>(desc->idx_heads == 32 ? 16 : 32, rows_per_seq);
  const int32_t max_gx = std::max<int32_t>(1, (desc->score_stride + kKeyTile - 1) / kKeyTile);
  const int32_t gx = (desc->num_rows <= 64) ? ((max_gx <= 656) ? max_gx : 512)
                                            : std::min<int32_t>(max_gx, 640);
  const int32_t gy = std::max<int32_t>(
      1, std::min<int32_t>((desc->num_rows + t_tile - 1) / t_tile, 65535));
  auto launch = [&](auto fn) {
    fn<<<dim3(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy)), kKeyTile, 0, stream>>>(
        static_cast<const __half*>(desc->q_idx_fp16),
        static_cast<const int8_t*>(desc->k_idx_cache_i8), desc->k_idx_scales_fp32,
        desc->q_weights_fp32, desc->block_table, desc->token_to_seq, desc->positions,
        desc->out_owned_lb, desc->out_owned_counts,
        static_cast<__half*>(desc->out_scores_fp16), static_cast<__half*>(desc->out_blk_max_fp16),
        desc->num_rows, desc->page_size_comp, desc->max_blocks_per_seq, desc->max_owned_blocks,
        desc->ratio, desc->score_stride, dcp_size, dcp_mask, dcp_shift, desc->dcp_rank,
        desc->virtual_dummy_block, desc->phys_dummy_block, q_layout, t_tile);
  };
  const bool emit_bm = (desc->out_blk_max_fp16 != nullptr);
  auto launch_heads = [&](auto with_bm, auto without_bm) {
    if (emit_bm) {
      launch(with_bm);
    } else {
      launch(without_bm);
    }
  };
  if (desc->idx_heads == 32) {
    launch_heads(mla_index_score_int8_mode_a_grouped_kernel<32, true>,
                 mla_index_score_int8_mode_a_grouped_kernel<32, false>);
  } else if (desc->idx_heads == 8) {
    launch_heads(mla_index_score_int8_mode_a_grouped_kernel<8, true>,
                 mla_index_score_int8_mode_a_grouped_kernel<8, false>);
  } else {
    launch_heads(mla_index_score_int8_mode_a_grouped_kernel<4, true>,
                 mla_index_score_int8_mode_a_grouped_kernel<4, false>);
  }
}

}  // namespace
