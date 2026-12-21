// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Attention: Turing-native INT8 MLA indexer scorer (Mode A and Mode B).
//
// Same descriptor, work split over rows and columns, visibility rules, score layout (FP16, -inf
// where nothing is visible) and `out_blk_max_fp16` as the Volta kernels of `mla_indexer_v4.cu`
// (`mla_index_score_int8_mode_{a,b}_kernel`; the Mode A tile walk and visibility rules are the ones
// of `mla_indexer_v4_common.cuh`, the Mode B bookkeeping is taken from the Volta kernel), but every
// tensor-core op is a native sm_75 mma.m16n8k8 instead of mma.m8n8k4 (HMMA.884), which is slow on
// sm_75:
//   C (16 keys x 8 heads) = K (16 keys x 8 dims) * Q^T (8 dims x 8 heads)
//   A = K, B = Q^T, both fed straight from global memory in fragment layout: lane (g, t) holds
//   keys g and g + 8 and the dims of its 32-column slice, so the keys never pass through shared
//   memory and a Mode A CTA has no barrier (the lanes of a warp exchange the cache rows of their
//   keys by shuffles).
// A lane (g = lane >> 2, t = lane & 3) owns, per 8-head tile, the heads 2t and 2t + 1 of keys g
// and g + 8: the head sum of a key is then a register sum plus two xor shuffles over t. With 4
// heads the tile's heads 4..7 have zero Q and zero weight, so they add +0 to every sum.
//
// The reduction (k) order is free as long as K and Q agree: k-step (v, s) takes the dims
// 8 (4 v + t) + 2 s + {0, 1}, so a lane reads each key as four 8-byte INT8 groups and each
// Q row as four 16-byte vectors, both fully coalesced over the four lanes of a key.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0.

#include "mla_indexer_v4_sm75.h"

#include "kernels/attention/mla_common.cuh"
#include "mla_indexer_v4_common.cuh"

#include "../common/mma_sm75.cuh"

namespace onecat::sm75 {
namespace {

using namespace onecat::mla_index;
using onecat::mla_detail::dequant_i8x8_fast;

constexpr int kD = kHeadDim;
constexpr int kModeAThreads = kKeyTile;         // Mode A: 4 warps x 32 keys = one key tile
constexpr int kModeBThreads = 256;              // Mode B: 8 warps x 16 keys = 16 candidate blocks
constexpr int kKSteps = kD / 8;                 // k-steps of one dot product

struct IndexParams {
  OnecatMlaIndexInt8Desc d;
  int32_t dcp_mask, dcp_shift, q_layout, t_tile;
};

IndexParams make_params(const OnecatMlaIndexInt8Desc& desc, int32_t t_tile) {
  const int32_t dcp_size = (desc.dcp_size > 0) ? desc.dcp_size : 1;
  IndexParams p{};
  p.d = desc;
  p.d.dcp_size = dcp_size;
  p.dcp_mask = dcp_size - 1;
  p.dcp_shift = idx_dcp_pow2_shift(dcp_size);
  p.q_layout = desc.q_is_ag_layout & 0xF;
  p.t_tile = t_tile;
  return p;
}

// Weights of the lane's heads 8 nt + 2 t and 8 nt + 2 t + 1 of one row (zero past kH).
template <int kH>
__device__ __forceinline__ void load_weights(const QwLayout<kH>& lay, const float* w_tok, int t,
                                             float (&w)[(kH + 7) / 8][2]) {
#pragma unroll
  for (int nt = 0; nt < (kH + 7) / 8; ++nt) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int h = 8 * nt + 2 * t + i;
      w[nt][i] = (h < kH) ? __ldg(w_tok + lay.w_head(h)) : 0.0f;
    }
  }
}

// The four 8-column groups (4 v + t) of one INT8 key row, dequantised, in the k-step order above:
// a[4 v + s] is the A register of k-step (v, s). Invalid rows (ridx < 0) are zero.
__device__ __forceinline__ void load_key_regs(const OnecatMlaIndexInt8Desc& d, int64_t ridx, int t,
                                              uint32_t (&a)[16]) {
  if (ridx < 0) {
#pragma unroll
    for (int i = 0; i < 16; ++i) a[i] = 0u;
    return;
  }
  const int8_t* row = static_cast<const int8_t*>(d.k_idx_cache_i8) + ridx * kD;
  uint2 raw[4];
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    raw[v] = __ldg(reinterpret_cast<const uint2*>(row + 8 * (4 * v + t)));
  }
  const float sc0 = __ldg(d.k_idx_scales_fp32 + ridx * 2);
  const float sc1 = __ldg(d.k_idx_scales_fp32 + ridx * 2 + 1);
#pragma unroll
  for (int v = 0; v < 4; ++v) {
    const uint4 h = dequant_i8x8_fast(raw[v], v < 2 ? sc0 : sc1);
    a[4 * v + 0] = h.x;
    a[4 * v + 1] = h.y;
    a[4 * v + 2] = h.z;
    a[4 * v + 3] = h.w;
  }
}

// Score of one key per lane quartet: sum over the lane's heads of w * relu(dot), then the two xor
// shuffles over t that complete the head sum.
template <int kNT>
__device__ __forceinline__ float head_sum(const float (&acc)[kNT][4], int half,
                                          const float (&w)[kNT][2]) {
  float s = 0.0f;
#pragma unroll
  for (int nt = 0; nt < kNT; ++nt) {
    s = fmaf(w[nt][0], fmaxf(acc[nt][2 * half], 0.0f), s);
    s = fmaf(w[nt][1], fmaxf(acc[nt][2 * half + 1], 0.0f), s);
  }
  s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
  s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
  return s;
}

// One 16-key tile (A registers a0 = keys g, a1 = keys g + 8) times the Q fragments of every
// 8-head tile: acc[nt] += K Q_nt^T over all 128 dims.
template <int kNT>
__device__ __forceinline__ void score_tile(const uint32_t (&a0)[16], const uint32_t (&a1)[16],
                                           const uint32_t (&q)[kNT][16], float (&acc)[kNT][4]) {
#pragma unroll
  for (int k = 0; k < kKSteps; ++k) {
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
      mma_m16n8k8_f16_f32(acc[nt], a0[k], a1[k], q[nt][k]);
    }
  }
}

// ============================================================================
// Mode A: all owned columns of the sequence, 128-key tiles x t_tile rows per CTA row.
// ============================================================================

// 32 heads keep 64 key registers, 32 accumulators and the Q fragments live: three CTAs per SM would
// cap them at 168 registers and spill (lmem must be 0), so two.
template <int kH, bool kEmitBlkMax>
__global__ __launch_bounds__(kModeAThreads, kH == 32 ? 2 : 3) void mla_index_score_mode_a_sm75_kernel(
    const IndexParams p) {
  static_assert(kH == 32 || kH == 8 || kH == 4, "kH must be 32, 8 or 4");
  constexpr int kNT = (kH + 7) / 8;
  const OnecatMlaIndexInt8Desc& d = p.d;
  const ModeAView view{d.token_to_seq,
                       d.positions,
                       d.block_table,
                       d.out_owned_lb,
                       d.out_owned_counts,
                       static_cast<__half*>(d.out_scores_fp16),
                       static_cast<__half*>(d.out_blk_max_fp16),
                       d.num_rows,
                       d.score_stride,
                       d.page_size_comp,
                       d.max_blocks_per_seq,
                       d.max_owned_blocks,
                       d.ratio,
                       p.dcp_mask,
                       p.dcp_shift,
                       d.dcp_rank,
                       d.virtual_dummy_block,
                       d.phys_dummy_block,
                       p.t_tile};

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  // Key slot (within the warp's 32 keys) the lane publishes the score of: row (mt, half) =
  // (t >> 1, t & 1) of its quartet.
  const int out_slot = 16 * (t >> 1) + 8 * (t & 1) + g;
  const int j_out = warp * 32 + out_slot;

  // The lane's B column is head 8 nt + g; with 4 heads the lanes g >= 4 hold zero Q.
  const bool q_lane = (g < kH);
  const QwLayout<kH> lay(d.num_rows, d.dcp_size, p.q_layout);
  int64_t q_off[kNT];
#pragma unroll
  for (int nt = 0; nt < kNT; ++nt) q_off[nt] = q_lane ? lay.q_head(8 * nt + g) + 8 * t : 0;
  const __half neg_inf = idx_neg_inf_half();
  const __half* q_all = static_cast<const __half*>(d.q_idx_fp16);
  const int32_t score_stride = d.score_stride;

  // Keys of the lane: i = 2 mt + half is row g + 8 half of the warp's 16-key tile mt.
  uint32_t a[4][16];
  int32_t gcol_out = -1;

  auto on_tile = [&](const TileKey& key) {
    gcol_out = __shfl_sync(0xFFFFFFFFu, key.gcol, out_slot);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      load_key_regs(d, __shfl_sync(0xFFFFFFFFu, key.ridx, 16 * (i >> 1) + 8 * (i & 1) + g), t,
                    a[i]);
    }
  };

  auto on_token = [&](int32_t tok, int32_t vis, int32_t col0, int /*team*/, int32_t /*next_row*/) {
    float acc[2][kNT][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.0f;
    const __half* q_tok = q_all + static_cast<int64_t>(tok) * lay.q_tok_stride;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      uint32_t q[kNT][4];
#pragma unroll
      for (int nt = 0; nt < kNT; ++nt) {
        const uint4 r = q_lane ? __ldg(reinterpret_cast<const uint4*>(q_tok + q_off[nt] + 32 * v))
                               : make_uint4(0u, 0u, 0u, 0u);
        q[nt][0] = r.x;
        q[nt][1] = r.y;
        q[nt][2] = r.z;
        q[nt][3] = r.w;
      }
#pragma unroll
      for (int s = 0; s < 4; ++s) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt) {
            mma_m16n8k8_f16_f32(acc[mt][nt], a[2 * mt][4 * v + s], a[2 * mt + 1][4 * v + s],
                                q[nt][s]);
          }
        }
      }
    }

    float w[kNT][2];
    load_weights<kH>(lay, d.q_weights_fp32 + static_cast<int64_t>(tok) * lay.w_tok_stride, t, w);
    const float s00 = head_sum<kNT>(acc[0], 0, w), s01 = head_sum<kNT>(acc[0], 1, w);
    const float s10 = head_sum<kNT>(acc[1], 0, w), s11 = head_sum<kNT>(acc[1], 1, w);
    // Two levels of selects on the bits of t: the chained form (t == 0 ? .. : t == 1 ? ..) compiled
    // to a divergent branch that made the 4-head blk_max kernel 6 to 9 % slower.
    const float tot_mt0 = (t & 1) ? s01 : s00, tot_mt1 = (t & 1) ? s11 : s10;
    const float tot = (t & 2) ? tot_mt1 : tot_mt0;
    const bool ok = (gcol_out >= 0) && (gcol_out < vis);
    const __half hv = ok ? __float2half_rn(tot) : neg_inf;
    if ((col0 + j_out) < score_stride) {
      view.out_scores[static_cast<int64_t>(tok) * score_stride + col0 + j_out] = hv;
    }
    if constexpr (kEmitBlkMax) {
      // The 8 keys of a block sit on the 8 lanes that differ in bits 2, 3 and 4 (g).
      float bm = blk_max_seed(ok, gcol_out, vis, hv);
      bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 4));
      bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 8));
      bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 16));
      if (g == 0) {
        const int32_t b_idx = (col0 >> 3) + (j_out >> 3);
        if (b_idx < (score_stride >> 3)) {
          view.out_blk_max[static_cast<int64_t>(tok) * (score_stride >> 3) + b_idx] =
              blk_max_half(bm);
        }
      }
    }
  };

  mode_a_tile_loop<1, kEmitBlkMax>(view, on_tile, on_token);
}

// ============================================================================
// Mode B: compacted candidate blocks of one row per CTA row; the Q fragments of the row stay in
// registers, every warp scores 16 keys (two candidate blocks) per step.
// ============================================================================

// Shared-memory lists of the DCP-owned candidates of one step (up to kModeBThreads blocks).
struct OwnedBlocks {
  int32_t bi[kModeBThreads];  // candidate index within the row (output column / 8)
  int32_t cb[kModeBThreads];  // candidate block (key column / 8)
  int32_t pb[kModeBThreads];  // physical block of the owning rank
  int32_t warp_cnt[kModeBThreads / 32];
  int32_t n_owned;
};

// The candidate slice [cb_beg, cb_end) of row `tok`. Every exit is taken by the whole CTA.
template <int kH>
__device__ __forceinline__ void mode_b_row(const IndexParams& p, int32_t tok, int32_t cb_beg,
                                           int32_t cb_end, OwnedBlocks& own) {
  constexpr int kNT = (kH + 7) / 8;
  const OnecatMlaIndexInt8Desc& d = p.d;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const __half neg_inf = idx_neg_inf_half();
  const uint4 neg_inf_u4 = make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u);

  // 1. Bulk -inf fill for this CTA's candidate-block slice.
  const int32_t score_stride = d.score_stride;
  __half* out_row = static_cast<__half*>(d.out_scores_fp16) + static_cast<int64_t>(tok) * score_stride;
  const bool row_a16 = ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u);
  for (int32_t bi = cb_beg + tid; bi < cb_end; bi += kModeBThreads) {
    const int32_t c0 = bi * 8;
    if (row_a16 && c0 + 8 <= score_stride) {
      *reinterpret_cast<uint4*>(out_row + c0) = neg_inf_u4;
    } else {
      for (int k = 0; k < 8 && c0 + k < score_stride; ++k) out_row[c0 + k] = neg_inf;
    }
  }

  const int32_t seq = __ldg(d.token_to_seq + tok);
  const int32_t pos = __ldg(d.positions + tok);
  const int32_t vis = (seq >= 0 && pos >= 0) ? ((pos + 1) / d.ratio) : 0;
  if (seq < 0 || vis <= 0) return;

  const int32_t* seq_bt = d.block_table + static_cast<int64_t>(seq) * d.max_blocks_per_seq;
  const int32_t* row_cand = d.cand_blocks + static_cast<int64_t>(tok) * d.num_cand_blocks;
  const int32_t page = d.page_size_comp;
  const bool p_pow2 = ((page & (page - 1)) == 0);
  const int32_t p_shift = p_pow2 ? idx_dcp_pow2_shift(page) : -1;
  const int32_t p_mask = page - 1;

  // The row's Q fragments (B operand of the 8-head tiles) and this lane's weights; with 4 heads the
  // lanes g >= 4 hold zero Q.
  const QwLayout<kH> lay(d.num_rows, d.dcp_size, p.q_layout);
  const __half* q_tok = static_cast<const __half*>(d.q_idx_fp16) + static_cast<int64_t>(tok) * lay.q_tok_stride;
  uint32_t q[kNT][16];
  float w[kNT][2];
#pragma unroll
  for (int nt = 0; nt < kNT; ++nt) {
    const bool q_lane = (8 * nt + g) < kH;
    const __half* q_row = q_tok + (q_lane ? lay.q_head(8 * nt + g) : 0) + 8 * t;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const uint4 r = q_lane ? __ldg(reinterpret_cast<const uint4*>(q_row + 32 * v))
                             : make_uint4(0u, 0u, 0u, 0u);
      q[nt][4 * v + 0] = r.x;
      q[nt][4 * v + 1] = r.y;
      q[nt][4 * v + 2] = r.z;
      q[nt][4 * v + 3] = r.w;
    }
  }
  load_weights<kH>(lay, d.q_weights_fp32 + static_cast<int64_t>(tok) * lay.w_tok_stride, t, w);

  for (int32_t c_base = cb_beg; c_base < cb_end; c_base += kModeBThreads) {
    // 2. Compact the DCP-owned candidate blocks of [c_base, min(cb_end, c_base + 256)).
    const int32_t bi = c_base + tid;
    int32_t cb = -1, pb = -1;
    if (bi < cb_end) {
      cb = __ldg(row_cand + bi);
      if (cb >= 0 && cb * 8 < vis) {
        const int32_t lb = (p_shift >= 0) ? ((cb * 8) >> p_shift) : ((cb * 8) / page);
        if (lb >= 0 && lb < d.max_blocks_per_seq) {
          pb = idx_dcp_filter_block(__ldg(seq_bt + lb), p.dcp_mask, p.dcp_shift, d.dcp_rank,
                                    d.virtual_dummy_block, d.phys_dummy_block);
        }
      }
    }
    const bool take = (pb >= 0);
    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, take);
    const int32_t lane_off = __popc(ballot & ((1u << lane) - 1u));
    if (lane == 31) own.warp_cnt[warp] = __popc(ballot);
    __syncthreads();
    if (tid == 0) {
      int32_t acc = 0;
      for (int wi = 0; wi < kModeBThreads / 32; ++wi) {
        const int32_t c = own.warp_cnt[wi];
        own.warp_cnt[wi] = acc;
        acc += c;
      }
      own.n_owned = acc;
    }
    __syncthreads();
    if (take) {
      const int32_t dst = own.warp_cnt[warp] + lane_off;
      own.bi[dst] = bi;
      own.cb[dst] = cb;
      own.pb[dst] = pb;
    }
    __syncthreads();

    // 3. Warp w scores the keys of owned blocks 2 w and 2 w + 1 of each group of 16 blocks:
    //    key row g of block 2 w (lane quartet rows g) and of block 2 w + 1 (rows g + 8).
    const int32_t n_owned = own.n_owned;
    for (int32_t o0 = 0; o0 < n_owned; o0 += 16) {
      const int32_t blk0 = o0 + 2 * warp;
      if (blk0 >= n_owned) continue;
      uint32_t a[2][16];
      bool key_ok[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int32_t blk = blk0 + i;
        int64_t ridx = -1;
        if (blk < n_owned) {
          const int32_t gcol = own.cb[blk] * 8 + g;
          if (gcol < vis) {
            const int32_t rib = (p_shift >= 0) ? (gcol & p_mask) : (gcol % page);
            ridx = static_cast<int64_t>(own.pb[blk]) * page + rib;
          }
        }
        key_ok[i] = (ridx >= 0);
        load_key_regs(d, ridx, t, a[i]);
      }
      float acc[kNT][4];
#pragma unroll
      for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[nt][e] = 0.0f;
      score_tile<kNT>(a[0], a[1], q, acc);
      // Lane (g, t): t == 0 publishes block blk0 (row g), t == 1 block blk0 + 1 (row g + 8).
      const float s0 = head_sum<kNT>(acc, 0, w), s1 = head_sum<kNT>(acc, 1, w);
      // key_ok is selected, not indexed with t: a runtime index would put it in local memory.
      if (t < 2 && (t == 0 ? key_ok[0] : key_ok[1])) {
        const int32_t blk = blk0 + t;
        const int32_t out_col = own.bi[blk] * 8 + g;
        if (out_col < score_stride) out_row[out_col] = __float2half_rn(t == 0 ? s0 : s1);
      }
    }
    __syncthreads();
  }
}

// CTA (x, y) takes the candidate slice x of the rows y, y + gridDim.y, ...
template <int kH>
__global__ __launch_bounds__(kModeBThreads, 1) void mla_index_score_mode_b_sm75_kernel(
    const IndexParams p) {
  static_assert(kH == 32 || kH == 8 || kH == 4, "kH must be 32, 8 or 4");
  __shared__ OwnedBlocks own;
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t gx = static_cast<int32_t>(gridDim.x);
  const int32_t cb_beg = (bx * p.d.num_cand_blocks) / gx;
  const int32_t cb_end = ((bx + 1) * p.d.num_cand_blocks) / gx;
  if (cb_beg >= cb_end) return;
  for (int32_t tok = static_cast<int32_t>(blockIdx.y); tok < p.d.num_rows;
       tok += static_cast<int32_t>(gridDim.y)) {
    mode_b_row<kH>(p, tok, cb_beg, cb_end, own);
  }
}

template <int kH>
void launch_mode_a(const IndexParams& p, bool emit_bm, dim3 grid, cudaStream_t stream) {
  if (emit_bm) {
    mla_index_score_mode_a_sm75_kernel<kH, true><<<grid, kModeAThreads, 0, stream>>>(p);
  } else {
    mla_index_score_mode_a_sm75_kernel<kH, false><<<grid, kModeAThreads, 0, stream>>>(p);
  }
}

}  // namespace

OnecatStatus mla_index_score_mode_a_launch(const OnecatMlaIndexInt8Desc& desc, dim3 grid,
                                           int32_t t_tile, cudaStream_t stream) {
  const IndexParams p = make_params(desc, t_tile);
  const bool emit_bm = (desc.out_blk_max_fp16 != nullptr);
  if (desc.idx_heads == 32) {
    launch_mode_a<32>(p, emit_bm, grid, stream);
  } else if (desc.idx_heads == 8) {
    launch_mode_a<8>(p, emit_bm, grid, stream);
  } else {
    launch_mode_a<4>(p, emit_bm, grid, stream);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_index_score_int8_dcp(mode_a sm75)");
}

OnecatStatus mla_index_score_mode_b_launch(const OnecatMlaIndexInt8Desc& desc, dim3 grid,
                                           cudaStream_t stream) {
  const IndexParams p = make_params(desc, 0);
  if (desc.idx_heads == 32) {
    mla_index_score_mode_b_sm75_kernel<32><<<grid, kModeBThreads, 0, stream>>>(p);
  } else if (desc.idx_heads == 8) {
    mla_index_score_mode_b_sm75_kernel<8><<<grid, kModeBThreads, 0, stream>>>(p);
  } else {
    mla_index_score_mode_b_sm75_kernel<4><<<grid, kModeBThreads, 0, stream>>>(p);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_attn_mla_index_score_int8_dcp(mode_b sm75)");
}

}  // namespace onecat::sm75
