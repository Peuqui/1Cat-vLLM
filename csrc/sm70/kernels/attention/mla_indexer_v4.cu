// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Attention: DCP-Sharded INT8 HMMA884 MLA Indexer Scorer
// (Mode A Full DCP + Mode B Candidate Block Pruning 2048x8, SM70 Volta AOT).
// Local/Global Radix Top-K live in `mla_indexer_topk.cu`.
// The Turing library (ONECAT_TARGET_SM75) scores with the mma.m16n8k8 kernels of
// `mla_indexer_v4_sm75.cu` instead: the scorers below never launch there.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.

#include "kernels/attention/mla_common.cuh"
#include "kernels/attention/mla_indexer_v4_common.cuh"
#if defined(ONECAT_TARGET_SM75)
#include "kernels/attention/mla_indexer_v4_sm75.h"
#endif
#include <atomic>

namespace {

using onecat::mla_index::idx_dcp_filter_block;
using onecat::mla_index::idx_dcp_pow2_shift;
using onecat::mla_index::idx_neg_inf_half;

#define MLA_IDX4_MMA_8N8K4(C, A0, A1, B0, B1)                       \
  asm volatile(                                                     \
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "            \
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "             \
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"                                \
      : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3]), "+f"(C[4]), \
        "+f"(C[5]), "+f"(C[6]), "+f"(C[7])                          \
      : "r"(A0), "r"(A1), "r"(B0), "r"(B1))

// ============================================================================
// 1. Per-Sequence DCP Logical Block Compaction (Deterministic Ascending Order)
// ============================================================================

__global__ __launch_bounds__(1024, 1) void mla_dcp_compact_blocks_kernel(
    const int32_t* __restrict__ block_table,
    int32_t* __restrict__ out_owned_lb, int32_t* __restrict__ out_owned_counts,
    int32_t num_seqs, int32_t max_blocks_per_seq, int32_t scan_blocks,
    int32_t max_owned_blocks, int32_t dcp_mask, int32_t dcp_shift,
    int32_t dcp_rank, int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  __shared__ int32_t s_warp_cnt[2][32];
  __shared__ int32_t s_total;

  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  if (seq >= num_seqs) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int32_t* seq_bt =
      block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
  int32_t* dst_lb = out_owned_lb + static_cast<int64_t>(seq) * max_owned_blocks;
  const bool bt_a16 = ((reinterpret_cast<uintptr_t>(seq_bt) & 15u) == 0u);

  if (tid == 0) s_total = 0;
  __syncthreads();

  for (int32_t base = 0; base < scan_blocks; base += 4096) {
    const int32_t vb0 = __ldg(seq_bt + base);
    if (vb0 < 0 || (virtual_dummy_block > 0 && vb0 == virtual_dummy_block)) break;
    const int buf = (base >> 12) & 1;
    const int32_t lb0 = base + (tid << 2);
    int32_t vbs[4] = {-1, -1, -1, -1};
    if (bt_a16 && lb0 + 3 < scan_blocks) {
      const int4 v4 = __ldg(reinterpret_cast<const int4*>(seq_bt + lb0));
      vbs[0] = v4.x; vbs[1] = v4.y; vbs[2] = v4.z; vbs[3] = v4.w;
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if (lb0 + k < scan_blocks) vbs[k] = __ldg(seq_bt + lb0 + k);
      }
    }
    uint32_t mask4 = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int32_t vb = vbs[k];
      if (vb >= 0 && !(virtual_dummy_block > 0 && vb == virtual_dummy_block) &&
          idx_dcp_filter_block(vb, dcp_mask, dcp_shift, dcp_rank,
                               virtual_dummy_block, phys_dummy_block) >= 0) {
        mask4 |= (1u << k);
      }
    }
    const int32_t cnt4 = __popc(mask4);
    int32_t linc = cnt4;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int32_t n = __shfl_up_sync(0xFFFFFFFFu, linc, off);
      if (lane >= off) linc += n;
    }
    const int32_t lane_off = linc - cnt4;
    if (lane == 31) s_warp_cnt[buf][warp] = linc;
    __syncthreads();

    if (warp == 0) {
      const int32_t wc = s_warp_cnt[buf][lane];
      int32_t winc = wc;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const int32_t n = __shfl_up_sync(0xFFFFFFFFu, winc, off);
        if (lane >= off) winc += n;
      }
      const int32_t base_out = s_total;
      s_warp_cnt[buf][lane] = base_out + (winc - wc);
      if (lane == 31) s_total = base_out + winc;
    }
    __syncthreads();

    if (mask4 != 0u) {
      int32_t pos = s_warp_cnt[buf][warp] + lane_off;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if ((mask4 & (1u << k)) != 0u) {
          if (pos < max_owned_blocks) dst_lb[pos] = lb0 + k;
          ++pos;
        }
      }
    }
  }

  if (tid == 0) out_owned_counts[seq] = min(s_total, max_owned_blocks);
}

// One m8n8k4 fragment layout drives the Volta scorers. A warp is four quad pairs (lanes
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
// 2. Mode A: Volta HMMA884 INT8 Full Local DCP Indexer Scorer (H=32, 8, or 4)
//    Teams of 4 warps score rows of a sequence against the same 128-key tile, two teams taking
//    alternate rows in a step of more than kModeADecodeMaxRows rows. The keys of the tile stay in
//    registers (one key per lane, B operand of m8n8k4, dequantised straight from the INT8 cache)
//    for all rows of the tile; Q of a row is staged once per team in shared memory (A operand).
//    The kernel of one team (decode steps) is bounded to three resident CTAs per SM, i.e. at most
//    168 registers a thread: what a CTA does per key tile before the first row (owned-block
//    indirection, key gather, dequantisation) waits on memory, so a third CTA shortens it, while
//    the rows are bound by the tensor cores either way. The 64 key and up to 32 accumulator
//    registers are fixed; the Q staging and the A fragments are addressed from one register each
//    to leave the rest for fragments loaded ahead of their MMA.
//    Supports q_is_ag_layout: 0=flat, 1=separate AG Q/W, 2=packed Q+W AG.
// ============================================================================

template <int kH, bool EmitBlkMax, int kTeams>
__global__ __launch_bounds__(onecat::mla_index::kKeyTile * kTeams, kTeams == 1 ? 3 : 1) void
mla_index_score_int8_mode_a_kernel(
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
  using namespace onecat::mla_index;
  constexpr int kNT = (kH + 7) / 8;                // 8-head tiles
  constexpr int kQRows = kNT * 8;                  // staged head rows (4 heads: 4 zero rows)
  constexpr int kChunks = kHeadDim / 8;            // 16-byte chunks (8 halves) of a Q row
  constexpr int kStage = (kH >= 8) ? kH * kChunks / kKeyTile : 1;  // Q chunks a thread stages
  // Chunks between the staged rows of two heads: one more than a row holds, so that the same chunk
  // of the 8 head rows a lane group reads per k-step falls on 8 different bank groups (272 bytes
  // apart, 16 modulo the 128 bytes of the banks) and a lane reads all of it at constant offsets
  // from one address.
  constexpr int kRowChunks = kChunks + 1;

  // Q and the head weights of the row of each team, two buffers per team: staging row n + 1 needs
  // no barrier against the reads of row n (the team barrier of row n + 1 already follows them).
  __shared__ alignas(16) uint4 qs[kTeams][2][kQRows * kRowChunks];
  __shared__ float ws[kTeams][2][kQRows];

  const ModeAView view{token_to_seq,  positions,        block_table,
                       owned_lb,      owned_counts,     out_scores,
                       out_blk_max,   num_rows,         score_stride,
                       page_size_comp, max_blocks_per_seq, max_owned_blocks,
                       ratio,         dcp_mask,         dcp_shift,
                       dcp_rank,      virtual_dummy_block, phys_dummy_block,
                       t_tile};

  const int team_tid = static_cast<int>(threadIdx.x) % kKeyTile;
  const int warp = team_tid >> 5, lane = team_tid & 31;
  const VoltaLane geo(lane);
  const QwLayout<kH> lay(num_rows, dcp_size, q_layout);
  const __half neg_inf = idx_neg_inf_half();

  // Q staging: the thread stages chunk c0 of the heads h0 + 8 u (u < kStage). h0 < 8 and the heads
  // of a rank block are a power of two, so head h0 + 8 u lies q_head(8 u) behind head h0 in the
  // source and 8 u rows behind it in the buffer: the thread keeps one source and one destination
  // offset in registers, not kStage of each. With 4 heads only the threads of heads 0..3 stage.
  static_assert(kKeyTile == 8 * kChunks, "a thread stages one chunk of every eighth head");
  const int h0 = team_tid / kChunks, c0 = team_tid % kChunks;
  const bool stages_q = (h0 < kH);
  const int64_t q_src0 = stages_q ? lay.q_head(h0) + 8 * c0 : 0;
  const int q_dst0 = h0 * kRowChunks + c0;
  // The weight of head team_tid is staged by thread team_tid (kH <= kKeyTile).
  const int64_t w_src = (team_tid < kH) ? lay.w_head(team_tid) : 0;
  // A fragments of the lane: chunk m of head row nt * 8 + r.
  const int a_base = geo.r * kRowChunks;
  if constexpr (kH < 8) {
    // The padding head rows 4..7 of both buffers are zero Q with zero weight for the whole launch.
    const int team = static_cast<int>(threadIdx.x) / kKeyTile;
    for (int i = team_tid; i < 2 * (kQRows - kH) * kRowChunks; i += kKeyTile) {
      const int buf = i / ((kQRows - kH) * kRowChunks);
      qs[team][buf][kH * kRowChunks + i % ((kQRows - kH) * kRowChunks)] =
          make_uint4(0u, 0u, 0u, 0u);
    }
    if (team_tid < 2 * (kQRows - kH)) {
      ws[team][team_tid / (kQRows - kH)][kH + team_tid % (kQRows - kH)] = 0.0f;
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
      kb[2 * i] = onecat::mla_detail::dequant_i8x8_fast(make_uint2(raw[i].x, raw[i].y), sc);
      kb[2 * i + 1] = onecat::mla_detail::dequant_i8x8_fast(make_uint2(raw[i].z, raw[i].w), sc);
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
    if (team_tid < kH) {
      w_pre = __ldg(q_weights_fp32 + static_cast<int64_t>(row) * lay.w_tok_stride + w_src);
    }
    q_pre_row = row;
  };

  auto on_token = [&](int32_t row, int32_t vis, int32_t col0, int team, int32_t next_row) {
    uint4* qb = qs[team][q_buf];
    float* wb = ws[team][q_buf];
    if (q_pre_row != row) fetch_row(row);
    if (stages_q) {
#pragma unroll
      for (int u = 0; u < kStage; ++u) qb[q_dst0 + u * 8 * kRowChunks] = q_pre[u];
    }
    if (team_tid < kH) wb[team_tid] = w_pre;
    // Named barrier of the team's 128 threads (id 0 is __syncthreads).
    asm volatile("bar.sync %0, %1;" ::"r"(1 + team), "r"(kKeyTile) : "memory");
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

  mode_a_tile_loop<kTeams, EmitBlkMax>(view, on_tile, on_token);
}

// ============================================================================
// 2b. Mode A H=4 Multi-Query-Parallel Volta HMMA884 Scorer (!is_ag fast path)
//     Packs 2 tokens (2x4 heads = 8 rows) into every m8n8k4 HMMA instruction!
//     - nt in {3, 4}: ALL 8 warps active (2 token-pairs x 4 key-chunks of 32
//       keys) in ONE SINGLE PASS over XOR-swizzled bank-free ks[128][128]!
//     - nt in {1, 2}: ALL 8 warps active (8 key-chunks of 16 keys, 2-way K
//       split reduced in-register via shfl_xor(8) before ReLU)!
//     Direct L1-cached owned_lb + block_table lookup (zero s_row_idx/s_gcol
//     SMEM), early exit for empty tail CTAs, and 1-barrier single-seq M<=4
//     fast path (s_q/vis/w preloaded once before col0 loop), regs <= 96, lmem=0.
// ============================================================================

template <bool EmitBlkMax>
__global__ __launch_bounds__(256, 2) void mla_index_score_int8_mode_a_h4_kernel(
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
    int32_t /*q_layout*/, int32_t t_tile) {
  (void)dcp_size;
  constexpr int kD = 128, kKTile = 128;

  __shared__ alignas(16) uint4 s_ks_u4[kKTile * 16];  // 32,768 B (swizzled)
  __shared__ alignas(16) __half s_q[16][kD + 8];      //  4,352 B (0-conflict)
  __shared__ int64_t s_row_idx[kKTile];               //  1,024 B (pre-resolved)

  const int32_t col_start = static_cast<int32_t>(blockIdx.x) * kKTile;
  if (col_start >= score_stride) return;
  const int32_t col_step = static_cast<int32_t>(gridDim.x) * kKTile;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5, lane = tid & 31;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int sub_t = lane >> 4;
  const int col_a = lane & 2;
  const int h0 = lane & 1;
  const int h2 = h0 + 2;

  const bool p_pow2 = ((page_size_comp & (page_size_comp - 1)) == 0);
  const int32_t p_shift = p_pow2 ? idx_dcp_pow2_shift(page_size_comp) : -1;
  const int32_t p_mask = page_size_comp - 1;
  const __half neg_inf = idx_neg_inf_half();

  const int32_t seq0 =
      (num_rows <= 4 && gridDim.y == 1) ? __ldg(token_to_seq) : -1;
  bool fast_single_seq = (seq0 >= 0);
  for (int32_t t = 1; fast_single_seq && t < num_rows; ++t) {
    if (__ldg(token_to_seq + t) != seq0) fast_single_seq = false;
  }

  auto load_q_tile = [&](int32_t tok_base, int nt_val) {
    const int q_r = tid >> 4, q_c = (tid & 15) << 3;
    const __half* q_base =
        q_idx_fp16 + static_cast<int64_t>(tok_base) * (4 * kD);
    *reinterpret_cast<uint4*>(&s_q[q_r][q_c]) =
        (tid < nt_val * 64)
            ? __ldg(reinterpret_cast<const uint4*>(
                  q_base + (static_cast<int64_t>(q_r) << 7) + q_c))
            : make_uint4(0u, 0u, 0u, 0u);
  };

  int32_t f_total_local = 0;
  int32_t f_vis0 = 0, f_vis1 = 0, f_vis2 = 0, f_vis3 = 0, f_max_vis = 0;
  float f_w0 = 0.0f, f_w2 = 0.0f;
  if (fast_single_seq) {
    f_total_local =
        min(__ldg(owned_counts + seq0) * page_size_comp, score_stride);
    if (col_start >= f_total_local) return;
    auto load_vis = [&](int32_t t) -> int32_t {
      if (t >= num_rows) return 0;
      const int32_t p = __ldg(positions + t);
      return (p >= 0) ? ((p + 1) / ratio) : 0;
    };
    f_vis0 = load_vis(0); f_vis1 = load_vis(1);
    f_vis2 = load_vis(2); f_vis3 = load_vis(3);
    f_max_vis = max(max(f_vis0, f_vis1), max(f_vis2, f_vis3));
    load_q_tile(0, num_rows);
    const int32_t my_dt = (num_rows <= 2) ? sub_t : (((wid & 1) << 1) | sub_t);
    if (my_dt < num_rows) {
      f_w0 = __ldg(q_weights_fp32 + static_cast<int64_t>(my_dt) * 4 + h0);
      f_w2 = __ldg(q_weights_fp32 + static_cast<int64_t>(my_dt) * 4 + h2);
    }
  }

  auto get_gcol = [&](const int32_t* seq_olb, int32_t lc) -> int32_t {
    if (seq_olb == nullptr) return -1;
    const int32_t blk = (p_shift >= 0) ? (lc >> p_shift) : (lc / page_size_comp);
    const int32_t off = (p_shift >= 0) ? (lc & p_mask) : (lc - blk * page_size_comp);
    const int32_t lb = __ldg(seq_olb + blk);
    return (lb >= 0) ? (lb * page_size_comp + off) : -1;
  };
  auto fill_neg_inf_row = [&](int32_t tok_i, int32_t col0) {
    if (tid < kKTile && (col0 + tid) < score_stride) {
      out_scores[static_cast<int64_t>(tok_i) * score_stride + col0 + tid] = neg_inf;
    }
    if constexpr (EmitBlkMax) {
      if (tid < (kKTile >> 3) && ((col0 >> 3) + tid) < (score_stride >> 3)) {
        out_blk_max[static_cast<int64_t>(tok_i) * (score_stride >> 3) +
                    (col0 >> 3) + tid] = neg_inf;
      }
    }
  };
  auto load_ks_tile = [&](int32_t cur_seq, int32_t col0, int32_t valid_cols) {
    const int32_t* seq_olb =
        owned_lb + static_cast<int64_t>(cur_seq) * max_owned_blocks;
    const int32_t* seq_bt =
        block_table + static_cast<int64_t>(cur_seq) * max_blocks_per_seq;
    if (tid < kKTile) {
      int64_t ridx = -1;
      if (tid < valid_cols) {
        const int32_t lc = col0 + tid;
        const int32_t blk =
            (p_shift >= 0) ? (lc >> p_shift) : (lc / page_size_comp);
        const int32_t lb = __ldg(seq_olb + blk);
        if (lb >= 0) {
          const int32_t pb = idx_dcp_filter_block(
              __ldg(seq_bt + lb), dcp_mask, dcp_shift, dcp_rank,
              virtual_dummy_block, phys_dummy_block);
          if (pb >= 0) {
            const int32_t off =
                (p_shift >= 0) ? (lc & p_mask) : (lc % page_size_comp);
            ridx = static_cast<int64_t>(pb) * page_size_comp + off;
          }
        }
      }
      s_row_idx[tid] = ridx;
    }
    __syncthreads();
    uint4 raw_buf[4];
    float sc_buf[4];
    bool ok_buf[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + u * 256, j = i >> 3, c = (i & 7) << 4;
      const int64_t ridx = (j < valid_cols) ? s_row_idx[j] : -1;
      if (ridx >= 0) {
        raw_buf[u] = __ldcs(
            reinterpret_cast<const uint4*>(k_idx_cache_i8 + ridx * kD + c));
        sc_buf[u] = __ldg(k_idx_scales_fp32 + ridx * 2 + (c >> 6));
        ok_buf[u] = true;
      } else {
        raw_buf[u] = make_uint4(0u, 0u, 0u, 0u);
        sc_buf[u] = 0.0f;
        ok_buf[u] = false;
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int i = tid + u * 256, j = i >> 3;
      const int c_u4 = (i & 7) << 1, flip = (i >> 2) & 1;
      const int swz = (j & 3) | ((j & 8) >> 1);
      uint4 lo = make_uint4(0u, 0u, 0u, 0u), hi = make_uint4(0u, 0u, 0u, 0u);
      if (ok_buf[u]) {
        lo = onecat::mla_detail::dequant_i8x8_fast(make_uint2(raw_buf[u].x, raw_buf[u].y),
                                   sc_buf[u]);
        hi = onecat::mla_detail::dequant_i8x8_fast(make_uint2(raw_buf[u].z, raw_buf[u].w),
                                   sc_buf[u]);
      }
      s_ks_u4[(j << 4) | ((c_u4 | flip) ^ swz)] = flip ? hi : lo;
      s_ks_u4[(j << 4) | ((c_u4 | (flip ^ 1)) ^ swz)] = flip ? lo : hi;
    }
  };

  auto reduce_emit_4keys = [&](int32_t col0, const int32_t* seq_olb,
                               int32_t valid_cols, int32_t tok_i, int32_t vis_i,
                               bool tok_active, bool write_lane,
                               int32_t key_base, int32_t blk_in_tile,
                               const float c[8]) {
    const float w0 =
        fast_single_seq
            ? f_w0
            : (tok_active
                   ? __ldg(q_weights_fp32 + static_cast<int64_t>(tok_i) * 4 + h0)
                   : 0.0f);
    const float w2 =
        fast_single_seq
            ? f_w2
            : (tok_active
                   ? __ldg(q_weights_fp32 + static_cast<int64_t>(tok_i) * 4 + h2)
                   : 0.0f);
    float s0 = fmaxf(c[0], 0.0f) * w0 + fmaxf(c[2], 0.0f) * w2;
    float s1 = fmaxf(c[1], 0.0f) * w0 + fmaxf(c[3], 0.0f) * w2;
    float s4 = fmaxf(c[4], 0.0f) * w0 + fmaxf(c[6], 0.0f) * w2;
    float s5 = fmaxf(c[5], 0.0f) * w0 + fmaxf(c[7], 0.0f) * w2;
    s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
    s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
    s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
    s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 1);
    const int32_t j0 = key_base + col_a;
    const bool fast_gcol = (p_shift >= 0 && page_size_comp >= 8);
    int32_t gcol_blk_base = -1;
    if (fast_gcol && seq_olb != nullptr && key_base < valid_cols) {
      const int32_t lc_b = col0 + key_base;
      const int32_t lb_b = __ldg(seq_olb + (lc_b >> p_shift));
      gcol_blk_base = (lb_b >= 0) ? ((lb_b << p_shift) + (lc_b & p_mask)) : -1;
    }
    auto eval_k = [&](int32_t jj, int32_t d8, float sv, __half& out_h) -> float {
      int32_t gcol = -1;
      if (jj < valid_cols && seq_olb != nullptr) {
        gcol = fast_gcol ? ((gcol_blk_base >= 0) ? (gcol_blk_base + d8) : -1)
                         : get_gcol(seq_olb, col0 + jj);
      }
      const bool ok = tok_active && (jj < valid_cols) && (gcol >= 0) && (gcol < vis_i);
      out_h = ok ? __float2half_rn(sv) : neg_inf;
      if constexpr (EmitBlkMax) {
        const bool is_last = ok && (vis_i > 0) && ((gcol >> 3) == ((vis_i - 1) >> 3));
        return is_last ? INFINITY : (ok ? __half2float(out_h) : -INFINITY);
      } else {
        return -INFINITY;
      }
    };
    __half hv0, hv1, hv4, hv5;
    const float b0 = eval_k(j0 + 0, col_a + 0, s0, hv0);
    const float b1 = eval_k(j0 + 1, col_a + 1, s1, hv1);
    const float b4 = eval_k(j0 + 4, col_a + 4, s4, hv4);
    const float b5 = eval_k(j0 + 5, col_a + 5, s5, hv5);
    if (tok_active && write_lane) {
      __half* dst = out_scores + static_cast<int64_t>(tok_i) * score_stride + col0;
      const bool a4 = ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u);
      if (a4 && (col0 + j0 + 1) < score_stride) {
        *reinterpret_cast<half2*>(dst + j0) = __halves2half2(hv0, hv1);
      } else {
        if ((col0 + j0 + 0) < score_stride) dst[j0 + 0] = hv0;
        if ((col0 + j0 + 1) < score_stride) dst[j0 + 1] = hv1;
      }
      if (a4 && (col0 + j0 + 5) < score_stride) {
        *reinterpret_cast<half2*>(dst + j0 + 4) = __halves2half2(hv4, hv5);
      } else {
        if ((col0 + j0 + 4) < score_stride) dst[j0 + 4] = hv4;
        if ((col0 + j0 + 5) < score_stride) dst[j0 + 5] = hv5;
      }
    }
    if constexpr (EmitBlkMax) {
      const float bm4 = fmaxf(fmaxf(b0, b1), fmaxf(b4, b5));
      const float bm8 = fmaxf(bm4, __shfl_xor_sync(0xFFFFFFFFu, bm4, 2));
      if (tok_active && write_lane && col_a == 0) {
        const int32_t b_idx = (col0 >> 3) + blk_in_tile;
        if (b_idx < (score_stride >> 3)) {
          out_blk_max[static_cast<int64_t>(tok_i) * (score_stride >> 3) + b_idx] =
              (isinf(bm8) && (bm8 > 0.0f))
                  ? __ushort_as_half(0x7C00u)
                  : (isfinite(bm8) ? __float2half_rn(bm8) : neg_inf);
        }
      }
    }
  };

  const int32_t t_stride = static_cast<int32_t>(gridDim.y) * t_tile;
  bool ks_dirty = false;
  for (int32_t col0 = col_start; col0 < score_stride; col0 += col_step) {
    if (fast_single_seq && col0 >= f_total_local) break;
    int32_t loaded_seq = -2, loaded_valid_cols = 0;
    bool any_active = false;
    for (int32_t t_beg = static_cast<int32_t>(blockIdx.y) * t_tile;
         t_beg < num_rows; t_beg += t_stride) {
      const int32_t t_end = min(num_rows, t_beg + t_tile);
      for (int32_t tok = t_beg; tok < t_end;) {
        const int32_t cur_seq = fast_single_seq ? seq0 : __ldg(token_to_seq + tok);
        const int32_t* seq_olb =
            (cur_seq >= 0)
                ? (owned_lb + static_cast<int64_t>(cur_seq) * max_owned_blocks)
                : nullptr;
        int32_t vis0 = 0, vis1 = 0, vis2 = 0, vis3 = 0;
        int nt = 1;

        if (fast_single_seq) {
          loaded_valid_cols = min(kKTile, f_total_local - col0);
          any_active = true;
          const int32_t first_gcol = get_gcol(seq_olb, col0);
          if (first_gcol < 0 || first_gcol >= f_max_vis) {
            for (int32_t t = 0; t < num_rows; ++t) fill_neg_inf_row(t, col0);
            tok = t_end;
            continue;
          }
          if (ks_dirty) { __syncthreads(); ks_dirty = false; }
          load_ks_tile(seq0, col0, loaded_valid_cols);
          __syncthreads();  // 1-barrier fast path: syncs both s_q and s_ks_u4!
          ks_dirty = true;
          vis0 = f_vis0; vis1 = f_vis1; vis2 = f_vis2; vis3 = f_vis3;
          nt = num_rows;
        } else {
          int32_t cur_valid = loaded_valid_cols;
          if (cur_seq != loaded_seq) {
            const int32_t ocnt = (cur_seq >= 0) ? __ldg(owned_counts + cur_seq) : 0;
            const int32_t total_local = min(ocnt * page_size_comp, score_stride);
            cur_valid = max(0, min(kKTile, total_local - col0));
            if (cur_valid <= 0) {
              loaded_seq = cur_seq;
              loaded_valid_cols = 0;
              do { ++tok; } while (tok < t_end && __ldg(token_to_seq + tok) == cur_seq);
              continue;
            }
            any_active = true;
          } else if (cur_valid <= 0) {
            ++tok;
            continue;
          }

          const int32_t first_gcol = get_gcol(seq_olb, col0);
          const int32_t pos0 = __ldg(positions + tok);
          vis0 = (cur_seq >= 0 && pos0 >= 0) ? ((pos0 + 1) / ratio) : 0;
          if (first_gcol < 0 || first_gcol >= vis0) {
            fill_neg_inf_row(tok, col0);
            ++tok;
            continue;
          }
          if (cur_seq != loaded_seq) {
            if (ks_dirty) { __syncthreads(); ks_dirty = false; }
            loaded_valid_cols = cur_valid;
            load_ks_tile(cur_seq, col0, loaded_valid_cols);
            loaded_seq = cur_seq;
          }
          auto try_add_tok = [&](int dt, int32_t& vis_out) -> bool {
            if ((tok + dt) < t_end && __ldg(token_to_seq + tok + dt) == cur_seq) {
              const int32_t pn = __ldg(positions + tok + dt);
              const int32_t vn = (pn >= 0) ? ((pn + 1) / ratio) : 0;
              if (first_gcol < vn) { vis_out = vn; nt = dt + 1; return true; }
            }
            return false;
          };
          if (try_add_tok(1, vis1) && try_add_tok(2, vis2)) (void)try_add_tok(3, vis3);
          load_q_tile(tok, nt);
          __syncthreads();  // Syncs both s_q and (if just loaded) s_ks_u4!
          ks_dirty = true;
        }

        if (nt <= 2) {
          const int n_half = qp & 1, k_split = qp >> 1;
          const int b_row = wid * 16 + n_half * 8 + r;
          const int b_swz = (b_row & 3) | ((b_row & 8) >> 1);
          const int k_u4_beg = k_split << 3;
          float c[8] = {};
#pragma unroll 4
          for (int ku = 0; ku < 8; ++ku) {
            const int k_u4 = k_u4_beg + ku;
            const uint4 a0 = *reinterpret_cast<const uint4*>(&s_q[r][k_u4 << 3]);
            const uint4 b0 = s_ks_u4[(b_row << 4) | (k_u4 ^ b_swz)];
            MLA_IDX4_MMA_8N8K4(c, a0.x, a0.y, b0.x, b0.y);
            MLA_IDX4_MMA_8N8K4(c, a0.z, a0.w, b0.z, b0.w);
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            c[i] += __shfl_xor_sync(0xFFFFFFFFu, c[i], 8);
          }
          reduce_emit_4keys(col0, seq_olb, loaded_valid_cols, tok + sub_t,
                            (sub_t == 0) ? vis0 : vis1, (sub_t < nt),
                            (k_split == 0) && ((lane & 1) == 0),
                            wid * 16 + n_half * 8, wid * 2 + n_half, c);
        } else {
          const int pair_id = wid & 1, key_chunk = wid >> 1;
          const int b_row = key_chunk * 32 + qp * 8 + r;
          const int b_swz = (b_row & 3) | ((b_row & 8) >> 1);
          const int q_row = (pair_id << 3) + r;
          float c[8] = {};
#pragma unroll 4
          for (int k_u4 = 0; k_u4 < 16; ++k_u4) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(&s_q[q_row][k_u4 << 3]);
            const uint4 b0 = s_ks_u4[(b_row << 4) | (k_u4 ^ b_swz)];
            MLA_IDX4_MMA_8N8K4(c, a0.x, a0.y, b0.x, b0.y);
            MLA_IDX4_MMA_8N8K4(c, a0.z, a0.w, b0.z, b0.w);
          }
          const int dt = (pair_id << 1) | sub_t;
          const int32_t vis_i = (pair_id == 0) ? ((sub_t == 0) ? vis0 : vis1)
                                               : ((sub_t == 0) ? vis2 : vis3);
          reduce_emit_4keys(col0, seq_olb, loaded_valid_cols, tok + dt, vis_i,
                            (dt < nt), ((lane & 1) == 0),
                            key_chunk * 32 + qp * 8, key_chunk * 4 + qp, c);
        }
        tok += nt;
        if (!fast_single_seq &&
            (tok < t_end || (t_beg + t_stride) < num_rows)) {
          __syncthreads();
          ks_dirty = false;
        }
      }
    }
    if (!any_active) break;
  }
}

// ============================================================================
// 3. Mode B: Compacted Multi-Block Candidate HMMA884 INT8 Indexer Scorer
//    2x uint4 16B loads + zero-I2F PRMT dequant + packed Q+W AG support.
// ============================================================================

template <int kH>
__global__ __launch_bounds__(256, 2) void mla_index_score_int8_mode_b_kernel(
    const __half* __restrict__ q_idx_fp16,
    const int8_t* __restrict__ k_idx_cache_i8,
    const float* __restrict__ k_idx_scales_fp32,
    const float* __restrict__ q_weights_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ cand_blocks, __half* __restrict__ out_scores,
    int32_t num_rows, int32_t page_size_comp, int32_t max_blocks_per_seq,
    int32_t ratio, int32_t score_stride, int32_t num_cand_blocks,
    int32_t dcp_size, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block, int32_t q_layout) {
  static_assert(kH == 32 || kH == 8 || kH == 4, "kH must be 32, 8, or 4");
  constexpr int kD = 128, kKTile = 64, kLD = kD + 8, kHeadGroups = (kH + 7) / 8;

  __shared__ alignas(16) __half ks[kKTile][kLD];
  __shared__ float s_wscores[kHeadGroups][kKTile];
  __shared__ int32_t s_own_bi[256];
  __shared__ int32_t s_own_cb[256];
  __shared__ int32_t s_own_pb[256];
  __shared__ int32_t s_warp_cnt[8];
  __shared__ int32_t s_n_owned;

  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t gx = static_cast<int32_t>(gridDim.x);
  const int32_t cb_beg = (bx * num_cand_blocks) / gx;
  const int32_t cb_end = ((bx + 1) * num_cand_blocks) / gx;
  if (cb_beg >= cb_end) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5, lane = tid & 31;
  const __half neg_inf = idx_neg_inf_half();
  const uint4 neg_inf_u4 =
      make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u);
  const bool p_pow2 = ((page_size_comp & (page_size_comp - 1)) == 0);
  const int32_t p_shift = p_pow2 ? idx_dcp_pow2_shift(page_size_comp) : -1;
  const int32_t p_mask = page_size_comp - 1;

  const int wm = wid >> 1, wn = wid & 1;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b_row = wn * 32 + qp * 8 + r;
  const int q_row = wm * 8 + r;
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int col_a = (lane & 2);
  const int j0 = wn * 32 + qp * 8 + col_a;

  const bool is_ag = (q_layout != 0 && dcp_size > 1);
  const bool is_packed_qw = (q_layout == 2 && dcp_size > 1);
  const int32_t local_h = is_ag ? (kH / dcp_size) : kH;
  const int64_t q_rank_stride_h =
      is_packed_qw ? (static_cast<int64_t>(num_rows) * local_h * (kD + 2))
                   : (static_cast<int64_t>(num_rows) * local_h * kD);
  const int64_t w_rank_stride_f =
      is_packed_qw ? (static_cast<int64_t>(num_rows) * local_h * (kD / 2 + 1))
                   : (static_cast<int64_t>(num_rows) * local_h);
  const int64_t w_in_rank_off_f =
      is_packed_qw ? (static_cast<int64_t>(num_rows) * local_h * (kD / 2)) : 0;

  const bool lane_has_q = (wm < kHeadGroups) && (q_row < kH);
  const bool lane_has_w = (wm < kHeadGroups) && ((wm * 8 + row_a) < kH);

  for (int32_t tok = static_cast<int32_t>(blockIdx.y); tok < num_rows;
       tok += static_cast<int32_t>(gridDim.y)) {
    // 1. Bulk neg_inf fill for this CTA's candidate-block slice (1 uint4/thread).
    __half* out_row = out_scores + static_cast<int64_t>(tok) * score_stride;
    const bool row_a16 = ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u);
    for (int32_t bi = cb_beg + tid; bi < cb_end; bi += 256) {
      const int32_t c0 = bi * 8;
      if (row_a16 && c0 + 8 <= score_stride) {
        *reinterpret_cast<uint4*>(out_row + c0) = neg_inf_u4;
      } else {
        for (int k = 0; k < 8 && c0 + k < score_stride; ++k) {
          out_row[c0 + k] = neg_inf;
        }
      }
    }

    const int32_t seq = __ldg(token_to_seq + tok);
    const int32_t pos = __ldg(positions + tok);
    const int32_t vis = (seq >= 0 && pos >= 0) ? ((pos + 1) / ratio) : 0;
    if (seq < 0 || vis <= 0) continue;

    const int32_t* seq_bt =
        block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
    const int32_t* row_cand =
        cand_blocks + static_cast<int64_t>(tok) * num_cand_blocks;

    const __half* q_ptr = nullptr;
    float w0_val = 0.0f, w2_val = 0.0f;
    if (lane_has_q) {
      if (is_ag) {
        const int rg = q_row / local_h, lh = q_row - rg * local_h;
        q_ptr = q_idx_fp16 + static_cast<int64_t>(rg) * q_rank_stride_h +
                (static_cast<int64_t>(tok) * local_h + lh) * kD;
      } else {
        q_ptr = q_idx_fp16 + (static_cast<int64_t>(tok) * kH + q_row) * kD;
      }
    }
    if (lane_has_w) {
      if (is_ag) {
        const int h0 = wm * 8 + row_a, h2 = h0 + 2;
        const int rg0 = h0 / local_h, rg2 = h2 / local_h;
        w0_val = __ldg(q_weights_fp32 +
                       static_cast<int64_t>(rg0) * w_rank_stride_f +
                       w_in_rank_off_f + static_cast<int64_t>(tok) * local_h +
                       (h0 - rg0 * local_h));
        w2_val = __ldg(q_weights_fp32 +
                       static_cast<int64_t>(rg2) * w_rank_stride_f +
                       w_in_rank_off_f + static_cast<int64_t>(tok) * local_h +
                       (h2 - rg2 * local_h));
      } else {
        w0_val = __ldg(q_weights_fp32 + static_cast<int64_t>(tok) * kH +
                       wm * 8 + row_a);
        w2_val = __ldg(q_weights_fp32 + static_cast<int64_t>(tok) * kH +
                       wm * 8 + row_a + 2);
      }
    }

    // Lazy-load this lane's entire Q row (128 halfs = 16 uint4s) on first owned chunk.
    uint4 q_reg[16];
    bool q_loaded = false;

    for (int32_t c_base = cb_beg; c_base < cb_end; c_base += 256) {
      // 2. Compact DCP-owned candidate blocks in [c_base, min(cb_end, c_base+256)).
      const int32_t bi = c_base + tid;
      int32_t cb = -1, pb = -1;
      if (bi < cb_end) {
        cb = __ldg(row_cand + bi);
        if (cb >= 0 && cb * 8 < vis) {
          const int32_t lb =
              (p_shift >= 0) ? ((cb * 8) >> p_shift) : ((cb * 8) / page_size_comp);
          if (lb >= 0 && lb < max_blocks_per_seq) {
            pb = idx_dcp_filter_block(__ldg(seq_bt + lb), dcp_mask, dcp_shift,
                                      dcp_rank, virtual_dummy_block,
                                      phys_dummy_block);
          }
        }
      }
      const bool take = (pb >= 0);
      const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, take);
      const int32_t lane_off = __popc(ballot & ((1u << lane) - 1u));
      if (lane == 31) s_warp_cnt[wid] = __popc(ballot);
      __syncthreads();
      if (tid == 0) {
        int32_t acc = 0;
        for (int w = 0; w < 8; ++w) {
          const int32_t c = s_warp_cnt[w];
          s_warp_cnt[w] = acc;
          acc += c;
        }
        s_n_owned = acc;
      }
      __syncthreads();
      if (take) {
        const int32_t dst = s_warp_cnt[wid] + lane_off;
        s_own_bi[dst] = bi;
        s_own_cb[dst] = cb;
        s_own_pb[dst] = pb;
      }
      __syncthreads();

      const int32_t n_owned = s_n_owned;
      if (n_owned <= 0) continue;
      if (!q_loaded && wm < kHeadGroups) {
#pragma unroll
        for (int qi = 0; qi < 16; ++qi) {
          q_reg[qi] = lane_has_q
                          ? __ldg(reinterpret_cast<const uint4*>(q_ptr) + qi)
                          : make_uint4(0u, 0u, 0u, 0u);
        }
        q_loaded = true;
      }
      // 3. Score dense 8-block (64-key) owned tiles via HMMA884 (2x uint4 16B loads + PRMT!).
      for (int32_t o0 = 0; o0 < n_owned; o0 += 8) {
        const int32_t cnt_blk = min(8, n_owned - o0);
        const int32_t n_keys = cnt_blk * 8;
        uint4 raw_buf[2];
        float sc_buf[2];
        bool ok_buf[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int i = tid + u * 256, j = i >> 3, c = (i & 7) << 4;
          ok_buf[u] = false;
          raw_buf[u] = make_uint4(0u, 0u, 0u, 0u);
          sc_buf[u] = 0.0f;
          if (j < n_keys) {
            const int bi_loc = o0 + (j >> 3), off8 = j & 7;
            const int32_t gcol = s_own_cb[bi_loc] * 8 + off8;
            if (gcol < vis) {
              const int32_t rib =
                  (p_shift >= 0) ? (gcol & p_mask) : (gcol % page_size_comp);
              const int64_t row_idx =
                  static_cast<int64_t>(s_own_pb[bi_loc]) * page_size_comp + rib;
              raw_buf[u] = __ldg(reinterpret_cast<const uint4*>(
                  k_idx_cache_i8 + row_idx * kD + c));
              sc_buf[u] = __ldg(k_idx_scales_fp32 + row_idx * 2 + (c >> 6));
              ok_buf[u] = true;
            }
          }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int i = tid + u * 256, j = i >> 3, c = (i & 7) << 4;
          if (ok_buf[u]) {
            *reinterpret_cast<uint4*>(&ks[j][c]) = onecat::mla_detail::dequant_i8x8_fast(
                make_uint2(raw_buf[u].x, raw_buf[u].y), sc_buf[u]);
            *reinterpret_cast<uint4*>(&ks[j][c + 8]) = onecat::mla_detail::dequant_i8x8_fast(
                make_uint2(raw_buf[u].z, raw_buf[u].w), sc_buf[u]);
          } else {
            *reinterpret_cast<uint4*>(&ks[j][c]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&ks[j][c + 8]) = make_uint4(0u, 0u, 0u, 0u);
          }
        }
        __syncthreads();

        if (wm < kHeadGroups) {
          float c0[8] = {};
#pragma unroll
          for (int ki = 0; ki < 8; ++ki) {
            const int k = ki * 16;
            const uint4 ba01 = *reinterpret_cast<const uint4*>(&ks[b_row][k]);
            const uint4 ba23 = *reinterpret_cast<const uint4*>(&ks[b_row][k + 8]);
            const uint4 a01 = q_reg[ki * 2];
            const uint4 a23 = q_reg[ki * 2 + 1];
            MLA_IDX4_MMA_8N8K4(c0, a01.x, a01.y, ba01.x, ba01.y);
            MLA_IDX4_MMA_8N8K4(c0, a01.z, a01.w, ba01.z, ba01.w);
            MLA_IDX4_MMA_8N8K4(c0, a23.x, a23.y, ba23.x, ba23.y);
            MLA_IDX4_MMA_8N8K4(c0, a23.z, a23.w, ba23.z, ba23.w);
          }
          float s0 = fmaxf(c0[0], 0.0f) * w0_val + fmaxf(c0[2], 0.0f) * w2_val;
          float s1 = fmaxf(c0[1], 0.0f) * w0_val + fmaxf(c0[3], 0.0f) * w2_val;
          float s4 = fmaxf(c0[4], 0.0f) * w0_val + fmaxf(c0[6], 0.0f) * w2_val;
          float s5 = fmaxf(c0[5], 0.0f) * w0_val + fmaxf(c0[7], 0.0f) * w2_val;
          s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 1);
          s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 1);
          s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
          s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 1);
          if constexpr (kH >= 8) {
            s0 += __shfl_xor_sync(0xFFFFFFFFu, s0, 16);
            s1 += __shfl_xor_sync(0xFFFFFFFFu, s1, 16);
            s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 16);
            s5 += __shfl_xor_sync(0xFFFFFFFFu, s5, 16);
          }
          if ((lane & 17) == 0) {
            s_wscores[wm][j0 + 0] = s0;
            s_wscores[wm][j0 + 1] = s1;
            s_wscores[wm][j0 + 4] = s4;
            s_wscores[wm][j0 + 5] = s5;
          }
        }
        __syncthreads();

        // Vectorized 16B (8-half) block write when full 8-tok block is visible.
        if (tid < cnt_blk) {
          const int bi_loc = o0 + tid;
          const int32_t out_c0 = s_own_bi[bi_loc] * 8;
          const int32_t gcol0 = s_own_cb[bi_loc] * 8;
          const int k0 = tid * 8;
          auto sum_k = [&](int off) -> float {
            float tot = s_wscores[0][k0 + off];
            if constexpr (kHeadGroups == 4) {
              tot += s_wscores[1][k0 + off] + s_wscores[2][k0 + off] +
                     s_wscores[3][k0 + off];
            }
            return tot;
          };
          if (row_a16 && gcol0 + 8 <= vis && out_c0 + 8 <= score_stride) {
            half2 h01 = __floats2half2_rn(sum_k(0), sum_k(1));
            half2 h23 = __floats2half2_rn(sum_k(2), sum_k(3));
            half2 h45 = __floats2half2_rn(sum_k(4), sum_k(5));
            half2 h67 = __floats2half2_rn(sum_k(6), sum_k(7));
            *reinterpret_cast<uint4*>(out_row + out_c0) = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h01),
                *reinterpret_cast<const uint32_t*>(&h23),
                *reinterpret_cast<const uint32_t*>(&h45),
                *reinterpret_cast<const uint32_t*>(&h67));
          } else {
            for (int off = 0; off < 8; ++off) {
              if (gcol0 + off < vis && out_c0 + off < score_stride) {
                out_row[out_c0 + off] = __float2half_rn(sum_k(off));
              }
            }
          }
        }
        __syncthreads();
      }
    }
  }
}

#undef MLA_IDX4_MMA_8N8K4

}  // namespace

// ============================================================================
// C ABI Exports
// ============================================================================

extern "C" {

OnecatStatus onecat_attn_mla_index_score_int8_dcp(
    OnecatSession sess, const OnecatMlaIndexInt8Desc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_score_int8_dcp: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_rows <= 0 || desc->score_stride <= 0) return ONECAT_OK;
  const int32_t dcp_size = (desc->dcp_size > 0) ? desc->dcp_size : 1;
  const bool mode_b = (desc->cand_blocks != nullptr);
  const bool reuse_owned = ((desc->q_is_ag_layout & 0x10) != 0);
  const int32_t q_layout = desc->q_is_ag_layout & 0xF;
  // Ratio 4 (pool of 4 tokens) is only qualified for Mode A: Mode B needs
  // page_size_comp % 8 == 0 and has no ratio-4 test.
  const bool ratio_supported = desc->ratio == 1 || desc->ratio == 2 ||
                               (desc->ratio == 4 && !mode_b);
  if (!desc->q_idx_fp16 || !desc->k_idx_cache_i8 || !desc->k_idx_scales_fp32 ||
      !desc->q_weights_fp32 || !desc->block_table || !desc->token_to_seq ||
      !desc->positions || !desc->out_scores_fp16 ||
      (desc->idx_heads != 4 && desc->idx_heads != 8 && desc->idx_heads != 32) ||
      desc->page_size_comp <= 0 || desc->max_blocks_per_seq <= 0 ||
      !ratio_supported ||
      (dcp_size & (dcp_size - 1)) != 0 || desc->dcp_rank < 0 ||
      desc->dcp_rank >= dcp_size ||
      (q_layout != 0 && dcp_size > 1 && (desc->idx_heads % dcp_size) != 0)) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_score_int8_dcp: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!mode_b &&
      (!desc->out_owned_lb || !desc->out_owned_counts || desc->num_seqs <= 0 ||
       desc->max_owned_blocks <= 0 || desc->max_comp_len <= 0)) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_score_int8_dcp: invalid Mode A args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (mode_b &&
      (desc->num_cand_blocks <= 0 || (desc->page_size_comp % 8) != 0)) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_index_score_int8_dcp: invalid Mode B args");
    return ONECAT_ERR_INVALID_ARG;
  }

  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_attn_mla_index_score_int8_dcp");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t dcp_mask = dcp_size - 1;
  const int32_t dcp_shift = idx_dcp_pow2_shift(dcp_size);

  if (mode_b) {
    const int32_t max_x = std::max<int32_t>(1, (desc->num_cand_blocks + 7) / 8);
    const int32_t target_x =
        (desc->num_rows >= 64)
            ? 4
            : ((desc->num_rows >= 16) ? 8 : ((desc->num_rows <= 8) ? 16 : 32));
    const dim3 grid(
        static_cast<unsigned int>(std::min<int32_t>(max_x, target_x)),
        static_cast<unsigned int>(std::min<int32_t>(desc->num_rows, 65535)));
#if defined(ONECAT_TARGET_SM75)
    return onecat::sm75::mla_index_score_mode_b_launch(*desc, grid, cu_stream);
#else
    auto launch_b = [&](auto fn) {
      fn<<<grid, 256, 0, cu_stream>>>(
          static_cast<const __half*>(desc->q_idx_fp16),
          static_cast<const int8_t*>(desc->k_idx_cache_i8),
          desc->k_idx_scales_fp32, desc->q_weights_fp32, desc->block_table,
          desc->token_to_seq, desc->positions, desc->cand_blocks,
          static_cast<__half*>(desc->out_scores_fp16), desc->num_rows,
          desc->page_size_comp, desc->max_blocks_per_seq, desc->ratio,
          desc->score_stride, desc->num_cand_blocks, dcp_size, dcp_mask,
          dcp_shift, desc->dcp_rank, desc->virtual_dummy_block,
          desc->phys_dummy_block, q_layout);
    };
    if (desc->idx_heads == 32) {
      launch_b(mla_index_score_int8_mode_b_kernel<32>);
    } else if (desc->idx_heads == 8) {
      launch_b(mla_index_score_int8_mode_b_kernel<8>);
    } else {
      launch_b(mla_index_score_int8_mode_b_kernel<4>);
    }
    return onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_attn_mla_index_score_int8_dcp(mode_b)");
#endif
  }

  // Mode A Step 0: Compact DCP-owned logical blocks per sequence (skip when reused!).
  if (!reuse_owned) {
    const int32_t scan_blocks = std::min<int32_t>(
        desc->max_blocks_per_seq,
        (desc->max_comp_len + desc->page_size_comp - 1) / desc->page_size_comp);
    mla_dcp_compact_blocks_kernel<<<static_cast<unsigned int>(desc->num_seqs),
                                    1024, 0, cu_stream>>>(
        desc->block_table, desc->out_owned_lb, desc->out_owned_counts,
        desc->num_seqs, desc->max_blocks_per_seq, scan_blocks,
        desc->max_owned_blocks, dcp_mask, dcp_shift, desc->dcp_rank,
        desc->virtual_dummy_block, desc->phys_dummy_block);
    OnecatStatus st = onecat::detail::check_cuda(
        cudaGetLastError(), "onecat_attn_mla_index_score_int8_dcp(compact)");
    if (st != ONECAT_OK) return st;
  }

#if !defined(ONECAT_TARGET_SM75)
  // Two CTAs of the H=4 fast path need 2 x 38 KB of shared memory per SM. The other Mode A
  // kernels hold 17.25 KB (one team) or 34.5 KB (two teams) and leave the carve-out to the driver,
  // so the key, block-table and Q loads keep their L1.
  static std::atomic<uint32_t> mode_a_carve_mask{0u};
  const uint32_t dbit =
      (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;
  if (dbit == 0u ||
      (mode_a_carve_mask.load(std::memory_order_relaxed) & dbit) == 0u) {
    (void)cudaFuncSetAttribute(mla_index_score_int8_mode_a_h4_kernel<true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(mla_index_score_int8_mode_a_h4_kernel<false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    if (dbit != 0u) {
      mode_a_carve_mask.fetch_or(dbit, std::memory_order_relaxed);
    }
  }
#endif

  // Split Y per sequence for multi-seq decode (M<=64) so each CTA loads `ks` ONCE;
  // for H=4 fast path with M<=16, raise gx cap to 320 so 128K-135K owned keys
  // (<=264 tiles of 128) run 1 tile/CTA with zero 2nd-wave tail imbalance!
  const bool decode_step =
      desc->num_rows <= onecat::mla_index::kModeADecodeMaxRows;
  const int32_t t_tile =
      (decode_step && desc->num_seqs > 1)
          ? std::max<int32_t>(
                1, (desc->num_rows + desc->num_seqs - 1) / desc->num_seqs)
          : 64;
  const int32_t max_gx =
      std::max<int32_t>(1, (desc->score_stride + 127) / 128);
  const int32_t gx =
      decode_step ? ((max_gx <= 656) ? max_gx : 512)
                  : std::min<int32_t>(max_gx, 640);
  const int32_t gy = std::max<int32_t>(
      1, std::min<int32_t>((desc->num_rows + t_tile - 1) / t_tile, 65535));
  const dim3 grid(static_cast<unsigned int>(gx), static_cast<unsigned int>(gy));
#if defined(ONECAT_TARGET_SM75)
  return onecat::sm75::mla_index_score_mode_a_launch(*desc, grid, t_tile, cu_stream);
#else
  const bool use_h4_fast =
      (desc->idx_heads == 4 && (q_layout == 0 || dcp_size <= 1));
  const bool emit_bm = (desc->out_blk_max_fp16 != nullptr);
  auto launch_a = [&](auto fn, int threads, __half* bm_ptr) {
    fn<<<grid, threads, 0, cu_stream>>>(
        static_cast<const __half*>(desc->q_idx_fp16),
        static_cast<const int8_t*>(desc->k_idx_cache_i8),
        desc->k_idx_scales_fp32, desc->q_weights_fp32, desc->block_table,
        desc->token_to_seq, desc->positions, desc->out_owned_lb,
        desc->out_owned_counts, static_cast<__half*>(desc->out_scores_fp16),
        bm_ptr, desc->num_rows, desc->page_size_comp, desc->max_blocks_per_seq,
        desc->max_owned_blocks, desc->ratio, desc->score_stride, dcp_size,
        dcp_mask, dcp_shift, desc->dcp_rank, desc->virtual_dummy_block,
        desc->phys_dummy_block, q_layout, t_tile);
  };
  // A decode step runs the kernel of one team (three CTAs per SM); a larger step the two-team
  // kernel (one CTA per SM) that scores two rows per key tile.
  auto launch_teams = [&](auto one_team, auto two_teams) {
    constexpr int kTile = onecat::mla_index::kKeyTile;
    auto* bm_h = static_cast<__half*>(desc->out_blk_max_fp16);
    if (decode_step) {
      launch_a(one_team, kTile, bm_h);
    } else {
      launch_a(two_teams, 2 * kTile, bm_h);
    }
  };
  if (desc->idx_heads == 32) {
    if (emit_bm) {
      launch_teams(mla_index_score_int8_mode_a_kernel<32, true, 1>,
                   mla_index_score_int8_mode_a_kernel<32, true, 2>);
    } else {
      launch_teams(mla_index_score_int8_mode_a_kernel<32, false, 1>,
                   mla_index_score_int8_mode_a_kernel<32, false, 2>);
    }
  } else if (desc->idx_heads == 8) {
    if (emit_bm) {
      launch_teams(mla_index_score_int8_mode_a_kernel<8, true, 1>,
                   mla_index_score_int8_mode_a_kernel<8, true, 2>);
    } else {
      launch_teams(mla_index_score_int8_mode_a_kernel<8, false, 1>,
                   mla_index_score_int8_mode_a_kernel<8, false, 2>);
    }
  } else if (use_h4_fast) {
    if (emit_bm) {
      launch_a(mla_index_score_int8_mode_a_h4_kernel<true>, 256,
               static_cast<__half*>(desc->out_blk_max_fp16));
    } else {
      launch_a(mla_index_score_int8_mode_a_h4_kernel<false>, 256, nullptr);
    }
  } else if (emit_bm) {
    launch_teams(mla_index_score_int8_mode_a_kernel<4, true, 1>,
                 mla_index_score_int8_mode_a_kernel<4, true, 2>);
  } else {
    launch_teams(mla_index_score_int8_mode_a_kernel<4, false, 1>,
                 mla_index_score_int8_mode_a_kernel<4, false, 2>);
  }
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_attn_mla_index_score_int8_dcp(mode_a)");
#endif
}

}  // extern "C"
