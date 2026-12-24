// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) grouped-GQA split-K decode/verify attention (head_dim 64/128;
// FP16, INT8, FP8 KV).
//
// Same contract as flash_v100_paged_gqa_decode_kernel
// (paged_attn_decode_gqa.cu): one CTA per (sequence, KV head, 32-row query
// tile, split), K and V loaded once for up to 32 grouped queries, online
// softmax in the log2 domain, FP16 partial outputs and natural-log LSE for the
// split-K combine, element-wise output stores for an output that is not 16-byte
// aligned. Q must be 4-byte aligned; the launcher in paged_attn_decode_gqa.cu
// keeps the Volta kernel for any other Q. The route (paged_gqa_decode_takes)
// sends at most 32 grouped queries, so a second query tile is not reached.
// Above 16 (paged_gqa_decode_wide, FP16 KV) Q is staged in shared memory,
// below it is read from global memory. The math runs on mma.sync.m16n8k8 +
// ldmatrix instead of the emulated m8n8k4:
//   S^T = K . Q^T: M = 16 keys (A from K through ldmatrix),
//                  N = 8 queries of the warp, k = head_dim
//   O^T += V^T . P^T: M = 16 head-dim rows (A from V through ldmatrix.trans),
//                     N = 8 queries, k = 8 keys
// Every lane (g = lane / 4, t = lane % 4) holds key g (and g + 8) of the 16-key
// block for queries 2t and 2t + 1, so the row statistics are a three-step
// shuffle over g and the O^T accumulators are rescaled lane-locally. P goes
// through a small shared tile because the B operand of the PV product wants
// queries along the lane groups. STRICT HYGIENE: Zero Torch / Python / getenv.
// lmem == 0.

#include "paged_attn_decode_gqa_sm75.h"

#include "../common/ldmatrix_sm75.cuh"
#include "../common/mma_sm75.cuh"
#include "paged_attn_common.cuh"

namespace onecat::sm75 {
namespace {

constexpr int kBm = 32;   // grouped query rows per CTA
constexpr int kBn = 32;   // keys per tile
constexpr int kPLd = 40;  // P tile row stride (halves), conflict-free u32 reads

// Max / sum over the eight lanes that share t (lane bits 2..4).
__device__ __forceinline__ float max_over_g(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
  return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
}

__device__ __forceinline__ float sum_over_g(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  return v + __shfl_xor_sync(0xFFFFFFFFu, v, 16);
}

// 32 keys x kHeadDim of K or V into the padded shared tile (FP16 values; INT8 /
// FP8 are converted exactly like the Volta loader: /128 and /256 are folded
// into the scales).
template <int kHeadDim, OnecatKvCodec kCodec>
__device__ __forceinline__ void load_tile(__half* s_tile, const void* cache,
                                          const int64_t* s_slot_head,
                                          const uint8_t* s_valid, int tid) {
  constexpr int kLd = kHeadDim + 8;
  constexpr int kCols8 = kHeadDim / 8;
  constexpr int kRounds = kBn * kCols8 / 128;
  // All global loads are issued before the first shared store so that their
  // latencies overlap (INT8 / FP8: one round at a time, the conversion keeps
  // the loaded words in registers and two rounds spill at the 128-register
  // budget of 4 CTAs per SM).
  constexpr int kBatch = (kCodec == ONECAT_KV_FP16) ? kRounds : 1;
  constexpr int kUnroll = (kCodec == ONECAT_KV_FP16) ? 1 : 2;
#pragma unroll kUnroll
  for (int i0 = 0; i0 < kRounds; i0 += kBatch) {
    uint4 out[kBatch];
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      const int idx = tid + (i0 + b) * 128;
      const int row = idx / kCols8;
      const int c8 = idx - row * kCols8;
      const bool valid = (s_valid[row] != 0u);
      const int64_t elem = s_slot_head[row] * kHeadDim + c8 * 8;
      out[b] = make_uint4(0u, 0u, 0u, 0u);
      if constexpr (kCodec == ONECAT_KV_FP16) {
        if (valid) {
          out[b] = __ldg(reinterpret_cast<const uint4*>(
              static_cast<const __half*>(cache) + elem));
        }
      } else {
        if (valid) {
          const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
              static_cast<const uint8_t*>(cache) + elem));
          if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
            out[b] = make_uint4(int8x2_to_half2_div128(raw.x, 0x4140u),
                                int8x2_to_half2_div128(raw.x, 0x4342u),
                                int8x2_to_half2_div128(raw.y, 0x4140u),
                                int8x2_to_half2_div128(raw.y, 0x4342u));
          } else {
            out[b] = make_uint4(e4m3x2_to_half2_div256(raw.x, 0x4140u),
                                e4m3x2_to_half2_div256(raw.x, 0x4342u),
                                e4m3x2_to_half2_div256(raw.y, 0x4140u),
                                e4m3x2_to_half2_div256(raw.y, 0x4342u));
          }
        }
      }
    }
#pragma unroll
    for (int b = 0; b < kBatch; ++b) {
      const int idx = tid + (i0 + b) * 128;
      const int row = idx / kCols8;
      const int c8 = idx - row * kCols8;
      *reinterpret_cast<uint4*>(s_tile + row * kLd + c8 * 8) = out[b];
    }
  }
}

// Q^T fragment (d = 8 j + 2t, +1) of the lane's query. kShared reads the shared
// copy of Q, which holds zeros for rows beyond the tile; otherwise ptr is in
// global memory and null for those rows. Q is 4-byte aligned (the launcher
// keeps the Volta kernel otherwise): element-wise loads in the QK loop cost the
// INT8 / FP8 head_dim 128 instances a spill at their 128-register budget.
template <bool kShared>
__device__ __forceinline__ uint32_t q_frag(const __half* ptr, int j) {
  if constexpr (kShared) {
    return *reinterpret_cast<const uint32_t*>(ptr + j * 8);
  } else {
    if (ptr == nullptr) return 0u;
    return __ldg(reinterpret_cast<const uint32_t*>(ptr + j * 8));
  }
}

// Eight FP16 values to global memory: one 16-byte store, element by element
// when unaligned.
__device__ __forceinline__ void store_row8(__half* dst, uint4 val) {
  if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
    *reinterpret_cast<uint4*>(dst) = val;
  } else {
    // Halves taken from the words in registers: the address of `val` would put
    // it on the stack.
    const uint32_t words[4] = {val.x, val.y, val.z, val.w};
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      dst[2 * j] =
          __ushort_as_half(static_cast<unsigned short>(words[j] & 0xFFFFu));
      dst[2 * j + 1] =
          __ushort_as_half(static_cast<unsigned short>(words[j] >> 16));
    }
  }
}

template <int kHeadDim, OnecatKvCodec kCodec, bool kWide>
__global__ __launch_bounds__(128, 4) void paged_gqa_decode_sm75_kernel(
    PagedGqaDecodeArgs a) {
  constexpr int kLd = kHeadDim + 8;
  constexpr int kKSteps = kHeadDim / 8;    // k8 steps of the QK product
  constexpr int kDBlocks = kHeadDim / 16;  // 16-row blocks of O^T

  // One 32 x kLd tile serves as the K / V tile in the loop and as the epilogue
  // staging area; the wide form adds a tile for Q (s_q, not referenced and so
  // not allocated otherwise).
  __shared__ alignas(16) __half s_kv[kBn * kLd];
  __shared__ alignas(16) __half s_q[kBm * kLd];
  __shared__ alignas(16) __half s_p[kBm * kPLd];
  __shared__ int64_t s_slot_head[kBn];
  __shared__ int64_t s_q_row[kBm];
  __shared__ int32_t s_qi[kBm];
  __shared__ float s_ks[kBn];
  __shared__ float s_vs[kBn];
  __shared__ uint8_t s_valid[kBn];

  const int32_t num_kv_heads = a.num_kv_heads;
  const int32_t seq_kv = static_cast<int32_t>(blockIdx.x);
  const int32_t seq = seq_kv / num_kv_heads;
  const int32_t kv_head = seq_kv - seq * num_kv_heads;
  const int32_t q_tile_base = static_cast<int32_t>(blockIdx.y) * kBm;
  const int32_t split_idx = static_cast<int32_t>(blockIdx.z);
  const int32_t num_splits = a.num_splits;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t gqa_ratio = a.num_q_heads / num_kv_heads;
  const int32_t q_start = a.query_start_loc[seq];
  const int32_t q_len = a.query_start_loc[seq + 1] - q_start;
  const int32_t num_group_queries = q_len * gqa_ratio;
  if (q_tile_base >= num_group_queries) return;

  const int32_t kv_len = a.seq_lens[seq];
  const int32_t prefix_len = kv_len - q_len;
  const int32_t gq_tile_end = min(num_group_queries, q_tile_base + kBm);
  const int32_t qi_min = q_tile_base / gqa_ratio;
  const int32_t qi_max = (gq_tile_end - 1) / gqa_ratio;
  const int32_t q_pos_min = prefix_len + qi_min;
  const int32_t q_pos_max = prefix_len + qi_max;

  const int32_t sliding_window = a.sliding_window;
  const int32_t tile_kv_lo =
      (sliding_window > 0) ? max(0, q_pos_min - sliding_window + 1) : 0;
  int32_t tile_kv_hi = kv_len;
  if (a.is_causal) {
    tile_kv_hi = min(kv_len, q_pos_max + 1);
  } else if (sliding_window > 0) {
    tile_kv_hi = min(kv_len, q_pos_max + sliding_window);
  }

  const int32_t total_kv = max(0, tile_kv_hi - tile_kv_lo);
  const int32_t total_tiles = (total_kv + kBn - 1) / kBn;
  const int32_t base_tiles = total_tiles / num_splits;
  const int32_t rem_tiles = total_tiles - base_tiles * num_splits;
  const int32_t sp_tile_begin =
      split_idx * base_tiles + min(split_idx, rem_tiles);
  const int32_t sp_tile_end =
      sp_tile_begin + base_tiles + (split_idx < rem_tiles ? 1 : 0);

  // (query index, flat output row) of the 32 rows of this tile.
  if (tid < kBm) {
    const int32_t gq = q_tile_base + tid;
    if (gq < num_group_queries) {
      const int32_t qi = gq / gqa_ratio;
      const int32_t qh = kv_head * gqa_ratio + (gq - qi * gqa_ratio);
      s_qi[tid] = qi;
      s_q_row[tid] = static_cast<int64_t>(q_start + qi) * a.num_q_heads + qh;
    } else {
      s_qi[tid] = 0;
      s_q_row[tid] = -1;
    }
  }

  constexpr int32_t kQCols8 = kHeadDim / 8;
  constexpr int32_t kQTotal8 = kBm * kQCols8;
  if (sp_tile_begin >= sp_tile_end) {
    if (num_splits > 1) {
      if (tid < kBm) {
        const int64_t q_row = s_q_row[tid];
        if (q_row >= 0) {
          a.partial_lse[q_row * num_splits + split_idx] = -FLT_MAX;
        }
      }
    } else {
      __syncthreads();
      const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
      for (int32_t i = tid; i < kQTotal8; i += 128) {
        const int32_t r = i / kQCols8;
        const int32_t c8 = i - r * kQCols8;
        const int64_t q_row = s_q_row[r];
        if (q_row >= 0) store_row8(a.output + q_row * kHeadDim + c8 * 8, zero4);
      }
    }
    return;
  }
  __syncthreads();

  if constexpr (kWide) {
#pragma unroll 1
    for (int32_t i = tid; i < kQTotal8; i += 128) {
      const int32_t r = i / kQCols8;
      const int32_t c8 = i - r * kQCols8;
      const int64_t q_row = s_q_row[r];
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (q_row >= 0) {
        // Four word loads: Q is only 4-byte aligned.
        const uint32_t* src = reinterpret_cast<const uint32_t*>(
            a.q + q_row * kHeadDim + c8 * 8);
        v = make_uint4(__ldg(src), __ldg(src + 1), __ldg(src + 2),
                       __ldg(src + 3));
      }
      *reinterpret_cast<uint4*>(s_q + r * kLd + c8 * 8) = v;
    }
    __syncthreads();
  }

  const int32_t sp_kv_begin = tile_kv_lo + sp_tile_begin * kBn;
  const int32_t sp_kv_end = min(tile_kv_hi, tile_kv_lo + sp_tile_end * kBn);

  // B fragments of Q^T (query g of this warp, d = 8 j + 2 t, +1): from the
  // shared copy of the wide form, else straight from global memory (L1
  // resident after the first tile). Keeping them in registers would not fit 128
  // registers.
  const __half* q_frag_ptr;
  if constexpr (kWide) {
    q_frag_ptr = s_q + (warp * 8 + g) * kLd + 2 * t;
  } else {
    const int64_t q_frag_row = s_q_row[warp * 8 + g];
    q_frag_ptr =
        (q_frag_row >= 0) ? (a.q + q_frag_row * kHeadDim + 2 * t) : nullptr;
  }

  // This lane's two queries (even / odd) of the warp's eight.
  const int32_t row_e = warp * 8 + 2 * t;
  const int32_t row_o = row_e + 1;
  const bool warp_active = (q_tile_base + warp * 8 < num_group_queries);
  const bool q_active_e = (q_tile_base + row_e < num_group_queries);
  const bool q_active_o = (q_tile_base + row_o < num_group_queries);
  const int32_t q_pos_e = prefix_len + s_qi[row_e];
  const int32_t q_pos_o = prefix_len + s_qi[row_o];
  const int32_t lo_e =
      (sliding_window > 0) ? max(0, q_pos_e - sliding_window + 1) : 0;
  const int32_t lo_o =
      (sliding_window > 0) ? max(0, q_pos_o - sliding_window + 1) : 0;
  int32_t hi_e = kv_len;
  int32_t hi_o = kv_len;
  if (a.is_causal) {
    hi_e = min(kv_len, q_pos_e + 1);
    hi_o = min(kv_len, q_pos_o + 1);
  } else if (sliding_window > 0) {
    hi_e = min(kv_len, q_pos_e + sliding_window);
    hi_o = min(kv_len, q_pos_o + sliding_window);
  }

  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_log2 = a.softmax_scale * kLog2E;

  float o_acc[kDBlocks][4];
#pragma unroll
  for (int b = 0; b < kDBlocks; ++b) {
#pragma unroll
    for (int c = 0; c < 4; ++c) o_acc[b][c] = 0.0f;
  }
  float m_e = -FLT_MAX, l_e = 0.0f, m_o = -FLT_MAX, l_o = 0.0f;

  const int32_t* seq_blocks =
      a.block_table + static_cast<int64_t>(seq) * a.max_blocks_per_seq;
  const int32_t lm = lane & 7;
  const int32_t lmi = lane >> 3;

  for (int32_t kv_tile = sp_kv_begin; kv_tile < sp_kv_end; kv_tile += kBn) {
    // 1. Physical slot and scales of the 32 keys.
    if (tid < kBn) {
      const int32_t kv_pos = kv_tile + tid;
      uint8_t valid = 0u;
      int64_t sh = 0;
      float ks = 1.0f;
      float vs = 1.0f;
      if (kv_pos < sp_kv_end) {
        const int32_t logical_block = kv_pos / a.block_size;
        const int32_t block_off = kv_pos - logical_block * a.block_size;
        const int32_t phys_block =
            (logical_block >= 0 && logical_block < a.max_blocks_per_seq)
                ? __ldg(seq_blocks + logical_block)
                : -1;
        if (phys_block >= 0) {
          valid = 1u;
          sh = (static_cast<int64_t>(phys_block) * a.block_size + block_off) *
                   num_kv_heads +
               kv_head;
          if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
            ks = __ldg(a.k_scales + sh) * 128.0f;
            vs = __ldg(a.v_scales + sh) * 128.0f;
          } else if constexpr (kCodec == ONECAT_KV_FP8_E4M3) {
            ks = __ldg(a.k_scales + sh) * 256.0f;
            vs = __ldg(a.v_scales + sh) * 256.0f;
          }
        }
      }
      s_valid[tid] = valid;
      s_slot_head[tid] = sh;
      s_ks[tid] = ks * scale_log2;
      s_vs[tid] = vs;
    }
    __syncthreads();

    // 2. S^T = K . Q^T: two 16-key blocks, k8 steps over the head dimension.
    load_tile<kHeadDim, kCodec>(s_kv, a.k_cache, s_slot_head, s_valid, tid);
    __syncthreads();
    float s_acc[2][4];
#pragma unroll
    for (int mb = 0; mb < 2; ++mb) {
#pragma unroll
      for (int c = 0; c < 4; ++c) s_acc[mb][c] = 0.0f;
    }
    if (warp_active) {
#pragma unroll
      for (int mb = 0; mb < 2; ++mb) {
#pragma unroll
        for (int j = 0; j < kKSteps; j += 2) {
          uint32_t r[4];
          ldmatrix_x4(r, s_kv + (mb * 16 + lm + (lmi & 1) * 8) * kLd +
                             (j + (lmi >> 1)) * 8);
          mma_m16n8k8_f16_f32(s_acc[mb], r[0], r[1],
                              q_frag<kWide>(q_frag_ptr, j));
          mma_m16n8k8_f16_f32(s_acc[mb], r[2], r[3],
                              q_frag<kWide>(q_frag_ptr, j + 1));
        }
      }

      // 3. Online softmax: lane (g, t) owns keys g, g + 8 of each block for
      // queries 2t, 2t + 1.
      float tile_max_e = -FLT_MAX, tile_max_o = -FLT_MAX;
#pragma unroll
      for (int mb = 0; mb < 2; ++mb) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int32_t kv_local = mb * 16 + g + ((c >> 1) << 3);
          const bool odd = (c & 1) != 0;
          const int32_t kv_pos = kv_tile + kv_local;
          const bool ok =
              (odd ? q_active_o : q_active_e) && (s_valid[kv_local] != 0u) &&
              (kv_pos >= (odd ? lo_o : lo_e)) && (kv_pos < (odd ? hi_o : hi_e));
          const float ks =
              (kCodec == ONECAT_KV_FP16) ? scale_log2 : s_ks[kv_local];
          s_acc[mb][c] = ok ? (s_acc[mb][c] * ks) : -FLT_MAX;
          if (odd) {
            tile_max_o = fmaxf(tile_max_o, s_acc[mb][c]);
          } else {
            tile_max_e = fmaxf(tile_max_e, s_acc[mb][c]);
          }
        }
      }
      tile_max_e = max_over_g(tile_max_e);
      tile_max_o = max_over_g(tile_max_o);
      const bool has_e = (tile_max_e > -1e30f);
      const bool has_o = (tile_max_o > -1e30f);
      const float m_new_e = has_e ? fmaxf(m_e, tile_max_e) : m_e;
      const float m_new_o = has_o ? fmaxf(m_o, tile_max_o) : m_o;
      const float alpha_e =
          has_e ? ((l_e > 0.0f) ? fast_exp2(m_e - m_new_e) : 0.0f) : 1.0f;
      const float alpha_o =
          has_o ? ((l_o > 0.0f) ? fast_exp2(m_o - m_new_o) : 0.0f) : 1.0f;

      float tile_l_e = 0.0f, tile_l_o = 0.0f;
#pragma unroll
      for (int mb = 0; mb < 2; ++mb) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int32_t kv_local = mb * 16 + g + ((c >> 1) << 3);
          const bool odd = (c & 1) != 0;
          const bool has = odd ? has_o : has_e;
          const float p =
              (has && s_acc[mb][c] > -1e30f)
                  ? fast_exp2(s_acc[mb][c] - (odd ? m_new_o : m_new_e))
                  : 0.0f;
          if (odd) {
            tile_l_o += p;
          } else {
            tile_l_e += p;
          }
          const float scaled =
              (kCodec == ONECAT_KV_FP16) ? p : p * s_vs[kv_local];
          s_p[(odd ? row_o : row_e) * kPLd + kv_local] =
              __float2half_rn(scaled);
        }
      }
      tile_l_e = sum_over_g(tile_l_e);
      tile_l_o = sum_over_g(tile_l_o);
      if (has_e) {
        l_e = l_e * alpha_e + tile_l_e;
        m_e = m_new_e;
      }
      if (has_o) {
        l_o = l_o * alpha_o + tile_l_o;
        m_o = m_new_o;
      }
#pragma unroll
      for (int b = 0; b < kDBlocks; ++b) {
        o_acc[b][0] *= alpha_e;
        o_acc[b][1] *= alpha_o;
        o_acc[b][2] *= alpha_e;
        o_acc[b][3] *= alpha_o;
      }
    }
    __syncthreads();

    // 4. O^T += V^T . P^T.
    load_tile<kHeadDim, kCodec>(s_kv, a.v_cache, s_slot_head, s_valid, tid);
    __syncthreads();
    if (warp_active) {
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const uint32_t p0 = *reinterpret_cast<const uint32_t*>(
            s_p + (warp * 8 + g) * kPLd + (2 * p) * 8 + 2 * t);
        const uint32_t p1 = *reinterpret_cast<const uint32_t*>(
            s_p + (warp * 8 + g) * kPLd + (2 * p + 1) * 8 + 2 * t);
#pragma unroll
        for (int b = 0; b < kDBlocks; ++b) {
          uint32_t r[4];
          ldmatrix_x4_trans(r, s_kv + (p * 16 + lm + (lmi >> 1) * 8) * kLd +
                                   b * 16 + (lmi & 1) * 8);
          mma_m16n8k8_f16_f32(o_acc[b], r[0], r[1], p0);
          mma_m16n8k8_f16_f32(o_acc[b], r[2], r[3], p1);
        }
      }
    }
    __syncthreads();
  }

  // 5. Epilogue: normalized FP16 rows into the dead K/V tile, then coalesced
  // stores (final output when there is one split, FP16 partial + natural-log
  // LSE otherwise).
  const float inv_l_e = (l_e > 0.0f) ? (1.0f / l_e) : 0.0f;
  const float inv_l_o = (l_o > 0.0f) ? (1.0f / l_o) : 0.0f;
  if (warp_active) {
#pragma unroll
    for (int b = 0; b < kDBlocks; ++b) {
      s_kv[row_e * kLd + b * 16 + g] = __float2half_rn(o_acc[b][0] * inv_l_e);
      s_kv[row_o * kLd + b * 16 + g] = __float2half_rn(o_acc[b][1] * inv_l_o);
      s_kv[row_e * kLd + b * 16 + g + 8] =
          __float2half_rn(o_acc[b][2] * inv_l_e);
      s_kv[row_o * kLd + b * 16 + g + 8] =
          __float2half_rn(o_acc[b][3] * inv_l_o);
    }
    if (num_splits > 1 && g == 0) {
      constexpr float kLn2 = 0.69314718055994530942f;
      const int64_t qr_e = s_q_row[row_e];
      if (qr_e >= 0) {
        a.partial_lse[qr_e * num_splits + split_idx] =
            (l_e > 0.0f) ? ((m_e + __log2f(l_e)) * kLn2) : -FLT_MAX;
      }
      const int64_t qr_o = s_q_row[row_o];
      if (qr_o >= 0) {
        a.partial_lse[qr_o * num_splits + split_idx] =
            (l_o > 0.0f) ? ((m_o + __log2f(l_o)) * kLn2) : -FLT_MAX;
      }
    }
  }
  __syncthreads();

#pragma unroll 1
  for (int32_t i = tid; i < kQTotal8; i += 128) {
    const int32_t r = i / kQCols8;
    const int32_t c8 = i - r * kQCols8;
    const int64_t q_row = s_q_row[r];
    if (q_row >= 0) {
      __half* dst =
          (num_splits == 1)
              ? (a.output + q_row * kHeadDim + c8 * 8)
              : (a.partial_o + (q_row * num_splits + split_idx) * kHeadDim +
                 c8 * 8);
      store_row8(dst, *reinterpret_cast<const uint4*>(s_kv + r * kLd + c8 * 8));
    }
  }
}

}  // namespace

template <int kHeadDim, OnecatKvCodec kCodec>
OnecatStatus launch_paged_gqa_decode(dim3 grid, const PagedGqaDecodeArgs& args,
                                     bool wide, cudaStream_t stream) {
  if constexpr (kCodec == ONECAT_KV_FP16) {
    if (wide) {
      paged_gqa_decode_sm75_kernel<kHeadDim, kCodec, true>
          <<<grid, 128, 0, stream>>>(args);
      return onecat::sm70::check_kernel_launch("paged_gqa_decode_sm75_kernel");
    }
  }
  paged_gqa_decode_sm75_kernel<kHeadDim, kCodec, false>
      <<<grid, 128, 0, stream>>>(args);
  return onecat::sm70::check_kernel_launch("paged_gqa_decode_sm75_kernel");
}

template OnecatStatus launch_paged_gqa_decode<64, ONECAT_KV_FP16>(
    dim3, const PagedGqaDecodeArgs&, bool, cudaStream_t);
template OnecatStatus
launch_paged_gqa_decode<64, ONECAT_KV_INT8_PER_TOKEN_HEAD>(
    dim3, const PagedGqaDecodeArgs&, bool, cudaStream_t);
template OnecatStatus launch_paged_gqa_decode<64, ONECAT_KV_FP8_E4M3>(
    dim3, const PagedGqaDecodeArgs&, bool, cudaStream_t);
template OnecatStatus launch_paged_gqa_decode<128, ONECAT_KV_FP16>(
    dim3, const PagedGqaDecodeArgs&, bool, cudaStream_t);
template OnecatStatus
launch_paged_gqa_decode<128, ONECAT_KV_INT8_PER_TOKEN_HEAD>(
    dim3, const PagedGqaDecodeArgs&, bool, cudaStream_t);
template OnecatStatus launch_paged_gqa_decode<128, ONECAT_KV_FP8_E4M3>(
    dim3, const PagedGqaDecodeArgs&, bool, cudaStream_t);

}  // namespace onecat::sm75
