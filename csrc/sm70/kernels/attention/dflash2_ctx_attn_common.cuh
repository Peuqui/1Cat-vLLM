// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Shared pieces of the DFlash2 paged GQA M=8 attention
// kernels: launch constants, argument block, split-K merge and bar/store
// helpers. Included by the Volta kernels (`dflash2_ctx_attn.cu`) and the
// Turing-native kernels (`dflash2_ctx_attn_sm75.cu`) so both share one
// split-K workspace layout and one merge implementation.
#pragma once

#include "qsa_common.cuh"

namespace onecat::dflash2_detail {

inline constexpr int kDfGqaDim = 128;
inline constexpr int kDfGqaTileK = 16;
inline constexpr int kDfGqaSmemLd = 136;
inline constexpr int kDfGqaMaxSplits = 80;


static __device__ __forceinline__ void df_bar_sync_wp64(int wp) {
  switch (wp) {
    case 0:
      asm volatile("bar.sync 1, 64;" ::: "memory");
      break;
    case 1:
      asm volatile("bar.sync 2, 64;" ::: "memory");
      break;
    case 2:
      asm volatile("bar.sync 3, 64;" ::: "memory");
      break;
    default:
      asm volatile("bar.sync 4, 64;" ::: "memory");
      break;
  }
}

static __device__ __forceinline__ void df_stcg_u2(uint2* p, uint2 v) {
  asm volatile("st.global.cg.v2.u32 [%0], {%1,%2};"
               :
               : "l"(p), "r"(v.x), "r"(v.y)
               : "memory");
}

static __device__ __forceinline__ uint2 df_ldcg_u2(const uint2* p) {
  uint2 v;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p));
  return v;
}

static __device__ __forceinline__ unsigned df_atomic_add_acq_rel_gpu(unsigned* addr,
                                                              unsigned val) {
  unsigned prev;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(prev)
               : "l"(addr), "r"(val)
               : "memory");
  return prev;
}

struct DfPagedGqaM8Args {
  const __half* q;
  const __half* kc;
  const __half* vc;
  const int32_t* block_table;
  const int32_t* seq_lens;
  __half* out;
  __half* ws_o;
  float2* ws_ml;
  unsigned* done;  // split-K arrival counters of the caller (zero on entry, zero again on exit)
  int64_t sq_tok, sq_head, so_tok, so_head;
  int64_t sk_block, sk_tok, sk_head, sv_block, sv_tok, sv_head;
  int32_t bt_stride, bt_cols;
  int32_t page_size, page_shift, page_mask;
  int32_t Hq, G, S;
  int32_t window_left;
  bool is_causal;
  float scale;
};

// Shared by the Volta and Turing kernels. Copies one K or V tile (16 keys x 128) of `kRows` rows per iteration into
// shared memory; `tid_in_group` runs over 16 * kRows threads. Out-of-range or
// unmapped keys are zero-filled (masked later by the score mask).
template <int32_t kRows>
__device__ __forceinline__ void df_load_kv_tile(
    const DfPagedGqaM8Args& a, const int32_t* bt, const __half* cache_h,
    int64_t s_blk, int64_t s_tok, int32_t kb, int32_t k_tile_end,
    int32_t page_fast, int32_t off_fast, int32_t tid_in_group,
    __half (*dst)[kDfGqaSmemLd]) {
  const int32_t r0 = tid_in_group >> 4;
  const int32_t c8 = (tid_in_group & 15) << 3;
  if (a.page_shift >= 4) {
    // Whole tile inside one page (page size >= 16 and kb is 16-aligned).
    const __half* base =
        (page_fast >= 0)
            ? (cache_h + static_cast<int64_t>(page_fast) * s_blk +
               static_cast<int64_t>(off_fast + r0) * s_tok + c8)
            : nullptr;
#pragma unroll
    for (int32_t i = 0; i < kDfGqaTileK / kRows; ++i) {
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (base != nullptr && kb + i * kRows + r0 < k_tile_end) {
        v = __ldg(reinterpret_cast<const uint4*>(base + (i * kRows) * s_tok));
      }
      *reinterpret_cast<uint4*>(&dst[i * kRows + r0][c8]) = v;
    }
  } else {
#pragma unroll
    for (int32_t i = 0; i < kDfGqaTileK / kRows; ++i) {
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      const int32_t key = kb + i * kRows + r0;
      if (key < k_tile_end) {
        const int32_t blk =
            (a.page_shift >= 0) ? (key >> a.page_shift) : (key / a.page_size);
        const int32_t off = (a.page_shift >= 0) ? (key & a.page_mask)
                                                : (key - blk * a.page_size);
        if (blk >= 0 && blk < a.bt_cols) {
          const int32_t p = __ldg(bt + blk);
          if (p >= 0) {
            v = __ldg(reinterpret_cast<const uint4*>(
                cache_h + static_cast<int64_t>(p) * s_blk + off * s_tok + c8));
          }
        }
      }
      *reinterpret_cast<uint4*>(&dst[i * kRows + r0][c8]) = v;
    }
  }
}

static __device__ __forceinline__ void df_merge_splits_row(const DfPagedGqaM8Args& a,
                                                    int32_t req, int32_t qh,
                                                    int32_t group_idx,
                                                    int32_t row,
                                                    int32_t active_splits,
                                                    int32_t lane) {
  constexpr int32_t D = kDfGqaDim;
  const int32_t c4 = lane << 2;
  const float2* bml =
      a.ws_ml + (static_cast<int64_t>(group_idx) * 8 + row) * a.S;
  const __half* base_ho =
      a.ws_o + (static_cast<int64_t>(group_idx) * 8 + row) * a.S * D + c4;

  const float2 ml0 = (lane < active_splits) ? qd_ldcg_f2(bml + lane)
                                            : make_float2(-1.0e30f, 0.0f);
  float2 ml1 = make_float2(-1.0e30f, 0.0f);
  float2 ml2 = make_float2(-1.0e30f, 0.0f);
  if (active_splits > 32) {
    if (32 + lane < active_splits) ml1 = qd_ldcg_f2(bml + 32 + lane);
    if (64 + lane < active_splits) ml2 = qd_ldcg_f2(bml + 64 + lane);
  }

  float M = (ml0.y > 0.0f) ? ml0.x : -1.0e30f;
  if (active_splits > 32) {
    if (ml1.y > 0.0f) M = fmaxf(M, ml1.x);
    if (ml2.y > 0.0f) M = fmaxf(M, ml2.x);
  }
#pragma unroll
  for (int32_t mo = 16; mo > 0; mo >>= 1) {
    M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, mo));
  }

  float w0 = (ml0.y > 0.0f) ? (qsa_fast_exp2(ml0.x - M) * ml0.y) : 0.0f;
  float w1 = 0.0f, w2 = 0.0f;
  if (active_splits > 32) {
    if (ml1.y > 0.0f) w1 = qsa_fast_exp2(ml1.x - M) * ml1.y;
    if (ml2.y > 0.0f) w2 = qsa_fast_exp2(ml2.x - M) * ml2.y;
  }
  float den = w0 + w1 + w2;
#pragma unroll
  for (int32_t mo = 16; mo > 0; mo >>= 1) {
    den += __shfl_xor_sync(0xffffffffu, den, mo);
  }
  const float inv_den = (den > 0.0f) ? (1.0f / fmaxf(den, 1.0e-24f)) : 0.0f;
  w0 *= inv_den;
  w1 *= inv_den;
  w2 *= inv_den;

  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  auto accum_u2 = [&](uint2 u, float w) {
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    acc.x = fmaf(w, f0.x, acc.x);
    acc.y = fmaf(w, f0.y, acc.y);
    acc.z = fmaf(w, f1.x, acc.z);
    acc.w = fmaf(w, f1.y, acc.w);
  };
  auto accum_chunk32 = [&](int32_t s_base, int32_t chunk_len, float my_w) {
    int32_t s = 0;
    for (; s + 3 < chunk_len; s += 4) {
      const int32_t sb = s_base + s;
      const uint2 u0 =
          df_ldcg_u2(reinterpret_cast<const uint2*>(base_ho + (sb + 0) * D));
      const uint2 u1 =
          df_ldcg_u2(reinterpret_cast<const uint2*>(base_ho + (sb + 1) * D));
      const uint2 u2 =
          df_ldcg_u2(reinterpret_cast<const uint2*>(base_ho + (sb + 2) * D));
      const uint2 u3 =
          df_ldcg_u2(reinterpret_cast<const uint2*>(base_ho + (sb + 3) * D));
      accum_u2(u0, __shfl_sync(0xffffffffu, my_w, s + 0));
      accum_u2(u1, __shfl_sync(0xffffffffu, my_w, s + 1));
      accum_u2(u2, __shfl_sync(0xffffffffu, my_w, s + 2));
      accum_u2(u3, __shfl_sync(0xffffffffu, my_w, s + 3));
    }
    for (; s < chunk_len; ++s) {
      const uint2 u0 =
          df_ldcg_u2(reinterpret_cast<const uint2*>(base_ho + (s_base + s) * D));
      accum_u2(u0, __shfl_sync(0xffffffffu, my_w, s));
    }
  };

  accum_chunk32(0, min(active_splits, 32), w0);
  if (active_splits > 32) {
    accum_chunk32(32, min(active_splits - 32, 32), w1);
    if (active_splits > 64) {
      accum_chunk32(64, active_splits - 64, w2);
    }
  }

  const half2 h01 = __floats2half2_rn(acc.x, acc.y);
  const half2 h23 = __floats2half2_rn(acc.z, acc.w);
  uint2 u;
  u.x = *reinterpret_cast<const uint32_t*>(&h01);
  u.y = *reinterpret_cast<const uint32_t*>(&h23);
  *reinterpret_cast<uint2*>(a.out + static_cast<int64_t>(req * 8 + row) * a.so_tok +
                            static_cast<int64_t>(qh) * a.so_head + c4) = u;
}

}  // namespace onecat::dflash2_detail
