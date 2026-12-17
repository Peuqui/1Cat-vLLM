// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 SSM: building blocks shared by the chunked WY prefill kernels (GDN, KDA).
//
// Everything here is moved verbatim out of gdn_chunk_prefill.cu so that the KDA kernel can reuse
// it: the HMMA m8n8k4 wrappers and the explicit 8-register accumulator, the 64x64 triangular
// inversion on a shared-memory tile, the A_bar writer and the per-quad dynamic FP16 state scale.
// Nothing in this header knows whether the gate is a scalar (GDN) or per channel (KDA).
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups. lmem == 0.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace onecat::chunk_wy {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
__device__ __forceinline__ void gdn_mma_m8n8k4_rc(
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6,
    float& c7, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),
        "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gdn_mma_m8n8k4_rr(
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6,
    float& c7, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),
        "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void gdn_mma_m8n8k4_cr(
    float& c0, float& c1, float& c2, float& c3, float& c4, float& c5, float& c6,
    float& c7, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.col.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3), "+f"(c4), "+f"(c5), "+f"(c6),
        "+f"(c7)
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#else
__device__ __forceinline__ void gdn_mma_m8n8k4_rc(float&, float&, float&,
                                                  float&, float&, float&,
                                                  float&, float&, uint32_t,
                                                  uint32_t, uint32_t,
                                                  uint32_t) {}
__device__ __forceinline__ void gdn_mma_m8n8k4_rr(float&, float&, float&,
                                                  float&, float&, float&,
                                                  float&, float&, uint32_t,
                                                  uint32_t, uint32_t,
                                                  uint32_t) {}
__device__ __forceinline__ void gdn_mma_m8n8k4_cr(float&, float&, float&,
                                                  float&, float&, float&,
                                                  float&, float&, uint32_t,
                                                  uint32_t, uint32_t,
                                                  uint32_t) {}
#endif

__device__ __forceinline__ float quad_reduce_max_abs(float val) {
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 1));
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 2));
  val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, 16));
  return val;
}

__device__ __forceinline__ int32_t
gdn_find_seq_for_token(int32_t tok, const int32_t* __restrict__ query_start_loc,
                       int32_t num_seqs) {
  if (num_seqs == 1) {
    return 0;
  }
  int32_t lo = 0;
  int32_t hi = num_seqs - 1;
  while (lo < hi) {
    const int32_t mid = lo + ((hi - lo + 1) >> 1);
    if (__ldg(query_start_loc + mid) <= tok) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

// Explicit 8-register MMA accumulator (ZERO arrays -> guaranteed lmem == 0).
struct GdnMma8x32 {
  float v0, v1, v2, v3, v4, v5, v6, v7;

  __device__ __forceinline__ void zero() {
    v0 = 0.0f;
    v1 = 0.0f;
    v2 = 0.0f;
    v3 = 0.0f;
    v4 = 0.0f;
    v5 = 0.0f;
    v6 = 0.0f;
    v7 = 0.0f;
  }

  __device__ __forceinline__ void scale(float s) {
    v0 *= s;
    v1 *= s;
    v2 *= s;
    v3 *= s;
    v4 *= s;
    v5 *= s;
    v6 *= s;
    v7 *= s;
  }

  // Per-row scale of the accumulator in the state layout of the recurrence kernels: v0,v1,v4,v5 sit
  // in one K row, v2,v3,v6,v7 in another (the KDA channel gate decays the K rows of the state).
  __device__ __forceinline__ void scale_rows(float s_lo, float s_hi) {
    v0 *= s_lo;
    v1 *= s_lo;
    v4 *= s_lo;
    v5 *= s_lo;
    v2 *= s_hi;
    v3 *= s_hi;
    v6 *= s_hi;
    v7 *= s_hi;
  }

  __device__ __forceinline__ float max_abs() const {
    const float a01 = fmaxf(fabsf(v0), fabsf(v1));
    const float a23 = fmaxf(fabsf(v2), fabsf(v3));
    const float a45 = fmaxf(fabsf(v4), fabsf(v5));
    const float a67 = fmaxf(fabsf(v6), fabsf(v7));
    return fmaxf(fmaxf(a01, a23), fmaxf(a45, a67));
  }

  __device__ __forceinline__ void mma_rc(uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    gdn_mma_m8n8k4_rc(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void mma_rr(uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    gdn_mma_m8n8k4_rr(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void mma_cr(uint32_t a0, uint32_t a1, uint32_t b0,
                                         uint32_t b1) {
    gdn_mma_m8n8k4_cr(v0, v1, v2, v3, v4, v5, v6, v7, a0, a1, b0, b1);
  }

  __device__ __forceinline__ void store_scaled_half_smem(
      __half* __restrict__ dst, int32_t stride, int32_t k0, int32_t r_e,
      int32_t r_o, int32_t c0, float inv_sc) const {
    *reinterpret_cast<half2*>(dst + (k0 + r_e) * stride + c0 + 0) =
        __floats2half2_rn(v0 * inv_sc, v1 * inv_sc);
    *reinterpret_cast<half2*>(dst + (k0 + r_e) * stride + c0 + 4) =
        __floats2half2_rn(v4 * inv_sc, v5 * inv_sc);
    *reinterpret_cast<half2*>(dst + (k0 + r_o) * stride + c0 + 0) =
        __floats2half2_rn(v2 * inv_sc, v3 * inv_sc);
    *reinterpret_cast<half2*>(dst + (k0 + r_o) * stride + c0 + 4) =
        __floats2half2_rn(v6 * inv_sc, v7 * inv_sc);
  }
};

static __device__ __forceinline__ float gdn_fast_exp2(float x) {
  float out;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

static __device__ __forceinline__ float gdn_fast_sigmoid(float x) {
  return __frcp_rn(1.0f + __expf(-x));
}

// Row stride (floats) of the 64x64 shared tile the inversion works on: odd, so that the column
// walks of the merge stages hit 0 bank conflicts.
constexpr int32_t kInvStride = 65;

// In-place inverse of the unit lower-triangular 64x64 tile `s_A` (1 on the diagonal, the strictly
// lower part holds A, the rest is never read). 256 threads, all of them must call this. `s_tmp`
// is a 32 x kInvStride scratch tile; it may alias memory that is dead at the call (the GDN prep
// kernel reuses its P tile). Ends with a barrier, so the result is visible to every thread.
//
// 4a-1: eight warps invert eight 8x8 diagonal blocks, 4a-2: merge to four 16x16 blocks,
// 4b: merge to two 32x32 blocks, 4c: merge to the 64x64 block, each via s_tmp.
__device__ __forceinline__ void invert_unit_lower_64(float (*s_A)[kInvStride],
                                                     float (*s_tmp)[kInvStride],
                                                     int32_t tid) {
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  // 4a-1: All 8 warps invert eight 8x8 diagonal blocks in parallel.
  {
    const int32_t base = warp * 8;
#pragma unroll
    for (int32_t i = 1; i < 8; ++i) {
      const int32_t r = base + i;
      const float a_rc = (lane < i) ? s_A[r][base + lane] : 0.0f;
      float sum = 0.0f;
#pragma unroll
      for (int32_t m = 1; m < i; ++m) {
        const float nl = __shfl_sync(0xFFFFFFFFu, a_rc, m);
        if (lane < m) {
          sum = __fmaf_rn(nl, s_A[base + m][base + lane], sum);
        }
      }
      if (lane < i) s_A[r][base + lane] = a_rc + sum;
      __syncwarp(0xFFFFFFFFu);
    }
  }
  __syncthreads();  // Also completes the caller's tile flush before s_tmp is written.

  // 4a-2: Merge 8x8 -> four 16x16 blocks via s_tmp (triangular bounds).
  {
    const int32_t blk = tid >> 6;
    const int32_t lr = (tid >> 3) & 7;
    const int32_t lc = tid & 7;
    const int32_t b0 = blk * 16;
    float t = s_A[b0 + 8 + lr][b0 + lc];
    for (int32_t m = lc + 1; m < 8; ++m) {
      t = __fmaf_rn(s_A[b0 + 8 + lr][b0 + m], s_A[b0 + m][b0 + lc], t);
    }
    s_tmp[blk * 8 + lr][lc] = t;
    __syncthreads();
    float a = t;
    for (int32_t m = 0; m < lr; ++m) {
      a = __fmaf_rn(s_A[b0 + 8 + lr][b0 + 8 + m], s_tmp[blk * 8 + m][lc], a);
    }
    s_A[b0 + 8 + lr][b0 + lc] = a;
    __syncthreads();
  }

  // 4b: Merge 16x16 -> two 32x32 blocks via s_tmp (triangular bounds).
  {
    const int32_t lr = tid >> 4;
    const int32_t lc = tid & 15;
    float t10 = s_A[16 + lr][lc];
    float t32 = s_A[48 + lr][32 + lc];
    for (int32_t m = lc + 1; m < 16; ++m) {
      t10 = __fmaf_rn(s_A[16 + lr][m], s_A[m][lc], t10);
      t32 = __fmaf_rn(s_A[48 + lr][32 + m], s_A[32 + m][32 + lc], t32);
    }
    s_tmp[lr][lc] = t10;
    s_tmp[16 + lr][lc] = t32;
    __syncthreads();
    float a10 = t10;
    float a32 = t32;
    for (int32_t m = 0; m < lr; ++m) {
      a10 = __fmaf_rn(s_A[16 + lr][16 + m], s_tmp[m][lc], a10);
      a32 = __fmaf_rn(s_A[48 + lr][48 + m], s_tmp[16 + m][lc], a32);
    }
    s_A[16 + lr][lc] = a10;
    s_A[48 + lr][32 + lc] = a32;
    __syncthreads();
  }

  // 4c: Merge 32x32 -> 64x64 via s_tmp (triangular bounds).
  {
    const int32_t lr = tid >> 3;
    const int32_t c_base = (tid & 7) * 4;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int32_t m = c_base; m < 32; ++m) {
      const float lhs = s_A[32 + lr][m];
      t0 = __fmaf_rn(lhs, s_A[m][c_base + 0], t0);
      t1 = __fmaf_rn(lhs, s_A[m][c_base + 1], t1);
      t2 = __fmaf_rn(lhs, s_A[m][c_base + 2], t2);
      t3 = __fmaf_rn(lhs, s_A[m][c_base + 3], t3);
    }
    s_tmp[lr][c_base + 0] = t0;
    s_tmp[lr][c_base + 1] = t1;
    s_tmp[lr][c_base + 2] = t2;
    s_tmp[lr][c_base + 3] = t3;
    __syncthreads();
    float m0 = t0, m1 = t1, m2 = t2, m3 = t3;
    for (int32_t m = 0; m < lr; ++m) {
      const float lhs = s_A[32 + lr][32 + m];
      m0 = __fmaf_rn(lhs, s_tmp[m][c_base + 0], m0);
      m1 = __fmaf_rn(lhs, s_tmp[m][c_base + 1], m1);
      m2 = __fmaf_rn(lhs, s_tmp[m][c_base + 2], m2);
      m3 = __fmaf_rn(lhs, s_tmp[m][c_base + 3], m3);
    }
    s_A[32 + lr][c_base + 0] = m0;
    s_A[32 + lr][c_base + 1] = m1;
    s_A[32 + lr][c_base + 2] = m2;
    s_A[32 + lr][c_base + 3] = m3;
    __syncthreads();
  }
}

// A_bar = inv[r][c] * beta[c] for r >= c < chunk_len, 0 elsewhere, clamped to the FP16 range, as
// row-major [token][64] FP16 rows of `a_bar_out` starting at token row `tok_base`. 256 threads.
__device__ __forceinline__ void store_a_bar(const float (*s_inv)[kInvStride],
                                            const float* s_beta,
                                            __half* __restrict__ a_bar_out,
                                            int64_t tok_base,
                                            int32_t chunk_len, int32_t tid) {
#pragma unroll
  for (int32_t i = 0; i < 2; ++i) {
    const int32_t idx = tid + i * 256;
    const int32_t r = idx >> 3;
    const int32_t c0 = (idx & 7) * 8;
    if (r < chunk_len) {
      auto eval_ab = [&](int32_t c) -> float {
        const float v = (r >= c && c < chunk_len) ? (s_inv[r][c] * s_beta[c]) : 0.0f;
        return fminf(fmaxf(v, -65504.0f), 65504.0f);
      };
      const half2 h01 = __floats2half2_rn(eval_ab(c0 + 0), eval_ab(c0 + 1));
      const half2 h23 = __floats2half2_rn(eval_ab(c0 + 2), eval_ab(c0 + 3));
      const half2 h45 = __floats2half2_rn(eval_ab(c0 + 4), eval_ab(c0 + 5));
      const half2 h67 = __floats2half2_rn(eval_ab(c0 + 6), eval_ab(c0 + 7));
      *reinterpret_cast<uint4*>(a_bar_out + (tok_base + r) * 64 + c0) =
          make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                     *reinterpret_cast<const uint32_t*>(&h23),
                     *reinterpret_cast<const uint32_t*>(&h45),
                     *reinterpret_cast<const uint32_t*>(&h67));
    }
  }
}

// Dynamic FP16 scale of the recurrent state for one 8-column quad: `warp_max[w][quad]` holds the
// max |value| each of the eight warps saw in that quad. Returns the scale (sc = max / 64, so the
// FP16 operand stays <= 64), its inverse, and whether any lane of the warp holds a non-zero state.
__device__ __forceinline__ void slice_q_scale(const float (*warp_max)[4],
                                              int32_t quad, float& sc,
                                              float& inv_sc, bool& has_h) {
  const float qm =
      fmaxf(fmaxf(fmaxf(warp_max[0][quad], warp_max[1][quad]),
                  fmaxf(warp_max[2][quad], warp_max[3][quad])),
            fmaxf(fmaxf(warp_max[4][quad], warp_max[5][quad]),
                  fmaxf(warp_max[6][quad], warp_max[7][quad])));
  sc = (qm > 1e-30f) ? (qm * (1.0f / 64.0f)) : 0.0f;
  inv_sc = (qm > 1e-30f) ? (64.0f / qm) : 0.0f;
  has_h = (__any_sync(0xFFFFFFFFu, qm > 1e-30f) != 0);
}

}  // namespace onecat::chunk_wy
