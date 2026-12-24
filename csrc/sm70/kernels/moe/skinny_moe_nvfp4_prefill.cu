// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Modified by 1CatAI. Incorporated vLLM portions retain Apache-2.0. See NOTICE.
// 1Cat-vLLM 2.3.0 — L2 Native NVFP4 High-Throughput BM96xBN128 SMEM Prefill (SM70).
// Covers QPN2 AND VEC4-interleaved NVFP4 MoE prefill (Qwen4 H=2048/I=128/K=8,
// Flash-Next H=2560/I=160/K=10/E=512, and all H%32==0, I%32==0, top_k<=32).
// Architecture:
//   - Parallel SMEM histogram + 256-thread warp-scan tile scheduler (BM=96)
//   - Double-buffered SMEM HMMA884 W13+SwiGLU/GeGLU (BM=96, BN=64x2, BK=32,
//     band-striped wm with dynamic mb skipping, dequant-HMMA overlap,
//     31,744 B SMEM -> 2 CTAs/SM, 128 regs/thread -> lmem == 0B,
//     full-8-warp odd-tail 64+32 for odd half_tiles such as I=160)
//   - Double-buffered SMEM HMMA884 Zero-Atomic Strip W2 (BM=96, BN=128, BK=32,
//     band-striped wm + dynamic mb skipping + 32-row banded s_out flush):
//     * Resident-As 4-slice/CTA fast path (K<=160, cur_slices>=4, 49,152 B SMEM
//       -> 2 CTAs/SM @ 96 KiB, weights 2-4 steps ahead across the slices,
//       128 regs/thread -> lmem == 0B)
//     * Streaming-As fallback (K>160 or cur_slices<4, 31,744 B SMEM -> 2 CTAs/SM)
//   - 4-deep rolling-load TopK reduction (specialized K=8 & K=10 + generic K<=32)
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). lmem == 0.

#include "../common/target_arch.hpp"
#include "skinny_moe_fp8_prefill_sm75.h"
#include "skinny_moe_nvfp4_common.cuh"
#include "skinny_moe_nvfp4_prefill_s6.cuh"
#include "skinny_moe_nvfp4_split.cuh"
#if defined(ONECAT_TARGET_SM75)
#include "skinny_moe_nvfp4_prefill_sm75.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::nvfp4_moe_detail::apply_swiglu_limit;
using onecat::sm70::nvfp4_moe_detail::fp8_e4m3_to_half2_pow7_dup;
using onecat::sm70::nvfp4_moe_detail::nvfp4_load_expert_scale;
using onecat::sm70::nvfp4_moe_detail::nvfp4_load_gscale;
using onecat::sm70::nvfp4_moe_detail::nvfp4_pf_act_pair;
using onecat::sm70::nvfp4_moe_detail::nvfp4_shared_gate;
using onecat::sm70::nvfp4_moe_detail::S6PrefillW13Raw;
using onecat::sm70::nvfp4_moe_detail::S6PrefillW2Raw;
using onecat::sm70::nvfp4_moe_detail::s6_prefill_w13_decode;
using onecat::sm70::nvfp4_moe_detail::s6_prefill_w13_load;
using onecat::sm70::nvfp4_moe_detail::s6_prefill_w2_decode;
using onecat::sm70::nvfp4_moe_detail::s6_prefill_w2_load;
using onecat::sm70::nvfp4_moe_detail::s6_w13_tile_bytes;
using onecat::sm70::nvfp4_moe_detail::s6_w2_tile_bytes;
using onecat::sm70::skinny_moe_detail::align256;
using onecat::sm70::wload::dequant_nvfp4_qpn2_x8;
using onecat::sm70::wload::h2_bits;
using onecat::sm70::wload::mma_m8n8k4_f32;

// Rows of one expert tile of the prefill kernels of this library: 96 for the Volta kernels, the
// 64-row tile of the Turing core.
#if defined(ONECAT_TARGET_SM75)
constexpr int kNvfp4PfTileM = onecat::sm75::kPrefillTileRows;
#else
constexpr int kNvfp4PfTileM = 96;
#endif

__device__ __forceinline__ uint4 nvfp4_pf_ldg_cs_u4(const void* ptr) {
  uint4 v;
  asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ void nvfp4_pf_stg_cs_u4(void* ptr, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

// ============================================================================
// 1. Parallel Histogram, 256-Thread Warp-Scan Schedule & Scatter
//    (tile rows: kNvfp4PfTileM)
// ============================================================================

__global__ __launch_bounds__(256) void nvfp4_pf_hist_kernel(
    const int32_t* __restrict__ topk_ids, int32_t* __restrict__ counts, int S,
    int E) {
  extern __shared__ int s_hist[];
  const bool use_smem = (E <= 1024);
  if (use_smem) {
    for (int i = threadIdx.x; i < E; i += blockDim.x) s_hist[i] = 0;
    __syncthreads();
  }
  const int stride = static_cast<int>(gridDim.x) * blockDim.x;
  for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x; i < S;
       i += stride) {
    const int e = __ldg(topk_ids + i);
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
      if (use_smem) {
        atomicAdd(&s_hist[e], 1);
      } else {
        atomicAdd(&counts[e], 1);
      }
    }
  }
  if (use_smem) {
    __syncthreads();
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
      const int v = s_hist[i];
      if (v > 0) atomicAdd(&counts[i], v);
    }
  }
}

__global__ __launch_bounds__(256) void nvfp4_pf_scan_schedule_kernel(
    const int32_t* __restrict__ counts, int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursors, int32_t* __restrict__ tile_exp,
    int32_t* __restrict__ tile_start, int32_t* __restrict__ tile_count,
    int32_t* __restrict__ num_tiles, int E) {
  __shared__ int s_wc[8];
  __shared__ int s_wt[8];
  const int tx = static_cast<int>(threadIdx.x);
  const int lane = tx & 31;
  const int warp = tx >> 5;

  int run_off = 0;
  int run_tile = 0;
  for (int base = 0; base < E; base += 256) {
    const int e = base + tx;
    const int c = (e < E) ? counts[e] : 0;
    const int nt = (c + kNvfp4PfTileM - 1) / kNvfp4PfTileM;

    int vc = c;
    int vt = nt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int pc = __shfl_up_sync(0xffffffffu, vc, d);
      const int pt = __shfl_up_sync(0xffffffffu, vt, d);
      if (lane >= d) {
        vc += pc;
        vt += pt;
      }
    }
    if (lane == 31) {
      s_wc[warp] = vc;
      s_wt[warp] = vt;
    }
    __syncthreads();

    if (warp == 0) {
      int wc = (lane < 8) ? s_wc[lane] : 0;
      int wt = (lane < 8) ? s_wt[lane] : 0;
#pragma unroll
      for (int d = 1; d < 8; d <<= 1) {
        const int pwc = __shfl_up_sync(0xffffffffu, wc, d);
        const int pwt = __shfl_up_sync(0xffffffffu, wt, d);
        if (lane >= d) {
          wc += pwc;
          wt += pwt;
        }
      }
      if (lane < 8) {
        s_wc[lane] = wc;
        s_wt[lane] = wt;
      }
    }
    __syncthreads();

    const int warp_off_c = (warp > 0) ? s_wc[warp - 1] : 0;
    const int warp_off_t = (warp > 0) ? s_wt[warp - 1] : 0;
    const int off_e = run_off + warp_off_c + (vc - c);
    const int toff_e = run_tile + warp_off_t + (vt - nt);

    if (e < E) {
      offsets[e] = off_e;
      cursors[e] = off_e;
      for (int i = 0; i < nt; ++i) {
        tile_exp[toff_e + i] = e;
        tile_start[toff_e + i] = off_e + i * kNvfp4PfTileM;
        const int rem = c - i * kNvfp4PfTileM;
        tile_count[toff_e + i] = (rem < kNvfp4PfTileM) ? rem : kNvfp4PfTileM;
      }
    }
    run_off += s_wc[7];
    run_tile += s_wt[7];
    __syncthreads();
  }
  if (tx == 0) {
    offsets[E] = run_off;
    num_tiles[0] = run_tile;
  }
}

__global__ __launch_bounds__(256) void nvfp4_pf_scatter_kernel(
    const int32_t* __restrict__ topk_ids, int32_t* __restrict__ cursors,
    int32_t* __restrict__ sorted_tok, int32_t* __restrict__ inv_perm, int S,
    int E, int top_k) {
  const int stride = static_cast<int>(gridDim.x) * blockDim.x;
  for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x; i < S;
       i += stride) {
    const int e = __ldg(topk_ids + i);
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
      const int pos = atomicAdd(&cursors[e], 1);
      sorted_tok[pos] = i / top_k;
      inv_perm[i] = pos;
    } else {
      inv_perm[i] = -1;
    }
  }
}

// The Volta kernels exist only in lib1cat_sm70.so; lib1cat_sm75.so runs the Turing kernels of
// skinny_moe_nvfp4_prefill_sm75.cu in their place.
#if !defined(ONECAT_TARGET_SM75)
#include "skinny_moe_nvfp4_prefill_volta.cuh"
#endif

// ============================================================================
// 2. Rolling-Load TopK Reduction (4-Deep Pipeline for K=8 & K=10 + Generic)
// ============================================================================

__global__ __launch_bounds__(256, 4) void nvfp4_pf_reduce_topk_kernel(
    const half* __restrict__ y_slots, const int32_t* __restrict__ inv_perm,
    const float* __restrict__ topk_weights, half* __restrict__ output,
    const half* __restrict__ shared_out,
    const half* __restrict__ shared_gate_logits, int M, int N, int topk,
    int col_offset, int strip_cols, int y_stride) {
  __shared__ int s_pos[32];
  __shared__ float s_wt[32];
  __shared__ float s_sg;
  const int tid = static_cast<int>(threadIdx.x);
  const int col_step = static_cast<int>(blockDim.x) * 8;

  auto fma_u4 = [](float acc[8], const uint4& v, float wt) {
    const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
    acc[0] = __fmaf_rn(wt, f0.x, acc[0]);
    acc[1] = __fmaf_rn(wt, f0.y, acc[1]);
    acc[2] = __fmaf_rn(wt, f1.x, acc[2]);
    acc[3] = __fmaf_rn(wt, f1.y, acc[3]);
    acc[4] = __fmaf_rn(wt, f2.x, acc[4]);
    acc[5] = __fmaf_rn(wt, f2.y, acc[5]);
    acc[6] = __fmaf_rn(wt, f3.x, acc[6]);
    acc[7] = __fmaf_rn(wt, f3.y, acc[7]);
  };
  auto load_y = [&](int pos, int c8) -> uint4 {
    return (pos >= 0) ? nvfp4_pf_ldg_cs_u4(
                            y_slots + static_cast<size_t>(pos) * y_stride + c8)
                      : make_uint4(0u, 0u, 0u, 0u);
  };

  for (int m = static_cast<int>(blockIdx.x); m < M; m += gridDim.x) {
    if (tid < topk && tid < 32) {
      const int idx = m * topk + tid;
      s_pos[tid] = __ldg(inv_perm + idx);
      s_wt[tid] = __ldg(topk_weights + idx);
    }
    if (tid == 0) {
      s_sg = (shared_out != nullptr) ? nvfp4_shared_gate(shared_gate_logits, m)
                                     : 0.0f;
    }
    __syncthreads();
    const float sg = s_sg;
    for (int c8 = tid * 8; c8 < strip_cols; c8 += col_step) {
      const int g_col = col_offset + c8;
      float acc[8] = {};
      if (topk == 8 || topk == 10) {
        const int p0 = s_pos[0], p1 = s_pos[1], p2 = s_pos[2], p3 = s_pos[3];
        const uint4 y0 = load_y(p0, c8);
        const uint4 y1 = load_y(p1, c8);
        const uint4 y2 = load_y(p2, c8);
        const uint4 y3 = load_y(p3, c8);
        if (p0 >= 0) fma_u4(acc, y0, s_wt[0]);
        const int p4 = s_pos[4];
        const uint4 y4 = load_y(p4, c8);
        if (p1 >= 0) fma_u4(acc, y1, s_wt[1]);
        const int p5 = s_pos[5];
        const uint4 y5 = load_y(p5, c8);
        if (p2 >= 0) fma_u4(acc, y2, s_wt[2]);
        const int p6 = s_pos[6];
        const uint4 y6 = load_y(p6, c8);
        if (p3 >= 0) fma_u4(acc, y3, s_wt[3]);
        const int p7 = s_pos[7];
        const uint4 y7 = load_y(p7, c8);
        if (p4 >= 0) fma_u4(acc, y4, s_wt[4]);
        if (topk == 10) {
          const int p8 = s_pos[8];
          const uint4 y8 = load_y(p8, c8);
          if (p5 >= 0) fma_u4(acc, y5, s_wt[5]);
          const int p9 = s_pos[9];
          const uint4 y9 = load_y(p9, c8);
          if (p6 >= 0) fma_u4(acc, y6, s_wt[6]);
          const uint4 sv =
              (shared_out != nullptr)
                  ? nvfp4_pf_ldg_cs_u4(shared_out + static_cast<size_t>(m) * N +
                                       g_col)
                  : make_uint4(0u, 0u, 0u, 0u);
          if (p7 >= 0) fma_u4(acc, y7, s_wt[7]);
          if (p8 >= 0) fma_u4(acc, y8, s_wt[8]);
          if (p9 >= 0) fma_u4(acc, y9, s_wt[9]);
          if (shared_out != nullptr) fma_u4(acc, sv, sg);
        } else {
          const uint4 sv =
              (shared_out != nullptr)
                  ? nvfp4_pf_ldg_cs_u4(shared_out + static_cast<size_t>(m) * N +
                                       g_col)
                  : make_uint4(0u, 0u, 0u, 0u);
          if (p5 >= 0) fma_u4(acc, y5, s_wt[5]);
          if (p6 >= 0) fma_u4(acc, y6, s_wt[6]);
          if (p7 >= 0) fma_u4(acc, y7, s_wt[7]);
          if (shared_out != nullptr) fma_u4(acc, sv, sg);
        }
      } else {
        for (int k = 0; k < topk; ++k) {
          const int pos = s_pos[k];
          if (pos >= 0) fma_u4(acc, load_y(pos, c8), s_wt[k]);
        }
        if (shared_out != nullptr) {
          fma_u4(acc,
                 nvfp4_pf_ldg_cs_u4(shared_out + static_cast<size_t>(m) * N +
                                    g_col),
                 sg);
        }
      }
      uint4 out4;
      auto* oh = reinterpret_cast<half2*>(&out4);
      oh[0] = __floats2half2_rn(acc[0], acc[1]);
      oh[1] = __floats2half2_rn(acc[2], acc[3]);
      oh[2] = __floats2half2_rn(acc[4], acc[5]);
      oh[3] = __floats2half2_rn(acc[6], acc[7]);
      nvfp4_pf_stg_cs_u4(output + static_cast<size_t>(m) * N + g_col, out4);
    }
    if (m + static_cast<int>(gridDim.x) < M) __syncthreads();
  }
}

// Launch helpers of the Volta kernels.
#if !defined(ONECAT_TARGET_SM75)
template <typename Fn>
static void set_max_smem_carveout(Fn* fn) {
  cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                       cudaSharedmemCarveoutMaxShared);
}

static void configure_nvfp4_prefill_smem_once(int dev_idx) {
  static std::mutex mu;
  static std::array<std::atomic<bool>, 16> configured{};
  if (dev_idx >= 0 && dev_idx < 16 &&
      !configured[dev_idx].load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> lock(mu);
    if (!configured[dev_idx].load(std::memory_order_relaxed)) {
      set_max_smem_carveout(nvfp4_pf_w13_smem_kernel<true, false, false>);
      set_max_smem_carveout(nvfp4_pf_w13_smem_kernel<false, false, false>);
      set_max_smem_carveout(nvfp4_pf_w13_smem_kernel<true, true, false>);
      set_max_smem_carveout(nvfp4_pf_w13_smem_kernel<false, true, false>);
      set_max_smem_carveout(nvfp4_pf_w13_smem_kernel<true, false, true>);
      set_max_smem_carveout(nvfp4_pf_w13_smem_kernel<true, true, true>);
      set_max_smem_carveout(nvfp4_pf_w2_smem_kernel<true, false>);
      set_max_smem_carveout(nvfp4_pf_w2_smem_kernel<false, false>);
      set_max_smem_carveout(nvfp4_pf_w2_smem_kernel<true, true>);
      set_max_smem_carveout(nvfp4_pf_w2_resident_as_kernel<true, 160>);
      set_max_smem_carveout(nvfp4_pf_w2_resident_as_kernel<false, 160>);
      configure_w13_all_n_smem();
      configured[dev_idx].store(true, std::memory_order_release);
    }
  }
}

template <bool Vec4, bool IsGeglu, bool S6>
static void launch_w13_k(int32_t max_tiles, dim3 gw13, cudaStream_t cs,
                         const OnecatMoeNvfp4GroupedDesc* d, half* inter_sorted,
                         const int32_t* sorted_tok, const int32_t* tile_exp,
                         const int32_t* tile_start, const int32_t* tile_count,
                         const int32_t* num_tiles_p) {
  if (try_launch_w13_all_n<Vec4, IsGeglu>(max_tiles, cs, d, inter_sorted,
                                          sorted_tok, tile_exp, tile_start,
                                          tile_count, num_tiles_p)) {
    return;
  }
  nvfp4_pf_w13_smem_kernel<Vec4, IsGeglu, S6><<<gw13, 256, 0, cs>>>(
      static_cast<const uint8_t*>(d->w13_codes),
      static_cast<const uint8_t*>(d->w13_scales), d->w13_gscales,
      d->w13_global_scale_host, static_cast<const half*>(d->hidden_states),
      inter_sorted, sorted_tok, tile_exp, tile_start, tile_count, num_tiles_p,
      d->intermediate_size, d->hidden_size, d->swiglu_limit);
}

static OnecatStatus launch_w13_volta(
    const OnecatMoeNvfp4GroupedDesc* d, int32_t max_tiles, half* inter_sorted,
    const int32_t* sorted_tok, const int32_t* tile_exp,
    const int32_t* tile_start, const int32_t* tile_count,
    const int32_t* num_tiles_p, cudaStream_t cs) {
  const int32_t w13_ny = ((d->intermediate_size >> 5) + 1) >> 1;
  const dim3 gw13(static_cast<unsigned>(max_tiles) *
                  static_cast<unsigned>(w13_ny));
  const bool is_geglu = (d->activation == ONECAT_MOE_ACT_GEGLU);
  const bool planes = d->scale_format == ONECAT_NVFP4_SCALES_S6_PLANES;
  using T = std::true_type;
  using F = std::false_type;
  auto run = [&](auto vec4, auto geglu, auto s6) {
    launch_w13_k<vec4(), geglu(), s6()>(max_tiles, gw13, cs, d, inter_sorted,
                                        sorted_tok, tile_exp, tile_start,
                                        tile_count, num_tiles_p);
  };
  // `launch_moe_nvfp4_prefill` has rejected planes without VEC4.
  if (!d->vec4_interleaved) {
    is_geglu ? run(F{}, T{}, F{}) : run(F{}, F{}, F{});
  } else if (planes) {
    is_geglu ? run(T{}, T{}, T{}) : run(T{}, F{}, T{});
  } else {
    is_geglu ? run(T{}, T{}, F{}) : run(T{}, F{}, F{});
  }
  return check_kernel_launch("nvfp4_pf_w13_smem_kernel");
}

template <bool Vec4>
static OnecatStatus launch_w2_slice(
    const OnecatMoeNvfp4GroupedDesc* d, int32_t max_tiles, int32_t s0,
    int32_t cur_slices, int32_t strip_cols, const half* inter_sorted,
    half* y_slots, const int32_t* tile_exp, const int32_t* tile_start,
    const int32_t* tile_count, const int32_t* num_tiles_p, cudaStream_t cs) {
  const auto* w2_c = static_cast<const uint8_t*>(d->w2_codes);
  const auto* w2_s = static_cast<const uint8_t*>(d->w2_scales);
  const int32_t H = d->hidden_size;
  const int32_t I = d->intermediate_size;
  if (I > 0 && I <= 160 && (I % 32) == 0 && cur_slices >= 4) {
    const dim3 gw2(static_cast<unsigned>(max_tiles) *
                   static_cast<unsigned>(ceil_div(cur_slices, 4)));
    nvfp4_pf_w2_resident_as_kernel<Vec4, 160><<<gw2, 256, 0, cs>>>(
        w2_c, w2_s, d->w2_gscales, d->w2_global_scale_host, d->per_expert_scale,
        inter_sorted, y_slots, tile_exp, tile_start, tile_count, num_tiles_p, H,
        I, s0, cur_slices, strip_cols);
    return check_kernel_launch("nvfp4_pf_w2_resident_as_kernel");
  }
  const dim3 gw2(static_cast<unsigned>(max_tiles) *
                 static_cast<unsigned>(cur_slices));
  auto launch = [&](auto kernel) {
    kernel<<<gw2, 256, 0, cs>>>(w2_c, w2_s, d->w2_gscales,
                                d->w2_global_scale_host, d->per_expert_scale,
                                inter_sorted, y_slots, tile_exp, tile_start,
                                tile_count, num_tiles_p, H, I, s0, cur_slices,
                                strip_cols);
  };
  // `launch_moe_nvfp4_prefill` has rejected planes without VEC4, so the planes
  // kernel exists for `Vec4` only.
  if constexpr (Vec4) {
    if (d->scale_format == ONECAT_NVFP4_SCALES_S6_PLANES) {
      launch(nvfp4_pf_w2_smem_kernel<true, true>);
    } else {
      launch(nvfp4_pf_w2_smem_kernel<true, false>);
    }
  } else {
    launch(nvfp4_pf_w2_smem_kernel<false, false>);
  }
  return check_kernel_launch("nvfp4_pf_w2_smem_kernel");
}

#endif  // !ONECAT_TARGET_SM75

// Sizes the prefill carves its workspace into: the tile tables and the W13 output of the whole
// call, then the W2 partials, one column strip at a time. The launcher and
// onecat_moe_nvfp4_grouped_workspace_bytes read them from here.
struct PrefillWorkspaceLayout {
  size_t cnt_b, offs_b, perm_b, tile_b, nt_b, inter_b;
  size_t fixed_b;       // tables and W13 output
  size_t one_slice_b;   // least W2 strip: one slice of 128 columns
  size_t all_slices_b;  // W2 in one strip
  int32_t max_tiles, n_slices;
};

PrefillWorkspaceLayout prefill_workspace_layout(int32_t S, int32_t E, int32_t H,
                                                int32_t I, int32_t tile_rows) {
  PrefillWorkspaceLayout l{};
  l.max_tiles = ceil_div(S, tile_rows) + E;
  l.n_slices = ceil_div(H, 128);
  l.cnt_b = align256(static_cast<size_t>(E) * sizeof(int32_t));
  l.offs_b = align256(static_cast<size_t>(E + 1) * sizeof(int32_t));
  l.perm_b = align256(static_cast<size_t>(S) * sizeof(int32_t));
  l.tile_b = align256(static_cast<size_t>(l.max_tiles) * sizeof(int32_t));
  l.nt_b = align256(sizeof(int32_t));
  l.inter_b = align256(static_cast<size_t>(S) * I * sizeof(half));
  l.fixed_b = l.cnt_b + l.offs_b + l.cnt_b + 2u * l.perm_b + 3u * l.tile_b +
              l.nt_b + l.inter_b;
  const size_t min_slice_cols = static_cast<size_t>(std::min<int32_t>(H, 128));
  l.one_slice_b = static_cast<size_t>(S) * min_slice_cols * sizeof(half);
  l.all_slices_b =
      l.n_slices == 1
          ? l.one_slice_b
          : static_cast<size_t>(S) * 128u * sizeof(half) * l.n_slices;
  return l;
}

}  // namespace

extern "C" size_t onecat_moe_nvfp4_grouped_workspace_bytes(
    int32_t num_tokens, int32_t num_experts, int32_t top_k, int32_t hidden_size,
    int32_t intermediate_size) {
  if (num_tokens <= 0 || num_experts <= 0 || top_k <= 0 || hidden_size <= 0 ||
      intermediate_size <= 0) {
    return 0;
  }
  using namespace onecat::sm70::skinny_moe_detail;
  using onecat::sm70::nvfp4_moe_detail::decode_workspace_layout;
  using onecat::sm70::nvfp4_moe_detail::w2_uses_fused_m8;
  const int32_t S = num_tokens * top_k;
  // The planner asks one library for the stages of every architecture: size the
  // tile tables for the smallest tile (the Turing one), which has the most.
  const PrefillWorkspaceLayout prefill = prefill_workspace_layout(
      S, num_experts, hidden_size, intermediate_size,
      onecat::sm75::kPrefillTileRows);
  // Path B (skinny): its plan arrays and W13 output, then W2 in one strip. The
  // one-launch W2 of the Volta library takes its counters and the tiles of the
  // largest call instead.
  size_t w2 = align256(static_cast<size_t>(S) * hidden_size * sizeof(half));
  if (w2_uses_fused_m8(num_tokens, hidden_size, intermediate_size, top_k)) {
    w2 = std::max(w2, tile_counter_bytes(hidden_size) +
                          one_launch_w2_bytes(hidden_size, top_k, false));
  }
  const size_t skinny =
      decode_workspace_layout(S, num_experts, std::min(S, num_experts),
                              intermediate_size)
          .w2 +
      w2;
  return std::max(skinny, prefill.fixed_b + prefill.all_slices_b);
}

namespace onecat {
namespace sm70 {
namespace nvfp4_moe_detail {

OnecatStatus launch_moe_nvfp4_prefill(const OnecatMoeNvfp4GroupedDesc* d,
                                      int dev_id, cudaStream_t cs) {
  // The kernels below read the scales in the format the descriptor names; a
  // layer whose planes they cannot read is rejected before anything runs.
  if (const OnecatStatus fmt = nvfp4_check_scale_format(
          d->scale_format, nvfp4_grouped_reads_planes(*d), "nvfp4_prefill");
      fmt != ONECAT_OK)
    return fmt;
#if !defined(ONECAT_TARGET_SM75)
  configure_nvfp4_prefill_smem_once(dev_id);
#endif

  const int32_t M = d->num_tokens;
  const int32_t E = d->num_experts;
  const int32_t tk = d->top_k;
  const int32_t H = d->hidden_size;
  const int32_t I = d->intermediate_size;
  const int32_t S = M * tk;
  const auto [cnt_b, offs_b, perm_b, tile_b, nt_b, inter_b, fixed_b,
              one_slice_b, all_slices_b, max_tiles, n_slices] =
      prefill_workspace_layout(S, E, H, I, kNvfp4PfTileM);
  if (d->workspace_bytes < fixed_b + one_slice_b) {
    onecat::detail::set_last_error("nvfp4_grouped(PF): workspace too small");
    return ONECAT_ERR_OOM;
  }

  const size_t avail_y = d->workspace_bytes - fixed_b;
  const size_t slice_128_b = static_cast<size_t>(S) * 128u * sizeof(half);
  const int32_t strip_slices =
      (n_slices == 1)
          ? 1
          : std::max<int32_t>(
                1, std::min<int32_t>(
                       n_slices, static_cast<int32_t>(avail_y / slice_128_b)));

  auto* ws = static_cast<uint8_t*>(d->workspace);
  size_t off = 0;
  auto* counts = reinterpret_cast<int32_t*>(ws + off);
  off += cnt_b;
  auto* offsets = reinterpret_cast<int32_t*>(ws + off);
  off += offs_b;
  auto* cursors = reinterpret_cast<int32_t*>(ws + off);
  off += cnt_b;
  auto* sorted_tok = reinterpret_cast<int32_t*>(ws + off);
  off += perm_b;
  auto* inv_perm = reinterpret_cast<int32_t*>(ws + off);
  off += perm_b;
  auto* tile_exp = reinterpret_cast<int32_t*>(ws + off);
  off += tile_b;
  auto* tile_start = reinterpret_cast<int32_t*>(ws + off);
  off += tile_b;
  auto* tile_count = reinterpret_cast<int32_t*>(ws + off);
  off += tile_b;
  auto* num_tiles_p = reinterpret_cast<int32_t*>(ws + off);
  off += nt_b;
  auto* inter_sorted = reinterpret_cast<half*>(ws + off);
  off += inter_b;
  auto* y_slots = reinterpret_cast<half*>(ws + off);

  OnecatStatus st = onecat::detail::check_cuda(
      cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t), cs),
      "nvfp4_pf memset counts");
  if (st != ONECAT_OK) return st;

  const int hblk = std::min(ceil_div(S, 256), 256);
  const size_t hist_smem =
      (E <= 1024) ? static_cast<size_t>(E) * sizeof(int32_t) : 0u;
  nvfp4_pf_hist_kernel<<<hblk, 256, hist_smem, cs>>>(d->expert_ids, counts, S,
                                                     E);
  nvfp4_pf_scan_schedule_kernel<<<1, 256, 0, cs>>>(
      counts, offsets, cursors, tile_exp, tile_start, tile_count, num_tiles_p,
      E);
  nvfp4_pf_scatter_kernel<<<hblk, 256, 0, cs>>>(
      d->expert_ids, cursors, sorted_tok, inv_perm, S, E, tk);

#if defined(ONECAT_TARGET_SM75)
  const onecat::sm75::MoeTileSchedule plan{tile_exp, tile_start, tile_count,
                                           num_tiles_p, max_tiles};
  st = onecat::sm75::moe_nvfp4_prefill_w13_act(*d, inter_sorted, sorted_tok,
                                               plan, cs);
#else
  st = launch_w13_volta(d, max_tiles, inter_sorted, sorted_tok, tile_exp,
                        tile_start, tile_count, num_tiles_p, cs);
#endif
  if (st != ONECAT_OK) return st;

  const int rctas = std::min(M, 32768);
  for (int32_t s0 = 0; s0 < n_slices; s0 += strip_slices) {
    const int32_t cur_slices = std::min(strip_slices, n_slices - s0);
    const int32_t col_offset = s0 * 128;
    const int32_t strip_cols = std::min(cur_slices * 128, H - col_offset);
#if defined(ONECAT_TARGET_SM75)
    st = onecat::sm75::moe_nvfp4_prefill_w2(*d, inter_sorted, y_slots, plan, s0,
                                            strip_cols, cs);
#else
    st = d->vec4_interleaved
             ? launch_w2_slice<true>(d, max_tiles, s0, cur_slices, strip_cols,
                                     inter_sorted, y_slots, tile_exp,
                                     tile_start, tile_count, num_tiles_p, cs)
             : launch_w2_slice<false>(d, max_tiles, s0, cur_slices, strip_cols,
                                      inter_sorted, y_slots, tile_exp,
                                      tile_start, tile_count, num_tiles_p, cs);
#endif
    if (st != ONECAT_OK) return st;

    const int rth = std::min(256, std::max(32, strip_cols / 8));
    nvfp4_pf_reduce_topk_kernel<<<rctas, rth, 0, cs>>>(
        y_slots, inv_perm, d->expert_weights, static_cast<half*>(d->output),
        static_cast<const half*>(d->shared_out),
        static_cast<const half*>(d->shared_gate_logits), M, H, tk, col_offset,
        strip_cols, strip_cols);
    st = check_kernel_launch("nvfp4_pf_reduce_topk_kernel");
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // namespace nvfp4_moe_detail
}  // namespace sm70
}  // namespace onecat
