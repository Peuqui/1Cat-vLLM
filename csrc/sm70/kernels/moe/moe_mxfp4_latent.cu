// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Native SM70 MXFP4/NVFP4 Non-Gated Clamped-ReLU^2
// 2-Matrix LatentMoE Kernels (Decode/Verify HMMA884 + Prefill BM128 HMMA884).
//
// Exact computation per token t and routed slot k in [0..top_k):
//   e = expert_ids[t, k],  w = expert_weights[t, k]
//   y = W1[e] @ x[t]                                        ([I])
//   a = max((limit > 0 ? limit * tanh(y / limit) : y), 0)^2 ([I], FP16)
//   out[t] = sum_k w * (W2[e] @ a)                          ([H], FP16/FP32)
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv().
// Zero cudaMalloc / host sync (100% CUDA-Graph safe). lmem == 0B, regs <= 128.

#include "moe_fused_common.cuh"
#include "moe_latent_router.cuh"
#include "moe_mxfp4_pf_bm128.cuh"
#include "comm/nvlink_comm_common.cuh"

#include <atomic>
#include <type_traits>

OnecatStatus onecat_trellis_latent_forward_impl(
    const OnecatMoeMxfp4LatentDesc* desc, cudaStream_t cu);

namespace {

using onecat::sm70::align_up_size;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::fp8_e4m3_to_half2_pow7_dup;
using onecat::sm70::moe_detail::kChoiceExperts;
using onecat::sm70::moe_detail::kChoiceRows;
using onecat::sm70::moe_detail::kChoiceSlots;
using onecat::sm70::moe_detail::kPieceRows;
using onecat::sm70::moe_detail::kPieceSlots;
using onecat::sm70::moe_detail::kPieceThreads;
using onecat::sm70::moe_detail::kPieceWords;
using onecat::sm70::moe_detail::latent_cut_pieces;
using onecat::sm70::moe_detail::latent_route_row;
using onecat::sm70::moe_detail::LatentRoute;
using onecat::sm70::moe_detail::LatentTickets;
using onecat::sm70::moe_detail::launch_moe_count_experts;
using onecat::sm70::moe_detail::launch_moe_qpn_route_small_or_mid;
using onecat::sm70::moe_detail::launch_moe_scatter_slots;
using onecat::sm70::moe_detail::moe_latent_pf_bm128_kernel;
using onecat::sm70::moe_detail::moe_latent_qpn_decode_bm16_kernel;
using onecat::sm70::moe_detail::moe_latent_route_plan_small_kernel;
using onecat::sm70::moe_detail::moe_latent_sigmoid_topk_plan_kernel;
using onecat::sm70::moe_detail::moe_latent_sigmoid_topk_plan_mid_kernel;
using onecat::sm70::moe_detail::qpn_dequant8_tm;
using onecat::sm70::moe_detail::qpn_e8m0_to_half2;

constexpr int kDecodeMaxTokens = 64;

// Exact Clamped Squared-ReLU matching wide_res.cu::clamped_relu2_scalar
// bit-for-bit: propagates NaN and rounds input & clamped value to FP16 before
// squaring so M<=16 decode and M>16 prefill have 0 ULP drift.
__device__ __forceinline__ float apply_clamped_relu2(float x, float limit) {
  const float xf = __half2float(__float2half_rn(x));
  if (isnan(xf)) return xf;
  if (xf <= 0.0f) return 0.0f;
  const float c = (limit > 0.0f) ? (limit * tanhf(xf / limit)) : xf;
  if (isnan(c)) return c;
  const float r = fmaxf(0.0f, __half2float(__float2half_rn(c)));
  return r * r;
}

__device__ __forceinline__ int fast_div_topk(int slot, int topk) {
  if (topk == 10) return slot / 10;
  if (topk == 8) return slot >> 3;
  if (topk == 6) return slot / 6;
  if (topk == 4) return slot >> 2;
  if (topk == 2) return slot >> 1;
  if (topk == 1) return slot;
  return slot / topk;
}

template <bool IsNvfp4>
__device__ __forceinline__ float ep_scale_for_expert(const float* gscales,
                                                     int e) {
  if constexpr (IsNvfp4) {
    return ((gscales != nullptr) ? __ldg(gscales + e) : 1.0f) * 128.0f;
  } else {
    return __ldg(gscales + e) * 16384.0f;
  }
}

// Consumes 8 QPN-ordered E2M1 weights (`qword`, 1 `uint32_t`) against 8 FP16
// activations (`av`, 1 `uint4`) via two SM70 HMMA884 instructions, keeping
// peak temporary registers to 4 `half2` (zero spill at 4 CTAs/SM).
__device__ __forceinline__ void mma_k8_qpn(float c[8], uint32_t qword,
                                           half2 sc2, uint4 av) {
  half2 b0, b1, b2, b3;
  qpn_dequant8_tm(qword, sc2, b0, b1, b2, b3);
  ONECAT_QPN_MMA_8N8K4(c, av.x, av.y,
                       *reinterpret_cast<const uint32_t*>(&b0),
                       *reinterpret_cast<const uint32_t*>(&b1));
  ONECAT_QPN_MMA_8N8K4(c, av.z, av.w,
                       *reinterpret_cast<const uint32_t*>(&b2),
                       *reinterpret_cast<const uint32_t*>(&b3));
}

// ============================================================================
// 1. Route Planner Helpers (Small/Mid Planners in moe_latent_router.cuh +
//    Wide Prefill Compact Prefix & M-Tile Builders below)
// ============================================================================

__global__ __launch_bounds__(256, 4) void moe_latent_compact_prefix_kernel(
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_cursors, int32_t* __restrict__ gids,
    int32_t* __restrict__ goff, int num_experts, int ngroups_max) {
  __shared__ int32_t s_w_act[8];
  __shared__ int32_t s_w_cnt[8];
  __shared__ int32_t s_next_ng;
  __shared__ int32_t s_next_pos;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  int prev_ng = 0;
  int prev_pos = 0;
  for (int base = 0; base < num_experts; base += 256) {
    const int e = base + tid;
    const int c = (e < num_experts) ? __ldg(expert_counts + e) : 0;
    const int act = (c > 0) ? 1 : 0;

    int a_inc = act;
    int c_inc = c;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int na = __shfl_up_sync(0xFFFFFFFFu, a_inc, off);
      const int nc = __shfl_up_sync(0xFFFFFFFFu, c_inc, off);
      if (lane >= off) {
        a_inc += na;
        c_inc += nc;
      }
    }
    if (lane == 31) {
      s_w_act[warp] = a_inc;
      s_w_cnt[warp] = c_inc;
    }
    __syncthreads();

    if (warp == 0) {
      const int wa = (lane < 8) ? s_w_act[lane] : 0;
      const int wc = (lane < 8) ? s_w_cnt[lane] : 0;
      int wa_inc = wa;
      int wc_inc = wc;
#pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const int na = __shfl_up_sync(0xFFFFFFFFu, wa_inc, off);
        const int nc = __shfl_up_sync(0xFFFFFFFFu, wc_inc, off);
        if (lane >= off) {
          wa_inc += na;
          wc_inc += nc;
        }
      }
      if (lane < 8) {
        s_w_act[lane] = wa_inc - wa;
        s_w_cnt[lane] = wc_inc - wc;
      }
      if (lane == 7) {
        s_next_ng = prev_ng + wa_inc;
        s_next_pos = prev_pos + wc_inc;
      }
    }
    __syncthreads();

    if (e < num_experts) {
      const int p_exc = prev_pos + s_w_cnt[warp] + c_inc - c;
      expert_cursors[e] = p_exc;
      if (act) {
        const int g_exc = prev_ng + s_w_act[warp] + a_inc - act;
        gids[g_exc] = e;
        goff[g_exc] = p_exc;
      }
    }
    prev_ng = s_next_ng;
    prev_pos = s_next_pos;
    __syncthreads();
  }

  for (int g = prev_ng + tid; g <= ngroups_max; g += 256) {
    goff[g] = prev_pos;
    if (g < ngroups_max) gids[g] = 0;
  }
}

template <int BM>
__global__ __launch_bounds__(256, 4) void moe_latent_build_mtiles_kernel(
    const int32_t* __restrict__ goff, int num_groups,
    int32_t* __restrict__ tile_grp, int32_t* __restrict__ tile_base,
    int32_t* __restrict__ tile_cnt) {
  const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (g >= num_groups) return;
  const int cnt = goff[g + 1] - goff[g];
  if (cnt <= 0) return;
  const int nt = (cnt + BM - 1) / BM;
  const int off = atomicAdd(tile_cnt, nt);
  for (int i = 0; i < nt; ++i) {
    tile_grp[off + i] = g;
    tile_base[off + i] = i * BM;
  }
}

// ============================================================================
// 2. Decode / Verify HMMA884 QPN Kernel (M <= 16)
//    - BN=64 (2 N-tiles/CTA), kSplit=2 (2 warps/tile -> 128t/CTA),
//      grid=(N/64, ngroups_max):
//      * API enforces N%64==0 and K%64==0 -> exact BN=64 & even SG=K/32.
//      * Halves CTA count, metadata loads & activation traffic vs BN=32,
//        doubles K-loop length (W1 K=768 -> 12 iters, W2 K=1024 -> 16 iters),
//        and fits all 544 W1 / 408 W2 active CTAs in ONE single wave on 80 SMs!
//      * kPingPong=true when (K % 128) == 0 (n_iters >= 2 even): branch-free
//        2-deep ping-pong register prefetch (q0/q1 + p0/p1).
//      * Tiny 2 KiB bank-free XOR-swizzled SMEM cs[2][2][128], 1 barrier when
//        cnt <= 4, coalesced 32-col stores, zero perm reload, lmem == 0B.
//    - Exact bit-for-bit M=1 == M=4 == M=16 parity: kSplit=2 depends solely on
//      K with deterministic per-tile FP32 reduction.
// ============================================================================

template <bool IsW1, bool IsNvfp4, bool kPingPong>
__global__ __launch_bounds__(128, (IsW1 && IsNvfp4) ? 6 : 7)
void moe_latent_qpn_decode_gemm_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, const half* __restrict__ src_act,
    void* __restrict__ dst_out, const int32_t* __restrict__ perm,
    const int32_t* __restrict__ gids, const int32_t* __restrict__ goff, int N,
    int K, int topk, float clamp_limit) {
  __shared__ __align__(16) float cs[2][2][128];

  const int grp = static_cast<int>(blockIdx.y);
  const int beg = __ldg(goff + grp);
  const int cnt = __ldg(goff + grp + 1) - beg;
  if (cnt <= 0) return;

  const int e = __ldg(gids + grp);
  const float ep_sc = ep_scale_for_expert<IsNvfp4>(gscales, e);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int t_loc = warp >> 1;
  const int ks = warp & 1;
  const int tile = (static_cast<int>(blockIdx.x) << 1) + t_loc;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  const int n_tiles = N >> 5;
  const int SG = K >> 5;
  const int n_iters = SG >> 1;
  const int sg_start = ks * n_iters;
  const size_t tile_sg_base =
      (static_cast<size_t>(e) * n_tiles + tile) * static_cast<size_t>(SG) +
      static_cast<size_t>(sg_start);
  const uint2* cb =
      reinterpret_cast<const uint2*>(qcodes) + tile_sg_base * 64u + lane;
  const uint8_t* sb = qscales + tile_sg_base * (IsNvfp4 ? 64u : 32u) + lane;

#pragma unroll 1
  for (int base = 0; base < cnt; base += 8) {
    const int rows = min(8, cnt - base);
    const int si = (lane < rows) ? __ldg(perm + beg + base + lane) : 0;
    const int my_slot = __shfl_sync(0xFFFFFFFFu, si, (r < rows) ? r : 0);
    const int src_row = IsW1 ? fast_div_topk(my_slot, topk) : my_slot;
    const uint4* xr_u4 =
        reinterpret_cast<const uint4*>(src_act +
                                       static_cast<size_t>(src_row) * K) +
        (static_cast<size_t>(sg_start) << 2);

    float c[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = 0.0f;

    auto do_step = [&](uint2& cur0, uint2& cur1, uint8_t& cs0, uint8_t& cs1,
                       auto pf_arg) {
      const uint4 a0 = __ldg(xr_u4 + 0);
      const uint4 a1 = __ldg(xr_u4 + 1);
      const half2 sc2_0 = IsNvfp4 ? fp8_e4m3_to_half2_pow7_dup(cs0)
                                  : qpn_e8m0_to_half2(cs0);
      mma_k8_qpn(c, cur0.x, sc2_0, a0);
      const uint4 a2 = __ldg(xr_u4 + 2);
      mma_k8_qpn(c, cur0.y, sc2_0, a1);
      if constexpr (kPingPong) {
        if constexpr (std::is_same_v<decltype(pf_arg), std::true_type>) {
          cur0 = __ldcs(cb + 128);
          cs0 = __ldcs(sb + (IsNvfp4 ? 128 : 64));
        }
      } else {
        if (pf_arg) {
          cur0 = __ldcs(cb + 64);
          cs0 = __ldcs(sb + (IsNvfp4 ? 64 : 32));
        }
      }
      const uint4 a3 = __ldg(xr_u4 + 3);
      const half2 sc2_1 = IsNvfp4 ? fp8_e4m3_to_half2_pow7_dup(cs1) : sc2_0;
      mma_k8_qpn(c, cur1.x, sc2_1, a2);
      mma_k8_qpn(c, cur1.y, sc2_1, a3);
      if constexpr (kPingPong) {
        if constexpr (std::is_same_v<decltype(pf_arg), std::true_type>) {
          cur1 = __ldcs(cb + 160);
          if constexpr (IsNvfp4) cs1 = __ldcs(sb + 160);
          cb += 64;
          sb += (IsNvfp4 ? 64 : 32);
        }
      } else {
        if (pf_arg) {
          cur1 = __ldcs(cb + 96);
          if constexpr (IsNvfp4) cs1 = __ldcs(sb + 96);
          cb += 64;
          sb += (IsNvfp4 ? 64 : 32);
        }
      }
      xr_u4 += 4;
    };

    if constexpr (kPingPong) {
      // (K % 128) == 0 guarantees n_iters = (K >> 6) >= 2 and even:
      // branch-free 2-deep ping-pong register prefetch (q0/q1 + p0/p1).
      uint2 q0 = __ldcs(cb);
      uint2 q1 = __ldcs(cb + 32);
      uint8_t s0 = __ldcs(sb);
      uint8_t s1 = 0u;
      if constexpr (IsNvfp4) s1 = __ldcs(sb + 32);

      uint2 p0 = __ldcs(cb + 64);
      uint2 p1 = __ldcs(cb + 96);
      uint8_t ps0 = __ldcs(sb + (IsNvfp4 ? 64 : 32));
      uint8_t ps1 = 0u;
      if constexpr (IsNvfp4) ps1 = __ldcs(sb + 96);

#pragma unroll 1
      for (int it = 0; it < n_iters - 2; it += 2) {
        do_step(q0, q1, s0, s1, std::true_type{});
        do_step(p0, p1, ps0, ps1, std::true_type{});
      }
      do_step(q0, q1, s0, s1, std::false_type{});
      do_step(p0, p1, ps0, ps1, std::false_type{});

      if (base + 8 < cnt) {
        cb -= static_cast<size_t>(n_iters - 2) * 64u;
        sb -= static_cast<size_t>(n_iters - 2) * (IsNvfp4 ? 64u : 32u);
      }
    } else {
      // (K % 128) == 64 fallback: n_iters >= 1 (may be 1 or odd).
      uint2 q0 = __ldcs(cb);
      uint2 q1 = __ldcs(cb + 32);
      uint8_t s0 = __ldcs(sb);
      uint8_t s1 = 0u;
      if constexpr (IsNvfp4) s1 = __ldcs(sb + 32);

#pragma unroll 1
      for (int it = 0; it < n_iters; ++it) {
        do_step(q0, q1, s0, s1, it + 1 < n_iters);
      }

      if (base + 8 < cnt) {
        cb -= static_cast<size_t>(n_iters - 1) * 64u;
        sb -= static_cast<size_t>(n_iters - 1) * (IsNvfp4 ? 64u : 32u);
      }
    }

    // Bank-free XOR-swizzled 4-row-pass SMEM epilogue (2 KiB total for BN=64):
    // 1 barrier total when cnt <= 4, coalesced 32-col stores, zero perm reload.
    const int qp = (lane >> 2) & 3;
    const int rl0 = lane & 1;
    const int rl2 = rl0 + 2;
    const int col0 = qp * 8 + (lane & 2);
    const int swz = rl0 << 2;
    const int my_row_off = (lane & 16) >> 2;
    float* wcs = cs[t_loc][ks];

#pragma unroll 1
    for (int row_off = 0; row_off < rows; row_off += 4) {
      if (base > 0 || row_off > 0) __syncthreads();
      const int pass_rows = min(4, rows - row_off);
      if (my_row_off == row_off) {
        if (rl0 < pass_rows) {
          *reinterpret_cast<float2*>(wcs + rl0 * 32 + (col0 ^ swz)) =
              make_float2(c[0], c[1]);
          *reinterpret_cast<float2*>(wcs + rl0 * 32 + ((col0 + 4) ^ swz)) =
              make_float2(c[4], c[5]);
        }
        if (rl2 < pass_rows) {
          *reinterpret_cast<float2*>(wcs + rl2 * 32 + (col0 ^ swz)) =
              make_float2(c[2], c[3]);
          *reinterpret_cast<float2*>(wcs + rl2 * 32 + ((col0 + 4) ^ swz)) =
              make_float2(c[6], c[7]);
        }
      }
      __syncthreads();

#pragma unroll 1
      for (int rl = ks; rl < pass_rows; rl += 2) {
        const int idx = rl * 32 + (lane ^ ((rl & 1) << 2));
        const float val = (cs[t_loc][0][idx] + cs[t_loc][1][idx]) * ep_sc;
        const int out_slot = __shfl_sync(0xFFFFFFFFu, si, row_off + rl);
        const size_t dst_idx = static_cast<size_t>(out_slot) * N +
                               static_cast<size_t>(tile) * 32u + lane;
        if constexpr (IsW1) {
          static_cast<half*>(dst_out)[dst_idx] =
              __float2half_rn(apply_clamped_relu2(val, clamp_limit));
        } else {
          static_cast<float*>(dst_out)[dst_idx] = val;
        }
      }
    }
  }
}

// ============================================================================
// 2b. The router and both matrices of a decode round's experts in one launch (H
//     and I multiples of 128):
//    - The first blocks pick the experts of a row each. Blocks start in the
//      order of their index, so these run when the others wait for them.
//    - An item is a piece (up to 8 rows of an expert) by 64 columns, first all
//      of W1, then all of W2. The blocks of a grid that fits on the SMs at once
//      take item after item from a counter, so an SM that is done with its
//      experts' W1 goes on with W2 at once instead of waiting for the slowest
//      one.
//    - W2 of a piece starts when `first_done` says that all blocks with its W1
//      are through. A block takes its next item while it works on the present
//      one, so all of W1 is in the hands of running blocks before any W2 is,
//      and no block ever waits for one that has no place on an SM yet.
//    - Weights are read evict-first: a round reads them once, and they must not
//      push the machine code of its other kernels out of the L2.
//    - The arithmetic is that of moe_latent_qpn_decode_gemm_kernel, bit for
//      bit.
// ============================================================================

constexpr int kPieceBlocksPerSm = 6;

template <bool IsNvfp4>
__global__
__launch_bounds__(kPieceThreads, kPieceBlocksPerSm) void moe_latent_decode_pieces_kernel(
    const uint8_t* __restrict__ w1_codes, const uint8_t* __restrict__ w1_scales,
    const float* __restrict__ w1_gscales, const uint8_t* __restrict__ w2_codes,
    const uint8_t* __restrict__ w2_scales, const float* __restrict__ w2_gscales,
    const half* hidden, half* inter, float* __restrict__ out,
    const LatentRoute route, int H, int I, float clamp_limit) {
  // The router's keys, then its rows and pieces of an expert, then sums.
  __shared__ __align__(16) uint64_t s_room[512];
  __shared__ int s_few[16];
  __shared__ int s_item, s_pieces;
  auto& cs = *reinterpret_cast<float(*)[2][2][128]>(s_room);
  LatentTickets* const tickets = route.tickets;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int t_loc = warp >> 1;  // which 32 of the item's 64 columns
  const int ks = warp & 1;      // which half of the inputs
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int across1 = I >> 6, across2 = H >> 6;

  const int routes = static_cast<int>(blockIdx.x);
  if (routes < route.rows) {
    latent_route_row(route, routes, s_room, s_few, tid);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      s_item = atomicAdd(&tickets->routed, 1u) + 1u ==
               static_cast<uint32_t>(route.rows);
      __threadfence();  // the last one reads what the others chose
    }
    __syncthreads();
    const bool last = s_item != 0;
    __syncthreads();
    if (last) {
      int* const s_rows = reinterpret_cast<int*>(s_room);
      latent_cut_pieces(route, s_rows, s_rows + 512, s_few, tid);
    }
  }

  // A launch draws a ticket for every item and one more for every block. The
  // last one closes the counter for the next launch.
  const auto draw = [&](int items) {
    const int mine = atomicAdd(&tickets->next, 1) - 1;
    if (mine == items + static_cast<int>(gridDim.x) - 1) {
      atomicExch(&tickets->next, 0);
    }
    return mine;
  };
  if (tid == 0) {
    uint64_t open = 0u;
    do {
      open = *reinterpret_cast<const volatile uint64_t*>(&tickets->next);
    } while (static_cast<uint32_t>(open) == 0u);
    __threadfence();  // the pieces were written before the counter was opened
    s_pieces = static_cast<int>(open >> 32);
    s_item = draw(s_pieces * (across1 + across2));
  }
  __syncthreads();
  const int num_pieces = s_pieces;
  const int items1 = num_pieces * across1,
            items = items1 + num_pieces * across2;
  int next = 0;
  int item = s_item;
#pragma unroll 1
  while (item < items) {
    if (tid == 0) next = draw(items);
    const bool first = item < items1;
    const int at = first ? item : item - items1;
    const int across = first ? across1 : across2;
    const int piece = at / across;
    const int tile = ((at - piece * across) << 1) + t_loc;
    const int N = first ? I : H, K = first ? H : I;
    // Written in this launch, so not by way of the read-only cache.
    const int word = lane < kPieceSlots + kPieceRows
                         ? route.pieces[piece * kPieceWords + lane]
                         : 0;
    const int e = __shfl_sync(0xFFFFFFFFu, word, 0);
    const int rows = __shfl_sync(0xFFFFFFFFu, word, 1);
    const int slot =
        __shfl_sync(0xFFFFFFFFu, word, kPieceSlots + (r < rows ? r : 0));

    const int iters = K >> 6;  // of 32 inputs each
    const size_t group =
        (static_cast<size_t>(e) * (N >> 5) + tile) * (K >> 5) + ks * iters;
    const uint2* cb =
        reinterpret_cast<const uint2*>(first ? w1_codes : w2_codes) +
        group * 64u + lane;
    // NVFP4 has a scale for 16 inputs, MXFP4 one for 32.
    constexpr int kScales = IsNvfp4 ? 64 : 32;
    const uint8_t* sb =
        (first ? w1_scales : w2_scales) + group * kScales + lane;
    uint2 q0 = __ldcs(cb), q1 = __ldcs(cb + 32), p0 = __ldcs(cb + 64),
          p1 = __ldcs(cb + 96);
    uint8_t s0 = __ldcs(sb), s1 = 0, t0 = __ldcs(sb + kScales), t1 = 0;
    if constexpr (IsNvfp4) {
      s1 = __ldcs(sb + 32);
      t1 = __ldcs(sb + 96);
    }
    const float ep_sc =
        ep_scale_for_expert<IsNvfp4>(first ? w1_gscales : w2_gscales, e);
    if (!first) {
      if (tid == 0) {
        while (*const_cast<volatile int32_t*>(route.first_done + piece) <
               across1) {
        }
      }
      __threadfence();
      __syncthreads();
    }

    const half* act =
        first
            ? hidden + static_cast<size_t>(fast_div_topk(slot, route.top_k)) * K
            : inter + static_cast<size_t>(slot) * K;
    const uint4* xr = reinterpret_cast<const uint4*>(act) + ks * iters * 4;
    float c[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    // 32 inputs with two groups of weights, whose registers then take the ones
    // after the next.
    const auto step = [&](uint2& qa, uint2& qb, uint8_t& sa, uint8_t& sc,
                          bool more) {
      const uint4 a0 = xr[0], a1 = xr[1];
      const half2 h0 =
          IsNvfp4 ? fp8_e4m3_to_half2_pow7_dup(sa) : qpn_e8m0_to_half2(sa);
      mma_k8_qpn(c, qa.x, h0, a0);
      const uint4 a2 = xr[2];
      mma_k8_qpn(c, qa.y, h0, a1);
      if (more) {
        qa = __ldcs(cb + 128);
        sa = __ldcs(sb + 2 * kScales);
      }
      const uint4 a3 = xr[3];
      const half2 h1 = IsNvfp4 ? fp8_e4m3_to_half2_pow7_dup(sc) : h0;
      mma_k8_qpn(c, qb.x, h1, a2);
      mma_k8_qpn(c, qb.y, h1, a3);
      if (more) {
        qb = __ldcs(cb + 160);
        if constexpr (IsNvfp4) sc = __ldcs(sb + 160);
        cb += 64;
        sb += kScales;
      }
      xr += 4;
    };
#pragma unroll 1
    for (int it = 0; it < iters - 2; it += 2) {
      step(q0, q1, s0, s1, true);
      step(p0, p1, t0, t1, true);
    }
    step(q0, q1, s0, s1, false);
    step(p0, p1, t0, t1, false);

    // Four rows at a time: each half's sums to shared memory, then their sum
    // out.
    const int col0 = ((lane >> 2) & 3) * 8 + (lane & 2);
    const int l0 = lane & 1, l2 = l0 + 2, swz = l0 << 2,
              mine = (lane & 16) >> 2;
    float* w = cs[t_loc][ks];
#pragma unroll 1
    for (int off = 0; off < rows; off += 4) {
      __syncthreads();
      const int now = min(4, rows - off);
      if (mine == off) {
        if (l0 < now) {
          *reinterpret_cast<float2*>(w + l0 * 32 + (col0 ^ swz)) =
              make_float2(c[0], c[1]);
          *reinterpret_cast<float2*>(w + l0 * 32 + ((col0 + 4) ^ swz)) =
              make_float2(c[4], c[5]);
        }
        if (l2 < now) {
          *reinterpret_cast<float2*>(w + l2 * 32 + (col0 ^ swz)) =
              make_float2(c[2], c[3]);
          *reinterpret_cast<float2*>(w + l2 * 32 + ((col0 + 4) ^ swz)) =
              make_float2(c[6], c[7]);
        }
      }
      __syncthreads();
#pragma unroll 1
      for (int l = ks; l < now; l += 2) {
        const int i = l * 32 + (lane ^ ((l & 1) << 2));
        const float val = (cs[t_loc][0][i] + cs[t_loc][1][i]) * ep_sc;
        const size_t to = static_cast<size_t>(__shfl_sync(
                              0xFFFFFFFFu, word, kPieceSlots + off + l)) *
                              N +
                          static_cast<size_t>(tile) * 32u + lane;
        if (first) {
          inter[to] = __float2half_rn(apply_clamped_relu2(val, clamp_limit));
        } else {
          out[to] = val;
        }
      }
    }
    if (tid == 0) s_item = next;
    if (first) __threadfence();
    __syncthreads();
    if (first && tid == 0) atomicAdd(route.first_done + piece, 1);
    item = s_item;
  }
}

// ============================================================================
// 3. Deterministic Weighted Route-Sum (Zero Atomics, FP16 or FP32 Output)
// ============================================================================

// High-parallelism decode route-sum (`grid=(H/32, M)`, 32t = 1 warp/CTA):
// saturates all 80 SMs at M=4, H=768 (96 CTAs vs 12 CTAs) and issues all 10
// FP32 L2 loads in a single burst while preserving strict k = 0..top_k-1
// IEEE FP32 FMA order (100% bit-exact!).
template <bool OutFp32>
__global__ __launch_bounds__(32, 16) void moe_latent_route_sum_decode_kernel(
    const float* __restrict__ down_f32, const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_weights, void* __restrict__ output,
    int num_tokens, int num_experts, int top_k, int hidden_size) {
  const int lane = static_cast<int>(threadIdx.x);
  const int col = static_cast<int>(blockIdx.x) * 32 + lane;
  const int tok = static_cast<int>(blockIdx.y);
  if (tok >= num_tokens || col >= hidden_size) return;

  const size_t base_slot = static_cast<size_t>(tok) * top_k;
  const size_t h_stride = static_cast<size_t>(hidden_size);
  const float* bp = down_f32 + base_slot * h_stride + col;
  float sum = 0.0f;

  if (top_k == 10) {
    int32_t ke = -1;
    float kw = 0.0f;
    if (lane < 10) {
      const int32_t e = __ldg(expert_ids + base_slot + lane);
      if (e >= 0 && e < num_experts) {
        ke = e;
        kw = __ldg(expert_weights + base_slot + lane);
      }
    }
    const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, ke >= 0);
    if (valid_mask == 0x3FFu) {
      const float d0 = __ldg(bp);
      bp += h_stride;
      const float d1 = __ldg(bp);
      bp += h_stride;
      const float d2 = __ldg(bp);
      bp += h_stride;
      const float d3 = __ldg(bp);
      bp += h_stride;
      const float d4 = __ldg(bp);
      bp += h_stride;
      const float d5 = __ldg(bp);
      bp += h_stride;
      const float d6 = __ldg(bp);
      bp += h_stride;
      const float d7 = __ldg(bp);
      bp += h_stride;
      const float d8 = __ldg(bp);
      bp += h_stride;
      const float d9 = __ldg(bp);
      sum = fmaf(__shfl_sync(0xFFFFFFFFu, kw, 0), d0, sum);
      sum = fmaf(__shfl_sync(0xFFFFFFFFu, kw, 1), d1, sum);
      sum = fmaf(__shfl_sync(0xFFFFFFFFu, kw, 2), d2, sum);
      sum = fmaf(__shfl_sync(0xFFFFFFFFu, kw, 3), d3, sum);
      sum = fmaf(__shfl_sync(0xFFFFFFFFu, kw, 4), d4, sum);
      sum = fmaf(__shfl_sync(0xFFFFFFFFu, kw, 5), d5, sum);
      sum = fmaf(__shfl_sync(0xFFFFFFFFu, kw, 6), d6, sum);
      sum = fmaf(__shfl_sync(0xFFFFFFFFu, kw, 7), d7, sum);
      sum = fmaf(__shfl_sync(0xFFFFFFFFu, kw, 8), d8, sum);
      sum = fmaf(__shfl_sync(0xFFFFFFFFu, kw, 9), d9, sum);
    } else {
      for (int k = 0; k < 10; ++k) {
        const float wk = __shfl_sync(0xFFFFFFFFu, kw, k);
        if ((valid_mask >> k) & 1u) {
          sum = fmaf(wk, __ldg(bp), sum);
        }
        bp += h_stride;
      }
    }
  } else {
    for (int k = 0; k < top_k; ++k) {
      const int32_t e = __ldg(expert_ids + base_slot + k);
      if (e >= 0 && e < num_experts) {
        const float w = __ldg(expert_weights + base_slot + k);
        sum = fmaf(w, __ldg(bp), sum);
      }
      bp += h_stride;
    }
  }

  const size_t out_off = static_cast<size_t>(tok) * h_stride + col;
  if constexpr (OutFp32) {
    static_cast<float*>(output)[out_off] = sum;
  } else {
    static_cast<half*>(output)[out_off] = __float2half_rn(sum);
  }
}

template <bool OutFp32>
__global__ __launch_bounds__(64, 8) void moe_latent_route_sum_prefill_kernel(
    const half* __restrict__ down_h, const float* __restrict__ expert_weights,
    const int32_t* __restrict__ inv_perm, void* __restrict__ output,
    int num_tokens, int top_k, int hidden_size) {
  const int col4 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int col = col4 * 4;
  if (col >= hidden_size) return;

  for (int tok = static_cast<int>(blockIdx.y); tok < num_tokens;
       tok += static_cast<int>(gridDim.y)) {
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const size_t base_slot = static_cast<size_t>(tok) * top_k;
    for (int k = 0; k < top_k; ++k) {
      const size_t slot = base_slot + k;
      const int32_t row_idx = __ldg(inv_perm + slot);
      if (row_idx < 0) continue;
      const float w = __ldg(expert_weights + slot);
      const uint2 u = __ldg(reinterpret_cast<const uint2*>(
          down_h + static_cast<size_t>(row_idx) * hidden_size + col));
      const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
      const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
      sum.x = fmaf(w, a.x, sum.x);
      sum.y = fmaf(w, a.y, sum.y);
      sum.z = fmaf(w, b.x, sum.z);
      sum.w = fmaf(w, b.y, sum.w);
    }
    const size_t out_off = static_cast<size_t>(tok) * hidden_size + col;
    if constexpr (OutFp32) {
      *reinterpret_cast<float4*>(static_cast<float*>(output) + out_off) = sum;
    } else {
      const half2 h01 = __floats2half2_rn(sum.x, sum.y);
      const half2 h23 = __floats2half2_rn(sum.z, sum.w);
      *reinterpret_cast<uint2*>(static_cast<half*>(output) + out_off) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                     *reinterpret_cast<const uint32_t*>(&h23));
    }
  }
}

// ============================================================================
// 4. Exact Workspace Sizing & Chunked Host Dispatcher
// ============================================================================

// Workspace of the work in pieces: the pieces and `first_done`.
inline size_t latent_pieces_bytes(int S) {
  return align_up_size(static_cast<size_t>(S) * kPieceWords * sizeof(int32_t),
                       256u) +
         align_up_size(static_cast<size_t>(S) * sizeof(int32_t), 256u);
}

// Whether the router's experts can run in pieces.
inline bool latent_takes_pieces(int M, int S, int E, int top_k, int H, int I) {
  return M <= kChoiceRows && S <= kChoiceSlots && E <= kChoiceExperts &&
         top_k <= 16 && ((H | I) & 127) == 0;
}

inline size_t latent_chunk_workspace_bytes(int M, int E, int top_k, int H,
                                           int I) {
  const size_t S = static_cast<size_t>(M) * static_cast<size_t>(top_k);
  const size_t ngroups_max = std::min(S, static_cast<size_t>(E));
  const bool use_decode = (M <= kDecodeMaxTokens);

  const size_t inter_bytes = align_up_size(S * I * sizeof(half), 256u);
  const size_t down_bytes = align_up_size(
      S * H * (use_decode ? sizeof(float) : sizeof(half)), 256u);
  const size_t perm_bytes = align_up_size(S * sizeof(int32_t), 256u);
  const size_t gids_bytes = align_up_size(ngroups_max * sizeof(int32_t), 256u);
  const size_t goff_bytes =
      align_up_size((ngroups_max + 1u) * sizeof(int32_t), 256u);

  if (use_decode) {
    const bool wide_route = !(S <= 64u || (S <= 512u && E <= 512));
    const size_t wide_bytes =
        wide_route
            ? (2u * align_up_size(static_cast<size_t>(E) * sizeof(int32_t),
                                  256u))
            : 0u;
    const size_t groups_bytes =
        perm_bytes + gids_bytes + goff_bytes + wide_bytes;
    const size_t plan_bytes =
        latent_takes_pieces(M, static_cast<int>(S), E, top_k, H, I)
            ? std::max(groups_bytes, latent_pieces_bytes(static_cast<int>(S)))
            : groups_bytes;
    return inter_bytes + down_bytes + plan_bytes;
  }

  const size_t counts_bytes =
      align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u);
  const size_t cursors_bytes = counts_bytes;
  const size_t inv_perm_bytes = perm_bytes;
  const size_t max_tiles = (S + 127u) / 128u + ngroups_max;
  const size_t mtile_bytes =
      2u * align_up_size(max_tiles * sizeof(int32_t), 256u) + 256u;
  return inter_bytes + down_bytes + counts_bytes + cursors_bytes + gids_bytes +
         goff_bytes + perm_bytes + inv_perm_bytes + mtile_bytes;
}

// Whether a call with the router in it goes in one: in pieces, or with the
// router's own launch, which takes 64 rows.
inline bool latent_router_fits(const OnecatMoeMxfp4LatentDesc& d) {
  const int M = d.num_tokens, H = d.hidden_size, I = d.intermediate_size;
  const size_t S = static_cast<size_t>(M) * d.top_k;
  if (M <= kDecodeMaxTokens) {
    return S <= 640u && latent_chunk_workspace_bytes(M, d.num_experts, d.top_k,
                                                     H, I) <= d.workspace_bytes;
  }
  const size_t need = align_up_size(S * I * sizeof(half), 256u) +
                      align_up_size(S * H * sizeof(float), 256u) +
                      latent_pieces_bytes(static_cast<int>(S));
  return d.scale_mode != 2 && d.router_tickets != nullptr &&
         latent_takes_pieces(M, static_cast<int>(S), d.num_experts, d.top_k, H,
                             I) &&
         need <= d.workspace_bytes;
}

inline bool latent_chunk_grid_ok(int M, int E, int top_k) {
  const size_t S = static_cast<size_t>(M) * static_cast<size_t>(top_k);
  const size_t ngroups_max = std::min(S, static_cast<size_t>(E));
  if (S > static_cast<size_t>(INT32_MAX / 2)) return false;
  if (M <= kDecodeMaxTokens) {
    return ngroups_max <= 65535u;
  }
  const size_t max_tiles = (S + 127u) / 128u + ngroups_max;
  return max_tiles <= 65535u;
}

// Two blocks of the prompt kernel hold 64 of the 96 KiB an SM can share. The
// rest serves it better as cache, so it asks for 60%, not for the maximum.
constexpr int kPrefillSharedPercent = 60;

template <bool IsW1, bool IsNvfp4>
inline void ensure_pf_bm128_smem() {
  static std::atomic<uint32_t> carve_mask{0u};
  int cur_dev = 0;
  (void)cudaGetDevice(&cur_dev);
  const uint32_t dbit =
      (cur_dev >= 0 && cur_dev < 32) ? (1u << cur_dev) : 0u;
  if (dbit == 0u ||
      (carve_mask.load(std::memory_order_relaxed) & dbit) == 0u) {
    (void)cudaFuncSetAttribute(moe_latent_pf_bm128_kernel<IsW1, IsNvfp4>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               kPrefillSharedPercent);
    if (dbit != 0u) carve_mask.fetch_or(dbit, std::memory_order_relaxed);
  }
}

template <bool IsNvfp4, bool OutFp32>
OnecatStatus moe_latent_run_chunk(
    const half* hidden, const uint8_t* w1_qcodes, const uint8_t* w1_qscales,
    const float* w1_gscales, const uint8_t* w2_qcodes,
    const uint8_t* w2_qscales, const float* w2_gscales,
    const int32_t* expert_ids, const float* expert_weights, void* output,
    uint8_t* ws, int M, int E, int top_k, int H, int I, float clamp_limit,
    bool defer_route_sum, const float* router_logits_fp32,
    const float* router_biases, int32_t* out_expert_ids,
    float* out_expert_weights, float routed_scale, cudaStream_t cu_stream) {
  const int S = M * top_k;
  const int ngroups_max = std::min(S, E);
  const bool use_decode = (M <= kDecodeMaxTokens);
  OnecatStatus st = ONECAT_OK;

  const size_t inter_bytes =
      align_up_size(static_cast<size_t>(S) * I * sizeof(half), 256u);
  const size_t down_bytes = align_up_size(
      static_cast<size_t>(S) * H * (use_decode ? sizeof(float) : sizeof(half)),
      256u);
  const size_t perm_bytes =
      align_up_size(static_cast<size_t>(S) * sizeof(int32_t), 256u);
  const size_t gids_bytes =
      align_up_size(static_cast<size_t>(ngroups_max) * sizeof(int32_t), 256u);
  const size_t goff_bytes = align_up_size(
      static_cast<size_t>(ngroups_max + 1) * sizeof(int32_t), 256u);

  size_t off = 0;
  auto* inter_buf = reinterpret_cast<half*>(ws + off);
  off += inter_bytes;
  void* down_buf = ws + off;
  off += down_bytes;
  auto* gids = reinterpret_cast<int32_t*>(ws + off);
  off += gids_bytes;
  auto* goff = reinterpret_cast<int32_t*>(ws + off);
  off += goff_bytes;
  auto* perm = reinterpret_cast<int32_t*>(ws + off);
  off += perm_bytes;

  if (use_decode) {
    if (router_logits_fp32 != nullptr && M <= 6 && S <= 64 && E <= 512 &&
        top_k <= 16) {
      moe_latent_sigmoid_topk_plan_kernel<<<1, static_cast<unsigned>(M * 32), 0,
                                            cu_stream>>>(
          router_logits_fp32, router_biases, out_expert_ids, out_expert_weights,
          perm, gids, goff, M, E, top_k, ngroups_max, routed_scale);
      st = check_kernel_launch("moe_latent_sigmoid_topk_plan_kernel");
      if (st != ONECAT_OK) return st;
    } else if (router_logits_fp32 != nullptr && M <= 64 && S <= 640 &&
               E <= 512 && top_k <= 16) {
      moe_latent_sigmoid_topk_plan_mid_kernel<<<1, 512, 0, cu_stream>>>(
          router_logits_fp32, router_biases, out_expert_ids, out_expert_weights,
          perm, gids, goff, M, E, top_k, ngroups_max, routed_scale);
      st = check_kernel_launch("moe_latent_sigmoid_topk_plan_mid_kernel");
      if (st != ONECAT_OK) return st;
    } else if (S <= 64) {
      moe_latent_route_plan_small_kernel<<<1, 32, 0, cu_stream>>>(
          expert_ids, perm, gids, goff, S, E, ngroups_max);
      st = check_kernel_launch("moe_latent_route_plan_small_kernel");
      if (st != ONECAT_OK) return st;
    } else if (S <= 512 && E <= 512) {
      st = launch_moe_qpn_route_small_or_mid(expert_ids, perm, gids, goff, S, E,
                                             ngroups_max, cu_stream);
      if (st != ONECAT_OK) return st;
    } else {
      const size_t e_bytes =
          align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u);
      auto* counts = reinterpret_cast<int32_t*>(ws + off);
      off += e_bytes;
      auto* cursors = reinterpret_cast<int32_t*>(ws + off);

      st = onecat::detail::check_cuda(
          cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t),
                          cu_stream),
          "moe_latent cudaMemsetAsync(counts)");
      if (st != ONECAT_OK) return st;

      st = launch_moe_count_experts(expert_ids, counts, S, E, cu_stream);
      if (st != ONECAT_OK) return st;

      moe_latent_compact_prefix_kernel<<<1, 256, 0, cu_stream>>>(
          counts, cursors, gids, goff, E, ngroups_max);
      st = check_kernel_launch("moe_latent_compact_prefix_kernel");
      if (st != ONECAT_OK) return st;

      st = launch_moe_scatter_slots(expert_ids, cursors, perm, nullptr, S, E,
                                    cu_stream);
      if (st != ONECAT_OK) return st;
    }

    const bool use_bm16 = (M > 16) && (S > E * 4);
    const dim3 grid_w1(static_cast<unsigned>(I >> 6),
                       static_cast<unsigned>(ngroups_max));
    if (use_bm16) {
      moe_latent_qpn_decode_bm16_kernel<true, IsNvfp4>
          <<<grid_w1, 128, 0, cu_stream>>>(w1_qcodes, w1_qscales, w1_gscales,
                                           hidden, inter_buf, perm, gids, goff,
                                           I, H, top_k, clamp_limit);
      st = check_kernel_launch("moe_latent_qpn_decode_bm16_kernel(w1)");
    } else if ((H & 127) == 0) {
      moe_latent_qpn_decode_gemm_kernel<true, IsNvfp4, true>
          <<<grid_w1, 128, 0, cu_stream>>>(w1_qcodes, w1_qscales, w1_gscales,
                                           hidden, inter_buf, perm, gids, goff,
                                           I, H, top_k, clamp_limit);
      st = check_kernel_launch("moe_latent_qpn_decode_gemm_kernel(w1,pp)");
    } else {
      moe_latent_qpn_decode_gemm_kernel<true, IsNvfp4, false>
          <<<grid_w1, 128, 0, cu_stream>>>(w1_qcodes, w1_qscales, w1_gscales,
                                           hidden, inter_buf, perm, gids, goff,
                                           I, H, top_k, clamp_limit);
      st = check_kernel_launch("moe_latent_qpn_decode_gemm_kernel(w1,1d)");
    }
    if (st != ONECAT_OK) return st;

    void* w2_dst = defer_route_sum ? output : down_buf;
    const dim3 grid_w2(static_cast<unsigned>(H >> 6),
                       static_cast<unsigned>(ngroups_max));
    if (use_bm16) {
      moe_latent_qpn_decode_bm16_kernel<false, IsNvfp4>
          <<<grid_w2, 128, 0, cu_stream>>>(w2_qcodes, w2_qscales, w2_gscales,
                                           inter_buf, w2_dst, perm, gids, goff,
                                           H, I, top_k, 0.0f);
      st = check_kernel_launch("moe_latent_qpn_decode_bm16_kernel(w2)");
    } else if ((I & 127) == 0) {
      moe_latent_qpn_decode_gemm_kernel<false, IsNvfp4, true>
          <<<grid_w2, 128, 0, cu_stream>>>(w2_qcodes, w2_qscales, w2_gscales,
                                           inter_buf, w2_dst, perm, gids, goff,
                                           H, I, top_k, 0.0f);
      st = check_kernel_launch("moe_latent_qpn_decode_gemm_kernel(w2,pp)");
    } else {
      moe_latent_qpn_decode_gemm_kernel<false, IsNvfp4, false>
          <<<grid_w2, 128, 0, cu_stream>>>(w2_qcodes, w2_qscales, w2_gscales,
                                           inter_buf, w2_dst, perm, gids, goff,
                                           H, I, top_k, 0.0f);
      st = check_kernel_launch("moe_latent_qpn_decode_gemm_kernel(w2,1d)");
    }
    if (st != ONECAT_OK || defer_route_sum) return st;

    const int32_t* sum_ids =
        (router_logits_fp32 != nullptr) ? out_expert_ids : expert_ids;
    const float* sum_weights =
        (router_logits_fp32 != nullptr) ? out_expert_weights : expert_weights;
    const dim3 grid_sum(static_cast<unsigned>(H >> 5),
                        static_cast<unsigned>(M));
    moe_latent_route_sum_decode_kernel<OutFp32><<<grid_sum, 32, 0, cu_stream>>>(
        static_cast<const float*>(down_buf), sum_ids, sum_weights, output, M, E,
        top_k, H);
    return check_kernel_launch("moe_latent_route_sum_decode_kernel");
  }

  // Prefill path (M > kDecodeMaxTokens): wide planner + tiles of up to 128
  // tokens of one expert (Volta HMMA884, fused clamped-ReLU^2 W1 epilogue) +
  // zero-atomic route-sum.
  const size_t e_bytes =
      align_up_size(static_cast<size_t>(E) * sizeof(int32_t), 256u);
  auto* counts = reinterpret_cast<int32_t*>(ws + off);
  off += e_bytes;
  auto* cursors = reinterpret_cast<int32_t*>(ws + off);
  off += e_bytes;
  auto* inv_perm = reinterpret_cast<int32_t*>(ws + off);
  off += perm_bytes;

  const int max_tiles = (S + 127) / 128 + ngroups_max;
  const size_t tg_bytes =
      align_up_size(static_cast<size_t>(max_tiles) * sizeof(int32_t), 256u);
  auto* tile_grp = reinterpret_cast<int32_t*>(ws + off);
  off += tg_bytes;
  auto* tile_base = reinterpret_cast<int32_t*>(ws + off);
  off += tg_bytes;
  auto* tile_cnt = reinterpret_cast<int32_t*>(ws + off);

  st = onecat::detail::check_cuda(
      cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t),
                      cu_stream),
      "moe_latent cudaMemsetAsync(counts)");
  if (st != ONECAT_OK) return st;

  st = launch_moe_count_experts(expert_ids, counts, S, E, cu_stream);
  if (st != ONECAT_OK) return st;

  moe_latent_compact_prefix_kernel<<<1, 256, 0, cu_stream>>>(
      counts, cursors, gids, goff, E, ngroups_max);
  st = check_kernel_launch("moe_latent_compact_prefix_kernel");
  if (st != ONECAT_OK) return st;

  st = launch_moe_scatter_slots(expert_ids, cursors, perm, inv_perm, S, E,
                                cu_stream);
  if (st != ONECAT_OK) return st;

  st = onecat::detail::check_cuda(
      cudaMemsetAsync(tile_cnt, 0, sizeof(int32_t), cu_stream),
      "moe_latent cudaMemsetAsync(tile_cnt)");
  if (st != ONECAT_OK) return st;

  moe_latent_build_mtiles_kernel<128>
      <<<static_cast<unsigned>(ceil_div(ngroups_max, 256)), 256, 0,
         cu_stream>>>(goff, ngroups_max, tile_grp, tile_base, tile_cnt);
  st = check_kernel_launch("moe_latent_build_mtiles_kernel(128)");
  if (st != ONECAT_OK) return st;

  ensure_pf_bm128_smem<true, IsNvfp4>();
  ensure_pf_bm128_smem<false, IsNvfp4>();

  const dim3 grid_w1(static_cast<unsigned>(((I >> 5) + 3) / 4),
                     static_cast<unsigned>(max_tiles));
  moe_latent_pf_bm128_kernel<true, IsNvfp4><<<grid_w1, 256, 0, cu_stream>>>(
      w1_qcodes, w1_qscales, w1_gscales, hidden, inter_buf, perm, gids, goff,
      tile_grp, tile_base, tile_cnt, I, H, top_k, clamp_limit);
  st = check_kernel_launch("moe_latent_pf_bm128_kernel(w1)");
  if (st != ONECAT_OK) return st;

  const dim3 grid_w2(static_cast<unsigned>(((H >> 5) + 3) / 4),
                     static_cast<unsigned>(max_tiles));
  moe_latent_pf_bm128_kernel<false, IsNvfp4><<<grid_w2, 256, 0, cu_stream>>>(
      w2_qcodes, w2_qscales, w2_gscales, inter_buf,
      static_cast<half*>(down_buf), perm, gids, goff, tile_grp, tile_base,
      tile_cnt, H, I, top_k, 0.0f);
  st = check_kernel_launch("moe_latent_pf_bm128_kernel(w2)");
  if (st != ONECAT_OK) return st;

  const dim3 grid_sum(static_cast<unsigned>(ceil_div(H / 4, 64)),
                      static_cast<unsigned>(std::min(M, 65535)));
  moe_latent_route_sum_prefill_kernel<OutFp32><<<grid_sum, 64, 0, cu_stream>>>(
      static_cast<const half*>(down_buf), expert_weights, inv_perm, output, M,
      top_k, H);
  return check_kernel_launch("moe_latent_route_sum_prefill_kernel");
}

// A decode round with its router: the experts of every row, both matrices, and
// unless the caller adds up the slots itself, their sum for every token. The
// workspace holds what latent_chunk_workspace_bytes says.
template <bool IsNvfp4, bool OutFp32>
OnecatStatus moe_latent_launch_pieces(const OnecatMoeMxfp4LatentDesc& d,
                                      int most_blocks, cudaStream_t cu_stream) {
  const int M = d.num_tokens, E = d.num_experts, top_k = d.top_k, S = M * top_k;
  const int H = d.hidden_size, I = d.intermediate_size;

  auto* ws = static_cast<uint8_t*>(d.workspace);
  auto* inter = reinterpret_cast<half*>(ws);
  ws += align_up_size(static_cast<size_t>(S) * I * sizeof(half), 256u);
  auto* slot_out = reinterpret_cast<float*>(ws);
  ws += align_up_size(static_cast<size_t>(S) * H * sizeof(float), 256u);
  if (d.defer_route_sum) slot_out = static_cast<float*>(d.output);
  LatentRoute route{};
  route.logits = d.router_logits_fp32;
  route.biases = d.router_biases;
  route.ids = d.out_expert_ids;
  route.weights = d.out_expert_weights;
  route.pieces = reinterpret_cast<int32_t*>(ws);
  ws += align_up_size(static_cast<size_t>(S) * kPieceWords * sizeof(int32_t),
                      256u);
  route.first_done = reinterpret_cast<int32_t*>(ws);
  route.tickets = static_cast<LatentTickets*>(d.router_tickets);
  route.rows = M;
  route.experts = E;
  route.top_k = top_k;
  route.scale = d.routed_scale;

  const int most_pieces = std::min(S, E + S / kPieceRows);
  const int blocks =
      std::max(M, std::min(most_blocks, most_pieces * ((I + H) >> 6)));
  moe_latent_decode_pieces_kernel<IsNvfp4>
      <<<static_cast<unsigned>(blocks), kPieceThreads, 0, cu_stream>>>(
          static_cast<const uint8_t*>(d.w1_qcodes),
          static_cast<const uint8_t*>(d.w1_qscales), d.w1_gscales,
          static_cast<const uint8_t*>(d.w2_qcodes),
          static_cast<const uint8_t*>(d.w2_qscales), d.w2_gscales,
          static_cast<const half*>(d.hidden_states), inter, slot_out, route, H,
          I, d.clamp_limit);
  const OnecatStatus st = check_kernel_launch("moe_latent_decode_pieces_kernel");
  if (st != ONECAT_OK || d.defer_route_sum) return st;

  const dim3 grid_sum(static_cast<unsigned>(H >> 5), static_cast<unsigned>(M));
  moe_latent_route_sum_decode_kernel<OutFp32><<<grid_sum, 32, 0, cu_stream>>>(
      slot_out, d.out_expert_ids, d.out_expert_weights, d.output, M, E, top_k,
      H);
  return check_kernel_launch("moe_latent_route_sum_decode_kernel");
}

// The blocks that route a launch's rows wait until the last of them is through,
// so all of them have to run at once. A stream with a share of the SMs takes
// its rows in as many launches as that needs.
template <bool IsNvfp4, bool OutFp32>
OnecatStatus moe_latent_run_pieces(const OnecatMoeMxfp4LatentDesc& d,
                                   OnecatStream stream) {
  int device = 0;
  int32_t sms = 0;
  (void)cudaGetDevice(&device);
  OnecatStatus st =
      onecat::comm::query_onecat_stream_sm_count(device, stream, &sms);
  if (st != ONECAT_OK) return st;
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int most_blocks = std::max<int>(1, sms) * kPieceBlocksPerSm;
  const size_t out_row = (d.defer_route_sum ? d.top_k * sizeof(float)
                          : OutFp32         ? sizeof(float)
                                            : sizeof(half)) *
                         d.hidden_size;
  for (int row = 0; row < d.num_tokens; row += most_blocks) {
    OnecatMoeMxfp4LatentDesc part = d;
    const size_t slot = static_cast<size_t>(row) * d.top_k;
    part.num_tokens = std::min(most_blocks, d.num_tokens - row);
    part.hidden_states = static_cast<const half*>(d.hidden_states) +
                         static_cast<size_t>(row) * d.hidden_size;
    part.router_logits_fp32 += static_cast<size_t>(row) * d.num_experts;
    part.out_expert_ids += slot;
    part.out_expert_weights += slot;
    part.output = static_cast<uint8_t*>(d.output) + row * out_row;
    st = moe_latent_launch_pieces<IsNvfp4, OutFp32>(part, most_blocks, cu_stream);
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

template <bool IsNvfp4, bool OutFp32>
OnecatStatus moe_latent_forward_dispatch(const OnecatMoeMxfp4LatentDesc* desc,
                                         OnecatStream stream) {
  const int M = desc->num_tokens;
  const int E = desc->num_experts;
  const int top_k = desc->top_k;
  const int H = desc->hidden_size;
  const int I = desc->intermediate_size;
  const size_t ws_bytes = desc->workspace_bytes;

  if (desc->router_logits_fp32 != nullptr && desc->router_tickets != nullptr &&
      latent_takes_pieces(M, M * top_k, E, top_k, H, I)) {
    return moe_latent_run_pieces<IsNvfp4, OutFp32>(*desc, stream);
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  // Binary search largest chunk cm in [1..M] fitting workspace & CUDA grid.
  const size_t min_need = latent_chunk_workspace_bytes(1, E, top_k, H, I);
  if (ws_bytes < min_need || !latent_chunk_grid_ok(1, E, top_k)) {
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "onecat_moe_mxfp4_qpn_latent_forward: workspace too small "
                  "(got %zu B, need >= %zu B for 1 token)",
                  ws_bytes, min_need);
    onecat::detail::set_last_error(msg);
    return ONECAT_ERR_OOM;
  }

  auto bsearch_fit = [&](int lo, int hi, int init) -> int {
    int best = init;
    while (lo <= hi) {
      const int mid = lo + ((hi - lo) >> 1);
      if (latent_chunk_workspace_bytes(mid, E, top_k, H, I) <= ws_bytes &&
          latent_chunk_grid_ok(mid, E, top_k)) {
        if (mid > best) best = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    return best;
  };

  int max_chunk = M;
  if (latent_chunk_workspace_bytes(M, E, top_k, H, I) > ws_bytes ||
      !latent_chunk_grid_ok(M, E, top_k)) {
    int best = bsearch_fit(1, std::min(M, kDecodeMaxTokens), 1);
    if (M > kDecodeMaxTokens) best = bsearch_fit(kDecodeMaxTokens + 1, M, best);
    max_chunk = best;
  }

  const auto* x_h = static_cast<const half*>(desc->hidden_states);
  const auto* w1c = static_cast<const uint8_t*>(desc->w1_qcodes);
  const auto* w1s = static_cast<const uint8_t*>(desc->w1_qscales);
  const auto* w2c = static_cast<const uint8_t*>(desc->w2_qcodes);
  const auto* w2s = static_cast<const uint8_t*>(desc->w2_qscales);
  auto* ws = static_cast<uint8_t*>(desc->workspace);
  const size_t out_elem_bytes = OutFp32 ? sizeof(float) : sizeof(half);

  for (int t0 = 0; t0 < M; t0 += max_chunk) {
    const int cm = std::min(max_chunk, M - t0);
    if (latent_chunk_workspace_bytes(cm, E, top_k, H, I) > ws_bytes) {
      const int sub_chunk = bsearch_fit(1, cm, 1);
      for (int st0 = 0; st0 < cm; st0 += sub_chunk) {
        const int scm = std::min(sub_chunk, cm - st0);
        const int tok_off = t0 + st0;
        void* out_ptr = static_cast<uint8_t*>(desc->output) +
                        static_cast<size_t>(tok_off) * H * out_elem_bytes;
        OnecatStatus st = moe_latent_run_chunk<IsNvfp4, OutFp32>(
            x_h + static_cast<size_t>(tok_off) * H, w1c, w1s, desc->w1_gscales,
            w2c, w2s, desc->w2_gscales,
            desc->expert_ids + static_cast<size_t>(tok_off) * top_k,
            desc->expert_weights + static_cast<size_t>(tok_off) * top_k,
            out_ptr, ws, scm, E, top_k, H, I, desc->clamp_limit, false, nullptr,
            nullptr, nullptr, nullptr, 0.0f, cu_stream);
        if (st != ONECAT_OK) return st;
      }
      continue;
    }

    void* out_ptr = static_cast<uint8_t*>(desc->output) +
                    static_cast<size_t>(t0) * H * out_elem_bytes;
    const int32_t* chunk_eids =
        (desc->expert_ids != nullptr)
            ? (desc->expert_ids + static_cast<size_t>(t0) * top_k)
            : nullptr;
    const float* chunk_ews =
        (desc->expert_weights != nullptr)
            ? (desc->expert_weights + static_cast<size_t>(t0) * top_k)
            : nullptr;
    OnecatStatus st = moe_latent_run_chunk<IsNvfp4, OutFp32>(
        x_h + static_cast<size_t>(t0) * H, w1c, w1s, desc->w1_gscales, w2c, w2s,
        desc->w2_gscales, chunk_eids, chunk_ews, out_ptr, ws, cm, E, top_k, H,
        I, desc->clamp_limit, desc->defer_route_sum, desc->router_logits_fp32,
        desc->router_biases, desc->out_expert_ids, desc->out_expert_weights,
        desc->routed_scale, cu_stream);
    if (st != ONECAT_OK) return st;
  }
  return ONECAT_OK;
}

}  // namespace

void onecat_moe_latent_fused_router(
    const float* logits, const float* biases, int32_t* out_ids, float* out_weights,
    int32_t* perm, int32_t* gids, int32_t* goff, int M, int E, int top_k,
    int ngroups_max, float routed_scale, cudaStream_t cu) {
  const int S = M * top_k;
  if (M > 0 && M <= 6 && S <= 64 && E <= 512 && top_k <= 16) {
    onecat::sm70::moe_detail::moe_latent_sigmoid_topk_plan_kernel
        <<<1, static_cast<unsigned>(M * 32), 0, cu>>>(
            logits, biases, out_ids, out_weights, perm, gids, goff, M, E, top_k,
            ngroups_max, routed_scale);
  } else {
    onecat::sm70::moe_detail::moe_latent_sigmoid_topk_plan_mid_kernel<<<1, 512, 0, cu>>>(
        logits, biases, out_ids, out_weights, perm, gids, goff, M, E, top_k,
        ngroups_max, routed_scale);
  }
}

extern "C" OnecatStatus onecat_moe_mxfp4_qpn_latent_forward(
    const OnecatMoeMxfp4LatentDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_latent_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens < 0 || desc->num_experts <= 0 || desc->top_k <= 0 ||
      desc->top_k > desc->num_experts ||
      desc->hidden_size <= 0 || desc->intermediate_size <= 0 ||
      (desc->hidden_size % 64) != 0 || (desc->intermediate_size % 64) != 0) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_latent_forward: invalid dimensions "
        "(requires H%64==0 and I%64==0)");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->scale_mode != 0 && desc->scale_mode != 1 && desc->scale_mode != 2) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_latent_forward: unsupported scale_mode "
        "(expected 0=MXFP4, 1=NVFP4, 2=TRELLIS)");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->hidden_states == nullptr || desc->w1_qcodes == nullptr ||
      desc->w1_qscales == nullptr || desc->w2_qcodes == nullptr ||
      desc->w2_qscales == nullptr ||
      (desc->router_logits_fp32 == nullptr &&
       (desc->expert_ids == nullptr || desc->expert_weights == nullptr)) ||
      desc->output == nullptr || desc->workspace == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_latent_forward: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const bool routes = desc->router_logits_fp32 != nullptr;
  if (desc->defer_route_sum && !(routes && latent_router_fits(*desc)) &&
      (desc->num_tokens > kDecodeMaxTokens ||
       latent_chunk_workspace_bytes(
           desc->num_tokens, desc->num_experts, desc->top_k, desc->hidden_size,
           desc->intermediate_size) > desc->workspace_bytes ||
       !latent_chunk_grid_ok(desc->num_tokens, desc->num_experts,
                             desc->top_k))) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_latent_forward: defer_route_sum requires "
        "single-chunk decode (num_tokens <= 64)");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (routes &&
      (desc->out_expert_ids == nullptr || desc->out_expert_weights == nullptr ||
       desc->num_experts > kChoiceExperts || desc->top_k > 16 ||
       !latent_router_fits(*desc) ||
       !latent_chunk_grid_ok(desc->num_tokens, desc->num_experts,
                             desc->top_k))) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_latent_forward: invalid fused router args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (reinterpret_cast<uintptr_t>(desc->router_tickets) %
          alignof(LatentTickets) !=
      0u) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_latent_forward: router_tickets needs 128-byte "
        "alignment");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->scale_mode == 0 &&
      (desc->w1_gscales == nullptr || desc->w2_gscales == nullptr)) {
    onecat::detail::set_last_error(
        "onecat_moe_mxfp4_qpn_latent_forward: null gscales in MXFP4 mode");
    return ONECAT_ERR_INVALID_ARG;
  }

  onecat::detail::ScopedDevice dg(onecat::detail::unwrap_stream_device(stream));
  if (dg.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dg.err, "onecat_moe_mxfp4_qpn_latent_forward");
  }

  if (desc->scale_mode == 2) {
    if (desc->trellis_codebooks == nullptr || desc->trellis_rate_id < 0 ||
        desc->trellis_rate_id > 4 || desc->trellis_words_per_sg < 2 ||
        desc->trellis_words_per_sg > 3) {
      onecat::detail::set_last_error(
          "onecat_moe_mxfp4_qpn_latent_forward: invalid trellis desc");
      return ONECAT_ERR_INVALID_ARG;
    }
    return onecat_trellis_latent_forward_impl(
        desc, onecat::detail::unwrap_stream(stream));
  }

  if (desc->scale_mode == 0) {
    if (desc->out_fp32) {
      return moe_latent_forward_dispatch<false, true>(desc, stream);
    }
    return moe_latent_forward_dispatch<false, false>(desc, stream);
  }
  if (desc->out_fp32) {
    return moe_latent_forward_dispatch<true, true>(desc, stream);
  }
  return moe_latent_forward_dispatch<true, false>(desc, stream);
}
