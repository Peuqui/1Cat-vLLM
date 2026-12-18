// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — K loops of the V100 VEC4 W13 decode kernel
// (`skinny_moe_nvfp4_w13_vec4_kernel`), written once for every scale format.
//
// The loops stream the weight codes, rebuild the scales and feed the tensor
// cores. Only the way the scales of one iteration (two K groups, gate and up)
// are fetched and decoded differs between the formats, and that is a policy
// ("feeder") the loop is instantiated with:
//
//   W13Fp8Feed   one u32 per iteration from the FP8 raster, double buffered
//   S6W13Feed    six-bit planes, see skinny_moe_nvfp4_s6.cuh
//
// A feeder provides (`qc` is a std::integral_constant<int, Q> with Q = the
// iteration index modulo 4 where the feeder works on 4-iteration chunks, 0 for
// the raster; `has_next` is whether another iteration follows):
//   static open(src, cached)       first scale loads
//   run<FULL_UNROLL>(iters, step)  drives `step(it, qc, has_next)` over 0..iters
//   begin_iter(qc)                 reset of per-iteration prefetch state
//   prefetch(qc, it)               loads for the next iteration (only if has_next)
//   decode(qc, has_next, ...)      the four scale half2s of iteration `it`
//   advance(qc, has_next)          scales of the next iteration become current
#pragma once

#include <type_traits>

#include "skinny_moe_nvfp4_common.cuh"

namespace onecat {
namespace sm70 {
namespace nvfp4_moe_detail {

// Where the scales of one warp's K slice live; each feeder reads its own member.
struct W13ScaleSrc {
  const uint32_t* fp8_words;  // raster: u32 of lane, iteration 0 of the warp
  const uint8_t* s6_tile;     // planes: first byte of the tile
  int warp;
  int lane;
  int iters;
};

struct W13Fp8Feed {
  const uint32_t* words;
  bool cached;
  uint32_t cur, nxt;

  __device__ __forceinline__ uint32_t load(const uint32_t* p) const {
    return cached ? __ldg(p) : __ldcs(p);
  }

  static __device__ __forceinline__ W13Fp8Feed open(const W13ScaleSrc& src,
                                                    bool cached) {
    W13Fp8Feed f;
    f.words = src.fp8_words;
    f.cached = cached;
    f.nxt = 0u;
    f.cur = f.load(f.words);
    return f;
  }

  template <bool FULL_UNROLL, class Step>
  __device__ __forceinline__ void run(int iters, Step&& step) {
    if constexpr (FULL_UNROLL) {
#pragma unroll
      for (int it = 0; it < iters; ++it)
        step(it, std::integral_constant<int, 0>{}, it + 1 < iters);
    } else {
      for (int it = 0; it < iters; ++it)
        step(it, std::integral_constant<int, 0>{}, it + 1 < iters);
    }
  }

  template <class Q>
  __device__ __forceinline__ void begin_iter(Q) {
    nxt = 0u;
  }
  template <class Q>
  __device__ __forceinline__ void prefetch(Q, int it) {
    nxt = load(words + (it + 1) * 32);
  }
  template <class Q>
  __device__ __forceinline__ void decode(Q, bool, half2& scg0, half2& scu0,
                                         half2& scg1, half2& scu1) {
    decode_fp8_scale_pair_pow7(cur, 0, scg0, scu0);
    decode_fp8_scale_pair_pow7(cur, 1, scg1, scu1);
  }
  template <class Q>
  __device__ __forceinline__ void advance(Q, bool) {
    cur = nxt;
  }
};

// One row block (<= 8 rows): used by MODE 0 and by the `cnt <= 8` path of
// MODE 1; codes and scales are streamed (`ldcs`).
template <bool FULL_UNROLL, class Feed>
__device__ __forceinline__ void w13_vec4_single_pass(
    float (&cg)[8], float (&cu)[8], const uint4* __restrict__ cb_v4,
    const W13ScaleSrc& src, const uint4* __restrict__ xr4) {
  uint4 q0_cur = __ldcs(cb_v4);
  uint4 q1_cur = __ldcs(cb_v4 + 32);
  Feed feed = Feed::open(src, false);
  feed.template run<FULL_UNROLL>(src.iters, [&](int it, auto qc, bool has_next) {
    uint4 q0_nxt = make_uint4(0u, 0u, 0u, 0u), q1_nxt = q0_nxt;
    feed.begin_iter(qc);
    if (has_next) {
      q0_nxt = __ldcs(cb_v4 + (2 * it + 2) * 32);
      q1_nxt = __ldcs(cb_v4 + (2 * it + 3) * 32);
      feed.prefetch(qc, it);
    }
    half2 scg0, scu0, scg1, scu1;
    feed.decode(qc, has_next, scg0, scu0, scg1, scu1);
    const uint4 ae0 = __ldg(xr4 + it * 4 + 0);
    const uint4 ae1 = __ldg(xr4 + it * 4 + 1);
    mma_k16_nvfp4_qpn2(cg, q0_cur.x, q0_cur.y, scg0, ae0, ae1);
    mma_k16_nvfp4_qpn2(cu, q0_cur.z, q0_cur.w, scu0, ae0, ae1);
    const uint4 ao0 = __ldg(xr4 + it * 4 + 2);
    const uint4 ao1 = __ldg(xr4 + it * 4 + 3);
    mma_k16_nvfp4_qpn2(cg, q1_cur.x, q1_cur.y, scg1, ao0, ao1);
    mma_k16_nvfp4_qpn2(cu, q1_cur.z, q1_cur.w, scu1, ao0, ao1);
    q0_cur = q0_nxt;
    q1_cur = q1_nxt;
    feed.advance(qc, has_next);
  });
}

// Two row blocks (9..16 rows) sharing one dequantisation (`nvfp4_mma_dual_k16`);
// `cache_w` selects L1-cached loads for the weights, which later row blocks of
// the same expert read again.
template <class Feed>
__device__ __forceinline__ void w13_vec4_dual_pass(
    float (&cg0)[8], float (&cu0)[8], float (&cg1)[8], float (&cu1)[8],
    const uint4* __restrict__ cb_v4, const W13ScaleSrc& src,
    const uint4* __restrict__ xr0, const uint4* __restrict__ xr1, bool has_r1,
    bool cache_w) {
  auto ld = [&](const uint4* p) { return cache_w ? __ldg(p) : __ldcs(p); };
  uint4 q0_cur = ld(cb_v4);
  uint4 q1_cur = ld(cb_v4 + 32);
  Feed feed = Feed::open(src, cache_w);
  feed.template run<false>(src.iters, [&](int it, auto qc, bool has_next) {
    uint4 q0_nxt = make_uint4(0u, 0u, 0u, 0u), q1_nxt = q0_nxt;
    feed.begin_iter(qc);
    if (has_next) {
      q0_nxt = ld(cb_v4 + (2 * it + 2) * 32);
      q1_nxt = ld(cb_v4 + (2 * it + 3) * 32);
      feed.prefetch(qc, it);
    }
    half2 scg0, scu0, scg1, scu1;
    feed.decode(qc, has_next, scg0, scu0, scg1, scu1);
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    const uint4 ae0 = __ldg(xr0 + it * 4 + 0);
    const uint4 ae1 = __ldg(xr0 + it * 4 + 1);
    const uint4 be0 = has_r1 ? __ldg(xr1 + it * 4 + 0) : zero;
    const uint4 be1 = has_r1 ? __ldg(xr1 + it * 4 + 1) : zero;
    nvfp4_mma_dual_k16(cg0, cg1, q0_cur.x, q0_cur.y, scg0, ae0, ae1, be0, be1,
                       has_r1);
    nvfp4_mma_dual_k16(cu0, cu1, q0_cur.z, q0_cur.w, scu0, ae0, ae1, be0, be1,
                       has_r1);
    const uint4 ao0 = __ldg(xr0 + it * 4 + 2);
    const uint4 ao1 = __ldg(xr0 + it * 4 + 3);
    const uint4 bo0 = has_r1 ? __ldg(xr1 + it * 4 + 2) : zero;
    const uint4 bo1 = has_r1 ? __ldg(xr1 + it * 4 + 3) : zero;
    nvfp4_mma_dual_k16(cg0, cg1, q1_cur.x, q1_cur.y, scg1, ao0, ao1, bo0, bo1,
                       has_r1);
    nvfp4_mma_dual_k16(cu0, cu1, q1_cur.z, q1_cur.w, scu1, ao0, ao1, bo0, bo1,
                       has_r1);
    q0_cur = q0_nxt;
    q1_cur = q1_nxt;
    feed.advance(qc, has_next);
  });
}

}  // namespace nvfp4_moe_detail
}  // namespace sm70
}  // namespace onecat
