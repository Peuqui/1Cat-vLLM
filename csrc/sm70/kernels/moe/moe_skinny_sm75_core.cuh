// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) MoE skinny core (decode and mid-batch, a few tokens per
// expert). The weights are the A operand of mma.m16n8k8 and the tokens the B
// operand ("swapped" GEMM): one m16 block covers 16 output columns and the
// tokens come in blocks of 8 (n8), so a single token costs one n8 block
// instead of a 64-row tile.
//
//   * The weight B-fragment layout of the prefill core (lane (g, t) holds
//     column g, k = 2t, 2t + 1 of an 8-column sub-tile) is exactly the A
//     fragment layout of m16n8k8 for columns {g, g + 8}: the fragments of
//     sub-tiles 2m and 2m + 1 form the A operand of 16-column block m. The
//     weight policies (`Src`, see moe_prefill_sm75_core.cuh) are shared; the
//     skinny core reads them with `load_streaming`.
//   * The activation fragment of token g (k = 2t, 2t + 1) is read straight
//     from global memory (L1 cached); nothing is staged in shared memory.
//   * Weights stream through a register ring (kRing k16 groups in flight).
//     A warp covers every kSplit-th k16 group, the kSplit partial sums are
//     added by the caller.
//   * C fragment: c0, c1 = column (16m + g), tokens 2t, 2t + 1; c2, c3 =
//     column (16m + 8 + g), same tokens.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.
#pragma once

#include "moe_prefill_sm75_core.cuh"

namespace onecat::sm75::sk {

using pf::BFrag;

constexpr int kColBlocks = 2;     // m16 blocks per 32-column weight tile

// Accumulators of one warp: [weight stream][m16 block][8-token block][c0..c3].
// A weight stream is one 32-column tile (W13 reads the gate and the up tile
// of the same columns as two streams that share the activation loads).
template <int kStreams, int kTokenBlocks>
using Acc = float[kStreams][kColBlocks][kTokenBlocks][4];

// `kRing` k16 groups are in flight per warp (the caller picks it with its
// `__launch_bounds__`: a deeper ring costs registers and so resident CTAs).
// `x_row[b]` is the activation row of token 8 * b + (lane >> 2) (padding
// tokens repeat a valid row, their results are never stored), `rows` the
// number of valid tokens, `first_group` the first k16 group of this warp.
// Loads of the steps after the last one are clamped to the last group (to
// group 0 when the warp has no step), so the steady state has no data
// dependent control flow and no load leaves the weight and activation rows.
template <int kSplit, int kRing, int kStreams, int kTokenBlocks, class Src>
__device__ __forceinline__ void mainloop(
    Src (&src)[kStreams], const half* const (&x_row)[kTokenBlocks], int K,
    int first_group, int rows, int lane, Acc<kStreams, kTokenBlocks>& acc) {
  using Raw = typename Src::Raw;
  const int n_groups = K >> 4;
  const int k_pair = (lane & 3) * 2;
  const int blocks = (rows + 7) >> 3;
  const int steps = (n_groups - first_group + kSplit - 1) / kSplit;
  // A warp whose first group lies behind the last group (K of 16 * kSplit or
  // fewer columns) has no step; its loads read group 0 and are never used.
  const int last_group = steps > 0 ? first_group + (steps - 1) * kSplit : 0;

  // One ring entry: the weight payload and the activation words of one k16
  // group, so no load is issued right before the mma that needs it.
  struct Entry {
    Raw q[kStreams];
    uint32_t x[kTokenBlocks][2];
    int group;
  };
  auto load_entry = [&](int step) {
    const int group = min(first_group + step * kSplit, last_group);
    Entry e;
    e.group = group;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) e.q[s] = src[s].load_streaming(group);
#pragma unroll
    for (int b = 0; b < kTokenBlocks; ++b) {
      const half* p = x_row[b] + group * 16 + k_pair;
      e.x[b][0] = __ldg(reinterpret_cast<const uint32_t*>(p));
      e.x[b][1] = __ldg(reinterpret_cast<const uint32_t*>(p + 8));
    }
    return e;
  };
  auto compute = [&](const Entry& cur) {
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      BFrag w;
      src[s].dequant(cur.q[s], lane, cur.group, w);
#pragma unroll
      for (int b = 0; b < kTokenBlocks; ++b) {
        if (b < blocks) {
#pragma unroll
          for (int m = 0; m < kColBlocks; ++m) {
            mma_m16n8k8_f16_f32(acc[s][m][b], w.v[2 * m][0], w.v[2 * m + 1][0],
                                cur.x[b][0]);
            mma_m16n8k8_f16_f32(acc[s][m][b], w.v[2 * m][1], w.v[2 * m + 1][1],
                                cur.x[b][1]);
          }
        }
      }
    }
  };

  Entry ring[kRing];
#pragma unroll
  for (int j = 0; j < kRing; ++j) ring[j] = load_entry(j);

  int step = 0;
  for (; step + kRing <= steps; step += kRing) {
#pragma unroll
    for (int j = 0; j < kRing; ++j) {
      const Entry cur = ring[j];
      ring[j] = load_entry(step + j + kRing);
      compute(cur);
    }
  }
#pragma unroll
  for (int j = 0; j < kRing; ++j) {
    if (step + j < steps) compute(ring[j]);
  }
}

// Output coordinates of accumulator element (m, b, i): column within the
// 32-column tile and token within the chunk.
__device__ __forceinline__ int acc_col(int m, int i, int lane) {
  return m * 16 + (lane >> 2) + ((i >> 1) << 3);
}
__device__ __forceinline__ int acc_token(int b, int i, int lane) {
  return b * 8 + (lane & 3) * 2 + (i & 1);
}

}  // namespace onecat::sm75::sk
