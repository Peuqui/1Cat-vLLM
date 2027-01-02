// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) NVFP4 MoE of the `row_invariant` calls: 1 to 8 tokens, QPN2
// weights, raster or planes, without a plan and without nibble exchange.
// Included by moe_fp4_sm75.cu after moe_fp4_group_decode_sm75.cuh;
// runtime/row_invariant.hpp names the calls.
//
// Lane (g = lane >> 2, t = lane & 3) loads, for the quad of k16 groups G..G+3,
// the 32 bytes of four neighbouring columns of group G + t. The k8 step j of
// m16n8k8 is then pair j of the groups G..G+3: every lane owns both k values of
// its step for its own group, so neither codes nor scales are exchanged.
//
// There is no plan: the CTA of a routed slot looks through the ids, and the
// first slot of an expert computes all tokens that route to it.
//   W13 : CTA = one gate/up tile pair of an expert; the warps are K slices.
//   W2  : one token: CTA = one 32-column output tile, one warp per slot, then
//         the expert sum and the shared expert. More tokens: CTA = four tiles
//         of an expert, one warp each; `reduce_kernel` sums the slot rows.
// Both W2 forms round and add in the same order, and W13 is one kernel, so a
// token has the same bytes at every token count.
#pragma once

namespace {
namespace group_decode {
namespace kq {

using onecat::detail::kRowInvariantMaxRows;
using onecat::detail::kRowInvariantMaxTopK;
using onecat::sm75::moe_detail::e2m1_pair_scaled;

constexpr int kKqChunk = onecat::detail::kRowInvariantMoeStep;  // K per chunk

constexpr int kQuadsPerChunk = 4;  // quads of k16 groups in a chunk
constexpr int kW13Slices = 4;      // warps of a W13 CTA
constexpr int kMaxSlots = kRowInvariantMaxRows * kRowInvariantMaxTopK;
static_assert(kMaxSlots <= 64);  // `Members` keeps them in 64 bits
// Warps of a one-token W2 CTA.
constexpr int kKqOneWarps = kRowInvariantMaxTopK;

// Quads in flight per warp. Longer rings and more CTAs per SM spill.
constexpr int kW13Ring = 2;
constexpr int kW13CtasPerSm = 4;
constexpr int kW2OneRing = 1;
constexpr int kW2OneCtasPerSm = 2;
constexpr int kW2Ring = 2;
constexpr int kW2CtasPerSm = 4;

// Output column of weight row (m block `b`, half `h`) in the tile.
__device__ __forceinline__ int out_col(int g, int b, int h) {
  return (g & 3) * 8 + (g & 4) + 2 * b + h;
}

struct Entry1 {
  uint4 c0, c1;  // columns 0, 1 and 2, 3 of the lane
  uint4 s;       // planes: the words of the quad; raster: the bytes in s.x
};

template <bool S6>
struct Stream {
  const uint4* codes;     // [group * 16 uint4], at column 4g
  const uint32_t* words;  // planes: chunk 0, word 0; raster: group 0
  uint32_t base = 0u;
  uint32_t spare = 0u;

  __device__ __forceinline__ void open(const WeightArgs& w, size_t tile_index,
                                       int groups, int g) {
    codes = reinterpret_cast<const uint4*>(
        reinterpret_cast<const uint2*>(w.qcodes) + tile_index * groups * 32 +
        4 * g);
    if constexpr (S6) {
      const uint8_t* t = w.qscales + tile_index * s6_tile_bytes(groups);
      base = __ldg(reinterpret_cast<const uint32_t*>(t) + g);
      words = reinterpret_cast<const uint32_t*>(t + kS6TileBaseBytes) + 4 * g;
    } else {
      words = reinterpret_cast<const uint32_t*>(w.qscales +
                                                tile_index * groups * 32) +
              g;
    }
  }

  // Quad `j` of chunk `chunk`, for the lane with k slot `t`.
  __device__ __forceinline__ Entry1 load(int chunk, int j, int t) const {
    const int group = chunk * (kKqChunk / 16) + j * 4 + t;
    Entry1 e;
    const uint4* at = codes + static_cast<size_t>(group) * 16;
    e.c0 = __ldcs(at);
    e.c1 = __ldcs(at + 1);
    if constexpr (S6) {
      if (j < kS6ChunkWords) {
        e.s = __ldg(reinterpret_cast<const uint4*>(
            words + static_cast<size_t>(chunk) * (kS6ChunkWords * 32) +
            j * 32));
      }
    } else {
      e.s.x = __ldg(words + static_cast<size_t>(group) * 8);
    }
    return e;
  }

  // The FP8 scale bytes of the lane's four columns in the quad. The quads of a
  // chunk are taken in order: the fourth one is the spare bits of the others.
  __device__ __forceinline__ uint32_t bytes(const Entry1& e, int j, int t) {
    if constexpr (S6) {
      uint32_t deltas;
      if (j < kS6ChunkWords) {
        const uint32_t pick = static_cast<uint32_t>(t) * 0x11u + 0x40u;
        const uint32_t x = __byte_perm(__byte_perm(e.s.x, e.s.y, pick),
                                       __byte_perm(e.s.z, e.s.w, pick), 0x5410);
        deltas = x & 0x3F3F3F3Fu;
        spare = (j == 0 ? 0u : spare) | (((x >> 6) & 0x03030303u) << (2 * j));
      } else {
        deltas = spare;
      }
      return base + deltas;
    } else {
      return e.s.x;
    }
  }
};

template <int kStreams>
struct Entry {
  Entry1 w[kStreams];
};

// acc[stream][m block] += quad `j`. `x0`, `x1` are the 16 activations of the
// lane's group for its token. The accumulators are independent chains: they
// take turns, so that no MMA waits for the one before it.
template <int kStreams, bool S6>
__device__ __forceinline__ void compute(Stream<S6> (&src)[kStreams],
                                        const Entry<kStreams>& e, int j, int t,
                                        const uint4 x0, const uint4 x1,
                                        Acc<kStreams>& acc) {
  const uint32_t x[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
  half2 sc[kStreams][4];
#pragma unroll
  for (int s = 0; s < kStreams; ++s) {
    const uint32_t scale = src[s].bytes(e.w[s], j, t);
    half2 h01, h23;
    onecat::sm70::fp8x4_linear_to_half2x2_unscaled(scale, h01, h23);
    h01 = __hmul2(h01, __float2half2_rn(32768.0f));
    h23 = __hmul2(h23, __float2half2_rn(32768.0f));
    sc[s][0] = __halves2half2(__low2half(h01), __low2half(h01));
    sc[s][1] = __halves2half2(__high2half(h01), __high2half(h01));
    sc[s][2] = __halves2half2(__low2half(h23), __low2half(h23));
    sc[s][3] = __halves2half2(__high2half(h23), __high2half(h23));
  }
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const int shift = 12 - 4 * (p & 3);
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
#pragma unroll
      for (int b = 0; b < kColBlocks; ++b) {
        const uint4& c = b == 0 ? e.w[s].c0 : e.w[s].c1;
        mma_m16n8k8_f16_f32(
            acc[s][b][0], acc[s][b][1], acc[s][b][2], acc[s][b][3],
            e2m1_pair_scaled(p < 4 ? c.x : c.y, shift, sc[s][2 * b]),
            e2m1_pair_scaled(p < 4 ? c.z : c.w, shift, sc[s][2 * b + 1]),
            x[p]);
      }
    }
  }
}

// The warp takes chunks slice, slice + kSplit, ... of the K dimension, with
// `kRing` quads in flight. `x_row` is the activation row of token lane >> 2.
template <int kSplit, int kRing, int kStreams, bool S6>
__device__ __forceinline__ void walk(Stream<S6> (&src)[kStreams],
                                     const half* x_row, int K, int slice,
                                     int lane, Acc<kStreams>& acc) {
  static_assert(kRing >= 1 && kQuadsPerChunk % kRing == 0);
  const int t = lane & 3;
  const int chunks = (K / kKqChunk - slice + kSplit - 1) / kSplit;
  if (chunks <= 0) return;
  auto load = [&](int n, int j) {
    Entry<kStreams> e;
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
      e.w[s] = src[s].load(slice + n * kSplit, j, t);
    }
    return e;
  };
  Entry<kStreams> ring[kRing];
#pragma unroll
  for (int i = 0; i < kRing; ++i) ring[i] = load(0, i);
  for (int n = 0; n < chunks; ++n) {
#pragma unroll
    for (int j = 0; j < kQuadsPerChunk; ++j) {
      const uint4* p = reinterpret_cast<const uint4*>(
          x_row +
          ((slice + n * kSplit) * (kKqChunk / 16) + j * 4 + t) * 16);
      compute<kStreams, S6>(src, ring[j % kRing], j, t, __ldg(p), __ldg(p + 1),
                            acc);
      const int next = j + kRing;
      const int chunk = n + next / kQuadsPerChunk;
      if (chunk < chunks) ring[j % kRing] = load(chunk, next % kQuadsPerChunk);
    }
  }
}

// The slots that route to the expert of slot `s`, as a bit mask. Warp-
// collective. False where an earlier slot owns the expert, or it has none.
struct Members {
  uint32_t lo, hi;
  int expert;

  __device__ __forceinline__ bool find(const int32_t* ids, int slots,
                                       int experts, int s, int lane) {
    expert = __ldg(ids + s);
    if (expert < 0 || expert >= experts) return false;
    lo = __ballot_sync(0xffffffffu,
                       lane < slots && __ldg(ids + lane) == expert);
    hi = __ballot_sync(0xffffffffu,
                       lane + 32 < slots && __ldg(ids + lane + 32) == expert);
    const int first = lo != 0u ? __ffs(lo) - 1 : 31 + __ffs(hi);
    return first == s;
  }
  __device__ __forceinline__ int count() const {
    return __popc(lo) + __popc(hi);
  }
  __device__ __forceinline__ int slot(int n) const {
    const int low = __popc(lo);
    return n < low ? static_cast<int>(__fns(lo, 0, n + 1))
                   : 32 + static_cast<int>(__fns(hi, 0, n - low + 1));
  }
};
// CTA (tile, slot): the gate/up tile pair of the expert of the slot, if the
// slot is the first that routes to it.
template <bool S6>
__global__ __launch_bounds__(kW13Slices * 32, kW13CtasPerSm) void w13_kernel(
    W13Args a, const int32_t* __restrict__ ids, int slots, int experts) {
  __shared__ float red[kW13Slices][2][32][9];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int k_slice = tid >> 5;
  const int tile = blockIdx.x;
  const int inter = a.half_tiles * 32;
  Members m;
  if (!m.find(ids, slots, experts, blockIdx.y, lane)) return;
  const int count = m.count();

  Stream<S6> src[2];
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    src[s].open(a.weights,
                static_cast<size_t>(m.expert) * (2 * a.half_tiles) +
                    s * a.half_tiles + tile,
                a.hidden >> 4, g);
  }
  const float scale =
      ((a.gscales != nullptr) ? __ldg(a.gscales + m.expert) : a.gscale_host) *
      128.0f;

  for (int base = 0; base < count; base += kTokens) {
    const int rows = min(kTokens, count - base);
    const int mine = m.slot(base + min(g, rows - 1));
    Acc<2> acc = {};
    walk<kW13Slices, kW13Ring>(
        src, a.x + static_cast<size_t>(mine / a.top_k) * a.hidden, a.hidden,
        k_slice, lane, acc);

    __syncthreads();  // red of the previous block has been consumed
#pragma unroll
    for (int s = 0; s < 2; ++s) {
#pragma unroll
      for (int b = 0; b < kColBlocks; ++b) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          red[k_slice][s][out_col(g, b, i >> 1)][acc_token(i, lane)] =
              acc[s][b][i];
        }
      }
    }
    __syncthreads();

    for (int p = tid; p < rows * 16; p += blockDim.x) {
      const int token = p >> 4;
      const int col = (p & 15) * 2;
      float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
#pragma unroll
      for (int s = 0; s < kW13Slices; ++s) {
        g0 += red[s][0][col][token];
        g1 += red[s][0][col + 1][token];
        u0 += red[s][1][col][token];
        u1 += red[s][1][col + 1][token];
      }
      *reinterpret_cast<half2*>(
          a.inter_slots + static_cast<size_t>(m.slot(base + token)) * inter +
          tile * 32 + col) =
          __floats2half2_rn(
              apply_gated_act(g0 * scale, u0 * scale, a.swiglu_limit, a.act),
              apply_gated_act(g1 * scale, u1 * scale, a.swiglu_limit, a.act));
    }
  }
}

// More than one token. CTA (strip, slot): four 32-column output tiles of the
// expert of the slot, one warp each; the rows go to the slots in `ws_y`.
template <bool S6>
__global__ __launch_bounds__(kW2Warps * 32, kW2CtasPerSm) void w2_kernel(
    W2Args a, const int32_t* __restrict__ ids, int slots, int experts,
    int hidden) {
  __shared__ __align__(16) half staged[kW2Warps][kTokens][kW2TileStride];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int g = lane >> 2;
  const int tile = blockIdx.x * kW2Warps + warp;
  if (tile >= (hidden >> 5)) return;
  Members m;
  if (!m.find(ids, slots, experts, blockIdx.y, lane)) return;
  const int count = m.count();
  Stream<S6> src[1];
  src[0].open(a.weights,
              static_cast<size_t>(m.expert) * (hidden >> 5) + tile,
              a.inter >> 4, g);
  const float scale =
      ((a.gscales != nullptr) ? __ldg(a.gscales + m.expert) : a.gscale_host) *
      128.0f;

  for (int base = 0; base < count; base += kTokens) {
    const int rows = min(kTokens, count - base);
    const int mine = m.slot(base + min(g, rows - 1));
    Acc<1> acc = {};
    walk<1, kW2Ring>(src,
                     a.inter_slots + static_cast<size_t>(mine) * a.inter,
                     a.inter, 0, lane, acc);
    __syncwarp();  // staged tile of the previous block has been copied out
#pragma unroll
    for (int b = 0; b < kColBlocks; ++b) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        staged[warp][acc_token(i, lane)][out_col(g, b, i >> 1)] =
            __float2half_rn(acc[0][b][i] * scale);
      }
    }
    __syncwarp();
    for (int c = lane; c < rows * 4; c += 32) {
      const int token = c >> 2;
      const int part = c & 3;
      *reinterpret_cast<uint4*>(
          a.ws_y + static_cast<size_t>(m.slot(base + token)) * hidden +
          tile * 32 + part * 8) =
          *reinterpret_cast<const uint4*>(&staged[warp][token][part * 8]);
    }
  }
}

// One token: every slot is its own expert. CTA = one 32-column output tile;
// warp w = slot w over the full K, then the expert sum and the shared expert
// with the arithmetic of `reduce_eight`.
template <bool S6>
__global__ __launch_bounds__(kKqOneWarps * 32, kW2OneCtasPerSm) void
w2_one_kernel(W2Args a, ReduceArgs r) {
  __shared__ half rows[kKqOneWarps][32];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int slot = tid >> 5;
  const int tile = blockIdx.x;
  const int expert = __ldg(r.expert_ids + slot);
  if (expert >= 0 && expert < r.experts) {
    Stream<S6> src[1];
    src[0].open(a.weights,
                static_cast<size_t>(expert) * (r.hidden >> 5) + tile,
                a.inter >> 4, g);
    const float scale =
        ((a.gscales != nullptr) ? __ldg(a.gscales + expert) : a.gscale_host) *
        128.0f;
    Acc<1> acc = {};
    walk<1, kW2OneRing>(src,
                        a.inter_slots + static_cast<size_t>(slot) * a.inter,
                        a.inter, 0, lane, acc);
    if ((lane & 3) == 0) {
#pragma unroll
      for (int b = 0; b < kColBlocks; ++b) {
        rows[slot][out_col(g, b, 0)] = __float2half_rn(acc[0][b][0] * scale);
        rows[slot][out_col(g, b, 1)] = __float2half_rn(acc[0][b][2] * scale);
      }
    }
  }
  __syncthreads();
  if (tid >= 32) return;
  const int col = tile * 32 + tid;
  float sum = 0.0f;
  for (int k = 0; k < r.top_k; ++k) {
    const int e = __ldg(r.expert_ids + k);
    if (e < 0 || e >= r.experts) continue;
    float weight = __ldg(r.expert_weights + k);
    if (r.per_expert_scale != nullptr) weight *= __ldg(r.per_expert_scale + e);
    sum = fmaf(__half2float(rows[k][tid]), weight, sum);
  }
  if (r.shared_out != nullptr) {
    float gate = 1.0f;
    if (r.shared_gate_logits != nullptr) {
      gate = 1.0f / (1.0f + __expf(-__half2float(__ldg(r.shared_gate_logits))));
    }
    sum = fmaf(__half2float(__ldg(r.shared_out + col)), gate, sum);
  }
  r.out[col] = __float2half_rn(sum);
}

// A `row_invariant` call; a call these kernels cannot serve is an error.
inline OnecatStatus forward(const OnecatMoeNvfp4GroupedDesc& d,
                            cudaStream_t stream) {
  const OnecatStatus served = onecat::detail::check_row_invariant_moe(
      "onecat_moe_nvfp4_grouped_forward", d);
  if (served != ONECAT_OK) return served;
  const onecat::sm75::moe_detail::KqScratch scratch =
      onecat::sm75::moe_detail::kq_scratch(d.num_tokens, d.top_k, d.hidden_size,
                                           d.intermediate_size);
  if (d.workspace_bytes < scratch.bytes) {
    onecat::detail::set_last_error(
        "onecat_moe_nvfp4_grouped_forward: workspace smaller than "
        "onecat_moe_nvfp4_grouped_workspace_bytes");
    return ONECAT_ERR_OOM;
  }
  const int tokens = d.num_tokens;
  const int slots = tokens * d.top_k;
  const int hidden = d.hidden_size;
  const int inter = d.intermediate_size;
  uint8_t* const ws = static_cast<uint8_t*>(d.workspace);
  auto* rows13 = reinterpret_cast<half*>(ws);
  auto* rows2 = reinterpret_cast<half*>(ws + scratch.ys);
  const W13Args a13{
      .weights = {static_cast<const uint8_t*>(d.w13_codes),
                  static_cast<const uint8_t*>(d.w13_scales)},
      .x = static_cast<const half*>(d.hidden_states),
      .inter_slots = rows13,
      .gscales = d.w13_gscales,
      .gscale_host = d.w13_global_scale_host,
      .swiglu_limit = d.swiglu_limit,
      .act = d.activation,
      .half_tiles = inter >> 5,
      .hidden = hidden,
      .top_k = d.top_k};
  const W2Args a2{
      .weights = {static_cast<const uint8_t*>(d.w2_codes),
                  static_cast<const uint8_t*>(d.w2_scales)},
      .inter_slots = rows13,
      .ws_y = rows2,
      .gscales = d.w2_gscales,
      .gscale_host = d.w2_global_scale_host,
      .inter = inter};
  const ReduceArgs r{rows2,
                     d.expert_ids,
                     d.expert_weights,
                     d.per_expert_scale,
                     static_cast<const half*>(d.shared_out),
                     static_cast<const half*>(d.shared_gate_logits),
                     static_cast<half*>(d.output),
                     tokens,
                     d.top_k,
                     hidden,
                     d.num_experts};
  with_s6(d.scale_format, [&](auto s6) {
    w13_kernel<s6()>
        <<<dim3(inter >> 5, slots), kW13Slices * 32, 0, stream>>>(
            a13, d.expert_ids, slots, d.num_experts);
    if (tokens == 1) {
      w2_one_kernel<s6()><<<hidden >> 5, d.top_k * 32, 0, stream>>>(a2, r);
    } else {
      w2_kernel<s6()>
          <<<dim3(ceil_div(hidden >> 5, kW2Warps), slots), kW2Warps * 32, 0,
             stream>>>(a2, d.expert_ids, slots, d.num_experts, hidden);
      const int threads = tokens * (hidden >> 3);
      reduce_kernel<<<ceil_div(threads, 128), 128, 0, stream>>>(r);
    }
  });
  return check_kernel_launch("moe_nvfp4_kq_sm75");
}

}  // namespace kq
}  // namespace group_decode
}  // namespace
