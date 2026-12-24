// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) signed-INT8 QPN8 GEMM, K % 128 == 0 and M <= 8 (K 2048 and
// 2560: M <= 64), with the optional FP16 b/a projection fused into the launch.
//
// One kernel for what the Volta library splits into a generic-K kernel and one
// kernel per fixed K (512, 1024, 1536, 2048, 2560, 10240; fp8_qpn8_splitk.cu,
// fp8_qpn8_gemm.cu, fp8_qpn8_mbatch.cuh): same QPN8 weight pre-pack,
// per-128-K-block column scales, split outputs and epilogue; the products run
// on mma.sync.m16n8k8 instead of the emulated Volta mma.m8n8k4 (HMMA.884).
//
// The weights are the B operand (8 output columns x 8 k) and the activations
// the A operand (16 tokens x 8 k). A CTA owns one strip of 8 output columns or
// two; one load instruction reads four whole 128-byte rows of the pre-pack.
// With two strips and at most 8 tokens the roles are exchanged: the weights fill
// A, the tokens B, one mma.sync instead of two.
//
// Fragment mapping without shuffles: lane (g, t) = (lane >> 2, lane & 3) loads
// the 16-byte QPN8 vector of column g for the k16 groups t and t + 4 of every
// 128-K block (a QPN8 vector holds 16 k of one column), and the activations of
// tokens g and g + 8 for exactly those k. Which lane holds which k does not
// matter to the sum as long as A and B agree.
// Products are exact in FP32; only the FP32 summation order differs from the
// Volta kernels.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "fp8_qpn8_gen_k_sm75.h"

#include "../common/mma_sm75.cuh"

#include <type_traits>

namespace onecat::sm75 {
namespace {

using onecat::sm70::check_kernel_launch;
using onecat::sm70::fp8_detail::int8x8_to_u32x4_fast;
using onecat::sm70::fp8_detail::SplitOutPod;

constexpr int kTileCols = 8;  // output columns of one CTA (N of m16n8k8)

// CTAs per SM the register budget is laid out for: 64 registers per thread for
// one strip of eight columns, 80 for two. The FP16 b/a rows take twice the
// registers of the codes: 128, and more for the unrolled blocks of 16 tokens.
constexpr int ctas_per_sm(int threads, int tokens, int col_tiles,
                          bool fused_ba) {
  const int resident = fused_ba ? (tokens == 16 ? 256 : 512)
                                : (col_tiles == 1 ? 1024 : 768);
  return resident >= threads ? resident / threads : 1;
}

struct PairSet {  // four k pairs (half2 each)
  unsigned p[4];
};

__device__ __forceinline__ PairSet to_pairs(const uint4& v) {
  return {{v.x, v.y, v.z, v.w}};
}

// QPN8 codes of the lane's column; scales of output columns 2t and 2t + 1.
struct QpnColumn {
  using Group = uint4;
  const uint4* codes;
  const half* scale0;
  const half* scale1;
  int n;

  __device__ __forceinline__ Group load(int group) const {
    return __ldcs(codes + static_cast<size_t>(group) * 32);
  }
  // k pairs 0..3 (part 0) or 4..7 (part 1) of a 16-k group.
  static __device__ __forceinline__ PairSet pairs(const Group& q, int part) {
    PairSet w;
    int8x8_to_u32x4_fast(part == 0 ? make_uint2(q.x, q.y) : make_uint2(q.z, q.w),
                         w.p[0], w.p[1], w.p[2], w.p[3]);
    return w;
  }
  __device__ __forceinline__ float2 scales(int block) const {
    const size_t row = static_cast<size_t>(block) * n;
    return make_float2(__half2float(__ldg(scale0 + row)),
                       __half2float(__ldg(scale1 + row)));
  }
};

// One FP16 row of the b/a weight; a null row (beyond ba_n) reads as zero.
struct Fp16Column {
  struct Group {
    uint4 part[2];
  };
  const half* row;

  __device__ __forceinline__ Group load(int group) const {
    if (row == nullptr) return {{make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)}};
    const uint4* v = reinterpret_cast<const uint4*>(row) + group * 2;
    return {{__ldg(v), __ldg(v + 1)}};
  }
  static __device__ __forceinline__ PairSet pairs(const Group& q, int part) {
    return to_pairs(q.part[part]);
  }
  __device__ __forceinline__ float2 scales(int) const {
    return make_float2(1.0f, 1.0f);
  }
};

// Eight tokens and sixteen columns fill the tile with the weights as A.
constexpr bool weights_are_a(int tokens, int col_tiles) {
  return tokens == 8 && col_tiles == 2;
}

// One 128-K block of the CTA: loads and products.
template <int Tokens, int ColTiles, typename Column>
struct Block {
  typename Column::Group weights[ColTiles][2];
  float2 scale[ColTiles];
  uint4 x[Tokens / 8][4];

  __device__ __forceinline__ void load_weights(const Column (&columns)[ColTiles],
                                               int block, int t) {
#pragma unroll
    for (int c = 0; c < ColTiles; ++c) {
      weights[c][0] = columns[c].load(block * 8 + t);
      weights[c][1] = columns[c].load(block * 8 + t + 4);
      scale[c] = columns[c].scales(block);
    }
  }
  __device__ __forceinline__ void load_activations(
      const half* const (&x_row)[2], int block, int t) {
#pragma unroll
    for (int r = 0; r < Tokens / 8; ++r) {
      const uint4* xp =
          reinterpret_cast<const uint4*>(x_row[r]) + (block * 8 + t) * 2;
      x[r][0] = __ldg(xp);
      x[r][1] = __ldg(xp + 1);
      x[r][2] = __ldg(xp + 8);
      x[r][3] = __ldg(xp + 9);
    }
  }
  // tot += scale * (X * W^T); the weights are A when they fill it.
  __device__ __forceinline__ void add_products(float (&tot)[ColTiles][4]) const {
    if constexpr (weights_are_a(Tokens, ColTiles)) {
      float sub[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int part = 0; part < 4; ++part) {
        const PairSet w0 = Column::pairs(weights[0][part >> 1], part & 1);
        const PairSet w1 = Column::pairs(weights[1][part >> 1], part & 1);
        const PairSet tokens = to_pairs(x[0][part]);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          mma_m16n8k8_f16_f32(sub, w0.p[p], w1.p[p], tokens.p[p]);
        }
      }
      // 0/1: column g, tokens 2t / 2t + 1; 2/3: column g + 8.
      tot[0][0] = fmaf(sub[0], scale[0].x, tot[0][0]);
      tot[0][1] = fmaf(sub[1], scale[0].x, tot[0][1]);
      tot[0][2] = fmaf(sub[2], scale[1].x, tot[0][2]);
      tot[0][3] = fmaf(sub[3], scale[1].x, tot[0][3]);
    } else {
      float sub[ColTiles][4];
#pragma unroll
      for (int c = 0; c < ColTiles; ++c) {
#pragma unroll
        for (int i = 0; i < 4; ++i) sub[c][i] = 0.0f;
      }
#pragma unroll
      for (int part = 0; part < 4; ++part) {
        const PairSet lo = to_pairs(x[0][part]);
        const PairSet hi = Tokens == 16 ? to_pairs(x[Tokens / 8 - 1][part])
                                        : PairSet{{0u, 0u, 0u, 0u}};
#pragma unroll
        for (int c = 0; c < ColTiles; ++c) {
          const PairSet w = Column::pairs(weights[c][part >> 1], part & 1);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            mma_m16n8k8_f16_f32(sub[c], lo.p[p], hi.p[p], w.p[p]);
          }
        }
      }
      // 0/1: token g, columns 2t / 2t + 1; 2/3: token g + 8.
#pragma unroll
      for (int c = 0; c < ColTiles; ++c) {
        tot[c][0] = fmaf(sub[c][0], scale[c].x, tot[c][0]);
        tot[c][1] = fmaf(sub[c][1], scale[c].y, tot[c][1]);
        if (Tokens == 16) {
          tot[c][2] = fmaf(sub[c][2], scale[c].x, tot[c][2]);
          tot[c][3] = fmaf(sub[c][3], scale[c].y, tot[c][3]);
        }
      }
    }
  }
};

// Output of the QPN8 columns: one [M, N] matrix or up to five column slices.
// element() is null where nothing is stored.
struct SingleOut {
  half* out;
  __device__ __forceinline__ half* element(int row, int col, int n) const {
    return out + static_cast<size_t>(row) * n + col;
  }
};
struct SplitOut {
  SplitOutPod pod;
  __device__ __forceinline__ half* element(int row, int col, int) const {
    if (col < pod.e0) return at(pod.o0, row, pod.n0, col);
    if (col < pod.e1) return at(pod.o1, row, pod.n1, col - pod.e0);
    if (col < pod.e2) return at(pod.o2, row, pod.n2, col - pod.e1);
    if (col < pod.e3) return at(pod.o3, row, pod.n3, col - pod.e2);
    if (col < pod.e4) return at(pod.o4, row, pod.n4, col - pod.e3);
    return nullptr;
  }
  static __device__ __forceinline__ half* at(half* out, int row, int n, int col) {
    return out + static_cast<size_t>(row) * n + col;
  }
};

// The fused b/a projection: n FP16 rows of K, written to b_out alone or half to
// b_out and half to a_out.
struct FusedBa {
  static constexpr bool kActive = true;
  const half* weight;
  half* b_out;
  half* a_out;
  int n;

  __device__ __forceinline__ half* element(int row, int col) const {
    if (col >= n) return nullptr;
    const int half_n = n >> 1;
    if (a_out == nullptr) return b_out + static_cast<size_t>(row) * n + col;
    return (col < half_n ? b_out + col : a_out + (col - half_n)) +
           static_cast<size_t>(row) * half_n;
  }
};
struct NoBa {
  static constexpr bool kActive = false;
};

// Every warp sums each Warps-th 128-K block. WarpBlocks > 0 is the fixed number
// of blocks per warp (K = Warps * WarpBlocks * 128, unrolled); 0 reads it from
// k. grid.y = column tiles (QPN8, then b/a), grid.x = token tiles: the CTAs that
// read the same weights run side by side and share them in L2.
template <int Warps, int WarpBlocks, int Tokens, int ColTiles,
          typename Out, typename Ba>
__global__ __launch_bounds__(
    Warps * 32,
    ctas_per_sm(Warps * 32, Tokens, ColTiles, Ba::kActive))
void int8_qpn8_gen_k_sm75_kernel(
    const uint8_t* __restrict__ codes, const half* __restrict__ group_scales,
    const half* __restrict__ input, int n, int k_arg, int m, float alpha,
    Out out, Ba ba) {
  constexpr int kThreads = Warps * 32;
  constexpr int kCols = ColTiles * kTileCols;
  static_assert(kThreads >= Tokens * kCols, "one thread per output element");
  __shared__ float partials[Warps][Tokens][kCols + 1];

  const int k = WarpBlocks > 0 ? Warps * WarpBlocks * 128 : k_arg;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int col_tile = static_cast<int>(blockIdx.y);
  const int row_base = static_cast<int>(blockIdx.x) * Tokens;

  // Token rows beyond M read row M - 1 (never stored).
  const auto token_row = [&](int row) {
    return input + static_cast<size_t>(row < m ? row : m - 1) * k;
  };
  const half* const x_row[2] = {token_row(row_base + g),
                                token_row(row_base + g + 8)};

  float tot[ColTiles][4];
#pragma unroll
  for (int c = 0; c < ColTiles; ++c) {
#pragma unroll
    for (int i = 0; i < 4; ++i) tot[c][i] = 0.0f;
  }
  // The output element of the thread. Its address is computed while the first
  // loads are under way: the output parameters are the last the kernel reads and
  // would otherwise miss the constant cache after the products.
  const int out_row = row_base + tid / kCols;
  const int out_col = tid % kCols;
  const bool stores = tid < Tokens * kCols && out_row < m;
  half* element = nullptr;

  // Warp-uniform loops: every lane executes every mma.sync.
  const auto accumulate = [&](const auto& columns, const auto& resolve_element) {
    using Column = std::remove_const_t<
        std::remove_reference_t<decltype(columns[0])>>;
    if constexpr (WarpBlocks > 0) {
      // All weights first: they come from DRAM, the activations mostly from L2.
      Block<Tokens, ColTiles, Column> blocks[WarpBlocks];
#pragma unroll
      for (int i = 0; i < WarpBlocks; ++i) {
        blocks[i].load_weights(columns, warp + i * Warps, t);
      }
      if (stores) element = resolve_element();
#pragma unroll
      for (int i = 0; i < WarpBlocks; ++i) {
        blocks[i].load_activations(x_row, warp + i * Warps, t);
        blocks[i].add_products(tot);
      }
    } else {
      const int k_blocks = k >> 7;
      Block<Tokens, ColTiles, Column> block;
      const auto load = [&](int index) {
        if (index >= k_blocks) return;
        block.load_weights(columns, index, t);
        block.load_activations(x_row, index, t);
        // Keeps the loads above the products: the compiler otherwise sinks some
        // of them between the products, one cache miss after the other.
        __syncwarp();
      };
      load(warp);
      if (stores) element = resolve_element();
      for (int index = warp; index < k_blocks; index += Warps) {
        block.add_products(tot);
        load(index + Warps);
      }
    }
  };
  // Sums the warps and stores the element.
  const auto reduce = [&]() {
    if constexpr (weights_are_a(Tokens, ColTiles)) {
      partials[warp][2 * t][g] = tot[0][0];
      partials[warp][2 * t + 1][g] = tot[0][1];
      partials[warp][2 * t][g + 8] = tot[0][2];
      partials[warp][2 * t + 1][g + 8] = tot[0][3];
    } else {
#pragma unroll
      for (int c = 0; c < ColTiles; ++c) {
        const int col = c * kTileCols + 2 * t;
        partials[warp][g][col] = tot[c][0];
        partials[warp][g][col + 1] = tot[c][1];
        if constexpr (Tokens == 16) {
          partials[warp][g + 8][col] = tot[c][2];
          partials[warp][g + 8][col + 1] = tot[c][3];
        }
      }
    }
    __syncthreads();
    if (element == nullptr) return;
    float val = 0.0f;
#pragma unroll
    for (int w = 0; w < Warps; ++w) val += partials[w][tid / kCols][out_col];
    *element = __float2half_rn(val * alpha);
  };

  if constexpr (Ba::kActive) {
    const int qpn_tiles = n / kCols;
    if (col_tile >= qpn_tiles) {
      const int col_base = (col_tile - qpn_tiles) * kCols;
      Fp16Column rows[ColTiles];
#pragma unroll
      for (int c = 0; c < ColTiles; ++c) {
        const int col = col_base + c * kTileCols + g;
        rows[c].row =
            col < ba.n ? ba.weight + static_cast<size_t>(col) * k : nullptr;
      }
      accumulate(rows, [&] { return ba.element(out_row, col_base + out_col); });
      reduce();
      return;
    }
  }
  // Column j of an 8-column strip is output column (j & 3) | (j >> 2) << 3 of a
  // 16-column tile, plus 4 in the second strip: the QPN8 vectors of a strip are
  // 128 contiguous bytes.
  const int col16 = ColTiles == 2 ? col_tile : col_tile >> 1;
  const int first_strip = ColTiles == 2 ? 0 : col_tile & 1;
  const auto tile_col = [&](int c) {
    const int j = c & 7;
    return (first_strip + (c >> 3)) * 4 + ((j & 3) | ((j >> 2) << 3));
  };
  const uint4* tile_codes = reinterpret_cast<const uint4*>(codes) +
                            static_cast<size_t>(col16 >> 1) * (k >> 4) * 32 +
                            (col16 & 1) * 8;
  const half* tile_scales = group_scales + col16 * 16;
  QpnColumn columns[ColTiles];
#pragma unroll
  for (int c = 0; c < ColTiles; ++c) {
    const int col = c * kTileCols + (weights_are_a(Tokens, ColTiles) ? g : 2 * t);
    columns[c] = {tile_codes + (first_strip + c) * 16 + g,
                  tile_scales + tile_col(col), tile_scales + tile_col(col | 1), n};
  }
  accumulate(columns, [&] {
    return out.element(out_row, col16 * 16 + tile_col(out_col), n);
  });
  reduce();
}

template <int Warps, int WarpBlocks, int Tokens, int ColTiles>
void launch_kernel(const QpnLaunch& a) {
  constexpr int kCols = ColTiles * kTileCols;
  const auto run = [&](auto out, auto ba, int ba_tiles) {
    const dim3 grid(static_cast<unsigned>((a.m + Tokens - 1) / Tokens),
                    static_cast<unsigned>(a.total_n / kCols + ba_tiles));
    int8_qpn8_gen_k_sm75_kernel<Warps, WarpBlocks, Tokens, ColTiles>
        <<<grid, Warps * 32, 0, a.stream>>>(a.codes, a.group_scales, a.input,
                                            a.total_n, a.k, a.m, a.alpha, out,
                                            ba);
  };
  const auto with_ba = [&](auto out) {
    if (a.ba_weight != nullptr) {
      run(out, FusedBa{a.ba_weight, a.b_output, a.a_output, a.ba_n},
          (a.ba_n + kCols - 1) / kCols);
    } else {
      run(out, NoBa{}, 0);
    }
  };
  if (a.split_out) {
    with_ba(SplitOut{a.split_pod});
  } else {
    with_ba(SingleOut{a.output});
  }
}

// Up to eight tokens: the fastest split per K, measured on 72 SMs. `tiles` is
// the number of 16-column tiles. With at most one per SM the latency of a CTA
// counts (many warps, unrolled blocks); above that the DRAM bandwidth does (few
// warps). Eight columns per CTA use twice the SMs at twice the activation
// reads, which is why more token rows favour sixteen.
void launch_few_tokens(const QpnLaunch& a, int sms) {
  const int k_blocks = a.k >> 7;
  const int tiles = a.total_n / 16;
  const bool half_empty = 2 * tiles <= sms;
  const bool ba = a.ba_weight != nullptr;
  switch (k_blocks) {
    case 1:
    case 2:
    case 3: return launch_kernel<4, 0, 8, 2>(a);
    case 4:
      if (tiles <= 2 * sms) return launch_kernel<4, 1, 8, 2>(a);
      if (4 * tiles <= 9 * sms) return launch_kernel<2, 2, 8, 1>(a);
      return launch_kernel<2, 0, 8, 1>(a);
    case 5:
    case 6:
    case 7:
      if (tiles <= sms) return launch_kernel<8, 0, 8, 2>(a);
      return launch_kernel<8, 0, 8, 1>(a);
    case 8:
      if (half_empty && a.split_out) return launch_kernel<8, 1, 8, 2>(a);
      if (8 * tiles <= 9 * sms) return launch_kernel<4, 2, 8, 2>(a);
      return launch_kernel<4, 0, 8, 1>(a);
    case 12:
      if (half_empty && a.split_out) return launch_kernel<12, 1, 8, 2>(a);
      if (tiles < sms && (half_empty || !a.split_out)) {
        return launch_kernel<6, 2, 8, 2>(a);
      }
      if (8 * tiles > 9 * sms && tiles <= 3 * sms) {
        return launch_kernel<4, 0, 8, 1>(a);
      }
      return launch_kernel<6, 0, 8, 1>(a);
    case 16:
      if (tiles > 4 * sms) return launch_kernel<8, 0, 8, 1>(a);
      if (tiles > sms) return launch_kernel<4, 0, 8, 1>(a);
      if (half_empty && a.split_out && !ba) {
        return launch_kernel<16, 1, 8, 2>(a);
      }
      if (tiles == sms || (a.m <= 4 && (!half_empty || ba))) {
        return launch_kernel<8, 0, 8, 1>(a);
      }
      return launch_kernel<8, 2, 8, 2>(a);
    case 20:
      if (tiles > 3 * sms) return launch_kernel<10, 0, 8, 1>(a);
      if (tiles > sms) return launch_kernel<4, 0, 8, 1>(a);
      if (half_empty && !a.split_out && !ba && a.m <= 6) {
        return launch_kernel<10, 2, 8, 1>(a);
      }
      if (a.m <= (ba ? 3 : 4) || (a.m <= 6 && !half_empty && !a.split_out)) {
        return launch_kernel<10, 0, 8, 1>(a);
      }
      return launch_kernel<10, 0, 8, 2>(a);
    default: break;
  }
  if (half_empty) {
    if (a.m > 4 && 4 * tiles > sms) return launch_kernel<16, 0, 8, 2>(a);
    return launch_kernel<16, 0, 8, 1>(a);
  }
  if (tiles > sms && k_blocks < 24) return launch_kernel<4, 0, 8, 1>(a);
  if (2 * tiles <= 3 * sms) return launch_kernel<8, 0, 8, 1>(a);
  launch_kernel<8, 0, 8, 2>(a);
}

// 9..64 tokens, K 2048 or 2560: one tile of sixteen tokens, or several of eight.
// With exactly one 16-column tile per SM the latter fill the SMs better.
void launch_mini_batch(const QpnLaunch& a, int sms) {
  if (a.m > 16 || a.total_n / 16 == sms) return launch_kernel<4, 0, 8, 2>(a);
  launch_kernel<10, 0, 16, 2>(a);
}

}  // namespace

OnecatStatus launch_int8_qpn8_gen_k(const QpnLaunch& a) {
  const bool mini_batch = a.m > 8 && a.m <= 64;
  if (a.m < 1 || a.m > 64 || (mini_batch && a.k != 2048 && a.k != 2560)) {
    onecat::detail::set_last_error(
        "launch_int8_qpn8_gen_k: m must be in 1..8, or up to 64 with k 2048 or "
        "2560");
    return ONECAT_ERR_INVALID_ARG;
  }
  int device = -1;
  OnecatStatus st = onecat::detail::check_cuda(cudaGetDevice(&device),
                                               "launch_int8_qpn8_gen_k");
  int32_t sms = 0;
  if (st == ONECAT_OK) st = onecat::detail::device_sm_count(device, &sms);
  if (st != ONECAT_OK) return st;
  if (mini_batch) {
    launch_mini_batch(a, sms);
  } else {
    launch_few_tokens(a, sms);
  }
  return check_kernel_launch("int8_qpn8_gen_k_sm75_kernel");
}

}  // namespace onecat::sm75
