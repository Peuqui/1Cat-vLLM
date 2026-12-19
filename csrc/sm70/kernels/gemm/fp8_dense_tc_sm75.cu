// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) tensor-core decode GEMM for block-scaled FP8 weights on
// mma.sync.m16n8k8.
// See fp8_dense_tc.h for the shared design; the Volta twin is fp8_dense_tc.cu.
//
// The block building block (expand, MMAs, lane mapping, why the factor is
// exact) is fp8_block_mma_sm75.cuh, shared with the LM head. This kernel adds
// the CTA structure: 16 weight rows per CTA, `Warps` warps splitting K in steps
// of four 32-K blocks, tokens in groups of 8. STRICT HYGIENE: Zero Torch /
// Python / getenv. lmem == 0. No HMMA.884.

#include "fp8_dense_tc_common.cuh"

#include "../common/fp8_block_mma_sm75.cuh"

namespace onecat::sm75 {
namespace {

using onecat::sm70::fp8_detail::block_factors;
using onecat::sm70::fp8_detail::kFp8TokenGroup;
using onecat::sm70::fp8_detail::load_raw_scales;
using onecat::sm70::fp8_detail::RawScales;
using onecat::sm70::fp8_detail::ScaleGeometry;

constexpr int kBlocksPerStep =
    4;  // 128 K per iteration of the K loop (one scale word)
constexpr int kRowsPerTile = 16;  // weight rows of one MMA tile

// One 16-row tile of weights per CTA (two tiles exceed the 128 registers of
// a thread at 512 threads per SM and never won the CTA-shape sweep);
// TokenGroups: 8-token groups per CTA (M <= 8 * groups). kFloat: FP32 block
// scales (else E8M0 bytes). kFull: no K tail in the 128-K step and, for E8M0,
// 4-byte aligned scale rows (word loads). kWide (FP32 scales with block_k >= 64
// and no K tail): a lane reads 16 contiguous weight bytes and 2 x 16 of
// activations per 64 K instead of 8 (four lanes read 64 contiguous bytes of a
// row per load), which both 32-K blocks of the pair share one scale for.
// 16 / Warps CTAs per SM: 512 threads, so a thread has up to 128 registers.
template <int Warps, int TokenGroups, bool kFloat, bool kFull, bool kWide>
__global__ __launch_bounds__(Warps * 32, 16 / Warps) void fp8_tc_sm75_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const half* __restrict__ input, const half* __restrict__ bias,
    half* __restrict__ output, int m, int n, int k, int row_div,
    int row_stride_bytes, int kb_shift) {
  constexpr int kRows = kRowsPerTile;
  constexpr int kTokens = kFp8TokenGroup * TokenGroups;
  __shared__ float partials[Warps][kTokens][kRows + 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int blocks_k = k >> 5;
  const int row0 = static_cast<int>(blockIdx.x) * kRows;
  const int token0 = static_cast<int>(blockIdx.y) * kTokens;

  const int row_lo = min(row0 + g, n - 1);
  const int row_hi = min(row0 + g + 8, n - 1);
  const uint2* w_lo =
      reinterpret_cast<const uint2*>(codes + static_cast<size_t>(row_lo) * k) +
      t;
  const uint2* w_hi =
      reinterpret_cast<const uint2*>(codes + static_cast<size_t>(row_hi) * k) +
      t;
  const uint4* w_lo_wide =
      reinterpret_cast<const uint4*>(codes + static_cast<size_t>(row_lo) * k) +
      t;
  const uint4* w_hi_wide =
      reinterpret_cast<const uint4*>(codes + static_cast<size_t>(row_hi) * k) +
      t;
  const uint8_t* s_lo =
      scales + static_cast<size_t>(row_lo / row_div) * row_stride_bytes;
  const uint8_t* s_hi =
      scales + static_cast<size_t>(row_hi / row_div) * row_stride_bytes;
  const uint4* x_ptr[TokenGroups];
#pragma unroll
  for (int group = 0; group < TokenGroups; ++group) {
    const int token = min(token0 + 8 * group + g, m - 1);
    x_ptr[group] =
        reinterpret_cast<const uint4*>(input + static_cast<size_t>(token) * k) +
        (kWide ? 2 * t : t);
  }

  float total[TokenGroups][4];
#pragma unroll
  for (int group = 0; group < TokenGroups; ++group) {
    total[group][0] = total[group][1] = 0.0f;
    total[group][2] = total[group][3] = 0.0f;
  }

  // Software pipeline: the weight and scale loads of the next K step are in
  // flight while the MMAs of the current one run, which doubles the bytes each
  // lane has outstanding.
  using Scales = RawScales<kBlocksPerStep>;
  struct Stage {
    uint2 q_lo[kBlocksPerStep], q_hi[kBlocksPerStep];
    Scales s_lo, s_hi;
  };
  auto load_stage = [&](Stage& stage, int kb) {
    const int count = min(kBlocksPerStep, blocks_k - kb);
    // The scales first: they are the longer dependency chain (load, convert,
    // multiply).
    stage.s_lo = load_raw_scales<kFloat, kFull, kBlocksPerStep>(
        s_lo, kb, blocks_k, kb_shift, 0, 1);
    stage.s_hi = load_raw_scales<kFloat, kFull, kBlocksPerStep>(
        s_hi, kb, blocks_k, kb_shift, 0, 1);
    if constexpr (kWide) {
#pragma unroll
      for (int pair = 0; pair < kBlocksPerStep / 2; ++pair) {
        const uint4 lo = __ldcs(w_lo_wide + 4 * (kb / 2 + pair));
        const uint4 hi = __ldcs(w_hi_wide + 4 * (kb / 2 + pair));
        stage.q_lo[2 * pair] = make_uint2(lo.x, lo.y);
        stage.q_lo[2 * pair + 1] = make_uint2(lo.z, lo.w);
        stage.q_hi[2 * pair] = make_uint2(hi.x, hi.y);
        stage.q_hi[2 * pair + 1] = make_uint2(hi.z, hi.w);
      }
    } else {
#pragma unroll
      for (int u = 0; u < kBlocksPerStep; ++u) {
        if (kFull || u < count) {
          stage.q_lo[u] = __ldcs(w_lo + 4 * (kb + u));
          stage.q_hi[u] = __ldcs(w_hi + 4 * (kb + u));
        }
      }
    }
  };
  // The activations are shared by every CTA of the column and stay in L1/L2;
  // they are loaded once per step, ahead of the next step's weight loads, so
  // only the weights and scales are held twice.
  auto load_x = [&](uint4(&x)[kBlocksPerStep][TokenGroups], int kb) {
    const int count = min(kBlocksPerStep, blocks_k - kb);
#pragma unroll
    for (int u = 0; u < kBlocksPerStep; ++u) {
      if (kFull || u < count) {
#pragma unroll
        for (int group = 0; group < TokenGroups; ++group) {
          // Wide: the two 8-K halves of lane t's 16 K of a block pair are
          // adjacent.
          const int block = kb + u;
          x[u][group] =
              __ldg(x_ptr[group] +
                    (kWide ? 8 * (block >> 1) + (block & 1) : 4 * block));
        }
      }
    }
  };
  auto consume_stage = [&](const Stage& stage,
                           const uint4(&x)[kBlocksPerStep][TokenGroups],
                           int kb) {
    const int count = min(kBlocksPerStep, blocks_k - kb);
    float factor_lo[kBlocksPerStep], factor_hi[kBlocksPerStep];
    block_factors<kFloat, kBlocksPerStep>(stage.s_lo, 0, 1, factor_lo);
    block_factors<kFloat, kBlocksPerStep>(stage.s_hi, 0, 1, factor_hi);
#pragma unroll
    for (int u = 0; u < kBlocksPerStep; ++u) {
      if (kFull || u < count) {
        const Fp8BlockPairs lo = expand_fp8_block(stage.q_lo[u]);
        const Fp8BlockPairs hi = expand_fp8_block(stage.q_hi[u]);
#pragma unroll
        for (int group = 0; group < TokenGroups; ++group) {
          float block[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          mma_fp8_block(block, lo, hi, x[u][group]);
          total[group][0] = fmaf(block[0], factor_lo[u], total[group][0]);
          total[group][1] = fmaf(block[1], factor_lo[u], total[group][1]);
          total[group][2] = fmaf(block[2], factor_hi[u], total[group][2]);
          total[group][3] = fmaf(block[3], factor_hi[u], total[group][3]);
        }
      }
    }
  };

  constexpr int kStride = Warps * kBlocksPerStep;
  int kb = warp * kBlocksPerStep;
  if (kb < blocks_k) {
    Stage current;
    load_stage(current, kb);
    for (; kb < blocks_k; kb += kStride) {
      uint4 x[kBlocksPerStep][TokenGroups];
      load_x(x, kb);
      Stage next{};
      if (kb + kStride < blocks_k) load_stage(next, kb + kStride);
      consume_stage(current, x, kb);
      current = next;
    }
  }

#pragma unroll
  for (int group = 0; group < TokenGroups; ++group) {
    partials[warp][8 * group + 2 * t][g] = total[group][0];
    partials[warp][8 * group + 2 * t + 1][g] = total[group][1];
    partials[warp][8 * group + 2 * t][g + 8] = total[group][2];
    partials[warp][8 * group + 2 * t + 1][g + 8] = total[group][3];
  }
  __syncthreads();
  for (int e = tid; e < kTokens * kRows; e += Warps * 32) {
    const int token = e / kRows;
    const int row = e % kRows;
    const int out_row = token0 + token;
    const int col = row0 + row;
    if (out_row < m && col < n) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < Warps; ++w) sum += partials[w][token][row];
      if (bias != nullptr) sum += __half2float(__ldg(bias + col));
      output[static_cast<size_t>(out_row) * n + col] = __float2half_rn(sum);
    }
  }
}

template <int Warps, int TokenGroups, bool kFloat, bool kFull, bool kWide>
OnecatStatus launch_variant(const OnecatGemmFp8Desc* desc,
                            const ScaleGeometry& scales, cudaStream_t stream) {
  const dim3 grid(
      onecat::sm70::ceil_div(desc->n, kRowsPerTile),
      onecat::sm70::ceil_div(desc->m, kFp8TokenGroup * TokenGroups));
  fp8_tc_sm75_kernel<Warps, TokenGroups, kFloat, kFull, kWide>
      <<<grid, Warps * 32, 0, stream>>>(
          static_cast<const uint8_t*>(desc->weight_codes),
          static_cast<const uint8_t*>(desc->weight_scales),
          static_cast<const half*>(desc->input),
          static_cast<const half*>(desc->bias),
          static_cast<half*>(desc->output), desc->m, desc->n, desc->k,
          scales.row_div, scales.row_stride_bytes, scales.kb_shift);
  return onecat::sm70::check_kernel_launch("fp8_tc_sm75_kernel");
}

template <int Warps, int TokenGroups>
OnecatStatus launch_by_scale_layout(const OnecatGemmFp8Desc* desc,
                                    bool wide_loads, cudaStream_t stream) {
  const ScaleGeometry scales = onecat::sm70::fp8_detail::scale_geometry(desc);
  const bool full = onecat::sm70::fp8_detail::fp8_tc_full_steps(desc);
  if (scales.is_float) {
    if (!full) {
      return launch_variant<Warps, TokenGroups, true, false, false>(
          desc, scales, stream);
    }
    // A scale covers at least a 64-K pair of blocks: the wide loads.
    return wide_loads && scales.kb_shift >= 1
               ? launch_variant<Warps, TokenGroups, true, true, true>(
                     desc, scales, stream)
               : launch_variant<Warps, TokenGroups, true, true, false>(
                     desc, scales, stream);
  }
  return full ? launch_variant<Warps, TokenGroups, false, true, false>(
                    desc, scales, stream)
              : launch_variant<Warps, TokenGroups, false, false, false>(
                    desc, scales, stream);
}

template <int Warps>
OnecatStatus launch_by_token_groups(const OnecatGemmFp8Desc* desc,
                                    bool wide_loads, cudaStream_t stream) {
  if (onecat::sm70::fp8_detail::fp8_token_groups_per_cta(desc->m) == 1)
    return launch_by_scale_layout<Warps, 1>(desc, wide_loads, stream);
  return launch_by_scale_layout<Warps, 2>(desc, wide_loads, stream);
}

}  // namespace

OnecatStatus launch_fp8_tc(const OnecatGemmFp8Desc* desc,
                           const onecat::sm70::fp8_detail::Fp8TcShape& shape,
                           cudaStream_t stream) {
  if (shape.row_tiles == 1 && shape.warps == 8)
    return launch_by_token_groups<8>(desc, shape.wide_loads, stream);
  if (shape.row_tiles == 1 && shape.warps == 4)
    return launch_by_token_groups<4>(desc, shape.wide_loads, stream);
  onecat::detail::set_last_error(
      "fp8 tensor-core decode: unsupported CTA shape");
  return ONECAT_ERR_INVALID_ARG;
}

}  // namespace onecat::sm75
