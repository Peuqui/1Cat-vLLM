// SPDX-License-Identifier: Apache-2.0
// Volta (mma.m8n8k4) tensor-core decode GEMM for MXFP8 weights, and the architecture dispatch of
// the MXFP8 decode path. See fp8_dense_tc.h for the shared design.
//
// Fragment mapping. The warp is four quad-pairs (QP q = lane bits 2..3), each an independent
// 8 x 8 x 4 MMA. A thread's index inside its QP is j = (lane & 3) + 4 * (lane bit 4): it supplies
// row j of operand A (a weight row) and column j of operand B (a token). All QPs of the warp share
// the same eight rows and eight tokens but take different K: QP q reads the 16 K of chunk q of a
// 64-K window, so the four QPs of a row read 64 contiguous bytes (one 32-byte sector per block) and
// the 32 lanes of one load touch 8 weight rows instead of 32. A 16-K chunk lies inside one 32-K
// block (QP 0, 1 block 2s; QP 2, 3 block 2s + 1), so the E8M0 factor of a QP's accumulator is one
// per weight row. The C fragment of a thread holds weight rows r and r + 2 and four tokens, hence
// two scale bytes per block; the sums over the four QPs are formed once, after the K loop.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "fp8_dense_tc_common.cuh"

namespace {

using onecat::sm70::MmaAcc8;
using onecat::sm70::fp8x4_linear_to_half2x2_unscaled;
using onecat::sm70::fp8_detail::kFp8TokenGroup;
using onecat::sm70::fp8_detail::load_block_factors;
using onecat::sm70::fp8_detail::ScaleGeometry;

// A window is 64 K (four 16-K chunks, one per QP); windows per iteration of the K loop.
constexpr int kWindowsPerStep = 2;

// Eight half2 of one 16-K chunk of one weight row (pair p = K 2p, 2p + 1), divided by 256.
struct ChunkPairs {
  half2 p[8];
};

__device__ __forceinline__ ChunkPairs expand_chunk(const uint4 q) {
  ChunkPairs c;
  fp8x4_linear_to_half2x2_unscaled(q.x, c.p[0], c.p[1]);
  fp8x4_linear_to_half2x2_unscaled(q.y, c.p[2], c.p[3]);
  fp8x4_linear_to_half2x2_unscaled(q.z, c.p[4], c.p[5]);
  fp8x4_linear_to_half2x2_unscaled(q.w, c.p[6], c.p[7]);
  return c;
}

__device__ __forceinline__ uint32_t as_u32(half2 v) {
  return *reinterpret_cast<const uint32_t*>(&v);
}

// acc += A(8 rows x 16 K) * B(16 K x 8 tokens): four m8n8k4 steps.
__device__ __forceinline__ void mma_chunk(MmaAcc8& acc, const ChunkPairs& w,
                                          const uint4 x_first,
                                          const uint4 x_second) {
  acc.mma(as_u32(w.p[0]), as_u32(w.p[1]), x_first.x, x_first.y);
  acc.mma(as_u32(w.p[2]), as_u32(w.p[3]), x_first.z, x_first.w);
  acc.mma(as_u32(w.p[4]), as_u32(w.p[5]), x_second.x, x_second.y);
  acc.mma(as_u32(w.p[6]), as_u32(w.p[7]), x_second.z, x_second.w);
}

// total += block * (factor of row r for v0 v1 v4 v5, of row r + 2 for v2 v3 v6 v7).
__device__ __forceinline__ void accumulate_scaled(MmaAcc8& total,
                                                  const MmaAcc8& block,
                                                  float f_row, float f_row2) {
  total.v0 = fmaf(block.v0, f_row, total.v0);
  total.v1 = fmaf(block.v1, f_row, total.v1);
  total.v2 = fmaf(block.v2, f_row2, total.v2);
  total.v3 = fmaf(block.v3, f_row2, total.v3);
  total.v4 = fmaf(block.v4, f_row, total.v4);
  total.v5 = fmaf(block.v5, f_row, total.v5);
  total.v6 = fmaf(block.v6, f_row2, total.v6);
  total.v7 = fmaf(block.v7, f_row2, total.v7);
}

// Sum over the four QPs (lane bits 2 and 3).
__device__ __forceinline__ float sum_quad_pairs(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  return v + __shfl_xor_sync(0xFFFFFFFFu, v, 8);
}

__device__ __forceinline__ void reduce_quad_pairs(MmaAcc8& v) {
  v.v0 = sum_quad_pairs(v.v0);
  v.v1 = sum_quad_pairs(v.v1);
  v.v2 = sum_quad_pairs(v.v2);
  v.v3 = sum_quad_pairs(v.v3);
  v.v4 = sum_quad_pairs(v.v4);
  v.v5 = sum_quad_pairs(v.v5);
  v.v6 = sum_quad_pairs(v.v6);
  v.v7 = sum_quad_pairs(v.v7);
}

// RowTiles: 8-row tiles of weights per CTA; TokenGroups: 8-token groups per CTA (M <= 8 * groups).
// kFloat: FP32 block scales (else E8M0 bytes). kFull: no K tail in the 128-K step and, for E8M0,
// 4-byte aligned scale rows (word loads).
template <int Warps, int RowTiles, int TokenGroups, bool kFloat, bool kFull>
__global__ __launch_bounds__(Warps * 32, 2) void fp8_tc_sm70_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const half* __restrict__ input, const half* __restrict__ bias,
    half* __restrict__ output, int m, int n, int k, int row_div, int row_stride_bytes,
    int kb_shift) {
  constexpr int kRows = 8 * RowTiles;
  constexpr int kTokens = kFp8TokenGroup * TokenGroups;
  __shared__ float partials[Warps][kTokens][kRows + 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int quad_pair = (lane >> 2) & 3;
  const int j = (lane & 3) + ((lane >> 4) & 1) * 4;
  const int blocks_k = k >> 5;
  const int windows = (blocks_k + 1) >> 1;
  const int row0 = static_cast<int>(blockIdx.x) * kRows;
  const int token0 = static_cast<int>(blockIdx.y) * kTokens;

  // Own weight row j of every tile (operand A) and own token j of every group (operand B).
  const uint4* w_ptr[RowTiles];
  const uint8_t* s_row[RowTiles];
  const uint8_t* s_row2[RowTiles];
  // C fragment rows of this thread: r = 4 * (lane bit 4) + (lane & 1), and r + 2.
  const int c_row = 4 * ((lane >> 4) & 1) + (lane & 1);
#pragma unroll
  for (int tile = 0; tile < RowTiles; ++tile) {
    const int own = min(row0 + 8 * tile + j, n - 1);
    w_ptr[tile] = reinterpret_cast<const uint4*>(codes + static_cast<size_t>(own) * k) + quad_pair;
    s_row[tile] = scales + static_cast<size_t>(min(row0 + 8 * tile + c_row, n - 1) / row_div) * row_stride_bytes;
    s_row2[tile] = scales + static_cast<size_t>(min(row0 + 8 * tile + c_row + 2, n - 1) / row_div) * row_stride_bytes;
  }
  const uint4* x_ptr[TokenGroups];
#pragma unroll
  for (int group = 0; group < TokenGroups; ++group) {
    const int token = min(token0 + 8 * group + j, m - 1);
    x_ptr[group] = reinterpret_cast<const uint4*>(input + static_cast<size_t>(token) * k) + 2 * quad_pair;
  }

  MmaAcc8 total[RowTiles][TokenGroups];
#pragma unroll
  for (int tile = 0; tile < RowTiles; ++tile) {
#pragma unroll
    for (int group = 0; group < TokenGroups; ++group) total[tile][group].zero();
  }

  for (int window0 = warp * kWindowsPerStep; window0 < windows;
       window0 += Warps * kWindowsPerStep) {
    uint4 q[kWindowsPerStep][RowTiles];
    uint4 xa[kWindowsPerStep][TokenGroups], xb[kWindowsPerStep][TokenGroups];
    bool valid[kWindowsPerStep];
#pragma unroll
    for (int u = 0; u < kWindowsPerStep; ++u) {
      const int window = window0 + u;
      const int block = 2 * window + (quad_pair >> 1);
      valid[u] = kFull ? true : (window < windows && block < blocks_k);
      if (valid[u]) {
#pragma unroll
        for (int tile = 0; tile < RowTiles; ++tile) q[u][tile] = __ldcs(w_ptr[tile] + 4 * window);
#pragma unroll
        for (int group = 0; group < TokenGroups; ++group) {
          xa[u][group] = __ldg(x_ptr[group] + 8 * window);
          xb[u][group] = __ldg(x_ptr[group] + 8 * window + 1);
        }
      } else {
#pragma unroll
        for (int tile = 0; tile < RowTiles; ++tile) q[u][tile] = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int group = 0; group < TokenGroups; ++group) {
          xa[u][group] = make_uint4(0, 0, 0, 0);
          xb[u][group] = make_uint4(0, 0, 0, 0);
        }
      }
    }
    // Factors of the blocks this thread's QP covers in the two windows: blocks
    // 2 * window0 + (quad_pair >> 1) and + 2.
    float f_row[RowTiles][kWindowsPerStep], f_row2[RowTiles][kWindowsPerStep];
#pragma unroll
    for (int tile = 0; tile < RowTiles; ++tile) {
      const int kb = 2 * window0;
      load_block_factors<kFloat, kFull>(s_row[tile], kb, blocks_k, kb_shift, quad_pair >> 1, 2, f_row[tile]);
      load_block_factors<kFloat, kFull>(s_row2[tile], kb, blocks_k, kb_shift, quad_pair >> 1, 2, f_row2[tile]);
    }
#pragma unroll
    for (int u = 0; u < kWindowsPerStep; ++u) {
#pragma unroll
      for (int tile = 0; tile < RowTiles; ++tile) {
        const ChunkPairs w = expand_chunk(q[u][tile]);
#pragma unroll
        for (int group = 0; group < TokenGroups; ++group) {
          MmaAcc8 block;
          block.zero();
          mma_chunk(block, w, xa[u][group], xb[u][group]);
          if (valid[u]) accumulate_scaled(total[tile][group], block, f_row[tile][u], f_row2[tile][u]);
        }
      }
    }
  }

  // Sum the four QPs, then the warps. After the shuffles every lane of a row-column position of
  // QP 0 (lane bits 2..3 == 0) holds the sum; those eight lanes write the 8 x 8 tile.
#pragma unroll
  for (int tile = 0; tile < RowTiles; ++tile) {
#pragma unroll
    for (int group = 0; group < TokenGroups; ++group) {
      reduce_quad_pairs(total[tile][group]);
      if (quad_pair == 0) {
        const int c_token = 8 * group + 2 * ((lane >> 1) & 1);
        const int row = 8 * tile + c_row;
        const MmaAcc8& t = total[tile][group];
        partials[warp][c_token + 0][row] = t.v0;
        partials[warp][c_token + 1][row] = t.v1;
        partials[warp][c_token + 0][row + 2] = t.v2;
        partials[warp][c_token + 1][row + 2] = t.v3;
        partials[warp][c_token + 4][row] = t.v4;
        partials[warp][c_token + 5][row] = t.v5;
        partials[warp][c_token + 4][row + 2] = t.v6;
        partials[warp][c_token + 5][row + 2] = t.v7;
      }
    }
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

template <int Warps, int RowTiles, int TokenGroups, bool kFloat, bool kFull>
OnecatStatus launch_variant(const OnecatGemmFp8Desc* desc, const ScaleGeometry& scales,
                            cudaStream_t stream) {
  constexpr int kRows = 8 * RowTiles;
  const dim3 grid(onecat::sm70::ceil_div(desc->n, kRows),
                  onecat::sm70::ceil_div(desc->m, kFp8TokenGroup * TokenGroups));
  fp8_tc_sm70_kernel<Warps, RowTiles, TokenGroups, kFloat, kFull><<<grid, Warps * 32, 0, stream>>>(
      static_cast<const uint8_t*>(desc->weight_codes),
      static_cast<const uint8_t*>(desc->weight_scales),
      static_cast<const half*>(desc->input), static_cast<const half*>(desc->bias),
      static_cast<half*>(desc->output), desc->m, desc->n, desc->k, scales.row_div,
      scales.row_stride_bytes, scales.kb_shift);
  return onecat::sm70::check_kernel_launch("fp8_tc_sm70_kernel");
}

// Row tiles per CTA (8 weight rows per tile). Measured on V100 (bench_fp8_dense_decode): the 8-row
// CTA wins where there are 1000 to 4000 of them (n 16384 .. 65535: kda_qkv, dsa_q_b, mlp_gate_up);
// below that the 16-row CTA amortises its K-split epilogue better, above it the 8-row epilogue
// overhead outweighs the finer granularity (lm_head).
constexpr int kNarrowCtaMinRows = 16384;
constexpr int kNarrowCtaMaxRows = 65536;

template <int TokenGroups, int RowTiles>
OnecatStatus launch_by_scale_layout(const OnecatGemmFp8Desc* desc, cudaStream_t stream) {
  const onecat::sm70::fp8_detail::ScaleGeometry scales = onecat::sm70::fp8_detail::scale_geometry(desc);
  const bool full = onecat::sm70::fp8_detail::fp8_tc_full_steps(desc);
  if (scales.is_float) {
    return full ? launch_variant<8, RowTiles, TokenGroups, true, true>(desc, scales, stream)
                : launch_variant<8, RowTiles, TokenGroups, true, false>(desc, scales, stream);
  }
  return full ? launch_variant<8, RowTiles, TokenGroups, false, true>(desc, scales, stream)
              : launch_variant<8, RowTiles, TokenGroups, false, false>(desc, scales, stream);
}

template <int TokenGroups>
OnecatStatus launch_by_width(const OnecatGemmFp8Desc* desc, cudaStream_t stream) {
  if (desc->n >= kNarrowCtaMinRows && desc->n < kNarrowCtaMaxRows) return launch_by_scale_layout<TokenGroups, 1>(desc, stream);
  return launch_by_scale_layout<TokenGroups, 2>(desc, stream);
}

}  // namespace

namespace onecat::sm70::fp8_detail {

namespace {

bool args_readable(const OnecatGemmFp8Desc* desc) {
  return desc->k % 32 == 0 && (reinterpret_cast<uintptr_t>(desc->weight_codes) & 15u) == 0u &&
         (reinterpret_cast<uintptr_t>(desc->input) & 15u) == 0u;
}

}  // namespace

Fp8DecodePath select_fp8_decode_path(KernelArch arch, const OnecatGemmFp8Desc* desc) {
  if (desc->m == 1) return Fp8DecodePath::kGemv;
  if (desc->layout == ONECAT_LAYOUT_FP8_BLOCK32 &&
      !(fp32_block_scales_ok(desc) && args_readable(desc))) {
    return Fp8DecodePath::kGemv;
  }
  return arch == KernelArch::kSm75 ? Fp8DecodePath::kTensorCoreSm75
                                   : Fp8DecodePath::kTensorCoreSm70;
}

OnecatStatus check_fp8_decode_args(const OnecatGemmFp8Desc* desc) {
  if (!args_readable(desc)) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp8: tensor-core decode needs k %% 32 == 0 and 16-byte aligned codes and "
        "input");
    return ONECAT_ERR_INVALID_ARG;
  }
  return ONECAT_OK;
}

OnecatStatus launch_fp8_tc(const OnecatGemmFp8Desc* desc, Fp8DecodePath path,
                            cudaStream_t stream) {
  const OnecatStatus checked = check_fp8_decode_args(desc);
  if (checked != ONECAT_OK) return checked;
  if (path == Fp8DecodePath::kTensorCoreSm75) return onecat::sm75::launch_fp8_tc(desc, stream);
  if (fp8_token_groups_per_cta(desc->m) == 1) return launch_by_width<1>(desc, stream);
  return launch_by_width<2>(desc, stream);
}

}  // namespace onecat::sm70::fp8_detail
