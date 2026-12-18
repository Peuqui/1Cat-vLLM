// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) tiled dense INT8-QPN8 GEMM, M = 17..512 (the range the generic launcher sends to
// dense_tiled_hmma_sm70_kernel<Int8Qpn8Tag>).
//
// Staging is the generic kernel's: BN = 128 (four 32-column QPN8 tiles), BK = 64 (two 32-halves),
// A tile and dequantised B tile in swizzled shared memory, B through TileBLoader<Int8Qpn8Tag>.
// The products change: every warp owns 32 tokens x 32 columns (one weight tile) and runs
// mma.m16n8k8 with A (activations) and B (weights) fragments from ldmatrix instead of the emulated
// m8n8k4. A CTA has kRowGroups x 4 warps (32 * kRowGroups tokens x 128 columns); warps whose m16
// token blocks lie beyond M skip the products. 64-token CTAs (2 groups) are the fastest or within
// noise for every M from 17 to 512 except M = 65..96 on wide weights (>= 48 column CTAs: qkv,
// gate_up), where one 96-token CTA beats two 64-token CTAs that dequantise the weights twice; a
// 128-token CTA was never faster. The B codes of the next two k steps are in flight while the current
// one is computed (two loader stages). The epilogue writes the same half2 stores as kEpiMultiOut
// (also used for a single output).
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "dense_int8_qpn8_tiled_sm75.h"

#include "../common/mma_sm75.cuh"

#include <type_traits>

namespace onecat::sm75 {
namespace {

using onecat::sm70::dense_detail::MultiOutPod;
using onecat::sm70::dense_detail::MultiWeightPod;
using onecat::sm70::dense_detail::ResolvedWeightTile;
using onecat::sm70::dense_detail::TileBLoader;
using onecat::sm70::dense_detail::resolve_out_tile;
using onecat::sm70::dense_detail::resolve_weight_tile;
using onecat::sm70::dense_detail::swiz32;
using onecat::sm70::qpn8_col_from_lane;
namespace wload = onecat::sm70::wload;
using Loader = TileBLoader<wload::Int8Qpn8Tag>;

constexpr int kLoaderThreads = 256;  // thread count TileBLoader<Int8Qpn8Tag> is laid out for
constexpr int kWideColumnCtas = 48;  // column CTAs from which a 96-token CTA pays off (measured)

template <int kRowGroups>
__global__ __launch_bounds__(kRowGroups * 128, kRowGroups == 2 ? 2 : 1) void
int8_qpn8_tiled_sm75_kernel(const half* __restrict__ a_fp16, MultiWeightPod mw, MultiOutPod mo,
                            int32_t m, int32_t k) {
  constexpr int BM = 32 * kRowGroups;           // tokens per CTA
  constexpr int kThreads = kRowGroups * 128;
  constexpr int kAStep = kThreads / 8;          // activation rows staged per round
  constexpr int kARounds = BM / kAStep;         // 2

  __shared__ alignas(16) half sA[2][BM][32];
  __shared__ alignas(16) half sB[2][128][32];
  __shared__ float s_epi_sc[4];
  __shared__ uint8_t s_epi_valid[4];
  __shared__ half* s_out_ptr[4];
  __shared__ int32_t s_out_stride[4];
  __shared__ int32_t s_out_col0[4];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t bx = static_cast<int32_t>(blockIdx.x);
  const int32_t num_k64 = k >> 6;

  // Two loader stages: b_loader[s & 1] carries the codes of k step s, so the DRAM latency of a step
  // is hidden by two compute steps instead of one.
  Loader b_loader[2];
  if (tid < 4) {
    const int32_t gcol = bx * 128 + tid * 32;
    const ResolvedWeightTile wt = resolve_weight_tile(mw, gcol);
    s_epi_sc[tid] = Loader::epilogue_scale(wt.global_scale);
    s_epi_valid[tid] = wt.valid ? 1u : 0u;
    half* dp = nullptr;
    int32_t ds = 0, dc = 0;
    resolve_out_tile(mo, gcol, dp, ds, dc);
    s_out_ptr[tid] = dp;
    s_out_stride[tid] = ds;
    s_out_col0[tid] = dc;
  }
  if (tid < kLoaderThreads) {
    const int32_t w0 = tid >> 5;
    const ResolvedWeightTile wt_b =
        resolve_weight_tile(mw, bx * 128 + (w0 >> 1) * 32);
#pragma unroll
    for (int st = 0; st < 2; ++st) {
      b_loader[st].init(wt_b, w0 >> 1, w0 & 1, tid & 31, k, 0, mw.block_n,
                        mw.block_k, mw.zp_mode);
    }
  }

  // A rows this thread stages: tid / 8 + r * kAStep, 16-byte chunk tid % 8.
  const int32_t k_u4 = k >> 3;
  const int32_t m_base = static_cast<int32_t>(blockIdx.y) * BM;
  const int32_t ar0 = tid >> 3;
  const uint4* ap = reinterpret_cast<const uint4*>(a_fp16) +
                    static_cast<size_t>(m_base + ar0) * k_u4 + (tid & 7);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const int32_t xc = tid & 7;
  const int32_t kh_a = xc >> 2;
  const int32_t k8_a = xc & 3;
#pragma unroll
  for (int r = 0; r < kARounds; ++r) {
    const int32_t row = ar0 + r * kAStep;
    const uint4 av = ((m_base + row) < m) ? __ldg(ap + r * kAStep * k_u4) : z4;
    *reinterpret_cast<uint4*>(&sA[kh_a][row][(k8_a ^ swiz32(row)) * 8]) = av;
  }
  if (tid < kLoaderThreads) {
    b_loader[0].prefetch(0, 0, (tid >> 5) & 1, mw.block_k);
    if (num_k64 > 1) b_loader[1].prefetch(1, 1, (tid >> 5) & 1, mw.block_k);
    b_loader[0].store_smem(sB, 0, tid, mw.block_k);
  }
  __syncthreads();

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t wc = warp & 3;   // 32-column weight tile
  const int32_t wr = warp >> 2;  // 32-token group
  // The warp's tokens start at m_base + wr * 32; whole m16 blocks beyond M are skipped.
  const int32_t tok0 = m_base + wr * 32;
  const bool mb0_active = tok0 < m;
  const bool mb1_active = tok0 + 16 < m;
  // ldmatrix row of this lane: A = 16 tokens (matrix = lane / 8: rows +0, +8), B = two 8-column tiles.
  const int32_t a_row0 = wr * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int32_t a_chunk_add = lane >> 4;
  const int32_t b_row = wc * 32 + (lane & 7) + ((lane >> 4) & 1) * 8;
  const int32_t b_chunk_add = (lane >> 3) & 1;

  float acc[2][4][4];
#pragma unroll
  for (int mb = 0; mb < 2; ++mb) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mb][j][c] = 0.0f;
    }
  }

  uint4 a_pf[kARounds];
#pragma unroll
  for (int r = 0; r < kARounds; ++r) a_pf[r] = z4;

  // Step ks: stage ks + 1 is fetched (A) and stored (A, B) while ks is computed; the loader of step
  // ks, free after its own store, fetches the B codes of step ks + 2.
  auto step = [&](int32_t ks, auto parity) {
    constexpr int kPar = decltype(parity)::value;
    Loader& ld_cur = b_loader[kPar];
    Loader& ld_next = b_loader[kPar ^ 1];
    const int32_t nks = ks + 1;
    const bool has_next = (nks < num_k64);
    if (has_next) {
      const size_t a_off = static_cast<size_t>(nks) * 8u;
#pragma unroll
      for (int r = 0; r < kARounds; ++r) {
        a_pf[r] = ((m_base + ar0 + r * kAStep) < m)
                      ? __ldg(ap + r * kAStep * k_u4 + a_off)
                      : z4;
      }
      if (tid < kLoaderThreads && ks + 2 < num_k64) {
        ld_cur.prefetch(ks + 2, ks + 2, (tid >> 5) & 1, mw.block_k);
      }
    }

    if (mb0_active) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int c2 = 0; c2 < 2; ++c2) {
          uint32_t a[2][4];
          ldmatrix_x4(a[0], &sA[h][a_row0][((2 * c2 + a_chunk_add) ^ swiz32(a_row0)) * 8]);
          if (mb1_active) {
            ldmatrix_x4(a[1], &sA[h][a_row0 + 16][((2 * c2 + a_chunk_add) ^ swiz32(a_row0 + 16)) * 8]);
          }
#pragma unroll
          for (int np = 0; np < 2; ++np) {
            const int32_t row = b_row + np * 16;
            uint32_t b[4];
            ldmatrix_x4(b, &sB[h][row][((2 * c2 + b_chunk_add) ^ swiz32(row)) * 8]);
            mma_m16n8k8_f16_f32(acc[0][2 * np], a[0][0], a[0][1], b[0]);
            mma_m16n8k8_f16_f32(acc[0][2 * np], a[0][2], a[0][3], b[1]);
            mma_m16n8k8_f16_f32(acc[0][2 * np + 1], a[0][0], a[0][1], b[2]);
            mma_m16n8k8_f16_f32(acc[0][2 * np + 1], a[0][2], a[0][3], b[3]);
            if (mb1_active) {
              mma_m16n8k8_f16_f32(acc[1][2 * np], a[1][0], a[1][1], b[0]);
              mma_m16n8k8_f16_f32(acc[1][2 * np], a[1][2], a[1][3], b[1]);
              mma_m16n8k8_f16_f32(acc[1][2 * np + 1], a[1][0], a[1][1], b[2]);
              mma_m16n8k8_f16_f32(acc[1][2 * np + 1], a[1][2], a[1][3], b[3]);
            }
          }
        }
      }
    }

    if (has_next) {
      __syncthreads();
#pragma unroll
      for (int r = 0; r < kARounds; ++r) {
        const int32_t row = ar0 + r * kAStep;
        *reinterpret_cast<uint4*>(&sA[kh_a][row][(k8_a ^ swiz32(row)) * 8]) = a_pf[r];
      }
      if (tid < kLoaderThreads) ld_next.store_smem(sB, nks, tid, mw.block_k);
      __syncthreads();
    }
  };

#pragma unroll 1
  for (int32_t ks = 0; ks < num_k64; ks += 2) {
    step(ks, std::integral_constant<int, 0>{});
    if (ks + 1 < num_k64) step(ks + 1, std::integral_constant<int, 1>{});
  }

  // Epilogue: four 8-column tiles per warp, all inside weight tile wc.
  half* dst = s_out_ptr[wc];
  if (s_epi_valid[wc] == 0u || dst == nullptr) return;
  const float sc = s_epi_sc[wc];
  const int32_t stride = s_out_stride[wc];
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;
#pragma unroll
  for (int mb = 0; mb < 2; ++mb) {
    const int32_t row_e = tok0 + mb * 16 + g;
    const int32_t row_o = row_e + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int32_t col = s_out_col0[wc] + nt * 8 + 2 * t;
      if (row_e < m) {
        *reinterpret_cast<half2*>(dst + static_cast<size_t>(row_e) * stride + col) =
            __floats2half2_rn(acc[mb][nt][0] * sc, acc[mb][nt][1] * sc);
      }
      if (row_o < m) {
        *reinterpret_cast<half2*>(dst + static_cast<size_t>(row_o) * stride + col) =
            __floats2half2_rn(acc[mb][nt][2] * sc, acc[mb][nt][3] * sc);
      }
    }
  }
}

}  // namespace

OnecatStatus launch_int8_qpn8_tiled(
    const half* a_fp16, const void* codes, const void* scales_f16,
    const MultiOutPod& mo, int32_t m, int32_t total_n, int32_t k, float alpha,
    cudaStream_t cu_stream) {
  MultiWeightPod mw{};
  mw.codes[0] = codes;
  mw.scales[0] = scales_f16;
  mw.global_scales[0] = alpha;
  mw.w_n[0] = total_n;
  mw.w_end[0] = total_n;
  mw.num_weights = 1;
  mw.total_n = total_n;

  const int32_t column_ctas = onecat::sm70::ceil_div(total_n, 128);
  const bool wide_tile = (m > 64 && m <= 96 && column_ctas >= kWideColumnCtas);
  const int32_t tokens_per_cta = wide_tile ? 96 : 64;
  const dim3 grid(static_cast<unsigned>(column_ctas),
                  static_cast<unsigned>(onecat::sm70::ceil_div(m, tokens_per_cta)), 1u);
  if (wide_tile) {
    int8_qpn8_tiled_sm75_kernel<3><<<grid, 384, 0, cu_stream>>>(a_fp16, mw, mo, m, k);
  } else {
    int8_qpn8_tiled_sm75_kernel<2><<<grid, 256, 0, cu_stream>>>(a_fp16, mw, mo, m, k);
  }
  return onecat::sm70::check_kernel_launch("int8_qpn8_tiled_sm75_kernel");
}

}  // namespace onecat::sm75
