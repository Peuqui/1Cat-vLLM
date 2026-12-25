// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75): the FP16 GEMM of 2..8 rows on the band of tc_m8_band_sm75 (when and in which
// shape: fp16_dense_tc.h). STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "fp16_dense_tc.h"
#include "fp16_dense_tc_kernels_sm75.cuh"
#include "kernels/gemm/fp16_gemm_core.cuh"
#include "runtime/internal.hpp"

namespace onecat::sm70::fp16_detail {

// The band on 72 SMs: 145..288 tiles, K = 1536..4096, beyond 216 tiles K % 256 = 0.
static_assert(!tc_m8_band_sm75(144, 1536, 72));
static_assert(tc_m8_band_sm75(145, 1536, 72));
static_assert(tc_m8_band_sm75(288, 4096, 72));
static_assert(!tc_m8_band_sm75(289, 1536, 72));
static_assert(!tc_m8_band_sm75(216, 1472, 72));
static_assert(!tc_m8_band_sm75(216, 4160, 72));
static_assert(tc_m8_band_sm75(216, 1600, 72));
static_assert(!tc_m8_band_sm75(218, 1600, 72));
static_assert(!tc_m8_band_sm75(218, 1664, 72));
static_assert(tc_m8_band_sm75(218, 1792, 72));

// Its shapes on 72 SMs.
constexpr bool band_shape_is(int tiles, int k, int warps, int steps) {
  const Fp16TcM8BandShapeSm75 shape = select_fp16_tc_m8_band_shape_sm75(tiles, k, 72);
  return shape.warps == warps && shape.steps == steps && shape.in_flight == (warps == 2 ? 2 : 1);
}
static_assert(band_shape_is(256, 1536, 4, 2));
static_assert(band_shape_is(146, 1536, 4, 2));
static_assert(band_shape_is(146, 2048, 2, 1));
static_assert(band_shape_is(288, 2048, 2, 1));
static_assert(band_shape_is(216, 1600, 4, 1));
static_assert(band_shape_is(216, 1792, 4, 1));
static_assert(band_shape_is(218, 1792, 4, 2));
static_assert(band_shape_is(288, 3840, 4, 2));

namespace {

// One tile of kTcRowTile weight rows and the eight tokens of one MMA per CTA, `Warps` warps
// splitting K. The four values of a lane's MMA fragment are added over the warps by the same lane:
// a warp takes 4 / Warps of them. N is a multiple of kTcRowTile (fp16_hmma_m8_shape), so every
// row of the tile is a column of the output.
template <int Warps, int kWindowsPerStep, int kInFlight>
__global__ __launch_bounds__(Warps * 32,
                             onecat::sm70::min_blocks_per_sm(Warps * 32, 16 / Warps))
    void fp16_tc_m8_band_kernel_sm75(const half* __restrict__ weight,
                                     const half* __restrict__ input, half* __restrict__ output,
                                     int m, int n, int k, float alpha, float beta) {
  constexpr int kFragment = 4;
  constexpr int kValuesPerWarp = kFragment / Warps;
  __shared__ float sums[Warps][kFragment][32];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row0 = static_cast<int>(blockIdx.x) * kTcRowTile;
  const int windows = k / kTcKWindow;
  constexpr int kRound = Warps * kWindowsPerStep;
  const int full_rounds = kWindowsPerStep == 1 ? windows : windows / kRound * kRound;

  float acc_a[kFragment] = {0.f, 0.f, 0.f, 0.f};
  float acc_b[kFragment] = {0.f, 0.f, 0.f, 0.f};
  tc_warp_accumulate_sm75<kWindowsPerStep, kInFlight>(acc_a, acc_b, weight, input, m, n, k, row0,
                                                      lane, warp * kWindowsPerStep, full_rounds,
                                                      kRound);
  if constexpr (kWindowsPerStep > 1) {
    tc_warp_accumulate_sm75<1, 1>(acc_a, acc_b, weight, input, m, n, k, row0, lane,
                                  full_rounds + warp, windows, Warps);
  }
#pragma unroll
  for (int i = 0; i < kFragment; ++i) sums[warp][i][lane] = acc_a[i] + acc_b[i];
  __syncthreads();
#pragma unroll
  for (int j = 0; j < kValuesPerWarp; ++j) {
    const int i = warp * kValuesPerWarp + j;
    const int token = 2 * (lane & 3) + (i & 1);
    const int col = row0 + (lane >> 2) + 8 * (i >> 1);
    if (token < m) {
      float sum = 0.0f;
#pragma unroll
      for (int w = 0; w < Warps; ++w) sum += sums[w][i][lane];
      write_gemv_elem<false>(output, static_cast<size_t>(token) * n + col, sum, alpha, beta, 0.0f);
    }
  }
}

template <int Warps, int kWindowsPerStep, int kInFlight>
OnecatStatus launch(const OnecatGemmFp16Desc* desc, cudaStream_t stream) {
  const unsigned grid = static_cast<unsigned>(desc->n / kTcRowTile);
  fp16_tc_m8_band_kernel_sm75<Warps, kWindowsPerStep, kInFlight>
      <<<grid, Warps * 32, 0, stream>>>(
          static_cast<const half*>(desc->b), static_cast<const half*>(desc->a),
          static_cast<half*>(desc->c), desc->m, desc->n, desc->k, desc->alpha, desc->beta);
  return onecat::sm70::check_kernel_launch("fp16_tc_m8_band_kernel_sm75");
}

}  // namespace

bool fp16_tc_m8_band_served_sm75(const OnecatGemmFp16Desc* desc) {
  cudaError_t err = cudaSuccess;
  const int sm_count = fp16_tc_sm_count_of_current_device(&err);
  // A failed device query is the launch's to report (launch_fp16_tc_m8_band_sm75 repeats it).
  if (err != cudaSuccess) return true;
  return tc_m8_band_sm75(desc->n / kTcRowTile, desc->k, sm_count);
}

OnecatStatus launch_fp16_tc_m8_band_sm75(const OnecatGemmFp16Desc* desc, cudaStream_t stream) {
  cudaError_t err = cudaSuccess;
  const int sm_count = fp16_tc_sm_count_of_current_device(&err);
  if (err != cudaSuccess) {
    return onecat::detail::check_cuda(err, "fp16 tensor-core m8 band (device query)");
  }
  const Fp16TcM8BandShapeSm75 shape =
      select_fp16_tc_m8_band_shape_sm75(desc->n / kTcRowTile, desc->k, sm_count);
  if (shape.warps == 2) return launch<2, 1, 2>(desc, stream);
  if (shape.steps == 1) return launch<4, 1, 1>(desc, stream);
  return launch<4, 2, 1>(desc, stream);
}

}  // namespace onecat::sm70::fp16_detail
