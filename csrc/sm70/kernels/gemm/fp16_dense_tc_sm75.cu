// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) launches of the FP16 tensor-core decode GEMM (kernels: fp16_dense_tc_kernels_sm75.cuh;
// design and the selection of kernel and CTA shape: fp16_dense_tc.h; selection of the calls:
// fp16_dense_tc.cu). STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "fp16_dense_tc.h"
#include "fp16_dense_tc_kernels_sm75.cuh"

namespace onecat::sm70::fp16_detail {

// The measured boundaries of the rules, on the 72 SMs of the Quadro RTX 8000 they were measured on.
// Tiny-N GEMV: two tokens stay; three and more move above kFp16GemvTinyNmMaxRows rows, and from
// kTcTinyNMinProducts products up to that many rows.
static_assert(!tc_beats_old_route_sm75(2, 96, 5120, false, 72));
static_assert(tc_beats_old_route_sm75(3, 96, 5120, false, 72));
static_assert(tc_beats_old_route_sm75(3, 80, 1024, false, 72));
static_assert(!tc_beats_old_route_sm75(2, 64, 8192, false, 72));
static_assert(!tc_beats_old_route_sm75(7, 48, 1536, false, 72));
static_assert(!tc_beats_old_route_sm75(8, 48, 1536, true, 72));
static_assert(tc_beats_old_route_sm75(5, 64, 2048, false, 72));
// Both sides of the tiny-N bounds: N 64 / 65 (one CTA per row from 65), N 128 / 129 and K 960 /
// 1024 (the edges of the tiny-N shape; outside it two tokens take the skinny rule).
static_assert(!tc_beats_old_route_sm75(3, 64, 1024, false, 72));
static_assert(tc_beats_old_route_sm75(3, 65, 1024, false, 72));
static_assert(!tc_beats_old_route_sm75(2, 128, 1024, false, 72));
static_assert(tc_beats_old_route_sm75(2, 129, 1024, false, 72));
static_assert(tc_beats_old_route_sm75(2, 96, 960, false, 72));
static_assert(!tc_beats_old_route_sm75(2, 96, 1024, false, 72));
// m8 HMMA kernel: one wave of tiles moves, the roofline stays.
static_assert(tc_beats_old_route_sm75(2, 1024, 4096, false, 72));
static_assert(!tc_beats_old_route_sm75(8, 2048, 512, false, 72));
// Both sides of one wave: 72 tiles (N 1152) and 74 tiles (N 1184, the next N of the m8 shape).
static_assert(tc_beats_old_route_sm75(2, 1152, 1024, false, 72));
static_assert(!tc_beats_old_route_sm75(2, 1184, 1024, false, 72));
// Skinny GEMV for up to four tokens: one wave of tiles, half a wave for two tokens, every N on a
// short K.
static_assert(tc_beats_old_route_sm75(2, 576, 2048, true, 72));
static_assert(!tc_beats_old_route_sm75(2, 592, 2048, true, 72));
static_assert(tc_beats_old_route_sm75(3, 1152, 1024, true, 72));
static_assert(tc_beats_old_route_sm75(4, 1000, 1536, false, 72));
static_assert(!tc_beats_old_route_sm75(3, 1168, 1024, true, 72));
static_assert(!tc_beats_old_route_sm75(4, 1280, 6144, true, 72));
static_assert(tc_beats_old_route_sm75(2, 65536, 128, true, 72));
static_assert(!tc_beats_old_route_sm75(2, 65536, 192, true, 72));
// The calls the old route left to cuBLAS (5..8 tokens, 256 <= N <= 4096, K >= 1024, no m8 HMMA
// shape) are all served: cuBLAS accumulates them in FP16 without accumulate_fp32.
static_assert(tc_beats_old_route_sm75(5, 1000, 1536, false, 72));
static_assert(tc_beats_old_route_sm75(8, 320, 4096, false, 72));
static_assert(tc_beats_old_route_sm75(5, 3592, 1024, false, 72));
static_assert(tc_beats_old_route_sm75(5, 4096, 8192, true, 72));
// K split over CTAs: one load step per slice, at most a quarter as many tiles as windows and a
// fifth as many as SMs.
static_assert(select_fp16_tc_k_slices_sm75(6, 80, 72, 64, 256) == 10);
static_assert(select_fp16_tc_k_slices_sm75(8, 32, 72, 64, 256) == 4);
static_assert(select_fp16_tc_k_slices_sm75(9, 32, 72, 64, 256) == 1);
static_assert(select_fp16_tc_k_slices_sm75(14, 128, 72, 64, 256) == 16);
static_assert(select_fp16_tc_k_slices_sm75(15, 128, 72, 64, 256) == 1);
static_assert(select_fp16_tc_k_slices_sm75(4, 24, 72, 64, 256) == 1);
// The scratch caps the slices: 14 tiles x 256 windows would take 32 one-step slices, the 256 tile
// slices of the scratch hold 18 per tile (bench shape N 224, K 16384).
static_assert(select_fp16_tc_k_slices_sm75(14, 256, 72, 64, 256) == 18);
// Unsplit CTA shape: 4 warps below K = 512, 8 up to K = 576, then 16; 4 warps again for K of
// 960..1216 on at most half a wave of tiles, and for one wave of 4-warp CTAs.
static_assert(select_fp16_tc_shape_sm75(6, 448, 72).warps == 4);
static_assert(select_fp16_tc_shape_sm75(6, 512, 72).warps == 8);
static_assert(select_fp16_tc_shape_sm75(6, 576, 72).warps == 8);
static_assert(select_fp16_tc_shape_sm75(6, 640, 72).warps == 16);
static_assert(select_fp16_tc_shape_sm75(6, 896, 72).warps == 16);
static_assert(select_fp16_tc_shape_sm75(6, 960, 72).warps == 4);
static_assert(select_fp16_tc_shape_sm75(36, 1024, 72).warps == 4);
static_assert(select_fp16_tc_shape_sm75(37, 1024, 72).warps == 16);
static_assert(select_fp16_tc_shape_sm75(6, 1216, 72).warps == 4);
static_assert(select_fp16_tc_shape_sm75(6, 1280, 72).warps == 16);
static_assert(select_fp16_tc_shape_sm75(72, 4096, 72).warps == 16);
static_assert(select_fp16_tc_shape_sm75(73, 4096, 72).warps == 4);
static_assert(select_fp16_tc_shape_sm75(288, 4096, 72).warps == 4);
static_assert(select_fp16_tc_shape_sm75(289, 4096, 72).warps == 16);

OnecatStatus launch_fp16_tc_decode(OnecatSession sess, const OnecatGemmFp16Desc* desc,
                                   cudaStream_t stream) {
  cudaError_t err = cudaSuccess;
  const int sm_count = fp16_tc_sm_count_of_current_device(&err);
  if (err != cudaSuccess) {
    return onecat::detail::check_cuda(err, "fp16 tensor-core decode (device query)");
  }
  const int tiles = ceil_div(desc->n, kTcRowTile);
  const int slices = select_fp16_tc_k_slices_sm75(
      tiles, desc->k / kTcKWindow, sm_count, static_cast<int>(onecat::detail::kFp16TinyNDoneElems),
      static_cast<int>(onecat::detail::kFp16TinyNPartialElems / kTcTileElems));
  if (slices > 1) {
    float* slice_sums = nullptr;
    unsigned int* slices_done = nullptr;
    onecat::detail::unwrap_fp16_tiny_n_scratch(sess, &slice_sums, &slices_done);
    return launch_fp16_tc_splitk_kernel_sm75(desc, slices, slice_sums, slices_done, stream);
  }
  const Fp16TcShape shape = select_fp16_tc_shape_sm75(tiles, desc->k, sm_count);
  if (shape.warps == 16) return launch_fp16_tc_kernel_sm75<16, 2>(desc, stream);
  if (shape.warps == 8) return launch_fp16_tc_kernel_sm75<8, 1>(desc, stream);
  return launch_fp16_tc_kernel_sm75<4, 1>(desc, stream);
}

}  // namespace onecat::sm70::fp16_detail
