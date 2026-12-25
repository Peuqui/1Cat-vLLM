// SPDX-License-Identifier: Apache-2.0
// Tensor-core decode GEMM for FP16 weights stored row-major [N, K] (C = alpha * A @ W^T for a
// handful of rows A). The weight is the MMA operand A (rows = output columns), the activations
// the operand B (columns = tokens), so one warp instruction serves 8 tokens at the price of one
// and the time of M = 2 and M = 8 is the weight traffic; the FP32 accumulation is the MMA's,
// rounded once to FP16 (or kept, for FP32 outputs such as router logits). Compared with cuBLAS
// the sum over K is taken in a different order (per quad pair / warp partial sums), not
// bit-identical. Volta: mma.m8n8k4, K in steps of 64 (fp16_dense_tc.cu, kernels in
// fp16_dense_tc_kernels.cuh). Turing: mma.m16n8k8 with FP32 accumulators and the same K step
// (fp16_dense_tc_sm75.cu, kernels in fp16_dense_tc_kernels_sm75.cuh). Which calls the route takes
// from the older kernels is measured per architecture: tc_beats_old_route (Volta) and
// tc_beats_old_route_sm75 (Turing).
//
// One selection point: `fp16_tc_decode_served`, one launch entry: `launch_fp16_tc_decode`; both
// called from try_launch_fp16_decode (fp16_hmma_decode.cu).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "onecat/ops_gemm.h"

namespace onecat::sm70::fp16_detail {

// CTA shape of a launch: warps splitting K, and the K steps a warp loads before it computes.
struct Fp16TcShape {
  int warps;
  int steps;
};

// K of a window: the K step of both kernels (Volta: four 16-K chunks, one per quad pair; Turing:
// four lanes of 16 K each) and the multiple of K a call must have.
inline constexpr int kTcKWindow = 64;

// Tokens a call may have: the 8 columns of one MMA (the n of mma.m8n8k4 and of m16n8k8). Larger M
// keeps its paths: the prefix-cache contract (test_prefix_numerics) needs equal results for equal
// rows at chunk sizes of 16 and more.
inline constexpr int kTcMaxTokens = 8;

// The calls of 2..8 tokens with a K that is a multiple of kTcKWindow for which the older routes
// of try_launch_fp16_decode have a kernel of their own; that function and the Turing rule below
// read them here.
// The m8 HMMA kernel (FP16 output only): tensor cores, the weights streamed once.
inline constexpr bool fp16_hmma_m8_shape(int n, int k) {
  return n % 32 == 0 && k % 64 == 0 && n >= 512 && (k >= 512 || (k >= 192 && n >= 2048));
}
// The tiny-N GEMV: CUDA cores, one CTA of 8 or 16 warps per output row splitting K; up to
// kFp16GemvTinyNmMaxRows rows (and from 48 output elements) one CTA of 4 warps per output element.
inline constexpr bool fp16_gemv_tiny_n_shape(int n, int k) { return n <= 128 && k >= 1024; }
inline constexpr int kFp16GemvTinyNmMaxRows = 64;

// Volta. Whether the tensor-core GEMM is not slower than the route the call took before (see
// try_launch_fp16_decode: the m8 HMMA kernel for M of 2..8 with FP16 output, N >= 512 a multiple
// of 32 and K a multiple of 64; otherwise the CUDA-core GEMV for M <= 4, and for M of 5..8 with
// N < 256, N > 4096 or K < 1024; otherwise cuBLAS). Where both routes stream the
// weights at the memory roofline (wide N, mid K) they are within a few percent of each other, and
// the old route is kept. The bounds were fitted on V100 sweeps of four shape sets (N = 64..151936,
// K = 64..16384, M = 2..8, FP16 and FP32 output, each call timed in a CUDA graph over rotating
// copies of the weights); a fifth set of shapes that took no part in the fit is the check quoted
// in the commit message, with the calls on which the rule is slower than the old route.
//  - Too few output rows for the weight stream: N below 64 for K < 1024; N below 96 for K of 1024
//    or more; N <= 128 from K = 1280 at M <= 4, where the GEMV splits K over more blocks.
//  - FP32 output at M <= 5 with a very wide N (lm_head logits, N >= 65536, K >= 512): both routes
//    are bound by the weight stream, the tensor cores are 1 to 5 % slower.
//  - K <= 128: served (the GEMV is at its worst on a short K).
//  - N not a multiple of 8 at M >= 5: served (above the minimum N of the first item). The old route is plain cuBLAS there; the tensor
//    cores take 50 to 63 % less time, and cuBLAS was up to 81 times over the FP16 rounding bound
//    (split-K with FP16 partial sums).
//  - FP32 output at M >= 5 (no m8 HMMA kernel, cuBLAS FP32): served at every N, 13 to 85 % faster.
//  - FP32 output at M <= 4: served up to N = 768 (N = 1024 from K = 1024); wider calls are parity.
//  - FP16 output at M <= 4: up to N = 768 for K <= 384, up to N = 1536 for K below 1024 and up to
//    N = 1536 or from K = 2560 beyond.
//  - FP16 output at M >= 5: up to N = 1536 below K = 1024; from K = 1024 N <= 576 and N >= 1024,
//    except N >= 3584 below K = 2560.
inline constexpr bool tc_beats_old_route(int tokens, int n, int k, bool out_fp32) {
  const int min_rows = k < 1024 ? 64 : ((tokens <= 4 && k >= 1280) ? 129 : 96);
  if (n < min_rows) return false;
  if (out_fp32 && tokens <= 5 && n >= 65536 && k >= 512) return false;
  if (k <= 128 || (n % 8 != 0 && tokens >= 5)) return true;
  if (out_fp32) return tokens >= 5 || n <= (k >= 1024 ? 1024 : 768);
  if (tokens <= 4) {
    if (k <= 384) return n <= 768;
    if (k < 1024) return n <= 1536;
    return n <= 1536 || k >= 2560;
  }
  if (k < 1024) return n <= 1536;
  if (n <= 576) return true;
  return n >= 1024 && !(n >= 3584 && k < 2560);
}

// Turing. Whether the tensor-core GEMM is not slower than the route the call took before, on a
// device with `sm_count` SMs. Measured on a Quadro RTX 8000 (72 SMs): both libraries in one
// process, the old routes against the tensor cores forced for every admissible call (1944 timed
// calls per output type, FP16 and FP32: M = 2..8 x N = 16..65536 x K = 128..8192), each call timed
// in a CUDA graph over rotating copies of the weights. The tensor-core kernel takes the same time
// for 2 and for 8 tokens; what it is compared with depends on the kernel the old route has for the
// call (the times below are the tensor cores' as a share of the old route's):
//  - The tiny-N GEMV (fp16_gemv_tiny_n_shape) is bound by its launch like the tensor-core kernel.
//    Two tokens cost it no more than the tensor cores on average (0.80 to 1.42, mean 1.04; only
//    K = 8192 wins throughout): kept. From three tokens it depends on the kernel: above
//    kFp16GemvTinyNmMaxRows rows the GEMV has one CTA per row and pays per token (0.70 to 0.98
//    with three tokens, 0.30 to 0.84 with four to eight). Up to that many rows it has one CTA per
//    output element, and its CUDA cores cost with the products M * N * K: the tensor cores win
//    from kTcTinyNMinProducts products (0.41 to 0.91); the next products below are mixed (0.74 to
//    1.09 down to 393216 products) and fewer are slower (0.89 to 1.49, mean 1.15).
//  - The m8 HMMA kernel (FP16 output, fp16_hmma_m8_shape) streams the weights with tensor cores
//    too. While the 16-row tiles fit one wave of the 16-warp CTAs (one per SM) the tensor-core
//    GEMM takes 0.69 to 0.98; with more tiles both run at the memory roofline (0.86 to 1.05,
//    slower in 39 of 220 calls), and the old route is kept.
//  - The skinny GEMV for up to four tokens streams the weights once with CUDA cores and pays per
//    token. It is bound by one wave of tiles like the m8 HMMA kernel (0.47 to 0.96 up to half a
//    wave and 0.76 to 1.00 up to a full one with three and four tokens; 0.80 to 1.13, mean 1.00,
//    beyond), and two tokens reach the roofline at half a wave already (0.51 to 1.00 up to there,
//    0.84 to 1.04 and slower in 28 of 92 calls in the second half). On a K of at most 128 the
//    GEMV pays per row and the tensor cores win at every N (0.56 to 0.97).
//  - Every other call (five and more tokens on the skinny GEMV, or cuBLAS) pays per token or two
//    kernels and a split-K reduction: served, 0.15 to 0.99. No call of 5..8 tokens is left to
//    cuBLAS, which accumulates in FP16 when the caller does not ask for accumulate_fp32.
inline constexpr long long kTcTinyNMinProducts = 655360;
inline constexpr bool tc_beats_old_route_sm75(int tokens, int n, int k, bool out_fp32,
                                              int sm_count) {
  const int tiles = (n + 15) / 16;
  if (fp16_gemv_tiny_n_shape(n, k)) {
    if (tokens < 3) return false;
    return n > kFp16GemvTinyNmMaxRows ||
           static_cast<long long>(tokens) * n * k >= kTcTinyNMinProducts;
  }
  if (!out_fp32 && fp16_hmma_m8_shape(n, k)) return tiles <= sm_count;
  if (tokens <= 4 && k > 128) return tokens == 2 ? 2 * tiles <= sm_count : tiles <= sm_count;
  return true;
}

// Whether the tensor-core GEMM serves the call: 2 <= M <= kTcMaxTokens, K a multiple of the
// K step, 16-byte aligned operands, beta 0 and no bias (the epilogue is alpha times the
// product). M = 1 stays on the CUDA-core GEMV: one token wastes seven of the eight MMA columns.
// So do the calls the architecture's rule (tc_beats_old_route, tc_beats_old_route_sm75) rejects.
bool fp16_tc_decode_served(const OnecatGemmFp16Desc* desc);

// SMs of the current device, queried once per device (the CTA shapes depend on it); 0 with `err`
// set when the query fails.
int fp16_tc_sm_count_of_current_device(cudaError_t* err);

// Turing, the launch of a call of `tiles` 16-row tiles and `windows` K windows on a device with
// `sm_count` SMs (measured on a Quadro RTX 8000, 72 SMs).
//
// A CTA that splits K over its warps takes one load step per 16 warps x 2 windows (K = 2048), and
// a step costs the latency of the weight memory, about 0.9 us, however few tiles the call has:
// the streams of a few tiles leave most of the memory bandwidth unused. Such a call is latency
// bound, and K is split over CTAs instead: slices of K of one load step each (kTcSplitWarps warps
// x kTcSplitWindowsPerStep windows) on their own CTAs, summed per tile in a fixed order
// (fp16_tc_splitk_kernel_sm75). A slice costs a CTA and its share of the reduction, so the split
// pays for a call of at least one unsplit load step with at most a quarter as many tiles as K
// windows (measured: up to 9 tiles at 32 and 40 windows, 12 at 48, 16 at 64) and at most a fifth
// as many tiles as SMs (14 of 72; at 16 tiles the split is slower from 192 windows).
inline constexpr int kTcSplitWarps = 4;
inline constexpr int kTcSplitWindowsPerStep = 2;

// CTAs per tile over which K is split; 1 = the unsplit kernel. `scratch_tiles` and
// `scratch_slices` are the tiles and the tile slices the session's split-K scratch holds.
// Precondition: tiles >= 1 (onecat_gemm_fp16 returns before the dispatch for n == 0).
inline constexpr int select_fp16_tc_k_slices_sm75(int tiles, int windows, int sm_count,
                                                  int scratch_tiles, int scratch_slices) {
  const int unsplit_step = 16 * 2;  // windows of one load step of the 16-warp shape
  if (windows < unsplit_step || 4 * tiles > windows || 5 * tiles > sm_count ||
      tiles > scratch_tiles) {
    return 1;
  }
  const int slice_step = kTcSplitWarps * kTcSplitWindowsPerStep;
  const int one_step_slices = (windows + slice_step - 1) / slice_step;
  const int slices = one_step_slices < scratch_slices / tiles ? one_step_slices
                                                              : scratch_slices / tiles;
  return slices >= 2 ? slices : 1;
}

// The CTA shape of the unsplit kernel, the fastest of the three per K (measured for 3 to 72
// tiles, at both graphics clocks the card runs these calls at, 1230 and 1620 MHz): 4 warps with
// one window per load step below K = 512; 8 warps with one window for K = 512 and 576 (7 to 16 %
// ahead at K = 512); 16 warps with two windows from K = 640 (up to 5 % ahead of 8 warps below
// K = 960, 7 to 20 % from K = 1280, where 8 warps need a third load step). K of 960 to 1216 on at
// most half as many tiles as SMs is the exception: 4 warps are up to 14 % ahead of both larger
// shapes there (at 48 tiles the 16-warp shape leads by 1 to 2 %).
// A call with more tiles than SMs that fit the device in one wave of 4-warp CTAs (four per SM)
// takes the 4-warp shape: the larger CTAs (two or one per SM) would leave a partly filled second
// wave.
inline constexpr Fp16TcShape select_fp16_tc_shape_sm75(int tiles, int k, int sm_count) {
  const bool one_wave_of_4_warps = tiles > sm_count && tiles <= 4 * sm_count;
  const bool mid_k_few_tiles = k >= 960 && k < 1280 && 2 * tiles <= sm_count;
  if (k < 512 || mid_k_few_tiles || one_wave_of_4_warps) return {4, 1};
  return k < 640 ? Fp16TcShape{8, 1} : Fp16TcShape{16, 2};
}

#if !defined(ONECAT_TARGET_SM75)
// Volta: the CTA shape the library uses for the call on a device with `sm_count` SMs: 16 warps
// splitting K when K >= 2048 and the call has fewer than half as many 8-row tiles as the device
// has SMs, else 4; two 64-K windows per load step for K of 320..768 and, on those narrow calls,
// from K = 3072, else one. Measured over the calls above: on average 1.5 percent above the best
// of the 9 shapes per call (16 / 8 / 4 warps x 1 / 2 windows).
Fp16TcShape select_fp16_tc_shape(const OnecatGemmFp16Desc* desc, int sm_count);
#endif

// Launches the kernel for a call `fp16_tc_decode_served` accepted, on the current device. `sess`
// provides the split-K scratch of the Turing launch.
OnecatStatus launch_fp16_tc_decode(OnecatSession sess, const OnecatGemmFp16Desc* desc,
                                   cudaStream_t stream);

}  // namespace onecat::sm70::fp16_detail
