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
// tc_beats_old_route_sm75 (Turing). Turing also takes calls of more than eight rows, as token
// groups of eight in the same K order (tc_rows_beat_old_route_sm75, kernels in
// fp16_dense_tc_rows_kernels_sm75.cuh).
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

// Tokens of one MMA column group: the 8 columns of one MMA (the n of mma.m8n8k4 and of m16n8k8).
// Up to this many rows a call is one group and the rules below decide per token count. A call of
// more rows is token groups of eight (row r is token r % 8 of group r / 8); see "Rows" below for
// what the prefix-cache contract (test_prefix_numerics: equal bits for equal rows at chunk sizes
// of 16 and more) asks of it.
inline constexpr int kTcMaxTokens = 8;

// The calls with a K that is a multiple of kTcKWindow for which the older routes
// of try_launch_fp16_decode have a kernel of their own (2..8 tokens unless stated); that function
// and the Turing rules below read them here.
// The m8 HMMA kernel (FP16 output only): tensor cores, the weights streamed once.
inline constexpr bool fp16_hmma_m8_shape(int n, int k) {
  return n % 32 == 0 && k % 64 == 0 && n >= 512 && (k >= 512 || (k >= 192 && n >= 2048));
}
// The tiny-N GEMV: CUDA cores, one CTA of 8 or 16 warps per output row splitting K; up to
// kFp16GemvTinyNmMaxRows rows (and from 48 output elements) one CTA of 4 warps per output element.
inline constexpr bool fp16_gemv_tiny_n_shape(int n, int k) { return n <= 128 && k >= 1024; }
// The tiny-N kernels for more than eight rows (K a multiple of 8): the HMMA kernel below, else
// CUDA-core GEMVs.
inline constexpr bool fp16_tiny_n_rows_shape(int n, int k) { return n <= 64 && k >= 1024; }
// The tiny-N HMMA kernel for more than eight rows: tensor cores, one CTA per 8 output columns and
// 8 rows that walks K alone beyond 256 rows (up to 256 rows K is split over up to 8 CTAs).
inline constexpr int kFp16HmmaTinyNCols = 8;
inline constexpr bool fp16_hmma_tiny_n_rows_shape(int n, int k) {
  return fp16_tiny_n_rows_shape(n, k) && n % kFp16HmmaTinyNCols == 0 && k % 512 == 0;
}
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
//    slower in 39 of 220 calls), and the old route is kept, except for the band that has a kernel
//    of its own (tc_m8_band_sm75).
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

// Turing, a band of the calls of the m8 HMMA kernel (FP16 output, fp16_hmma_m8_shape): more than
// two and up to four 16-row tiles per SM, K from kTcM8BandMinK to kTcM8BandMaxK, and beyond three
// tiles per SM only a K whose K windows are a multiple of four (K % 256 = 0). The wq_b projection
// of GLM's indexer, 4096 x 1536, is in it on 72 SMs. The band has a tensor-core kernel of its own
// (fp16_dense_tc_m8_band_sm75.cu) with the products of the kernels above and an epilogue in which
// every lane adds the sums of its own MMA fragment, which saves the shared-memory transpose.
// Measured on a Quadro RTX 8000 (72 SMs) against the m8 HMMA kernel: beyond K = 4096 the kernel
// gains next to nothing and loses on some calls; beyond three tiles per SM and with K % 256 != 0
// every shape of it loses on some calls, which therefore keep the m8 HMMA kernel. The band is a
// bound in N, K and the device only, so every call of up to eight rows of a shape takes one
// kernel.
inline constexpr int kTcM8BandMinK = 1536;
inline constexpr int kTcM8BandMaxK = 4096;
inline constexpr bool tc_m8_band_sm75(int tiles, int k, int sm_count) {
  return k >= kTcM8BandMinK && k <= kTcM8BandMaxK && tiles > 2 * sm_count &&
         tiles <= 4 * sm_count && (tiles <= 3 * sm_count || k % (4 * kTcKWindow) == 0);
}

// Its shape: warps that split K, windows per step of a warp's chain, windows in flight. Where two
// windows per step leave a last round of steps that is not full, the kernel deals its windows out
// one per warp. The order of the sum over K depends on N, K and the device, not on the rows.
// Four warps take every call of the band but those of K = 2048, which two take; up to three tiles
// per SM a K that is no multiple of 512 takes single windows.
struct Fp16TcM8BandShapeSm75 {
  int warps;
  int steps;
  int in_flight;
};
inline constexpr Fp16TcM8BandShapeSm75 select_fp16_tc_m8_band_shape_sm75(int tiles, int k,
                                                                         int sm_count) {
  if (k == 2048) return {2, 1, 2};
  if (k % 512 != 0 && tiles <= 3 * sm_count) return {4, 1, 1};
  return {4, 2, 1};
}

// Whether the current device's band holds a call of the m8 HMMA kernel, and its launch there.
bool fp16_tc_m8_band_served_sm75(const OnecatGemmFp16Desc* desc);
OnecatStatus launch_fp16_tc_m8_band_sm75(const OnecatGemmFp16Desc* desc, cudaStream_t stream);

// Whether the tensor-core GEMM serves the call: M >= 2, K a multiple of the K step, 16-byte
// aligned operands, beta 0 and no bias (the epilogue is alpha times the product). M = 1 stays on
// the CUDA-core GEMV: one token wastes seven of the eight MMA columns. So do the calls the
// architecture's rule rejects: tc_beats_old_route / tc_beats_old_route_sm75 up to kTcMaxTokens
// rows, tc_rows_beat_old_route_sm75 for more (Turing; Volta serves up to kTcMaxTokens rows).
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

// Turing, the order in which K is summed for an output element: over `slices` CTAs per tile when
// slices > 1 (select_fp16_tc_k_slices_sm75), else over the warps of `shape`. It depends on N, K
// and the device only, never on the rows of the call.
struct Fp16TcKOrderSm75 {
  int slices;
  Fp16TcShape shape;
};
inline constexpr Fp16TcKOrderSm75 select_fp16_tc_k_order_sm75(int tiles, int k, int sm_count,
                                                              int scratch_tiles,
                                                              int scratch_slices) {
  return {select_fp16_tc_k_slices_sm75(tiles, k / kTcKWindow, sm_count, scratch_tiles,
                                       scratch_slices),
          select_fp16_tc_shape_sm75(tiles, k, sm_count)};
}

// Rows (Turing). A call of more than kTcMaxTokens rows sums K for every row in the K order above,
// which is the same for every token group: the result of a row is the same bits at any M, and the
// bits the row has in a call of up to eight rows that the tensor cores serve. The rule that
// admits such a call therefore must not depend on M either: a bound in M would give a row two
// results, one from the tensor cores below the bound and one from the old route above it, which
// the prefix cache must not see (test_prefix_numerics compares M = 16..4096; the rows of a call of
// up to eight tokens are outside that contract, and so is M = 1 on the CUDA-core GEMV).
//
// What may depend on M is the schedule, since all schedules give the same bits
// (fp16_dense_tc_rows_kernels_sm75.cuh; measured on a Quadro RTX 8000, 72 SMs):
//  - wide: one CTA per tile and token group, K in parallel over its warps, or with split K over
//    the CTAs of its slices, as for eight rows. The split takes the session's split-K scratch: a
//    counter per tile and token group and the results of a group per slice (it was sized for the
//    tiles of one group). Token groups beyond what the scratch holds follow in further launches
//    on the stream, all of the same size.
//  - wide, slices in turn: split K without the scratch. The CTA of a tile and token group takes
//    the slices in rounds, kTcRowsSlicesAbreast side by side while it has an SM to itself, else
//    one at a time.
//  - tiled: a warp multiplies a 16-row tile with four token groups and walks K alone in the same
//    order: one read of the weights serves four groups. It pays the load latency of every K
//    window, which a call of that many rows hides behind its other warps.
// Split K: a launch through the scratch costs about as much as kTcRowsSlicesPerLaunch slices one
// at a time, so several launches are taken while the slices are that many times the launches.
// Their time against that, in calls of up to 216 CTAs: two launches 0.54 to 0.93 from 8 slices on
// (53 calls at 8, 10, 12 and 16 slices) and 0.85 to 1.23 at 4 to 7 slices (behind in 33 of 67);
// three launches 0.78 to 0.96 from 12 slices on (17 calls), 0.97 to 1.20 at 8 and 1.03 to 1.16 at
// 10; four launches 0.95 to 1.06 at 16 slices (behind in 5 of 8), so the launches end at
// kTcRowsScratchLaunches. Up to one CTA per SM the other choice is the slices abreast, and a
// launch costs about as much as a full round of them: against two launches they take 0.87 to
// 1.13 of the time at 8 to 11 slices (ahead by more than 2 percent in 101 of 142 calls, behind in
// 18) and 1.00 to 1.51 at 12 to 16 (behind in 145 of 150). A third launch takes 0.90 to 1.21 of
// their time at 12 to 16 slices (behind by more than 2 percent in 73 of 94 calls) and 0.84 to
// 0.99 at 18 and 20 (ahead in 20 of 21); a fourth 0.93 to 1.13 at 24 slices (behind in 6 of 8).
// Every CTA of a wide schedule reads the weights of its tile again, so the tiled schedule takes
// over when the CTAs are many: from more than kTcRowsWideCtasPerSm tiles times token groups per
// SM. At that many CTAs the wide schedules take 0.60 to 0.97 of its time (N = 16..64, 10 calls
// with every K order). With one CTA more per SM the unsplit 4-warp CTAs (K around 1024) still
// lead (0.77 to 1.00 at 255 to 288 CTAs, 10 calls; 1.23 to 1.26 at 384 and 432), so they go on to
// kTcRowsWide4WarpCtasPerSm; the 16-warp CTAs are behind there in 5 of 10 calls (0.90 to 1.09)
// and the slices in turn at K = 2048 in 4 of 10 (0.83 to 1.12; 0.67 to 0.93 at K = 4096 and
// 8192).
enum class Fp16TcRowsScheduleSm75 { kWide, kWideSlicesInTurn, kTiled };
inline constexpr int kTcRowsWideCtasPerSm = 3;
inline constexpr int kTcRowsWide4WarpCtasPerSm = 4;
inline constexpr int kTcRowsSlicesPerLaunch = 4;
inline constexpr int kTcRowsScratchLaunches = 3;
// 6 x kTcSplitWarps warps: the most whose threads keep their values in registers (768 threads
// leave each 80 registers; the 64 that the 1024 threads of 8 slices leave put 16 bytes of every
// thread on the stack).
inline constexpr int kTcRowsSlicesAbreast = 6;

// Weight rows of a tile: the rows one warp's MMA covers, and one CTA serves.
inline constexpr int kTcRowTile = 16;
inline constexpr int fp16_tc_row_tiles(int n) { return (n + kTcRowTile - 1) / kTcRowTile; }

// Slices that a CTA of the slices in turn takes side by side: up to one CTA per SM a CTA has its
// SM to itself and fills it; CTAs that share their SMs take one slice at a time (a CTA of that
// many warps holds an SM alone, so the others would wait for it).
inline constexpr int select_fp16_tc_rows_slices_abreast_sm75(int ctas, int sm_count) {
  return ctas <= sm_count ? kTcRowsSlicesAbreast : 1;
}

// Token groups of a call of N columns with split K that one launch sums in the split-K scratch of
// `scratch_tiles` counters and `scratch_elems` floats: a counter per tile of a group, and per
// slice the results of a group (its eight tokens times the N columns; a tile that N does not fill
// takes the room of its rows only).
// Precondition: slices > 1 (select_fp16_tc_k_slices_sm75 then holds the tiles within the counters
// and the slices of full tiles within the floats, so the result is at least 1).
inline constexpr int fp16_tc_rows_scratch_groups_sm75(int n, int slices, int scratch_tiles,
                                                      int scratch_elems) {
  const int by_counters = scratch_tiles / fp16_tc_row_tiles(n);
  const int by_elems = scratch_elems / (slices * kTcMaxTokens * n);
  return by_counters < by_elems ? by_counters : by_elems;
}

// Token groups per launch of a call of `groups` whose launches hold `scratch_groups` each: the
// launches the scratch needs, of equal size. A launch costs the same however few CTAs it has, and
// one of fewer CTAs is over sooner (N = 24, K = 5120, 192 rows: 12 + 12 groups 12.53 us, 17 + 7
// 13.64).
inline constexpr int fp16_tc_rows_launch_groups_sm75(int groups, int scratch_groups) {
  const int launches = (groups + scratch_groups - 1) / scratch_groups;
  return (groups + launches - 1) / launches;
}

// `scratch_groups`: fp16_tc_rows_scratch_groups_sm75 of the call (read with split K only).
inline constexpr Fp16TcRowsScheduleSm75 select_fp16_tc_rows_schedule_sm75(
    int tiles, int groups, Fp16TcKOrderSm75 order, int sm_count, int scratch_groups) {
  const bool unsplit_4_warps = order.slices == 1 && order.shape.warps == 4;
  const int ctas_per_sm = unsplit_4_warps ? kTcRowsWide4WarpCtasPerSm : kTcRowsWideCtasPerSm;
  if (static_cast<long long>(tiles) * groups > static_cast<long long>(ctas_per_sm) * sm_count) {
    return Fp16TcRowsScheduleSm75::kTiled;
  }
  if (order.slices == 1) return Fp16TcRowsScheduleSm75::kWide;
  const int launches = (groups + scratch_groups - 1) / scratch_groups;
  const int abreast = select_fp16_tc_rows_slices_abreast_sm75(tiles * groups, sm_count);
  const int slices_per_launch = abreast == 1 ? kTcRowsSlicesPerLaunch : abreast;
  const bool launches_pay = launches == 1 || (launches <= kTcRowsScratchLaunches &&
                                              launches * slices_per_launch <= order.slices);
  return launches_pay ? Fp16TcRowsScheduleSm75::kWide : Fp16TcRowsScheduleSm75::kWideSlicesInTurn;
}

// Chains of an unsplit K order that have K windows: chain c starts at window c * windows_per_step.
inline constexpr int fp16_tc_active_chains(int chains, int windows_per_step, int windows) {
  const int started = (windows + windows_per_step - 1) / windows_per_step;
  return started < chains ? started : chains;
}

// Warps of a CTA of the wide schedule with unsplit K summed in `chains` chains, of which
// `active_chains` have K windows (K = 1536: 12 of the 16; the others add +0.0, which changes no
// sum). A warp per active chain up to one CTA per SM; beyond that the second CTA of an SM waits
// for memory, and CTAs of 8 warps that take their chains in turn are ahead (0.75 to 0.90 of the
// time at 73 to 216 CTAs, 34 calls; 0.80 to 1.18 up to 72 CTAs, behind in 82 of 87).
inline constexpr int select_fp16_tc_rows_warps_sm75(int ctas, int chains, int active_chains,
                                                    int sm_count) {
  const int warps = chains == 16 && ctas > sm_count ? 8 : chains;
  return warps < active_chains ? warps : active_chains;
}

// Turing, calls of more than kTcMaxTokens rows that the tensor cores take from the old route. The
// rule is a bound in N, K and the device only (see above): a shape is taken at every M or at
// none. Measured on a Quadro RTX 8000 at M = 9..4096, time against the old route:
//  - The shapes of the old route's tiny-N HMMA kernel (fp16_hmma_tiny_n_rows_shape) from one full
//    16-row tile are taken, but for the next four points.
//  - One tile on the unsplit 16-chain order (N = 16, K = 1536 on 72 SMs) stays with that kernel.
//    A token group is one CTA of 12 warps there; the old kernel has two CTAs of 8 warps for it
//    and, where it does not split K (14 to 18 token groups), is ahead by 1 to 2 percent (3.51 to
//    3.54 us against 3.44 to 3.51). The chains in turn on CTAs of 4 or 8 warps (4.14 and 3.87 us
//    at 128 rows) and the chains over two or three CTAs through the scratch (4.02 and 3.98) were
//    slower still.
//  - A last tile that N does not fill costs the work of a full one. The old kernel has a CTA per
//    kFp16HmmaTinyNCols columns and eight rows, wastes nothing, and is at its best with one CTA
//    per SM, where it does not split K. On the unsplit 4-warp order nothing makes up for the
//    waste. With fewer than kTcRowsUnsplitRaggedTiles tiles (N = 24, K = 1024: a quarter of the
//    work is waste) the lead there shrinks to 2 percent with FP16 output, and with FP32 output
//    the old kernel is ahead (176 rows: 3.92 us against 3.95 in both assignments of the two
//    libraries); the shape stays with it. With a sixth wasted (N = 40) these kernels lead at
//    every row count (by 6 percent at least), and so does the 16-chain order (N = 24, K = 1536:
//    by 3 percent at least).
//  - With split K, the split through the scratch makes up for the waste (N = 24: a third more
//    work than the columns need) while such a call fits kTcRowsRaggedLaunches launches (N = 24,
//    192 rows at K = 7168, two launches: 17.89 us against 18.35). Beyond that a third launch does
//    not (K = 7680: 20.62 us against 19.02; N = 40, 112 rows: 20.60 against 18.85; N = 56, 80
//    rows: 20.01 against 19.14), and the slices abreast are level with the old kernel at best
//    (19.51 against 18.95, 18.46 against 18.81, 18.21 against 18.92). Such a shape stays with the
//    old kernel: N = 24, 40 and 56 from K = 7680 on 72 SMs. Full tiles lead there (N = 32,
//    K = 7680, 144 rows: 17.72 us against 19.05).
//  - K of more slices than kTcRowsAbreastRounds rounds of the slices abreast stays with that
//    kernel (from K = 9728 on 72 SMs). A call of few token groups that the launches do not hold
//    takes its slices abreast on one SM per CTA, while the old kernel splits K over the SMs the
//    call leaves idle: at 11 rounds it is ahead in 9 of 104 calls (N = 16, K = 33280, 80 rows, 10
//    CTAs: 51.05 us against 56.15; N = 32, 33 rows, 10 CTAs: 45.40 against 55.01). A build that
//    served every K led at 4 to 6 rounds in a probe of full tiles (K = 9728, 10240, 12288 and
//    16384, 416 calls: 0.18 to 0.91 of the old time); the grid of every K step and both output
//    types reaches kTcRowsAbreastRounds rounds, which is as far as the rule goes.
//  - N = 8 stays with that kernel: half of every 16-row tile would be empty, and the kernel was
//    ahead in 7 of 60 calls, by up to 1.37 times (K = 1024, 2048 rows).
//  - Every other shape stays on its old route, cuBLAS for most. A build that served them all was
//    4 to 19 times faster at 9 rows for N = 80..128 with FP16 output, but behind at 4096 rows: by
//    up to 1.09 times at N = 80, 1.22 at N = 96, 1.64 at N = 128, 2.01 at N = 160 and 1.26 at
//    N = 64, K = 512; with FP32 output N = 96 and 128 were behind from 64 rows at K of 4096 and
//    more, by up to 4.84 times. The gain at few rows is not taken, since M cannot bound the rule.
// `scratch_tiles` and `scratch_elems`: the counters and the floats of the split-K scratch.
inline constexpr int kTcRowsUnsplitRaggedTiles = 3;
inline constexpr int kTcRowsRaggedLaunches = 2;
inline constexpr int kTcRowsAbreastRounds = 3;
inline constexpr bool tc_rows_beat_old_route_sm75(int n, int k, int sm_count, int scratch_tiles,
                                                  int scratch_elems) {
  if (n < kTcRowTile || !fp16_hmma_tiny_n_rows_shape(n, k)) return false;
  const int tiles = fp16_tc_row_tiles(n);
  const bool full_tiles = n % kTcRowTile == 0;
  const Fp16TcKOrderSm75 order = select_fp16_tc_k_order_sm75(
      tiles, k, sm_count, scratch_tiles, scratch_elems / (kTcMaxTokens * kTcRowTile));
  if (order.slices == 1) {
    if (order.shape.warps == 16) return tiles > 1;
    return full_tiles || tiles >= kTcRowsUnsplitRaggedTiles;
  }
  if (order.slices > kTcRowsAbreastRounds * kTcRowsSlicesAbreast) return false;
  if (full_tiles) return true;
  // The token groups of the call that the old kernel runs on one CTA per SM, and their launches.
  const int old_best_groups = sm_count / (n / kFp16HmmaTinyNCols);
  const int scratch_groups =
      fp16_tc_rows_scratch_groups_sm75(n, order.slices, scratch_tiles, scratch_elems);
  return old_best_groups <= kTcRowsRaggedLaunches * scratch_groups;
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
