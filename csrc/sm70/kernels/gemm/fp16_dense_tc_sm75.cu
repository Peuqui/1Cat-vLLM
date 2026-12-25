// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) launches of the FP16 tensor-core decode GEMM (kernels: fp16_dense_tc_kernels_sm75.cuh;
// design and the selection of kernel and CTA shape: fp16_dense_tc.h; selection of the calls:
// fp16_dense_tc.cu). STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include <algorithm>

#include "fp16_dense_tc.h"
#include "fp16_dense_tc_kernels_sm75.cuh"
#include "fp16_dense_tc_rows_kernels_sm75.cuh"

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

// Rows: the calls of more than kTcMaxTokens rows, on 72 SMs with the split-K scratch of a session
// (64 counters, 32768 floats: 256 slices of a full tile).
constexpr int kRowsSms = 72;
constexpr int kRowsScratchTiles = 64;
constexpr int kRowsScratchElems = 32768;
constexpr bool rows_served_72(int n, int k) {
  return tc_rows_beat_old_route_sm75(n, k, kRowsSms, kRowsScratchTiles, kRowsScratchElems);
}
// The shapes of the old route's tiny-N HMMA kernel from one full 16-row tile; both sides of each
// bound (N 8 / 16, N 64 / 72, K 512 / 1024, N and K off the kernel's multiples), and the narrow
// long shape that stays on cuBLAS.
static_assert(rows_served_72(64, 1024));
static_assert(rows_served_72(16, 8192));
static_assert(!rows_served_72(8, 1024));
static_assert(!rows_served_72(8, 2048));
static_assert(!rows_served_72(72, 1024));
static_assert(!rows_served_72(64, 512));
static_assert(!rows_served_72(60, 1024));
static_assert(!rows_served_72(64, 1088));
static_assert(!rows_served_72(96, 5120));
// Their K orders: unsplit below K = 2048, with 4 warps up to K = 1216 and 16 from K = 1280 (the
// 8-warp shape is for K below 640, which the rows rule excludes); split over CTAs from K = 2048.
static_assert(select_fp16_tc_k_slices_sm75(4, 31, 72, 64, 256) == 1);
static_assert(select_fp16_tc_k_slices_sm75(4, 32, 72, 64, 256) == 4);
static_assert(select_fp16_tc_shape_sm75(4, 1024, 72).warps == 4);
static_assert(select_fp16_tc_shape_sm75(4, 1536, 72).warps == 16);
// One tile on the unsplit 16-chain order stays with the old kernel: N = 16 at K = 1536, not at
// K = 1024 (4 warps) or 2048 (split K), and not two tiles.
static_assert(!rows_served_72(16, 1536));
static_assert(rows_served_72(16, 1024));
static_assert(rows_served_72(16, 2048));
static_assert(rows_served_72(24, 1536));
static_assert(rows_served_72(32, 1536));
// A last tile that N does not fill, on the unsplit 4-warp order: served from
// kTcRowsUnsplitRaggedTiles tiles (N = 40 and 56), not with two (N = 24); full tiles and the
// 16-chain order (N = 24, K = 1536 above) are.
static_assert(!rows_served_72(24, 1024));
static_assert(rows_served_72(40, 1024));
static_assert(rows_served_72(56, 1024));
static_assert(rows_served_72(32, 1024));
constexpr int rows_scratch_groups_72(int n, int slices) {
  return fp16_tc_rows_scratch_groups_sm75(n, slices, kRowsScratchTiles, kRowsScratchElems);
}
// A last tile that N does not fill: served while the token groups that the old kernel runs on one
// CTA per SM fit kTcRowsRaggedLaunches launches. N = 24: 24 groups (3 CTAs each), 12 a launch at
// K = 7168 (14 slices), 11 at K = 7680; N = 40: 14 groups, 7 and 6 a launch; N = 56: 10 groups, 5
// and 4. Full tiles are served up to kTcRowsAbreastRounds rounds of the slices abreast: K = 9216
// (18 slices), not K = 9728.
static_assert(rows_scratch_groups_72(24, 14) == 12);
static_assert(rows_scratch_groups_72(24, 15) == 11);
static_assert(rows_served_72(24, 7168));
static_assert(!rows_served_72(24, 7680));
static_assert(rows_served_72(40, 7168));
static_assert(!rows_served_72(40, 7680));
static_assert(rows_served_72(56, 7168));
static_assert(!rows_served_72(56, 7680));
static_assert(!rows_served_72(56, 8192));
static_assert(rows_served_72(32, 7680));
static_assert(rows_served_72(48, 8192));
static_assert(rows_served_72(16, 9216));
static_assert(!rows_served_72(16, 9728));
static_assert(rows_served_72(64, 9216));
static_assert(!rows_served_72(64, 9728));
static_assert(!rows_served_72(64, 33280));
// The shapes of the callers: GDN in_proj_ba (24 x 5120) and the Qwen4 b+a (64 x 2048).
static_assert(rows_served_72(24, 5120));
static_assert(rows_served_72(64, 2048));
// The rows kernels end a K slice and a load step at the K windows of the call (the `min` of the
// kernels for up to eight rows, whose K need not fill its last slice or step). K of a taken shape
// always fills them: a slice is one load step of the split shape, and an unsplit K is whole load
// steps of its CTA shape. That bound therefore changes no taken call. Checked for every N and K
// around the taken class (N up to 72, every K window up to K = 16384), on 72 SMs and on counts
// where the widest shapes stay unsplit (16) or not (40).
constexpr bool rows_k_fills_its_steps(int sm_count) {
  for (int n = kFp16HmmaTinyNCols; n <= 72; n += kFp16HmmaTinyNCols) {
    for (int k = kTcKWindow; k <= 16384; k += kTcKWindow) {
      if (!tc_rows_beat_old_route_sm75(n, k, sm_count, kRowsScratchTiles, kRowsScratchElems)) {
        continue;
      }
      const Fp16TcKOrderSm75 order = select_fp16_tc_k_order_sm75(
          fp16_tc_row_tiles(n), k, sm_count, kRowsScratchTiles,
          kRowsScratchElems / (kTcMaxTokens * kTcRowTile));
      const int windows = k / kTcKWindow;
      if (order.slices > 1) {
        if (windows != order.slices * kTcSplitWarps * kTcSplitWindowsPerStep) return false;
      } else if (windows % order.shape.steps != 0) {
        return false;
      }
    }
  }
  return true;
}
static_assert(rows_k_fills_its_steps(kRowsSms));
static_assert(rows_k_fills_its_steps(40));
static_assert(rows_k_fills_its_steps(16));
// The schedule of a call of N columns and `groups` token groups.
constexpr Fp16TcRowsScheduleSm75 rows_schedule_72(int n, int k, int groups) {
  const int tiles = fp16_tc_row_tiles(n);
  const Fp16TcKOrderSm75 order = select_fp16_tc_k_order_sm75(
      tiles, k, kRowsSms, kRowsScratchTiles, kRowsScratchElems / kTcTileElems);
  return select_fp16_tc_rows_schedule_sm75(
      tiles, groups, order, kRowsSms,
      order.slices > 1 ? rows_scratch_groups_72(n, order.slices) : 0);
}
// N = 64, K = 8192 (4 tiles, 16 slices): the scratch holds the slices of 4 token groups. Up to
// one CTA per SM (18 groups) the wide schedule takes the launches that full rounds of the slices
// abreast pay for (two: 8 groups) and more groups take the slices in turn, abreast; so do the
// groups beyond, one slice at a time (they would be 5 launches and more), up to
// kTcRowsWideCtasPerSm CTAs per SM (216 CTAs: 54 token groups); tiled beyond.
static_assert(rows_scratch_groups_72(64, 16) == 4);
static_assert(rows_schedule_72(64, 8192, 4) == Fp16TcRowsScheduleSm75::kWide);
static_assert(rows_schedule_72(64, 8192, 8) == Fp16TcRowsScheduleSm75::kWide);
static_assert(rows_schedule_72(64, 8192, 9) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(select_fp16_tc_rows_slices_abreast_sm75(4 * 18, kRowsSms) == kTcRowsSlicesAbreast);
static_assert(select_fp16_tc_rows_slices_abreast_sm75(4 * 19, kRowsSms) == 1);
static_assert(rows_schedule_72(64, 8192, 54) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(rows_schedule_72(64, 8192, 55) == Fp16TcRowsScheduleSm75::kTiled);
// Beyond one CTA per SM kTcRowsScratchLaunches launches, while the slices are
// kTcRowsSlicesPerLaunch times the launches: N = 24 (2 tiles, from 37 token groups) at K = 6144
// (12 slices, 14 groups a launch) up to 42 groups, at K = 5632 (11 slices, 15 groups) no third
// launch; two launches at K = 4096 (8 slices, 21 groups) up to 42 groups, none at K = 3584 (7
// slices, 24 groups).
static_assert(rows_scratch_groups_72(24, 12) == 14);
static_assert(rows_schedule_72(24, 6144, 42) == Fp16TcRowsScheduleSm75::kWide);
static_assert(rows_schedule_72(24, 6144, 43) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(rows_scratch_groups_72(24, 11) == 15);
static_assert(rows_schedule_72(24, 5632, 37) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(rows_scratch_groups_72(24, 8) == 21);
static_assert(rows_schedule_72(24, 4096, 42) == Fp16TcRowsScheduleSm75::kWide);
static_assert(rows_schedule_72(24, 4096, 43) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(rows_schedule_72(24, 3584, 37) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
// Up to one CTA per SM two launches from two full rounds of the slices abreast on: N = 64 at
// K = 6144 (12 slices, 5 groups a launch) up to 10 groups; at K = 5632 (11 slices, 5 groups), at
// K = 4096 (8 slices, 8 groups) and at K = 3584 (7 slices, 9 groups) one launch only.
static_assert(rows_scratch_groups_72(64, 12) == 5);
static_assert(rows_schedule_72(64, 6144, 10) == Fp16TcRowsScheduleSm75::kWide);
static_assert(rows_schedule_72(64, 6144, 11) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(rows_scratch_groups_72(64, 11) == 5);
static_assert(rows_schedule_72(64, 5632, 5) == Fp16TcRowsScheduleSm75::kWide);
static_assert(rows_schedule_72(64, 5632, 6) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(rows_schedule_72(64, 4096, 8) == Fp16TcRowsScheduleSm75::kWide);
static_assert(rows_schedule_72(64, 4096, 9) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(rows_schedule_72(64, 3584, 9) == Fp16TcRowsScheduleSm75::kWide);
static_assert(rows_schedule_72(64, 3584, 10) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(rows_schedule_72(64, 2048, 16) == Fp16TcRowsScheduleSm75::kWide);
static_assert(rows_schedule_72(64, 2048, 17) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
// Three launches from three full rounds on: K = 9216 (18 slices, 3 token groups a launch) up to
// 9 groups; K = 8192 (16 slices, 4 groups) takes two (8 groups) and the slices abreast beyond.
static_assert(rows_scratch_groups_72(64, 18) == 3);
static_assert(rows_schedule_72(64, 9216, 9) == Fp16TcRowsScheduleSm75::kWide);
static_assert(rows_schedule_72(64, 9216, 10) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
// One tile (N = 16, K = 2048: 4 slices): the 64 counters of the scratch bound the launch.
static_assert(rows_scratch_groups_72(16, 4) == 64);
static_assert(rows_schedule_72(16, 2048, 64) == Fp16TcRowsScheduleSm75::kWide);
static_assert(rows_schedule_72(16, 2048, 65) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(rows_schedule_72(16, 2048, 216) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(rows_schedule_72(16, 2048, 217) == Fp16TcRowsScheduleSm75::kTiled);
// A tile that N does not fill takes the room of its rows: N = 24 (a tile and a half) holds 28
// token groups of 6 slices (K = 3072) and 24 of 7 (K = 3584) in a launch, N = 32 (two tiles) 21
// and 18. The tiny-N HMMA kernel of the old route runs such a call on one CTA per 8 rows and 8
// tokens and is at its best up to one CTA per SM: 24 token groups (192 rows) at N = 24.
static_assert(rows_scratch_groups_72(24, 6) == 28);
static_assert(rows_scratch_groups_72(32, 6) == 21);
static_assert(rows_schedule_72(24, 3072, 28) == Fp16TcRowsScheduleSm75::kWide);
static_assert(rows_schedule_72(24, 3072, 29) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(rows_schedule_72(24, 3584, 24) == Fp16TcRowsScheduleSm75::kWide);
static_assert(rows_schedule_72(24, 3584, 25) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(rows_schedule_72(32, 3584, 18) == Fp16TcRowsScheduleSm75::kWide);
static_assert(rows_schedule_72(32, 3584, 19) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
// Unsplit K: wide up to 288 CTAs of 4 warps (N = 64, K = 1024: 72 token groups) and up to 216 of
// the 16-chain order (N = 48, K = 1536, 3 tiles: 72 token groups), tiled beyond. K = 1536 has
// windows for 12 of the 16 chains; the CTAs have a warp for each up to one CTA per SM (72) and 8
// warps beyond.
static_assert(rows_schedule_72(64, 1024, 72) == Fp16TcRowsScheduleSm75::kWide);
static_assert(rows_schedule_72(64, 1024, 73) == Fp16TcRowsScheduleSm75::kTiled);
static_assert(rows_schedule_72(48, 1536, 72) == Fp16TcRowsScheduleSm75::kWide);
static_assert(rows_schedule_72(48, 1536, 73) == Fp16TcRowsScheduleSm75::kTiled);
static_assert(fp16_tc_active_chains(16, 2, 1536 / kTcKWindow) == 12);
static_assert(fp16_tc_active_chains(16, 2, 2048 / kTcKWindow) == 16);
static_assert(fp16_tc_active_chains(4, 1, 1024 / kTcKWindow) == 4);
static_assert(select_fp16_tc_rows_warps_sm75(72, 16, 12, 72) == 12);
static_assert(select_fp16_tc_rows_warps_sm75(73, 16, 12, 72) == 8);
static_assert(select_fp16_tc_rows_warps_sm75(72, 16, 16, 72) == 16);
static_assert(select_fp16_tc_rows_warps_sm75(288, 4, 4, 72) == 4);
// Launches of equal size: 24 token groups at 17 a launch go as 12 and 12, 14 at 6 as 5, 5 and 4.
static_assert(fp16_tc_rows_launch_groups_sm75(24, 17) == 12);
static_assert(fp16_tc_rows_launch_groups_sm75(14, 6) == 5);
static_assert(fp16_tc_rows_launch_groups_sm75(17, 17) == 17);
static_assert(fp16_tc_rows_launch_groups_sm75(18, 17) == 9);
// The calls of test_fp16_gemm_row_invariance (2, 3, 8, 13, 32, 38, 126, 128 and 501 token groups)
// take every schedule: N = 64, K = 8192 one launch, two (8 groups), the 16 slices in turn abreast
// in rounds of 6, 6 and 4 (13 groups, 52 CTAs) and one at a time (38, 152 CTAs) and the tiled
// schedule; N = 24, K = 5120 (a tile and a half, 10 slices, 17 groups a launch) one launch (13
// groups) and the slices in turn (38); N = 24, K = 6144 the 12 slices abreast in two rounds (32
// groups) and three launches of 13, 13 and 12 groups (38); N = 56, K = 4096 (9 groups a launch)
// the 8 slices abreast in rounds of 6 and 2 (13 groups); N = 64, K = 9216 (3 groups a launch)
// three launches of 3, 3 and 2 groups (8 groups) and the 18 slices abreast in three rounds (13
// groups); N = 16, K = 2048 the slices in turn at 126 and 128 groups; N = 48, K = 1536 the CTAs
// of 12 warps (39 CTAs at 13 groups) and of 8 (114 at 38).
static_assert(rows_schedule_72(24, 6144, 32) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(select_fp16_tc_rows_slices_abreast_sm75(2 * 32, kRowsSms) == kTcRowsSlicesAbreast);
// Four launches are not taken where 16 slices would pay for them (2 tiles, 10 token groups a
// launch, 40 groups).
static_assert(select_fp16_tc_rows_schedule_sm75(2, 40, Fp16TcKOrderSm75{16, Fp16TcShape{16, 2}},
                                                kRowsSms, 10) ==
              Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(rows_schedule_72(64, 8192, 13) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(select_fp16_tc_rows_slices_abreast_sm75(4 * 13, kRowsSms) == kTcRowsSlicesAbreast);
static_assert(rows_schedule_72(64, 8192, 38) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(select_fp16_tc_rows_slices_abreast_sm75(4 * 38, kRowsSms) == 1);
static_assert(rows_schedule_72(64, 8192, 126) == Fp16TcRowsScheduleSm75::kTiled);
static_assert(rows_scratch_groups_72(24, 10) == 17);
static_assert(rows_schedule_72(24, 5120, 13) == Fp16TcRowsScheduleSm75::kWide);
static_assert(rows_schedule_72(24, 5120, 38) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(rows_schedule_72(24, 5120, 126) == Fp16TcRowsScheduleSm75::kTiled);
static_assert(rows_schedule_72(24, 6144, 38) == Fp16TcRowsScheduleSm75::kWide);
static_assert(fp16_tc_rows_launch_groups_sm75(38, 14) == 13);
static_assert(rows_scratch_groups_72(56, 8) == 9);
static_assert(rows_schedule_72(56, 4096, 13) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(rows_schedule_72(64, 9216, 8) == Fp16TcRowsScheduleSm75::kWide);
static_assert(fp16_tc_rows_launch_groups_sm75(8, 3) == 3);
static_assert(rows_schedule_72(64, 9216, 13) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(rows_schedule_72(16, 2048, 126) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(rows_schedule_72(16, 2048, 128) == Fp16TcRowsScheduleSm75::kWideSlicesInTurn);
static_assert(rows_schedule_72(16, 2048, 501) == Fp16TcRowsScheduleSm75::kTiled);
static_assert(fp16_tc_rows_launch_groups_sm75(13, 9) == 7);
static_assert(select_fp16_tc_rows_warps_sm75(3 * 13, 16, 12, 72) == 12);
static_assert(select_fp16_tc_rows_warps_sm75(3 * 38, 16, 12, 72) == 8);

namespace {

// Launch of a call with K split over `slices` CTAs per tile. `slice_sums` holds tiles * slices *
// kTcTileElems floats, `slices_done` one zeroed counter per tile.
OnecatStatus launch_fp16_tc_splitk_kernel_sm75(const OnecatGemmFp16Desc* desc, int slices,
                                               float* slice_sums, unsigned int* slices_done,
                                               cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>(onecat::sm70::ceil_div(desc->n, kTcRowTile)),
                  static_cast<unsigned>(slices));
  const auto* weight = static_cast<const half*>(desc->b);
  const auto* input = static_cast<const half*>(desc->a);
  if (desc->out_fp32) {
    fp16_tc_splitk_kernel_sm75<true><<<grid, kTcSplitWarps * 32, 0, stream>>>(
        weight, input, desc->c, slice_sums, slices_done, desc->m, desc->n, desc->k, desc->alpha);
  } else {
    fp16_tc_splitk_kernel_sm75<false><<<grid, kTcSplitWarps * 32, 0, stream>>>(
        weight, input, desc->c, slice_sums, slices_done, desc->m, desc->n, desc->k, desc->alpha);
  }
  return onecat::sm70::check_kernel_launch("fp16_tc_splitk_kernel_sm75");
}

}  // namespace

OnecatStatus launch_fp16_tc_decode(OnecatSession sess, const OnecatGemmFp16Desc* desc,
                                   cudaStream_t stream) {
  cudaError_t err = cudaSuccess;
  const int sm_count = fp16_tc_sm_count_of_current_device(&err);
  if (err != cudaSuccess) {
    return onecat::detail::check_cuda(err, "fp16 tensor-core decode (device query)");
  }
  const int tiles = ceil_div(desc->n, kTcRowTile);
  const int scratch_tiles = static_cast<int>(onecat::detail::kFp16TinyNDoneElems);
  const int scratch_elems = static_cast<int>(onecat::detail::kFp16TinyNPartialElems);
  const Fp16TcKOrderSm75 order = select_fp16_tc_k_order_sm75(tiles, desc->k, sm_count,
                                                             scratch_tiles,
                                                             scratch_elems / kTcTileElems);
  const Fp16TcShape shape = order.shape;
  if (desc->m <= kTcMaxTokens) {
    if (order.slices > 1) {
      float* slice_sums = nullptr;
      unsigned int* slices_done = nullptr;
      onecat::detail::unwrap_fp16_tiny_n_scratch(sess, &slice_sums, &slices_done);
      return launch_fp16_tc_splitk_kernel_sm75(desc, order.slices, slice_sums, slices_done,
                                               stream);
    }
    if (shape.warps == 16) return launch_fp16_tc_kernel_sm75<16, 2>(desc, stream);
    if (shape.warps == 8) return launch_fp16_tc_kernel_sm75<8, 1>(desc, stream);
    return launch_fp16_tc_kernel_sm75<4, 1>(desc, stream);
  }
  // More rows than one token group: the same K order, on the schedule that fits the call.
  const bool split = order.slices > 1;
  const int groups = ceil_div(desc->m, kTcTokenGroup);
  const int scratch_groups =
      split ? fp16_tc_rows_scratch_groups_sm75(desc->n, order.slices, scratch_tiles, scratch_elems)
            : 0;
  const Fp16TcRowsScheduleSm75 schedule =
      select_fp16_tc_rows_schedule_sm75(tiles, groups, order, sm_count, scratch_groups);
  if (schedule == Fp16TcRowsScheduleSm75::kTiled) {
    // The sections, chains and load steps of the kernel whose sums the tiled one reproduces.
    const int windows = desc->k / kTcKWindow;
    const int windows_per_section = split ? ceil_div(windows, order.slices) : windows;
    const int chains = split ? kTcSplitWarps : shape.warps;
    const int chain_step = split ? kTcSplitWindowsPerStep : shape.steps;
    return launch_fp16_tc_rows_tiled_kernel_sm75(desc, windows_per_section, chains, chain_step,
                                                 stream);
  }
  if (schedule == Fp16TcRowsScheduleSm75::kWideSlicesInTurn) {
    if (select_fp16_tc_rows_slices_abreast_sm75(tiles * groups, sm_count) == 1) {
      return launch_fp16_tc_rows_slices_in_turn_kernel_sm75<1>(desc, order.slices, stream);
    }
    return launch_fp16_tc_rows_slices_in_turn_kernel_sm75<kTcRowsSlicesAbreast>(desc, order.slices,
                                                                                stream);
  }
  if (split) {
    float* slice_sums = nullptr;
    unsigned int* slices_done = nullptr;
    onecat::detail::unwrap_fp16_tiny_n_scratch(sess, &slice_sums, &slices_done);
    // The launches the scratch needs, of equal size; they follow one another on the stream, and
    // each leaves the counters zeroed for the next.
    const int launch_rows =
        kTcTokenGroup * fp16_tc_rows_launch_groups_sm75(groups, scratch_groups);
    const size_t out_row_bytes =
        static_cast<size_t>(desc->n) * (desc->out_fp32 ? sizeof(float) : sizeof(half));
    for (int row0 = 0; row0 < desc->m; row0 += launch_rows) {
      OnecatGemmFp16Desc rows = *desc;
      rows.m = std::min(launch_rows, desc->m - row0);
      rows.a = static_cast<const half*>(desc->a) + static_cast<size_t>(row0) * desc->k;
      rows.c = static_cast<char*>(desc->c) + static_cast<size_t>(row0) * out_row_bytes;
      const OnecatStatus status = launch_fp16_tc_rows_splitk_kernel_sm75(
          &rows, order.slices, slice_sums, slices_done, stream);
      if (status != ONECAT_OK) return status;
    }
    return ONECAT_OK;
  }
  const int warps = select_fp16_tc_rows_warps_sm75(
      tiles * groups, shape.warps,
      fp16_tc_active_chains(shape.warps, shape.steps, desc->k / kTcKWindow), sm_count);
  if (shape.warps == 16 && warps > 8) {
    return launch_fp16_tc_rows_kernel_sm75<16, 16, 2>(desc, warps, stream);
  }
  if (shape.warps == 16) {
    return launch_fp16_tc_rows_kernel_sm75<8, 16, 2>(desc, warps, stream);
  }
  if (shape.warps == 4) return launch_fp16_tc_rows_kernel_sm75<4, 4, 1>(desc, warps, stream);
  // The 8-warp order is for K below 640, which the rows rule does not take; a rule that did would
  // need its kernel here.
  onecat::detail::set_last_error(
      "fp16 tensor-core GEMM: no kernel of %d warps for %d rows (N=%d, K=%d)", shape.warps,
      desc->m, desc->n, desc->k);
  return ONECAT_ERR_INTERNAL;
}

}  // namespace onecat::sm70::fp16_detail
