// SPDX-License-Identifier: Apache-2.0
// Launch rules of the Turing (sm_75) NVFP4 MoE skinny kernels as pure
// functions: host only, so a test can pin their values.
#pragma once

namespace onecat::sm75 {

// Geometry of a skinny launch after the caller's validation (the defaults of
// the descriptor are resolved). `groups` = min(tokens * top_k, experts): the
// expert groups of the plan.
struct SkinnyDims {
  int tokens;
  int hidden_size;
  int inter_size;
  int top_k;
  int groups;
};

// The kernel instance of a launch and the shape of its grid.
struct SkinnyLaunch {
  int token_blocks;   // n8 token blocks per weight pass
  int ctas_per_sm;    // launch bound of the instance
  int items_per_cta;  // expert groups a CTA takes
};

// n8 token blocks per weight pass. One block keeps the register footprint
// small (more warps in flight, decode and sparse batches are DRAM bound);
// two blocks win once the average expert group holds several tokens.
// Measured crossover (RTX 8000, CUDA graph, three rotated rounds, W2 with its
// group-major grid): one block is faster by 0.4 to 1.5 % up to 2.7 slots per
// expert on GLM-5.3 shapes (E = 288, top-k 8) and 3.0 on Qwen4-35B-A3B shapes
// (E = 256, top-k 8); two blocks are faster by 1.4 % at 3.6 and 0.7 % at 4.0,
// and by 5 to 33 % from 4.4 slots on. The rule switches at 3.5 slots per
// expert, counted in half slots.
constexpr int kSkinnyTokensPerBlock = 8;
constexpr int kSkinnyMaxTokenBlocks = 2;
constexpr int kHalfSlotsPerExpertForTwoBlocks = 7;

constexpr bool skinny_single_token_block(const SkinnyDims& g) {
  return 2 * g.tokens * g.top_k < kHalfSlotsPerExpertForTwoBlocks * g.groups;
}

// Launch bounds of the instances (CTAs per SM). The W2 kernel with one token
// block has two: the bound sets the register budget, the result is the same.
constexpr int kSkinnyW13CtasPerSm = 4;
constexpr int kSkinnyW2CtasPerSm = 5;
constexpr int kSkinnyW2CtasPerSmLean = 6;
constexpr int kSkinnyW2CtasPerSmTwoBlocks = 4;

// The rules below shape a launch whose work items (a W13 tile pair or a W2
// CTA strip of one expert group) are equal, each exactly one weight pass:
// no group can hold more tokens than one token block. `resident` is the
// number of CTAs the kernel holds in flight on the device. The CTAs of a last
// wave that is far from full are bound by the latency of their own load
// chains instead of the memory bandwidth, so a thin wave takes almost as long
// as a full one. All numbers: RTX 8000 (72 SMs), CUDA graph of the grouped
// forward, a different routing per launch, three rounds forward and reversed.
constexpr bool skinny_equal_items(const SkinnyDims& g) {
  return g.tokens <= kSkinnyTokensPerBlock;
}

// Expert groups per CTA: two if the launch would run as one full wave and a
// second one of less than half the resident CTAs; it then runs as two equal
// waves: one token on a Mistral5-like shape (H 768, I 1024, top-k 10; 320
// W13 items on 288 resident CTAs) took 47.1 us unpaired and 39.6 us paired,
// two tokens on a Gemma4-like shape (H 2816, I 704, top-k 8; 352 items) 115.3
// and 106.7 us. With more full waves in front, pairing the last two was
// slower on some shapes (Qwen4-35B-A3B shape, 6 tokens: 157.1 against 150.7
// us).
constexpr int skinny_items_per_cta(int items, int resident) {
  return items > resident && 2 * items < 3 * resident ? 2 : 1;
}

// Rows of the launch grid: a CTA of row y takes the groups y, y + rows, ...
constexpr int skinny_grid_rows(int groups, int items_per_cta) {
  return (groups + items_per_cta - 1) / items_per_cta;
}

// Of two instances of a kernel that hold `fewer` and `more` CTAs in flight,
// the resident count of the one to launch: an instance that needs one wave
// (the one with fewer CTAs first: it has more registers), else the one whose
// last wave is fuller. W2 with 360 against 432 resident CTAs: 4 tokens on a
// DeepSeek-like shape (H 4096, I 2048, top-k 6; 768 items, last wave 48
// against 336) 597.8 against 572.8 us; 4 tokens on the GLM-5.3 shape (1024
// items, last wave 304 against 160) 732.4 against 745.0 us.
constexpr int skinny_pick_resident(int items, int fewer, int more) {
  if (items <= fewer) return fewer;
  if (items <= more) return more;
  const int last_fewer = (items - 1) % fewer + 1;
  const int last_more = (items - 1) % more + 1;
  return last_fewer * more >= last_more * fewer ? fewer : more;
}

constexpr SkinnyLaunch skinny_w13_launch(const SkinnyDims& g, int sm_count) {
  if (!skinny_single_token_block(g)) {
    return {kSkinnyMaxTokenBlocks, kSkinnyW13CtasPerSm, 1};
  }
  if (!skinny_equal_items(g)) return {1, kSkinnyW13CtasPerSm, 1};
  const int items = (g.inter_size >> 5) * g.groups;
  return {1, kSkinnyW13CtasPerSm,
          skinny_items_per_cta(items, kSkinnyW13CtasPerSm * sm_count)};
}

// `strip_ctas`: CTAs per expert group of the column strip (four output tiles
// each).
constexpr SkinnyLaunch skinny_w2_launch(const SkinnyDims& g, int strip_ctas,
                                        int sm_count) {
  if (!skinny_single_token_block(g)) {
    return {kSkinnyMaxTokenBlocks, kSkinnyW2CtasPerSmTwoBlocks, 1};
  }
  if (!skinny_equal_items(g)) return {1, kSkinnyW2CtasPerSm, 1};
  const int items = strip_ctas * g.groups;
  const int resident = kSkinnyW2CtasPerSm * sm_count;
  if (skinny_pick_resident(items, resident, kSkinnyW2CtasPerSmLean * sm_count) !=
      resident) {
    return {1, kSkinnyW2CtasPerSmLean, 1};
  }
  return {1, kSkinnyW2CtasPerSm, skinny_items_per_cta(items, resident)};
}

}  // namespace onecat::sm75
