// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) head_dim 256 grouped paged decode / verify: launcher of the
// kernels of paged_attn_decode_2cta_sm75.cu.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "onecat/ops_attention.h"
#include "onecat/types.h"

namespace onecat::sm75 {

// CTAs of the kernel that share an SM. Two CTAs of up to 16 query rows with a
// byte V stage do; the others need more than half of its shared memory or
// registers and run alone.
constexpr int32_t paged_gqa_decode_2cta_ctas_per_sm(int32_t row_tiles,
                                                    bool byte_kv) {
  return (row_tiles <= 2 && byte_kv) ? 2 : 1;
}

// KV splits, at most `max_splits`, of a call with `rows` query rows whose grid
// has `base_ctas` CTAs per split: `num_q_tiles` CTAs of `row_tiles` blocks of
// eight query rows per KV head, over `kv_len` keys on `sms` SMs.
// The CTAs run in waves that fill every SM. A wave takes as long as one CTA (or
// two that share an SM), or as the memory needs to read its keys if that is
// longer; the CTAs of one KV head read the same keys. Splits shorten the waves
// and add the combine step. Candidates are one split, the number that puts one
// CTA on every SM, and a few more than that. The constants are measured on a
// Quadro RTX 8000 (72 SMs).
constexpr int32_t paged_gqa_decode_2cta_splits(int64_t base_ctas, int64_t rows,
                                               int32_t num_q_tiles,
                                               int32_t row_tiles, bool byte_kv,
                                               int32_t kv_len,
                                               int32_t max_splits,
                                               int32_t sms) {
  // Nanoseconds per key: a CTA alone on its SM, and the memory for one KV head
  // per SM.
  const int64_t cta_ns =
      row_tiles >= 6 ? 85 : (row_tiles >= 4 ? 62 : 53);
  const int64_t memory_ns = byte_kv ? 63 : 114;
  constexpr int64_t kPairPercent = 165;  // two CTAs on an SM against one
  // The combine step, and its share per query row and SM: fixed and per split.
  constexpr int64_t kCombineNs = 4000;
  constexpr int64_t kCombineRowNs = 2400;
  constexpr int64_t kCombineRowSplitNs = 300;
  constexpr int32_t kMoreSplits = 4;
  const int32_t ctas_per_sm =
      paged_gqa_decode_2cta_ctas_per_sm(row_tiles, byte_kv);
  const int64_t base = std::max<int64_t>(1, base_ctas);
  const int64_t slots = static_cast<int64_t>(sms) * ctas_per_sm;
  const int32_t cap = std::max<int32_t>(1, max_splits);
  const int32_t fill =
      static_cast<int32_t>(std::clamp<int64_t>(sms / base, 1, cap));
  const int32_t last = std::min<int32_t>(fill + kMoreSplits, cap);
  // Nanoseconds, times sms.
  const auto wave = [&](int64_t ctas) -> int64_t {
    if (ctas == 0) return 0;
    const int64_t compute = ctas > sms ? cta_ns * kPairPercent / 100 : cta_ns;
    return std::max(compute * sms, memory_ns * ctas / num_q_tiles);
  };
  const auto cost = [&](int32_t splits) {
    const int64_t ctas = base * splits;
    const int64_t keys = (kv_len + splits - 1) / splits;
    const int64_t combine =
        splits > 1
            ? kCombineNs * sms +
                  (kCombineRowNs + kCombineRowSplitNs * splits) * rows
            : 0;
    return (ctas / slots * wave(slots) + wave(ctas % slots)) * keys + combine;
  };
  int32_t best = cost(1) <= cost(fill) ? 1 : fill;
  for (int32_t splits = fill + 1; splits <= last; ++splits) {
    if (cost(splits) < cost(best)) best = splits;
  }
  return best;
}

// Keys a query row reads: the sliding window ends at its position, and the
// positions of a call are at most `max_q_len` apart.
constexpr int32_t paged_gqa_decode_2cta_keys(int32_t max_kv_len,
                                             int32_t sliding_window,
                                             int32_t max_q_len) {
  return sliding_window > 0
             ? std::min(max_kv_len, sliding_window + max_q_len - 1)
             : max_kv_len;
}

// `splits` as chosen for the whole KV of `max_kv_len` keys, of which a query row
// reads `keys`. The kernel deals the window out in tiles of 32 keys and a call
// takes as long as its longest split, so where the window cuts the KV, splits
// that do not shorten that one only add CTAs and work for the combine step.
constexpr int32_t paged_gqa_decode_2cta_window_splits(int32_t splits,
                                                      int32_t keys,
                                                      int32_t max_kv_len) {
  if (keys >= max_kv_len) return splits;
  const int32_t tiles = (keys + 31) / 32;
  const int32_t longest = (tiles + splits - 1) / splits;
  return (tiles + longest - 1) / longest;
}

// The first key of a one-tile call with blocks of this many keys is a multiple
// of it.
constexpr int32_t kOneTileKeyAlign = 16;

// Behind a sliding window, one token of one FP16 sequence with up to eight
// query rows reads one tile of 32 keys per split, in CTAs of one tile. With
// blocks of kOneTileKeyAlign keys its first split starts at the multiple of it
// at or before the window, so that a tile is two whole blocks: up to that many
// keys less one more, which the kernel counts as invalid. Returns the alignment
// of that first key, kOneTileKeyAlign or 1, or 0 where the call takes the
// general kernel; a KV of up to 256 keys is one split, whatever the split
// count.
constexpr int32_t paged_gqa_decode_2cta_one_tile_align(
    int32_t row_tiles, int32_t num_seqs, int32_t num_tokens,
    int32_t max_kv_len, int32_t sliding_window, int32_t block_size,
    int32_t num_splits) {
  if (row_tiles != 1 || num_seqs != 1 || num_tokens != 1 ||
      sliding_window <= 0) {
    return 0;
  }
  const int32_t keys =
      paged_gqa_decode_2cta_keys(max_kv_len, sliding_window, 1);
  if (keys <= 256 || keys > 32 * num_splits) return 0;
  const bool aligned =
      block_size == kOneTileKeyAlign &&
      std::min(max_kv_len, keys + kOneTileKeyAlign - 1) <= 32 * num_splits;
  return aligned ? kOneTileKeyAlign : 1;
}

// The arguments of paged_gqa_decode_2cta_qreg_sm75_kernel.
struct PagedGqaDecode2ctaArgs {
  const __half* q;
  const void* k_cache;
  const void* v_cache;
  const float* k_scales;
  const float* v_scales;
  const int32_t* block_table;
  const int32_t* seq_lens;
  const int32_t* query_start_loc;
  __half* output;
  __half* partial_o;
  float* partial_lse;
  int32_t max_blocks_per_seq;
  int32_t num_q_heads;
  int32_t num_kv_heads;
  int32_t block_size;
  int32_t sliding_window;
  float softmax_scale;
  bool is_causal;
  int32_t num_splits;
  int32_t num_q_tiles;
};

// head_dim 256, row_tiles (1, 2, 4 or 6) blocks of eight query rows per CTA,
// any alignment of Q, gate and output, the gate of a one-split call applied in
// the kernel. Split-K partials as laid out by
// onecat::paged_attn_detail::launch_paged_gqa_decode_2cta. The `num_q_tiles`
// CTAs of a KV head are neighbours in the grid: they start together and read
// their common KV through the L2 cache once. `one_tile_align` is what
// paged_gqa_decode_2cta_one_tile_align gives for the call; the combine step
// then has to count the splits of a window that is wider by one key less.
template <OnecatKvCodec kCodec>
OnecatStatus launch_paged_gqa_decode_2cta(
    const OnecatPagedAttnDesc* desc, int32_t row_tiles, int32_t num_q_tiles,
    const __half* gate, __half* partial_o, float* partial_lse,
    int32_t block_size_shift, int32_t num_splits, int32_t one_tile_align,
    cudaStream_t stream);

}  // namespace onecat::sm75
