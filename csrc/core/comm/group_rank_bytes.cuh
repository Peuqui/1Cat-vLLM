// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Sizes of the peer-visible buffers one rank of a single-process P2P group holds.
#pragma once

#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

// The group's allocation and `onecat_comm_group_rank_bytes` both read the
// sizes from here.
struct GroupRankBytes {
  // Per slot; a rank has two slots.
  size_t stage_in;
  size_t stage_out;
  size_t pair;
  size_t push;   // 0 unless the group has 2 or 4 ranks
  size_t ll_ar;  // 0 without the LL all-reduce
  size_t flags;  // ready flags; the gather flags have the same size
  size_t pair_flags;
  // Once per rank; both 0 without the LL all-reduce.
  size_t top1x;
  size_t sh_ll;  // 0 unless the group has 8 ranks

  size_t total() const {
    return 2 * (stage_in + stage_out + pair + push + ll_ar + 2 * flags +
                pair_flags) +
           top1x + sh_ll;
  }
};

// `direct_p2p`: the ranks reach each other's device memory (verified peer
// access or the dual-island bridge). A group of 8 has the LL all-reduce only
// then; groups of 2 and 4 always have it.
inline GroupRankBytes group_rank_bytes(size_t world_size, bool direct_p2p) {
  const bool push = world_size == 2 || world_size == 4;
  const bool ll_ar = push || (world_size == 8 && direct_p2p);
  const size_t ll_ar_chans = world_size == 8 ? 6u : world_size;
  const size_t top1x_slots = world_size == 8 ? 6u : 4u;
  GroupRankBytes bytes{};
  bytes.stage_in = kStageSlotBytes;
  bytes.stage_out = kStageSlotBytes;
  bytes.pair = kPairSlotBytes;
  bytes.push = push ? world_size * kPushMaxElems * sizeof(__half) : 0;
  bytes.ll_ar = ll_ar ? ll_ar_chans * kLlArMaxBytes : 0;
  bytes.flags = static_cast<size_t>(kMaxBarrierBlocks) *
                static_cast<size_t>(kMaxP2PRanks) * sizeof(uint32_t);
  bytes.pair_flags = static_cast<size_t>(kMaxBarrierBlocks) * sizeof(uint32_t);
  bytes.top1x =
      ll_ar ? top1x_slots * static_cast<size_t>(kTop1xMaxRows) * sizeof(uint4)
            : 0;
  bytes.sh_ll = (ll_ar && world_size == 8) ? kShLlTotalBytes : 0;
  return bytes;
}

}  // namespace onecat::comm
