// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Shared-memory tile of the head_dim = 128 prefill kernel, and whether the target of this
// library can hold it. The kernel and its test read the answer from here.
#pragma once

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

#include "../common/target_arch.hpp"

namespace onecat::paged_attn_detail {

inline constexpr int32_t kPrefillD128Dim = 128;
inline constexpr int32_t kPrefillD128Rows = 128;  // query rows of a CTA; each of its 8 warps owns two groups of 8
inline constexpr int32_t kPrefillD128Keys = 96;   // KV rows held in SMEM at a time

// Dynamic shared memory of one CTA: Q, two buffers for K and V, P, the validity bytes and the scales.
inline constexpr size_t kPrefillD128SmemBytes =
    (kPrefillD128Rows * (kPrefillD128Dim + 8) + 2 * kPrefillD128Keys * kPrefillD128Dim +
     kPrefillD128Rows * 40) * sizeof(__half) +
    2 * kPrefillD128Keys + 16 + 2 * kPrefillD128Keys * sizeof(float);
static_assert(kPrefillD128SmemBytes <= 98304u, "SM70 allows 96 KiB of SMEM");

// The tile needs 93 KB of dynamic shared memory; Turing (sm_75) allows 64 KB per block.
inline constexpr bool kPrefillD128FitsTarget =
    kPrefillD128SmemBytes <= onecat::sm70::kMaxSmemPerBlockBytes;

}  // namespace onecat::paged_attn_detail
