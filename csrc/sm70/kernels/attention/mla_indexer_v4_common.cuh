// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 Attention: rules of the INT8 MLA indexer scorer that the Volta kernels
// (`mla_indexer_v4.cu`, m8n8k4) and the Turing kernels (`mla_indexer_v4_sm75.cu`, m16n8k8) share:
// which physical block a DCP rank reads for a virtual block, and the FP16 -inf of a cell nothing
// is visible in.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace onecat::mla_index {

__host__ __device__ __forceinline__ int32_t idx_dcp_pow2_shift(int32_t x) {
  int32_t s = 0;
  while ((1 << s) < x && s < 16) {
    ++s;
  }
  return s;
}

// Physical block of virtual block `vb` on this DCP rank, or -1 when another rank owns it (or `vb`
// is unmapped). A positive `virtual_dummy_block` maps to `phys_dummy_block`.
__device__ __forceinline__ int32_t idx_dcp_filter_block(
    int32_t vb, int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  if (vb < 0) return -1;
  if (virtual_dummy_block > 0 && vb == virtual_dummy_block) {
    return phys_dummy_block;
  }
  if (dcp_mask == 0) return vb;
  if ((vb & dcp_mask) == dcp_rank) return vb >> dcp_shift;
  return -1;
}

__device__ __forceinline__ __half idx_neg_inf_half() {
  return __ushort_as_half(0xFC00u);
}

}  // namespace onecat::mla_index
