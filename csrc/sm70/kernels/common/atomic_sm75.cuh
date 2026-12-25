// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Atomics with an explicit memory order for the Turing kernels.
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.
#pragma once

namespace onecat::sm75 {

// atomicAdd with acquire and release at device scope (the CUDA intrinsic orders nothing).
__device__ __forceinline__ unsigned int atom_add_acq_rel_u32(unsigned int* counter,
                                                             unsigned int value) {
  unsigned int old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(counter), "r"(value)
               : "memory");
  return old;
}

}  // namespace onecat::sm75
