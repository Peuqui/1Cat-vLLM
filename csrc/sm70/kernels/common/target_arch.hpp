// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Architecture of the library being built. Every lib1cat_sm<NN>.so is compiled
// for exactly one architecture. Two mechanisms tell the sources which one:
//   - device code uses __CUDA_ARCH__ (nvcc compiles each .cu for the target
//     named by CMAKE_CUDA_ARCHITECTURES);
//   - host code uses ONECAT_TARGET_SM75, which CMake defines for
//     lib1cat_sm75.so (Turing) and not for lib1cat_sm70.so (Volta).
// Host code that picks a kernel by what the architecture can hold asks here,
// so the choice is made at compile time and never depends on a runtime query.
#pragma once

#include <cstddef>

namespace onecat::sm70 {

#if defined(ONECAT_TARGET_SM75)
// Turing allows 64 KiB of shared memory per block, static and dynamic together.
inline constexpr size_t kMaxSmemPerBlockBytes = 64u * 1024u;
inline constexpr bool kTargetIsTuring = true;
#else
// Volta allows 96 KiB per block with the opt-in, static and dynamic together.
inline constexpr size_t kMaxSmemPerBlockBytes = 96u * 1024u;
inline constexpr bool kTargetIsTuring = false;
#endif

}  // namespace onecat::sm70
