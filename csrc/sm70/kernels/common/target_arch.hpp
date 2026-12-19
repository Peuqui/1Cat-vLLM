// SPDX-License-Identifier: Apache-2.0
// Architecture of the library being built. Every lib1cat_sm<NN>.so is compiled
// for exactly one architecture; CMake defines ONECAT_TARGET_SM75 for
// lib1cat_sm75.so (Turing) and nothing for lib1cat_sm70.so (Volta). Host code
// that picks a kernel by what the architecture can hold asks here, so the
// choice is made at compile time and never depends on a runtime query.
#pragma once

#include <cstddef>

namespace onecat::sm70 {

#if defined(ONECAT_TARGET_SM75)
inline constexpr bool kTargetIsTuring = true;
// Turing allows 64 KiB of dynamic shared memory per block.
inline constexpr size_t kMaxDynamicSmemBytes = 64u * 1024u;
#else
inline constexpr bool kTargetIsTuring = false;
// Volta allows 96 KiB with the opt-in.
inline constexpr size_t kMaxDynamicSmemBytes = 96u * 1024u;
#endif

}  // namespace onecat::sm70
