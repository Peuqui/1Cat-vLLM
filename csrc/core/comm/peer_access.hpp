// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Whether the ranks of a local group may open peer access to each other. A group
// without peer access communicates host-mapped over PCIe, so no NVLink path runs.
#pragma once

#include <cstdio>
#include <string>

namespace onecat::comm {

enum class PeerAccessBlock { kNone, kDisabledByEnv, kNvlinkNotClaimed };

// `has_nvlink_link`: at least one pair of the group is linked by NVLink, which
// peer access between that pair would use. Direct PCIe peer access does not
// depend on the NVLINK_P2P_LL claim of the library.
constexpr PeerAccessBlock peer_access_block(bool disabled_by_env,
                                            bool library_claims_nvlink,
                                            bool has_nvlink_link) noexcept {
  if (disabled_by_env) {
    return PeerAccessBlock::kDisabledByEnv;
  }
  if (has_nvlink_link && !library_claims_nvlink) {
    return PeerAccessBlock::kNvlinkNotClaimed;
  }
  return PeerAccessBlock::kNone;
}

// Why a host-mapped group has no direct peer access, for the startup line.
inline std::string direct_p2p_note(PeerAccessBlock block,
                                   const char* backend_lib) {
  switch (block) {
    case PeerAccessBlock::kDisabledByEnv:
      return "disabled via ONECAT_DISABLE_NVLINK";
    case PeerAccessBlock::kNvlinkNotClaimed:
      return std::string("disabled: the GPUs are linked by NVLink and ") +
             backend_lib + " does not claim NVLINK_P2P_LL";
    case PeerAccessBlock::kNone:
      break;
  }
  return "not detected";
}

// The startup line of a host-mapped group.
inline void log_host_mapped_group(int world_size, PeerAccessBlock block,
                                  const char* backend_lib) {
  std::fprintf(stderr,
               "[1cat-comm] TP=%d using host-mapped zero-copy PCIe LL comm "
               "(CUDA Graphs supported; direct P2P %s)\n",
               world_size, direct_p2p_note(block, backend_lib).c_str());
}

}  // namespace onecat::comm
