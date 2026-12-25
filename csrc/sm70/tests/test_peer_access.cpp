// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Truth table of the peer-access decision of a local group. No device needed:
// the NVLink rows cannot be reached on a machine without NVLink hardware.
#include "comm/peer_access.hpp"

#include <cstdio>
#include <string>

int main() {
  using onecat::comm::PeerAccessBlock;
  using onecat::comm::peer_access_block;
  struct Row {
    bool disabled_by_env, library_claims_nvlink, has_nvlink_link;
    PeerAccessBlock expected;
  };
  constexpr Row kRows[] = {
      {false, true, true, PeerAccessBlock::kNone},
      {false, true, false, PeerAccessBlock::kNone},
      {false, false, true, PeerAccessBlock::kNvlinkNotClaimed},
      {false, false, false, PeerAccessBlock::kNone},
      {true, true, true, PeerAccessBlock::kDisabledByEnv},
      {true, true, false, PeerAccessBlock::kDisabledByEnv},
      {true, false, true, PeerAccessBlock::kDisabledByEnv},
      {true, false, false, PeerAccessBlock::kDisabledByEnv},
  };
  int failures = 0;
  for (const Row& row : kRows) {
    const PeerAccessBlock got = peer_access_block(
        row.disabled_by_env, row.library_claims_nvlink, row.has_nvlink_link);
    if (got != row.expected) {
      std::fprintf(stderr,
                   "FAIL env_disabled=%d claims=%d nvlink=%d: got %d, want %d\n",
                   row.disabled_by_env, row.library_claims_nvlink,
                   row.has_nvlink_link, static_cast<int>(got),
                   static_cast<int>(row.expected));
      ++failures;
    }
  }
  const std::string note = onecat::comm::direct_p2p_note(
      PeerAccessBlock::kNvlinkNotClaimed, "lib1cat_sm75.so");
  if (note.find("NVLink") == std::string::npos ||
      note.find("lib1cat_sm75.so does not claim NVLINK_P2P_LL") ==
          std::string::npos) {
    std::fprintf(stderr, "FAIL note: %s\n", note.c_str());
    ++failures;
  }
  std::printf("test_peer_access: %zu rows, %d failures\n",
              sizeof(kRows) / sizeof(kRows[0]), failures);
  return failures == 0 ? 0 : 1;
}
