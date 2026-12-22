// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Two-rank local group for the copy-path tests (test_copy_allreduce,
// test_copy_path_rms_norm). Registered with ONECAT_DISABLE_NVLINK=1 (CMakeLists.txt), so the ranks
// form a host-mapped group on any machine with two GPUs.
#pragma once

#include "onecat/comm.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace copy_path_test {

inline constexpr int32_t kRanks = 2;

inline int g_failures = 0;

#define EXPECT(cond, msg)                                                       \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (last_error='%s')\n", __FILE__,    \
                   __LINE__, (msg), onecat_last_error());                       \
      ++::copy_path_test::g_failures;                                           \
      return false;                                                             \
    }                                                                           \
  } while (0)

#define EXPECT_OK(expr) EXPECT((expr) == ONECAT_OK, #expr " failed")

struct Group {
  OnecatSession sess[kRanks] = {};
  OnecatComm comm[kRanks] = {};
  OnecatStream compute[kRanks] = {};

  bool create() {
    for (int32_t r = 0; r < kRanks; ++r) {
      EXPECT_OK(onecat_session_create(r, &sess[r]));
      compute[r] = onecat_session_compute_stream(sess[r]);
    }
    EXPECT_OK(onecat_comm_create_local_p2p(sess, kRanks, comm));
    return true;
  }
  void destroy() {
    for (int32_t r = 0; r < kRanks; ++r) onecat_comm_destroy(comm[r]);
    for (int32_t r = 0; r < kRanks; ++r) onecat_session_destroy(sess[r]);
  }
  bool set_copy_path(bool enabled) {
    for (int32_t r = 0; r < kRanks; ++r) EXPECT_OK(onecat_comm_set_copy_path(comm[r], enabled));
    return true;
  }
};

// Runs `fn(rank)` on one thread per rank: the copy path meets the ranks on the host.
inline bool run_ranks(auto&& fn) {
  std::atomic<bool> ok{true};
  std::vector<std::thread> threads;
  for (int32_t r = 0; r < kRanks; ++r) {
    threads.emplace_back([&, r]() {
      if (!fn(r)) ok.store(false);
    });
  }
  for (auto& t : threads) t.join();
  return ok.load();
}

}  // namespace copy_path_test
