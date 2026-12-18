// SPDX-License-Identifier: Apache-2.0
// L0/L2 shared: per-kernel function attributes, applied once per device.
//
// `cudaFuncSetAttribute` is a per-device setting that is only needed before the first launch of a
// kernel on a device. `FuncAttrOnce` holds the "done" bit of every device for ONE kernel (one
// instance per kernel, usually a function-local static): the attributes are set under a lock, the
// result is checked, and the bit is set only after the attributes were applied, so a failed call is
// reported and retried instead of being remembered as done.
#pragma once

#include "device_caps.hpp"
#include "runtime/internal.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace onecat::sm70 {

class FuncAttrOnce {
 public:
  static constexpr int kNoCarveout = -1;

  // Applies, once per device, the dynamic shared memory limit `dynamic_smem_bytes` (0: leave it) and
  // the preferred shared memory carveout `carveout_percent` (`kNoCarveout`: leave it) to `kernel`.
  // A limit above what `device` offers is ONECAT_ERR_UNSUPPORTED; a failing runtime call is
  // ONECAT_ERR_CUDA with `op_name` in the message. Devices past 31 have no done bit and are
  // configured on every call.
  OnecatStatus ensure(const void* kernel, int device, size_t dynamic_smem_bytes,
                      int carveout_percent, const char* op_name) {
    const uint32_t bit = (device >= 0 && device < 32) ? (1u << device) : 0u;
    if (bit != 0u && (done_mask_.load(std::memory_order_acquire) & bit) != 0u) {
      return ONECAT_OK;
    }
    if (dynamic_smem_bytes != 0) {
      const DeviceCaps& caps = device_caps(device);
      if (!caps.valid) {
        onecat::detail::set_last_error("%s: capabilities of device %d unavailable", op_name, device);
        return ONECAT_ERR_CUDA;
      }
      if (caps.max_smem_optin < dynamic_smem_bytes) {
        onecat::detail::set_last_error(
            "%s: the device offers less dynamic shared memory per block than the kernel needs", op_name);
        return ONECAT_ERR_UNSUPPORTED;
      }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (bit != 0u && (done_mask_.load(std::memory_order_relaxed) & bit) != 0u) {
      return ONECAT_OK;
    }
    if (carveout_percent != kNoCarveout) {
      const OnecatStatus st = onecat::detail::check_cuda(
          cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, carveout_percent),
          op_name);
      if (st != ONECAT_OK) {
        return st;
      }
    }
    if (dynamic_smem_bytes != 0) {
      const OnecatStatus st = onecat::detail::check_cuda(
          cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               static_cast<int>(dynamic_smem_bytes)),
          op_name);
      if (st != ONECAT_OK) {
        return st;
      }
    }
    done_mask_.fetch_or(bit, std::memory_order_release);
    return ONECAT_OK;
  }

 private:
  std::mutex mutex_;
  std::atomic<uint32_t> done_mask_{0u};
};

}  // namespace onecat::sm70
