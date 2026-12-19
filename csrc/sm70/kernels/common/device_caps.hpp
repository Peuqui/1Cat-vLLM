// SPDX-License-Identifier: Apache-2.0
// L0/L2 shared: per-device capability query and kernel-architecture selection.
//
// Host-side launchers that choose a kernel by architecture or shared-memory
// limit ask here instead of calling cudaDeviceGetAttribute themselves.
// Capabilities are queried once per device and cached. A failed query is not
// cached and is never read as "device without capabilities": the entry has
// `valid == false` and `query_error` set, and every caller must report that
// as ONECAT_ERR_CUDA (set_last_error + return) instead of picking a kernel.
//
// Kernel implementations live in separate files per architecture
// (`<op>_sm75.cu`, later `<op>_sm80.cu`); `kernel_arch()` returns the newest
// architecture that has implementations and that the device can run.
#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <mutex>

namespace onecat::sm70 {

struct DeviceCaps {
  bool valid = false;
  int sm = 0;                     // major * 10 + minor, e.g. 70, 75
  size_t max_smem_optin = 0;      // max dynamic shared memory per block (opt-in)
  cudaError_t query_error = cudaSuccess;  // why `valid` is false
};

inline constexpr int kMaxCapsDevices = 32;

// Capabilities of `device`, by value. `valid == false` when the device index is
// out of range or a query failed; `query_error` then holds the CUDA error. The
// failed query's error is cleared from the thread's last-error state so it
// cannot surface in a later, unrelated cudaGetLastError() check.
inline DeviceCaps device_caps(int device) {
  static std::mutex mu;
  static std::array<DeviceCaps, kMaxCapsDevices> table{};
  if (device < 0 || device >= kMaxCapsDevices) {
    DeviceCaps out;
    out.query_error = cudaErrorInvalidDevice;
    return out;
  }
  std::lock_guard<std::mutex> lock(mu);
  DeviceCaps& caps = table[static_cast<size_t>(device)];
  if (!caps.valid) {
    int major = 0, minor = 0, smem = 0;
    cudaError_t err = cudaDeviceGetAttribute(
        &major, cudaDevAttrComputeCapabilityMajor, device);
    if (err == cudaSuccess) {
      err = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                                   device);
    }
    if (err == cudaSuccess) {
      err = cudaDeviceGetAttribute(
          &smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    }
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      DeviceCaps failed;
      failed.query_error = err;
      return failed;
    }
    caps.sm = major * 10 + minor;
    caps.max_smem_optin = static_cast<size_t>(smem);
    caps.valid = true;
  }
  return caps;
}

enum class KernelArch {
  kSm70,  // generic Volta implementation (also runs on newer architectures)
  kSm75,  // Turing-specific implementation (mma.m16n8k8, ldmatrix)
};

// Newest kernel architecture with implementations that `caps` can execute.
inline KernelArch kernel_arch(const DeviceCaps& caps) {
  return caps.sm >= 75 ? KernelArch::kSm75 : KernelArch::kSm70;
}

}  // namespace onecat::sm70
