// SPDX-License-Identifier: Apache-2.0
// L0/L2 shared: per-device capability query and kernel-architecture selection.
//
// SSOT for "what can this device do": every host-side launcher asks here
// instead of calling cudaDeviceGetAttribute or testing __CUDA_ARCH__ itself.
// Capabilities are queried once per device and cached.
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
  int sm_count = 0;               // streaming multiprocessors
  size_t max_smem_optin = 0;      // max dynamic shared memory per block (opt-in)
};

inline constexpr int kMaxCapsDevices = 16;

// Cached capabilities of `device`. Returns an all-zero (`valid == false`)
// entry when the device index is out of range or the query fails.
inline const DeviceCaps& device_caps(int device) {
  static std::mutex mu;
  static std::array<DeviceCaps, kMaxCapsDevices> table{};
  static const DeviceCaps invalid{};
  if (device < 0 || device >= kMaxCapsDevices) return invalid;
  std::lock_guard<std::mutex> lock(mu);
  DeviceCaps& caps = table[static_cast<size_t>(device)];
  if (!caps.valid) {
    int major = 0, minor = 0, smem = 0, sm_count = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                               device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor,
                               device) != cudaSuccess ||
        cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                               device) != cudaSuccess ||
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                               device) != cudaSuccess) {
      return invalid;
    }
    caps.sm = major * 10 + minor;
    caps.max_smem_optin = static_cast<size_t>(smem);
    caps.sm_count = sm_count;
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
