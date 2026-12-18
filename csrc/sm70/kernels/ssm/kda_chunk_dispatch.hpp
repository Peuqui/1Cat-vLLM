// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 SSM: which KDA chunk recurrence kernel a device runs.
//
// One host-side answer for the launcher and for the test that must prove the Turing kernel is hit:
// the architecture of the device the stream runs on decides, Volta runs the m8n8k4 kernel
// (kda_chunk_prefill.cu), Turing the m16n8k8 kernel (kda_chunk_recurrent_sm75.cu). No fallback.
#pragma once

#include "../common/device_caps.hpp"

namespace onecat::kda_chunk {

inline onecat::sm70::KernelArch recurrence_arch(int device) {
  return onecat::sm70::kernel_arch(onecat::sm70::device_caps(device));
}

}  // namespace onecat::kda_chunk
