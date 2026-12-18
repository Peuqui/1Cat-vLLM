// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) KDA chunk recurrence (mma.m16n8k8), launched by onecat_kda_chunk_prefill_forward on
// devices whose kernel_arch is kSm75. Arguments are validated by the caller.
#pragma once

#include "kda_chunk_recurrent_common.cuh"

namespace onecat::sm75 {

OnecatStatus kda_chunk_recurrence_launch(const onecat::kda_chunk::RecurrentArgs& args, cudaStream_t stream,
                                         int device);

}  // namespace onecat::sm75
