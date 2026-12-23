// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) KDA chunk recurrence (mma.m16n8k8), the recurrence onecat_kda_chunk_prefill_forward of
// lib1cat_sm75.so launches. Arguments are validated by the caller.
#pragma once

#include "kernels/ssm/kda_chunk_recurrent_common.cuh"

namespace onecat::sm75 {

OnecatStatus launch_recurrence(const onecat::kda_chunk::RecurrentArgs& args, dim3 grid, cudaStream_t stream,
                               int device);

}  // namespace onecat::sm75
