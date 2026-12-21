// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: Turing (sm_75) INT8 MLA indexer scorer, launchers.
// Same descriptor, grids, score layout and `out_blk_max_fp16` as the Volta kernels in
// `mla_indexer_v4.cu` (`mla_index_score_int8_mode_{a,b}_kernel`); implemented with mma.m16n8k8
// instead of mma.m8n8k4 (HMMA.884), which is slow on sm_75. `onecat_attn_mla_index_score_int8_dcp`
// calls them in the Turing library after validating the descriptor and (Mode A) compacting the
// owned blocks.
#pragma once

#include "onecat/ops_attention_mla.h"
#include "onecat/types.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace onecat::sm75 {

// Mode A: `grid` and `t_tile` are the ones the Volta launcher computes (128-key column tiles,
// `t_tile` rows per CTA row); 128 threads per CTA.
OnecatStatus mla_index_score_mode_a_launch(const OnecatMlaIndexInt8Desc& desc, dim3 grid,
                                           int32_t t_tile, cudaStream_t stream);

// Mode B: `grid` is the one of the Volta launcher (candidate-block slices x rows); 256 threads
// per CTA.
OnecatStatus mla_index_score_mode_b_launch(const OnecatMlaIndexInt8Desc& desc, dim3 grid,
                                           cudaStream_t stream);

}  // namespace onecat::sm75
