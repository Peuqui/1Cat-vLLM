// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) NVFP4 MoE prefill: W13 + SwiGLU/GeGLU and W2 grouped GEMMs.
//
// Kernels and main loop are the shared Turing prefill core
// (moe_prefill_sm75_core.cuh); the NVFP4 weight and scaling policies live in
// moe_nvfp4_src_sm75.cuh (shared with the skinny kernels).
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "skinny_moe_nvfp4_prefill_sm75.h"

#include "moe_nvfp4_src_sm75.cuh"

namespace onecat::sm75 {
namespace {

using onecat::sm70::check_kernel_launch;
using namespace pf;

template <bool IsGeglu, class Src>
OnecatStatus launch_w13(const OnecatMoeNvfp4GroupedDesc& d, half* act_sorted,
                        const int32_t* sorted_tok, const MoeTileSchedule& plan,
                        cudaStream_t stream) {
  const int half_tiles = d.intermediate_size >> 5;
  const int n_y = (half_tiles + kTilesPerCta - 1) / kTilesPerCta;
  const dim3 grid(static_cast<unsigned>(plan.max_tiles) *
                  static_cast<unsigned>(n_y));
  w13_act_kernel<Src, Nvfp4Act<IsGeglu>>
      <<<grid, kThreads, 0, stream>>>(
          WeightArgs{static_cast<const uint8_t*>(d.w13_codes),
                     static_cast<const uint8_t*>(d.w13_scales)},
          Nvfp4Act<IsGeglu>{d.w13_gscales, d.w13_global_scale_host,
                            d.swiglu_limit},
          static_cast<const half*>(d.hidden_states), act_sorted, sorted_tok,
          plan.tile_exp, plan.tile_start, plan.tile_count, plan.num_tiles,
          2 * d.intermediate_size, d.hidden_size);
  return check_kernel_launch("nvfp4_prefill_w13_act_kernel(sm75)");
}

template <class Src>
OnecatStatus launch_w2(const OnecatMoeNvfp4GroupedDesc& d, const half* act_sorted,
                       half* y_slots, const MoeTileSchedule& plan,
                       int n_blk_base, int y_stride, cudaStream_t stream) {
  const int slices = (y_stride + 127) >> 7;
  const dim3 grid(static_cast<unsigned>(plan.max_tiles) *
                  static_cast<unsigned>(slices));
  w2_kernel<Src, Nvfp4Epi><<<grid, kThreads, 0, stream>>>(
      WeightArgs{static_cast<const uint8_t*>(d.w2_codes),
                 static_cast<const uint8_t*>(d.w2_scales)},
      Nvfp4Epi{d.w2_gscales, d.w2_global_scale_host, d.per_expert_scale},
      act_sorted, y_slots, plan.tile_exp, plan.tile_start, plan.tile_count,
      plan.num_tiles, d.hidden_size, d.intermediate_size, n_blk_base, y_stride);
  return check_kernel_launch("nvfp4_prefill_w2_kernel(sm75)");
}

}  // namespace

OnecatStatus moe_nvfp4_prefill_w13_act(const OnecatMoeNvfp4GroupedDesc& d,
                                       half* act_sorted,
                                       const int32_t* sorted_tok,
                                       const MoeTileSchedule& plan,
                                       cudaStream_t stream) {
  const bool geglu = d.activation == ONECAT_MOE_ACT_GEGLU;
  if (d.scale_format == ONECAT_NVFP4_SCALES_S6_PLANES) {
    return geglu ? launch_w13<true, Nvfp4PlanesSrc>(d, act_sorted, sorted_tok,
                                                    plan, stream)
                 : launch_w13<false, Nvfp4PlanesSrc>(d, act_sorted, sorted_tok,
                                                     plan, stream);
  }
  return geglu ? launch_w13<true, Nvfp4Src>(d, act_sorted, sorted_tok, plan,
                                            stream)
               : launch_w13<false, Nvfp4Src>(d, act_sorted, sorted_tok, plan,
                                             stream);
}

OnecatStatus moe_nvfp4_prefill_w2(const OnecatMoeNvfp4GroupedDesc& d,
                                  const half* act_sorted, half* y_slots,
                                  const MoeTileSchedule& plan, int n_blk_base,
                                  int y_stride, cudaStream_t stream) {
  return d.scale_format == ONECAT_NVFP4_SCALES_S6_PLANES
             ? launch_w2<Nvfp4PlanesSrc>(d, act_sorted, y_slots, plan,
                                         n_blk_base, y_stride, stream)
             : launch_w2<Nvfp4Src>(d, act_sorted, y_slots, plan, n_blk_base,
                                   y_stride, stream);
}

}  // namespace onecat::sm75
