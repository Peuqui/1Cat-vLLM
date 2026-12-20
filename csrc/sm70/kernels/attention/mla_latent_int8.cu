// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: latent MLA attention over the
// per-64-group INT8 latent cache (host entry; the kernel is the INT8 variant of
// the scalar attention in `mla_attn_scalar.cuh`). Zero getenv, lmem == 0.

#include "kernels/attention/mla_attn_scalar.cuh"
#include "kernels/attention/mla_common.cuh"

namespace {

OnecatStatus v41_mla_latent_int8_dispatch(OnecatSession sess,
                                          const OnecatMlaLatentInt8Desc* desc,
                                          OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_attn_mla_latent_int8: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) {
    return ONECAT_OK;
  }
  if (!desc->q_fp16 || !desc->comp_cache_i8 || !desc->comp_scales_fp32 ||
      !desc->topk_indices || !desc->block_table || !desc->token_to_seq ||
      !desc->positions || !desc->out_fp16 || desc->num_q_heads <= 0 ||
      desc->head_dim != 512 || desc->max_blocks_per_seq <= 0 ||
      desc->block_size <= 0 || desc->topk <= 0) {
    onecat::detail::set_last_error("onecat_attn_mla_latent_int8: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int target_dev = (sess != nullptr)
                             ? onecat::detail::unwrap_device(sess)
                             : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_attn_mla_latent_int8");
  }
  // Latent attention: every position is a top-k entry (ratio 1), no window.
  const ScalarAttnLaunch launch{static_cast<const __half*>(desc->q_fp16),
                                nullptr,
                                desc->comp_cache_i8,
                                desc->comp_scales_fp32,
                                desc->block_table,
                                desc->token_to_seq,
                                desc->positions,
                                desc->topk_indices,
                                nullptr,
                                static_cast<__half*>(desc->out_fp16),
                                desc->workspace,
                                desc->workspace_bytes,
                                desc->num_tokens,
                                desc->num_q_heads,
                                desc->max_blocks_per_seq,
                                desc->block_size,
                                1,
                                0,
                                desc->topk,
                                desc->softmax_scale};
  return v41_mla_scalar_launch<true>(launch,
                                     onecat::detail::unwrap_stream(stream));
}

}  // namespace

extern "C" {

OnecatStatus onecat_attn_mla_latent_int8(OnecatSession sess,
                                         const OnecatMlaLatentInt8Desc* desc,
                                         OnecatStream stream) {
  return v41_mla_latent_int8_dispatch(sess, desc, stream);
}

}  // extern "C"
