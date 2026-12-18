// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: GLM latent MLA attention over the
// per-64-group INT8 latent cache (host entry: the tensor-core kernels of
// `mla_latent_int8_tc*` for batches, the INT8 variant of the scalar attention
// in `mla_attn_scalar.cuh` for a single token). Zero getenv, lmem == 0.

#include "../common/device_caps.hpp"
#include "mla_attn_scalar.cuh"
#include "mla_common.cuh"
#include "mla_latent_int8_tc.cuh"

namespace {

// From this many tokens on the tensor-core kernel (one CTA per token and 16 heads, on Volta
// up to two groups of heads) is at least as fast as the scalar kernel with its split-K
// decode path (bench_mla_latent_tc, 64 heads, top-k 2051: equal on V100 at two tokens,
// faster on Turing; one token stays faster on the split-K path).
constexpr int32_t kTcMinTokens = 2;

// The tensor-core kernel of the device the launch runs on (the current device, which the guard of
// the caller has bound): the Turing kernel where the device has one, else the Volta kernel.
OnecatStatus launch_tensor_core(const OnecatMlaLatentInt8Desc& desc,
                                cudaStream_t stream) {
  int dev = 0;
  const OnecatStatus st = onecat::detail::check_cuda(
      cudaGetDevice(&dev), "onecat_attn_mla_latent_int8");
  if (st != ONECAT_OK) return st;
  const onecat::sm70::DeviceCaps& caps = onecat::sm70::device_caps(dev);
  if (!caps.valid) {
    onecat::detail::set_last_error(
        "onecat_attn_mla_latent_int8: device capabilities unavailable");
    return ONECAT_ERR_CUDA;
  }
  const onecat::mla_detail::MlaLatentTcArgs args =
      onecat::mla_detail::make_latent_tc_args(desc);
  return onecat::sm70::kernel_arch(caps) == onecat::sm70::KernelArch::kSm75
             ? onecat::sm75::mla_latent_int8_tc_launch(args, dev, stream)
             : onecat::mla_detail::mla_latent_int8_tc_launch(args, dev, stream);
}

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
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->num_tokens >= kTcMinTokens) {
    return launch_tensor_core(*desc, cu_stream);
  }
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
  return v41_mla_scalar_launch<true>(launch, cu_stream);
}

}  // namespace

extern "C" {

OnecatStatus onecat_attn_mla_latent_int8(OnecatSession sess,
                                         const OnecatMlaLatentInt8Desc* desc,
                                         OnecatStream stream) {
  return v41_mla_latent_int8_dispatch(sess, desc, stream);
}

}  // extern "C"
