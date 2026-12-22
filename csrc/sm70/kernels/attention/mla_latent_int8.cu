// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 Attention: latent MLA attention over the
// per-64-group INT8 latent cache (host entry: the tensor-core kernel of the
// library's architecture in `mla_latent_int8_tc*` for batches, the INT8 variant
// of the scalar attention in `mla_attn_scalar.cuh` while its split-K launch is
// the faster one, `scalar_is_faster`). Zero getenv, lmem == 0.

#include "kernels/attention/mla_attn_scalar.cuh"
#include "kernels/attention/mla_common.cuh"
#include "kernels/attention/mla_latent_int8_tc.cuh"

namespace {

// Vector width of the tensor-core kernels' loads of the cache rows and (Turing) of q; the scalar
// kernel loads 8 and 4 bytes. A call with one of the two pointers off that grid stays on it.
constexpr uintptr_t kTcLoadBytes = 16;

bool tc_aligned(const OnecatMlaLatentInt8Desc& desc) {
  return ((reinterpret_cast<uintptr_t>(desc.q_fp16) |
           reinterpret_cast<uintptr_t>(desc.comp_cache_i8)) % kTcLoadBytes) == 0;
}

// CTAs per SM of the scalar split-K launch up to which the scalar kernel is the faster one. The
// launch cuts every token's key list into parts for one CTA of 8 heads each: with kScalarSplits
// parts (3 to 8 tokens) it is faster up to one CTA per SM, with the finer split of one and two
// tokens (half as long a part) up to three; the next CTA costs it more than the tensor-core
// kernel takes. Measured in tests/bench_mla_latent_tc.cu, tables "the entry's switch" (8 to 96
// heads, 1 to 8 tokens) and "one and two tokens at the edge", on 80 and 72 SMs.
constexpr int64_t kScalarFasterCtasPerSm = 1;
constexpr int64_t kScalarFasterCtasPerSmFine = 3;

// Where the scalar launch does not split (more than kScalarSplitMaxTokens tokens, no workspace)
// the tensor-core kernel is the faster one throughout (table "the scalar kernel without split-K").
bool scalar_is_faster(const ScalarAttnLaunch& launch, int32_t sm_count) {
  const int32_t splits = v41_mla_scalar_splits(launch);
  if (splits == 1) {
    return false;
  }
  const int64_t head_groups = (launch.num_q_heads + kScalarCtaHeads - 1) / kScalarCtaHeads;
  const int64_t ctas_per_sm =
      splits > kScalarSplits ? kScalarFasterCtasPerSmFine : kScalarFasterCtasPerSm;
  return launch.num_tokens * head_groups * splits <= ctas_per_sm * sm_count;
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
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  // The guard above made the launch device current.
  int dev = 0;
  OnecatStatus st = onecat::detail::check_cuda(cudaGetDevice(&dev),
                                               "onecat_attn_mla_latent_int8");
  if (st != ONECAT_OK) return st;
  int32_t sm_count = 0;
  st = onecat::detail::device_sm_count(dev, &sm_count);
  if (st != ONECAT_OK) return st;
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
  if (tc_aligned(*desc) && !scalar_is_faster(launch, sm_count)) {
    return onecat::mla_detail::mla_latent_int8_tc_launch(
        onecat::mla_detail::make_latent_tc_args(*desc), dev, cu_stream);
  }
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
