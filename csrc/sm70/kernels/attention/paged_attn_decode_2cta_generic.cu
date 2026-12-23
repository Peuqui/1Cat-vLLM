// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GQA decode/verify for a head_dim other than 256 (FP16 / INT8 / FP8 KV), the
// fallback of launch_paged_gqa_decode_2cta. lmem == 0.

#include "paged_attn_common.cuh"

namespace {

// Generic runtime-head_dim fallback for non-256 GQA decode/verify calls
// routed through launch_paged_gqa_decode_2cta (zero lmem, arbitrary head_dim).
template <OnecatKvCodec kCodec>
__global__ __launch_bounds__(128, 4) void
flash_v100_paged_gqa_decode_generic_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache,
    const void* __restrict__ v_cache, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc, __half* __restrict__ output,
    const __half* __restrict__ gate, int32_t num_seqs,
    int32_t max_blocks_per_seq, int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim, int32_t block_size, int32_t sliding_window,
    float softmax_scale, bool is_causal) {
  extern __shared__ float smem_dyn[];
  float* s_q = smem_dyn;
  float* s_o = smem_dyn + head_dim;
  __shared__ float s_warp[4];

  const int32_t tok = static_cast<int32_t>(blockIdx.x), q_head = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int32_t seq = find_seq_for_token(tok, query_start_loc, num_seqs);
  const int32_t seq_len = __ldg(seq_lens + seq), q_start = __ldg(query_start_loc + seq);
  const int32_t q_len = __ldg(query_start_loc + seq + 1) - q_start;
  const int32_t q_pos = (seq_len - q_len) + (tok - q_start);
  const int32_t kv_lo = (sliding_window > 0) ? max(0, q_pos - sliding_window + 1) : 0;
  int32_t kv_hi = is_causal ? min(seq_len, q_pos + 1)
                            : ((sliding_window > 0) ? min(seq_len, q_pos + sliding_window) : seq_len);
  const int32_t kv_head = q_head / (num_q_heads / num_kv_heads);
  const int64_t q_base = (static_cast<int64_t>(tok) * num_q_heads + q_head) * head_dim;
  for (int32_t d = tid; d < head_dim; d += 128) {
    s_q[d] = __half2float(__ldg(q + q_base + d));
    s_o[d] = 0.0f;
  }
  __syncthreads();

  auto load_elem = [](const void* cache, int64_t off, float sc) -> float {
    if constexpr (kCodec == ONECAT_KV_FP16) {
      return __half2float(__ldg(static_cast<const __half*>(cache) + off));
    } else if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
      return static_cast<float>(__ldg(static_cast<const int8_t*>(cache) + off)) * sc;
    } else {
      return fp8_e4m3fn_to_f32(__ldg(static_cast<const uint8_t*>(cache) + off)) * sc;
    }
  };
  const int32_t* seq_bt = block_table + static_cast<int64_t>(seq) * max_blocks_per_seq;
  float m_val = -FLT_MAX, l_val = 0.0f;
  for (int32_t kv_idx = kv_lo; kv_idx < kv_hi; ++kv_idx) {
    const int32_t logical_blk = kv_idx / block_size, blk_off = kv_idx - logical_blk * block_size;
    const int32_t phys_blk = (logical_blk >= 0 && logical_blk < max_blocks_per_seq)
                                 ? __ldg(seq_bt + logical_blk) : -1;
    if (phys_blk < 0) continue;
    const int64_t slot_h = (static_cast<int64_t>(phys_blk) * block_size + blk_off) * num_kv_heads + kv_head;
    const int64_t base_off = slot_h * head_dim;
    const float k_sc = (kCodec == ONECAT_KV_FP16) ? 1.0f : __ldg(k_scales + slot_h);
    const float v_sc = (kCodec == ONECAT_KV_FP16) ? 1.0f : __ldg(v_scales + slot_h);
    float partial = 0.0f;
    for (int32_t d = tid; d < head_dim; d += 128) {
      partial = fmaf(s_q[d], load_elem(k_cache, base_off + d, k_sc), partial);
    }
    partial = warp_reduce_sum(partial);
    if (lane == 0) s_warp[warp] = partial;
    __syncthreads();
    const float score = (s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3]) * softmax_scale;
    const float m_new = fmaxf(m_val, score);
    const float alpha = (l_val > 0.0f) ? __expf(m_val - m_new) : 0.0f;
    const float p = __expf(score - m_new);
    l_val = l_val * alpha + p;
    m_val = m_new;
    for (int32_t d = tid; d < head_dim; d += 128) {
      s_o[d] = fmaf(p, load_elem(v_cache, base_off + d, v_sc), s_o[d] * alpha);
    }
    __syncthreads();
  }

  const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  __half* out_ptr = output + q_base;
  const __half* gate_ptr = (gate != nullptr) ? (gate + q_base) : nullptr;
  for (int32_t d = tid; d < head_dim; d += 128) {
    float v = s_o[d] * inv_l;
    if (gate_ptr != nullptr) {
      const float g = __half2float(__ldg(gate_ptr + d));
      v *= 1.0f / (1.0f + __expf(-g));
    }
    out_ptr[d] = __float2half_rn(v);
  }
}

}  // namespace

namespace onecat::paged_attn_detail {

template <OnecatKvCodec kCodec>
OnecatStatus launch_paged_gqa_decode_generic(const OnecatPagedAttnDesc* desc,
                                             const __half* gate,
                                             cudaStream_t stream) {
  const dim3 ggrid(static_cast<unsigned int>(desc->num_tokens),
                   static_cast<unsigned int>(desc->num_q_heads));
  const size_t smem_bytes =
      static_cast<size_t>(desc->head_dim) * 2u * sizeof(float);
  flash_v100_paged_gqa_decode_generic_kernel<kCodec>
      <<<ggrid, 128, smem_bytes, stream>>>(
          static_cast<const __half*>(desc->q), desc->k_cache, desc->v_cache,
          static_cast<const float*>(desc->k_scales),
          static_cast<const float*>(desc->v_scales), desc->block_table,
          desc->seq_lens, desc->query_start_loc,
          static_cast<__half*>(desc->output), gate, desc->num_seqs,
          desc->max_blocks_per_seq, desc->num_q_heads, desc->num_kv_heads,
          desc->head_dim, desc->block_size, desc->sliding_window,
          desc->softmax_scale, desc->is_causal);
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_paged_attention(gqa_decode_generic)");
}

template OnecatStatus launch_paged_gqa_decode_generic<ONECAT_KV_FP16>(
    const OnecatPagedAttnDesc*, const __half*, cudaStream_t);
template OnecatStatus launch_paged_gqa_decode_generic<ONECAT_KV_INT8_PER_TOKEN_HEAD>(
    const OnecatPagedAttnDesc*, const __half*, cudaStream_t);
template OnecatStatus launch_paged_gqa_decode_generic<ONECAT_KV_FP8_E4M3>(
    const OnecatPagedAttnDesc*, const __half*, cudaStream_t);

}  // namespace onecat::paged_attn_detail
