// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 SSM: KDA chunk recurrence, the part that does not depend on the tensor-core shape.
//
// The recurrence over the 64-token chunks of one (head, V slice) is one algorithm for Volta
// (mma.m8n8k4, kda_chunk_prefill.cu) and Turing (mma.m16n8k8, kda_chunk_recurrent_sm75.cu). This header
// holds everything the two share: constants, the kernel arguments, the register prefetch of the next
// chunk, the staging of the operand tiles and the chunk loop with its four barriers. An architecture
// supplies a policy `P` with exactly the parts that touch the MMA fragment layouts:
//   P::Smem    shared-memory layout (s_a, s_b, s_ap, s_v, s_decay, warp_max are read here; the tiles of
//              the products have the padding their ldmatrix / fragment loads need)
//   P::kStaggerPrefetch  whether the prefetch of the next chunk is issued in two groups (see the chunk loop)
//   P::stage_v  stores V of the CTA's 32 columns (token row tid >> 2, 8 halves at (tid & 3) * 8) into s_v
//   P::Lane    per-thread fragment coordinates
//   P::Scales  dynamic FP16 scales of the state, P::State the register state and its transfers,
//   P::u_step / vd_step / o_step / update the four products, P::emit_output the FP32 output.
//
// Algebra of one chunk with the state H [K = 128][V slice] (K rows live in registers):
//   u  = V - K~ H_old                (K~ = k 2^G: the decay of every channel up to the token)
//   vd = A_bar u
//   O  = Q~ H_old + P vd             (Q~ = q 2^G, P = Aqk)
//   H  = diag_K(2^G_last) H_old + Kg^T vd      (Kg = k 2^(G_last - G))
// H_old goes to the tensor cores as FP16 with a dynamic scale per 8 V columns (slice_q_scale).
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups. lmem == 0.
#pragma once

#include "../common/device_caps.hpp"
#include "../common/sm70_common.cuh"
#include "chunk_wy_common.cuh"

#include <cuda_fp16.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace onecat::kda_chunk {

constexpr int kHeadDim = 128;
constexpr int kChunk = 64;

// Index of a chunk in the per-chunk sections of the workspace (g_cum), formed by the prep kernel and by the
// recurrence without a search: `left` is the first token of the chunk (global, within the call) and `seq` its
// sequence. floor(left / 64) + seq is injective over all chunks of a call:
//   - inside a sequence the chunks start 64 tokens apart, so floor(left / 64) rises by exactly 1;
//   - from the last chunk of a sequence (first token left_last) to a chunk of a later sequence s' > s, whose
//     first token is at least left_last + 1, floor(left / 64) does not fall and seq rises by at least 1.
// So the index rises strictly in chunk order. The largest one is floor((T - 1) / 64) + num_seqs - 1 (the last
// chunk starts at most at token T - 1, its sequence is at most num_seqs - 1), so chunk_capacity() entries
// hold them all and also bound the number of chunks; empty sequences only leave holes. Skipped sequences
// keep their entries unwritten. A call of a single sequence has exactly ceil(T / 64) chunks and no surplus.
__host__ __device__ constexpr int64_t chunk_index(int64_t left, int64_t seq) {
  return left / kChunk + seq;
}

// Requires num_tokens >= 1 and num_seqs >= 1.
__host__ __device__ constexpr int64_t chunk_capacity(int64_t num_tokens, int64_t num_seqs) {
  return (num_tokens + kChunk - 1) / kChunk + num_seqs - 1;
}

constexpr int kRecThreads = 256;
constexpr int kRecBv = 32;  // V columns of one CTA
constexpr int kRecCtasPerHead = kHeadDim / kRecBv;

// Everything the recurrence kernel reads: the FP16 operand tiles of P2b in the workspace, V from the
// qkv rows, the state slots and the sequence table.
struct RecurrentArgs {
  const __half* qkv;
  const __half* a_bar;
  const __half* p_mat;
  const __half* k_tilde;
  const __half* q_tilde;
  const __half* k_gate;
  const float* g_cum;  // [chunk_capacity][H][128], see chunk_index
  float* ssm_state;
  float* output;
  const int32_t* state_slots;
  const int32_t* query_start_loc;
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t num_heads;
  int64_t qkv_row_stride;
};

inline dim3 recurrent_grid(const RecurrentArgs& args) {
  return dim3(static_cast<unsigned int>(args.num_heads * kRecCtasPerHead),
              static_cast<unsigned int>(args.num_seqs));
}

// Opts a recurrence kernel into its dynamic shared memory once per device. The limit is that of the
// device the stream runs on: Turing offers 64 KiB per block, Volta 96 KiB. One instance per kernel.
class DynamicSmemOptIn {
 public:
  OnecatStatus ensure(const void* kernel, size_t bytes, int device) {
    // Devices past 31 have no bit and set the attribute on every call.
    const uint32_t bit = (device >= 0 && device < 32) ? (1u << device) : 0u;
    if (bit != 0u && (done_mask_.load(std::memory_order_acquire) & bit) != 0u) {
      return ONECAT_OK;
    }
    if (onecat::sm70::device_caps(device).max_smem_optin < bytes) {
      onecat::detail::set_last_error(
          "onecat_kda_chunk_prefill_forward: the device offers less dynamic shared memory per block than the recurrence needs");
      return ONECAT_ERR_UNSUPPORTED;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (bit == 0u || (done_mask_.load(std::memory_order_relaxed) & bit) == 0u) {
      OnecatStatus st = onecat::detail::check_cuda(
          cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)),
          "onecat_kda_chunk_prefill_forward");
      if (st != ONECAT_OK) {
        return st;
      }
      done_mask_.fetch_or(bit, std::memory_order_release);
    }
    return ONECAT_OK;
  }

 private:
  std::mutex mutex_;
  std::atomic<uint32_t> done_mask_{0u};
};

// Register prefetch of the next chunk (explicit members, no dynamic indexing: lmem == 0). Rows past the
// chunk are zero, never the NaN pattern of an unwritten workspace.
struct ChunkPrefetch {
  uint4 kt[4], qt[4], kg[4];  // K~, Q~, Kg: 4 x 16 bytes per thread of the 64 x 128 tiles
  uint4 av[2];                // A_bar rows
  uint4 vv = make_uint4(0u, 0u, 0u, 0u);  // V of this CTA's 32 columns
  float glast = 0.0f;         // g_cum of the last row of the chunk, one channel per thread < 128

  // The 16 loads of a chunk come in two groups so that a loop can issue them apart from each other: a
  // burst of all of them at once fills the load queue of the SM (lg_throttle) before the first of them has
  // returned. The groups must be issued in order; together they are the whole prefetch.
  __device__ __forceinline__ void load_gate_and_k_tilde_q_tilde(const RecurrentArgs& a, int32_t head, int32_t seq,
                                                                int32_t chunk_tok, int32_t chunk_valid) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int64_t head_base = static_cast<int64_t>(head) * a.num_tokens + chunk_tok;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    if (tid < kHeadDim) {
      glast = __ldg(a.g_cum + (chunk_index(chunk_tok, seq) * a.num_heads + head) * kHeadDim + tid);
    }
#pragma unroll
    for (int32_t slot_i = 0; slot_i < 4; ++slot_i) {
      const int32_t idx = tid + slot_i * kRecThreads;
      const int32_t r = idx >> 4, c8 = (idx & 15) * 8;
      if (r < chunk_valid) {
        const int64_t off = (head_base + r) * kHeadDim + c8;
        kt[slot_i] = __ldg(reinterpret_cast<const uint4*>(a.k_tilde + off));
        qt[slot_i] = __ldg(reinterpret_cast<const uint4*>(a.q_tilde + off));
      } else {
        kt[slot_i] = qt[slot_i] = zero4;
      }
    }
  }

  __device__ __forceinline__ void load_k_gate_a_bar_v(const RecurrentArgs& a, int32_t head, int32_t col_start,
                                                      int32_t chunk_tok, int32_t chunk_valid) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int64_t head_base = static_cast<int64_t>(head) * a.num_tokens + chunk_tok;
    const int64_t hd = static_cast<int64_t>(a.num_heads) * kHeadDim;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int32_t slot_i = 0; slot_i < 4; ++slot_i) {
      const int32_t idx = tid + slot_i * kRecThreads;
      const int32_t r = idx >> 4, c8 = (idx & 15) * 8;
      kg[slot_i] = (r < chunk_valid) ? __ldg(reinterpret_cast<const uint4*>(a.k_gate + (head_base + r) * kHeadDim + c8))
                                     : zero4;
    }
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
      const int32_t r = (tid + i * kRecThreads) >> 3, c = ((tid + i * kRecThreads) & 7) * 8;
      av[i] = (r < chunk_valid) ? __ldg(reinterpret_cast<const uint4*>(a.a_bar + (head_base + r) * kChunk + c))
                                : zero4;
    }
    const int32_t vr = tid >> 2, vc8 = (tid & 3) * 8;
    vv = (vr < chunk_valid)
             ? __ldg(reinterpret_cast<const uint4*>(a.qkv + (chunk_tok + vr) * a.qkv_row_stride + 2 * hd +
                                                    head * kHeadDim + col_start + vc8))
             : zero4;
  }

  __device__ __forceinline__ void load(const RecurrentArgs& a, int32_t head, int32_t col_start, int32_t seq,
                                       int32_t chunk_tok, int32_t chunk_valid) {
    load_gate_and_k_tilde_q_tilde(a, head, seq, chunk_tok, chunk_valid);
    load_k_gate_a_bar_v(a, head, col_start, chunk_tok, chunk_valid);
  }
};

// One 64 x 128 tile (136 halves per padded row) from the four vectors per thread.
__device__ __forceinline__ void stage_tile(__half (*dst)[136], const uint4 (&v)[4]) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
#pragma unroll
  for (int32_t slot_i = 0; slot_i < 4; ++slot_i) {
    const int32_t idx = tid + slot_i * kRecThreads;
    *reinterpret_cast<uint4*>(&dst[idx >> 4][(idx & 15) * 8]) = v[slot_i];
  }
}

// A 64 x 64 tile (A_bar, then P) from two vectors per thread.
template <int kStride>
__device__ __forceinline__ void stage_square(__half (*dst)[kStride], const uint4 (&v)[2]) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  *reinterpret_cast<uint4*>(&dst[tid >> 3][(tid & 7) * 8]) = v[0];
  *reinterpret_cast<uint4*>(&dst[(tid + kRecThreads) >> 3][((tid + kRecThreads) & 7) * 8]) = v[1];
}

__device__ __forceinline__ half2 clamp_to_half2(float a, float b) {
  return __floats2half2_rn(fminf(fmaxf(a, -65504.0f), 65504.0f), fminf(fmaxf(b, -65504.0f), 65504.0f));
}

// The chunk loop of one CTA (one head, 32 V columns, one sequence). Schedule: 4 CTAs per head, 256
// threads, one CTA per SM; `s_a` holds K~ for the u product and is overwritten by Q~ after it.
template <class P>
__device__ __forceinline__ void run_recurrence(const RecurrentArgs& a, typename P::Smem& sm) {
  const int32_t head = blockIdx.x / kRecCtasPerHead;
  const int32_t col_start = (blockIdx.x % kRecCtasPerHead) * kRecBv;
  const int32_t seq = blockIdx.y;
  const int32_t bos = __ldg(a.query_start_loc + seq);
  const int32_t eos = __ldg(a.query_start_loc + seq + 1);
  const int32_t seq_len = eos - bos;
  const int32_t slot = __ldg(a.state_slots + seq);
  if (seq_len <= 0 || slot < 0) {
    return;  // a skipped sequence leaves output and state untouched (as kda_recurrent.cu)
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const typename P::Lane lane_ids;
  float* st_head = a.ssm_state + (static_cast<int64_t>(slot) * a.num_heads + head) *
                                     (static_cast<int64_t>(kHeadDim) * kHeadDim);
  typename P::State state;
  state.load(st_head, col_start, lane_ids);
  state.publish_max(sm, lane_ids);

  ChunkPrefetch pre;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  pre.load(a, head, col_start, seq, bos, min(kChunk, seq_len));
  __syncthreads();  // warp_max of chunk 0 is visible

  const int32_t num_iters = (seq_len + kChunk - 1) / kChunk;
  for (int32_t i_s = 0; i_s < num_iters; ++i_s) {
    const int32_t left = bos + i_s * kChunk;
    const int32_t valid_len = min(kChunk, eos - left);
    const int64_t head_tok_base = static_cast<int64_t>(head) * a.num_tokens + left;

    typename P::Scales scales;
    scales.compute(sm.warp_max, lane_ids);

    // 1. Stage K~, Kg, A_bar, V, 2^G_last and the scaled H_old behind ONE barrier.
    if (tid < kHeadDim) {
      sm.s_decay[tid] = exp2f(pre.glast);
    }
    stage_tile(sm.s_a, pre.kt);
    stage_tile(sm.s_b, pre.kg);
    stage_square(sm.s_ap, pre.av);
    P::stage_v(sm, tid, pre.vv);
    if (scales.has_h) {
      state.stage_half(sm, scales, lane_ids);
    }
    __syncthreads();  // barrier 1

    // 2. u = V - K~ H_old, while P is fetched.
    uint4 p_pre[2] = {zero4, zero4};
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
      const int32_t pr = (tid + i * kRecThreads) >> 3, pc = ((tid + i * kRecThreads) & 7) * 8;
      if (pr < valid_len) {
        p_pre[i] = __ldg(reinterpret_cast<const uint4*>(a.p_mat + (head_tok_base + pr) * kChunk + pc));
      }
    }
    if (scales.has_h) {
      P::u_step(sm, scales, lane_ids);
      __syncthreads();  // barrier 2 (CTA-uniform): every warp is done with K~ and u is complete
    }

    // 3. vd = A_bar u, then vd -> s_vd, P -> s_ap and Q~ -> s_a (K~ is dead).
    const typename P::VdAcc vd = P::vd_step(sm, lane_ids);
    __syncthreads();  // A_bar and u are consumed before P overwrites s_ap
    P::vd_store(sm, vd, lane_ids);
    stage_square(sm.s_ap, p_pre);
    stage_tile(sm.s_a, pre.qt);
    __syncthreads();  // barrier 3

    // The global loads of chunk i + 1 overlap the tensor-core work of step 4. A policy whose output product
    // is long (Volta m8n8k4) issues them in two groups, the second one behind that product, so that the load
    // queue is not filled by all 16 loads at once; a policy with a short product (Turing) issues them all
    // before it, because a delayed second group has less time to land.
    const bool has_next = i_s + 1 < num_iters;
    const int32_t next_left = left + kChunk;
    const int32_t next_valid = min(kChunk, eos - next_left);
    if (has_next) {
      pre.load_gate_and_k_tilde_q_tilde(a, head, seq, next_left, next_valid);
      if (!P::kStaggerPrefetch) {
        pre.load_k_gate_a_bar_v(a, head, col_start, next_left, next_valid);
      }
    }

    // 4. O -> FP32 output [token][head][128], then H = diag(2^G_last) H_old + Kg^T vd.
    const typename P::OAcc o = P::o_step(sm, scales, lane_ids);
    if (has_next && P::kStaggerPrefetch) {
      pre.load_k_gate_a_bar_v(a, head, col_start, next_left, next_valid);
    }
    P::emit_output(o, a.output, a.num_heads, head, col_start, left, valid_len, lane_ids);
    state.decay_rows(sm, lane_ids);
    P::update_state(sm, state, lane_ids);
    if (i_s + 1 < num_iters) {
      state.publish_max(sm, lane_ids);
      __syncthreads();  // barrier 4: the next chunk overwrites the tiles
    }
  }

  // The final FP32 state goes back to HBM once.
  state.store(st_head, col_start, lane_ids);
}

}  // namespace onecat::kda_chunk
