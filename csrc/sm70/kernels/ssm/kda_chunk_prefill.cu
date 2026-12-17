// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 SSM: KDA chunked prefill (WY form, chunk 64).
//
// Same maths as kda_recurrent.cu, evaluated per chunk of 64 tokens instead of token by token. The
// stages are built one after the other; this file holds the prep stage P1 (gate cumsum, beta, L2
// normalisation), P2a (intra-chunk matrices A and Aqk), P2b (inversion, A_bar, P and the FP16 tiles of
// the recurrence) and the launcher. The recurrence is not there yet, so the forward reports
// ONECAT_ERR_UNSUPPORTED after P2b instead of pretending to have computed the output.
//
// Chunks restart at the first token of every sequence of the call. A continuation (a sequence that
// already has state) therefore does not align to multiples of 64 of its absolute position; the
// state carries the history.
//
// Gate floor: the intra-chunk matrices multiply 2^(G_i - G_j) over 16-row sub-blocks in FP32. With
// the gate in (lower_bound, 0) the exponent of the discarded triangle reaches about
// 16 * |lower_bound| / ln 2 bit, which must stay below 127: |lower_bound| <= 5.4. The launcher
// rejects a lower floor rather than falling back to the recurrent kernel.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups. lmem == 0.

#include "../common/sm70_common.cuh"
#include "chunk_wy_common.cuh"

#include <cstddef>
#include <cstdint>

namespace {

using onecat::sm70::sigmoid_f32;
using onecat::sm70::warp_reduce_sum;

constexpr int kHeadDim = 128;
constexpr int kLanes = 32;
constexpr int kKeysPerLane = kHeadDim / kLanes;  // 4
constexpr int kChunk = 64;
constexpr int kPrepThreads = kHeadDim;  // one thread per channel, four warps
constexpr float kL2Eps = 1e-6f;          // as kda_recurrent.cu
constexpr float kRcpLn2 = 1.4426950408889634f;
constexpr float kMinLowerBound = -5.4f;
constexpr size_t kSectionAlign = 256;

constexpr size_t align_up(size_t bytes) {
  return (bytes + kSectionAlign - 1) / kSectionAlign * kSectionAlign;
}

// Workspace sections in the order documented in ops_ssm.h.
struct WorkspaceLayout {
  size_t g_cum;
  size_t beta;
  size_t q_norm;
  size_t k_norm;
  size_t a_mat;
  size_t aqk_mat;
  size_t a_bar;
  size_t p_mat;
  size_t k_tilde;
  size_t q_tilde;
  size_t k_gate;
  size_t total;
};

WorkspaceLayout workspace_layout(int64_t tokens, int64_t heads) {
  const size_t rows = static_cast<size_t>(tokens * heads);
  WorkspaceLayout l;
  l.g_cum = 0;
  l.beta = l.g_cum + align_up(rows * kHeadDim * sizeof(float));
  l.q_norm = l.beta + align_up(rows * sizeof(float));
  l.k_norm = l.q_norm + align_up(rows * kHeadDim * sizeof(__half));
  l.a_mat = l.k_norm + align_up(rows * kHeadDim * sizeof(__half));
  l.aqk_mat = l.a_mat + align_up(rows * kChunk * sizeof(float));
  l.a_bar = l.aqk_mat + align_up(rows * kChunk * sizeof(float));
  l.p_mat = l.a_bar + align_up(rows * kChunk * sizeof(__half));
  l.k_tilde = l.p_mat + align_up(rows * kChunk * sizeof(__half));
  l.q_tilde = l.k_tilde + align_up(rows * kHeadDim * sizeof(__half));
  l.k_gate = l.q_tilde + align_up(rows * kHeadDim * sizeof(__half));
  l.total = l.k_gate + align_up(rows * kHeadDim * sizeof(__half));
  return l;
}

__device__ __forceinline__ void load_half4(const __half* p, float (&out)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  out[0] = lo.x;
  out[1] = lo.y;
  out[2] = hi.x;
  out[3] = hi.y;
}

__device__ __forceinline__ void store_half4(__half* p, const float (&v)[4]) {
  const __half2 lo = __floats2half2_rn(v[0], v[1]);
  const __half2 hi = __floats2half2_rn(v[2], v[3]);
  *reinterpret_cast<uint2*>(p) =
      make_uint2(*reinterpret_cast<const uint32_t*>(&lo),
                 *reinterpret_cast<const uint32_t*>(&hi));
}

// Block x of the grid is one chunk of one sequence. The grid holds ceil(T / 64) + num_seqs chunks,
// an upper bound of the real count (every sequence adds at most one partial chunk); surplus blocks
// find no chunk and leave. Resolving chunk -> sequence by walking query_start_loc costs num_seqs
// reads, negligible next to the 64 x 128 work of the block.
__device__ __forceinline__ bool find_chunk(const int32_t* query_start_loc,
                                           int32_t num_seqs, int32_t chunk_id,
                                           int32_t& seq, int64_t& t_begin,
                                           int32_t& len) {
  int32_t first_chunk = 0;
  for (int32_t s = 0; s < num_seqs; ++s) {
    const int32_t begin = query_start_loc[s];
    const int32_t tokens = query_start_loc[s + 1] - begin;
    const int32_t chunks = (tokens + kChunk - 1) / kChunk;
    if (chunk_id < first_chunk + chunks) {
      const int32_t in_seq = (chunk_id - first_chunk) * kChunk;
      seq = s;
      t_begin = begin + in_seq;
      len = min(kChunk, tokens - in_seq);
      return true;
    }
    first_chunk += chunks;
  }
  return false;
}

// P1: per (chunk, head): g_cum, beta, normalised q and k.
__global__ __launch_bounds__(kPrepThreads) void kda_chunk_prep_kernel(
    const __half* __restrict__ qkv, const __half* __restrict__ g_raw,
    const __half* __restrict__ beta_raw, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, float* __restrict__ g_cum,
    float* __restrict__ beta_out, __half* __restrict__ q_norm,
    __half* __restrict__ k_norm, int32_t num_seqs, int32_t num_heads,
    int64_t qkv_row_stride, int64_t beta_row_stride, float lower_bound,
    float scale) {
  const int head = blockIdx.y;
  int32_t seq = 0;
  int64_t t_begin = 0;
  int32_t len = 0;
  if (!find_chunk(query_start_loc, num_seqs, blockIdx.x, seq, t_begin, len) ||
      state_slots[seq] < 0) {
    return;
  }
  const int channel = threadIdx.x;
  const int lane = channel & (kLanes - 1);
  const int warp = channel / kLanes;
  const int64_t hd = static_cast<int64_t>(num_heads) * kHeadDim;

  // Gate cumsum: this thread owns one channel and walks the chunk. The gates are all negative, so
  // the running sum has no cancellation and FP32 keeps its relative error at the rounding level.
  const float gate_scale = expf(a_log[head]);
  const float bias = dt_bias[head * kHeadDim + channel];
  float running = 0.0f;
  for (int i = 0; i < len; ++i) {
    const int64_t t = t_begin + i;
    const float g = __half2float(g_raw[t * hd + head * kHeadDim + channel]);
    running += lower_bound * sigmoid_f32(gate_scale * (g + bias));
    g_cum[(t * num_heads + head) * kHeadDim + channel] = running * kRcpLn2;
  }

  // L2 normalisation: one warp per token, four channels per lane (as kda_recurrent.cu).
  for (int i = warp; i < len; i += kPrepThreads / kLanes) {
    const int64_t t = t_begin + i;
    const __half* row = qkv + t * qkv_row_stride + head * kHeadDim;
    float q[kKeysPerLane], k[kKeysPerLane];
    load_half4(row + lane * kKeysPerLane, q);
    load_half4(row + hd + lane * kKeysPerLane, k);
    float q_sq = 0.0f, k_sq = 0.0f;
#pragma unroll
    for (int j = 0; j < kKeysPerLane; ++j) {
      q_sq += q[j] * q[j];
      k_sq += k[j] * k[j];
    }
    q_sq = warp_reduce_sum(q_sq);
    k_sq = warp_reduce_sum(k_sq);
    const float q_scale = scale / sqrtf(q_sq + kL2Eps);
    const float k_scale = 1.0f / sqrtf(k_sq + kL2Eps);
#pragma unroll
    for (int j = 0; j < kKeysPerLane; ++j) {
      q[j] *= q_scale;
      k[j] *= k_scale;
    }
    const int64_t out = (t * num_heads + head) * kHeadDim + lane * kKeysPerLane;
    store_half4(q_norm + out, q);
    store_half4(k_norm + out, k);
  }

  for (int i = channel; i < len; i += kPrepThreads) {
    const int64_t t = t_begin + i;
    beta_out[t * num_heads + head] =
        sigmoid_f32(__half2float(beta_raw[t * beta_row_stride + head]));
  }
}

// ---- P2a: intra-chunk matrices A and Aqk, FP32 SIMT ----
//
// One block per (chunk, head). The 64 x 64 matrices are cut into 16 x 16 sub-blocks, each into 4 x 4
// tiles of one thread (16 outputs per matrix). A warp holds two sub-blocks of the same kind, so no
// warp diverges:
//   sub-blocks 0..3   diagonal (i, i): the decay 2^(G_i - G_j) is evaluated element by element, the
//                     exponent is masked BEFORE the exp2 (never positive, also in the discarded half)
//   sub-blocks 4..9   below the diagonal (bi > bj): 2^(G_i - G_j) = 2^(G_i - gn) * 2^(gn - G_j) with
//                     gn = G of the first row of sub-block bi; both factors are <= 1
//   sub-blocks 10..15 above the diagonal: only zeros are written
// The sum over the 128 channels runs in four slices of 32 channels staged in shared memory. Rows of a
// partial chunk past `len` repeat the gate of the last real row (exponents stay <= 0) and have q = k = 0.
constexpr int kIntraThreads = 256;
constexpr int kSub = 16;
constexpr int kSliceChannels = 32;
constexpr int kSliceStride = kSliceChannels + 1;  // odd: the column walks hit two banks, not one

struct IntraSmem {
  float g[kChunk][kSliceStride];
  float q[kChunk][kSliceStride];
  float k[kChunk][kSliceStride];
  float beta[kChunk];
};

// Sub-block (bi, bj) of group `group` (16 groups = 16 threads each).
__device__ __forceinline__ void sub_block_of_group(int group, int& bi, int& bj) {
  if (group < 4) {
    bi = bj = group;
  } else if (group < 10) {
    const int idx = group - 4;
    bi = 1 + (idx > 0) + (idx > 2);
    bj = idx - bi * (bi - 1) / 2;
  } else {
    const int idx = group - 10;
    bj = 1 + (idx > 0) + (idx > 2);
    bi = idx - bj * (bj - 1) / 2;
  }
}

__global__ __launch_bounds__(kIntraThreads) void kda_chunk_intra_kernel(
    const float* __restrict__ g_cum, const float* __restrict__ beta,
    const __half* __restrict__ q_norm, const __half* __restrict__ k_norm,
    float* __restrict__ a_mat, float* __restrict__ aqk_mat,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, int32_t num_seqs,
    int32_t num_heads, int32_t num_tokens) {
  __shared__ IntraSmem sm;
  const int head = blockIdx.y;
  int32_t seq = 0;
  int64_t t_begin = 0;
  int32_t len = 0;
  if (!find_chunk(query_start_loc, num_seqs, blockIdx.x, seq, t_begin, len) ||
      state_slots[seq] < 0) {
    return;
  }
  const int tid = threadIdx.x;
  const int group = tid >> 4;
  const int tile = tid & 15;
  int bi = 0, bj = 0;
  sub_block_of_group(group, bi, bj);
  const int row0 = bi * kSub + (tile >> 2) * 4;
  const int col0 = bj * kSub + (tile & 3) * 4;

  if (tid < kChunk) {
    sm.beta[tid] = tid < len ? beta[(t_begin + tid) * num_heads + head] : 0.0f;
  }
  float acc_a[4][4], acc_q[4][4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      acc_a[r][s] = 0.0f;
      acc_q[r][s] = 0.0f;
    }
  }

  for (int slice = 0; slice < kHeadDim / kSliceChannels; ++slice) {
    __syncthreads();  // the previous slice is consumed
    for (int e = tid; e < kChunk * kSliceChannels; e += kIntraThreads) {
      const int r = e / kSliceChannels;
      const int c = e % kSliceChannels;
      const bool real = r < len;
      const int64_t row = (t_begin + (real ? r : len - 1)) * num_heads + head;
      const int64_t at = row * kHeadDim + slice * kSliceChannels + c;
      sm.g[r][c] = g_cum[at];
      sm.q[r][c] = real ? __half2float(q_norm[at]) : 0.0f;
      sm.k[r][c] = real ? __half2float(k_norm[at]) : 0.0f;
    }
    __syncthreads();
    if (group >= 10) {
      continue;
    }
    if (group < 4) {
#pragma unroll 4
      for (int c = 0; c < kSliceChannels; ++c) {
        float gi[4], qi[4], ki[4], gj[4], kj[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          gi[r] = sm.g[row0 + r][c];
          qi[r] = sm.q[row0 + r][c];
          ki[r] = sm.k[row0 + r][c];
          gj[r] = sm.g[col0 + r][c];
          kj[r] = sm.k[col0 + r][c];
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float exponent = (row0 + r >= col0 + s) ? gi[r] - gj[s] : 0.0f;
            const float kj_decayed = kj[s] * exp2f(exponent);
            acc_a[r][s] = fmaf(ki[r], kj_decayed, acc_a[r][s]);
            acc_q[r][s] = fmaf(qi[r], kj_decayed, acc_q[r][s]);
          }
        }
      }
    } else {
      const int gn_row = bi * kSub;
#pragma unroll 4
      for (int c = 0; c < kSliceChannels; ++c) {
        const float gn = sm.g[gn_row][c];
        float qt[4], kt[4], kh[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const float to_ref = exp2f(sm.g[row0 + r][c] - gn);
          qt[r] = sm.q[row0 + r][c] * to_ref;
          kt[r] = sm.k[row0 + r][c] * to_ref;
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          kh[s] = sm.k[col0 + s][c] * exp2f(gn - sm.g[col0 + s][c]);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            acc_a[r][s] = fmaf(kt[r], kh[s], acc_a[r][s]);
            acc_q[r][s] = fmaf(qt[r], kh[s], acc_q[r][s]);
          }
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int i = row0 + r;
    if (i >= len) {
      continue;
    }
    float a_vals[4], aqk_vals[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int j = col0 + s;
      a_vals[s] = (i > j) ? sm.beta[i] * acc_a[r][s] : 0.0f;
      aqk_vals[s] = (i >= j) ? acc_q[r][s] : 0.0f;
    }
    const int64_t out = (static_cast<int64_t>(head) * num_tokens + t_begin + i) * kChunk + col0;
    *reinterpret_cast<float4*>(a_mat + out) =
        make_float4(a_vals[0], a_vals[1], a_vals[2], a_vals[3]);
    *reinterpret_cast<float4*>(aqk_mat + out) =
        make_float4(aqk_vals[0], aqk_vals[1], aqk_vals[2], aqk_vals[3]);
  }
}

// ---- P2b: inversion, A_bar, P and the FP16 tiles of the recurrence ----
//
// One block per (chunk, head), 256 threads. It turns the FP32 matrices of P2a into the operands of the
// HMMA recurrence kernel, in the layouts that kernel reads without a transpose (the GDN recurrence,
// gdn_chunk_recurrent_sm70_kernel, loads the same shapes):
//   a_bar, p_mat   FP16 [H][T][64]: row-major 64-wide rows, loaded as 8-half vectors with
//                  (vh * T + token) * 64 + c0 (GDN a_bar / p_mat loads; store_a_bar writes this layout).
//   k_tilde, q_tilde, k_gate   FP16 [H][T][128], head-major: one (head, chunk) is a contiguous 16 KiB
//                  block that the recurrence stages with row = idx >> 4, column = (idx & 15) * 8
//                  (GDN load_qk_slot) into 136-half padded shared-memory rows, fully coalesced. The
//                  token-major q_norm / k_norm of P1 would need a 24 KiB stride between the rows of a head.
// A_bar = (I + A)^-1 diag(beta) reuses the GDN inversion: invert_unit_lower_64 inverts (I - X) for the
// strictly lower X in the tile, so the tile holds X = -A (beta is already part of A) and 1 on the
// diagonal; rows and columns past the chunk length stay the identity.
// K~ = k 2^G, Q~ = q 2^G and Kg = k 2^(G_last - G): the exponents are never positive, the products
// only underflow, and the FP16 values never exceed |k| and |q|, so no clamp is needed there. P (= Aqk)
// is clamped to the FP16 range like A_bar.
constexpr int kInverseThreads = 256;
constexpr int kTileVec = 8;  // halves per vector access

struct InverseSmem {
  float tile[kChunk][onecat::chunk_wy::kInvStride];
  float scratch[32][onecat::chunk_wy::kInvStride];
  float beta[kChunk];
};

__device__ __forceinline__ float2 clamp_pair(float a, float b) {
  return make_float2(fminf(fmaxf(a, -65504.0f), 65504.0f), fminf(fmaxf(b, -65504.0f), 65504.0f));
}

// Packs eight floats into one 16-byte vector of FP16.
__device__ __forceinline__ uint4 pack_half8(const float (&v)[kTileVec]) {
  uint4 out;
  uint32_t* words = reinterpret_cast<uint32_t*>(&out);
#pragma unroll
  for (int i = 0; i < kTileVec / 2; ++i) {
    const __half2 h = __floats2half2_rn(v[2 * i], v[2 * i + 1]);
    words[i] = *reinterpret_cast<const uint32_t*>(&h);
  }
  return out;
}

__device__ __forceinline__ void unpack_half8(uint4 raw, float (&v)[kTileVec]) {
  const uint32_t* words = reinterpret_cast<const uint32_t*>(&raw);
#pragma unroll
  for (int i = 0; i < kTileVec / 2; ++i) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&words[i]));
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

__global__ __launch_bounds__(kInverseThreads, 2) void kda_chunk_inverse_kernel(
    const float* __restrict__ g_cum, const float* __restrict__ beta,
    const __half* __restrict__ q_norm, const __half* __restrict__ k_norm,
    const float* __restrict__ a_mat, const float* __restrict__ aqk_mat,
    __half* __restrict__ a_bar_out, __half* __restrict__ p_out,
    __half* __restrict__ k_tilde, __half* __restrict__ q_tilde,
    __half* __restrict__ k_gate, const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, int32_t num_seqs,
    int32_t num_heads, int32_t num_tokens) {
  __shared__ InverseSmem sm;
  const int head = blockIdx.y;
  int32_t seq = 0;
  int64_t t_begin = 0;
  int32_t len = 0;
  if (!find_chunk(query_start_loc, num_seqs, blockIdx.x, seq, t_begin, len) ||
      state_slots[seq] < 0) {
    return;
  }
  const int tid = threadIdx.x;
  const int64_t head_tok = static_cast<int64_t>(head) * num_tokens + t_begin;

  // Tiles: one thread per 8 channels of a row.
  const float* g_last_row = g_cum + ((t_begin + len - 1) * num_heads + head) * kHeadDim;
  for (int e = tid; e < len * (kHeadDim / kTileVec); e += kInverseThreads) {
    const int r = e / (kHeadDim / kTileVec);
    const int c8 = (e % (kHeadDim / kTileVec)) * kTileVec;
    const int64_t at = ((t_begin + r) * num_heads + head) * kHeadDim + c8;
    const float4* g_vec = reinterpret_cast<const float4*>(g_cum + at);
    const float4* last_vec = reinterpret_cast<const float4*>(g_last_row + c8);
    const float4 g_lo = g_vec[0], g_hi = g_vec[1], l_lo = last_vec[0], l_hi = last_vec[1];
    const float g[kTileVec] = {g_lo.x, g_lo.y, g_lo.z, g_lo.w, g_hi.x, g_hi.y, g_hi.z, g_hi.w};
    const float g_last[kTileVec] = {l_lo.x, l_lo.y, l_lo.z, l_lo.w, l_hi.x, l_hi.y, l_hi.z, l_hi.w};
    float q[kTileVec], k[kTileVec];
    unpack_half8(*reinterpret_cast<const uint4*>(q_norm + at), q);
    unpack_half8(*reinterpret_cast<const uint4*>(k_norm + at), k);
    float kt[kTileVec], qt[kTileVec], kg[kTileVec];
#pragma unroll
    for (int i = 0; i < kTileVec; ++i) {
      const float decay = exp2f(g[i]);
      kt[i] = k[i] * decay;
      qt[i] = q[i] * decay;
      kg[i] = k[i] * exp2f(g_last[i] - g[i]);
    }
    const int64_t out = (head_tok + r) * kHeadDim + c8;
    *reinterpret_cast<uint4*>(k_tilde + out) = pack_half8(kt);
    *reinterpret_cast<uint4*>(q_tilde + out) = pack_half8(qt);
    *reinterpret_cast<uint4*>(k_gate + out) = pack_half8(kg);
  }

  // P = Aqk as FP16 with the clamp.
  for (int e = tid; e < len * (kChunk / kTileVec); e += kInverseThreads) {
    const int r = e / (kChunk / kTileVec);
    const int c0 = (e % (kChunk / kTileVec)) * kTileVec;
    const float4* src = reinterpret_cast<const float4*>(aqk_mat + (head_tok + r) * kChunk + c0);
    const float4 lo = src[0], hi = src[1];
    const float2 p01 = clamp_pair(lo.x, lo.y), p23 = clamp_pair(lo.z, lo.w);
    const float2 p45 = clamp_pair(hi.x, hi.y), p67 = clamp_pair(hi.z, hi.w);
    const float v[kTileVec] = {p01.x, p01.y, p23.x, p23.y, p45.x, p45.y, p67.x, p67.y};
    *reinterpret_cast<uint4*>(p_out + (head_tok + r) * kChunk + c0) = pack_half8(v);
  }

  // A_bar: load X = -A with a unit diagonal, invert, write beta-scaled FP16.
  for (int e = tid; e < kChunk * kChunk; e += kInverseThreads) {
    const int r = e / kChunk;
    const int c = e % kChunk;
    float x = (r == c) ? 1.0f : 0.0f;
    if (r > c && r < len) {  // c < r < len; columns of A past len are 0 anyway
      x = -a_mat[(head_tok + r) * kChunk + c];
    }
    sm.tile[r][c] = x;
  }
  if (tid < kChunk) {
    sm.beta[tid] = tid < len ? beta[(t_begin + tid) * num_heads + head] : 0.0f;
  }
  __syncthreads();
  onecat::chunk_wy::invert_unit_lower_64(sm.tile, sm.scratch, tid);
  onecat::chunk_wy::store_a_bar(sm.tile, sm.beta, a_bar_out, head_tok, len, tid);
}

}  // namespace

extern "C" {

size_t onecat_kda_chunk_workspace_bytes(int32_t num_tokens, int32_t num_heads) {
  if (num_tokens <= 0 || num_heads <= 0) {
    return 0;
  }
  return workspace_layout(num_tokens, num_heads).total;
}

OnecatStatus onecat_kda_chunk_prefill_forward(const OnecatKdaChunkDesc* desc,
                                              OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_kda_chunk_prefill_forward: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->head_dim != kHeadDim || desc->num_heads <= 0 ||
      desc->num_seqs < 0 || desc->num_tokens < 0 ||
      desc->qkv_row_stride < 3 * desc->num_heads * kHeadDim ||
      desc->beta_row_stride < desc->num_heads) {
    onecat::detail::set_last_error(
        "onecat_kda_chunk_prefill_forward: invalid dimensions (head_dim must be 128)");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!(desc->lower_bound >= kMinLowerBound && desc->lower_bound <= 0.0f)) {
    onecat::detail::set_last_error(
        "onecat_kda_chunk_prefill_forward: lower_bound must lie in [-5.4, 0]; a lower gate "
        "floor overflows the FP32 exponent of the 16-row sub-blocks (use the recurrent kernel)");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs == 0 || desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (desc->qkv == nullptr || desc->g_raw == nullptr ||
      desc->beta_raw == nullptr || desc->a_log == nullptr ||
      desc->dt_bias == nullptr || desc->ssm_state == nullptr ||
      desc->state_slots == nullptr || desc->query_start_loc == nullptr ||
      desc->output == nullptr || desc->workspace == nullptr) {
    onecat::detail::set_last_error(
        "onecat_kda_chunk_prefill_forward: null required buffer");
    return ONECAT_ERR_INVALID_ARG;
  }
  const WorkspaceLayout layout = workspace_layout(desc->num_tokens, desc->num_heads);
  if (desc->workspace_bytes < layout.total) {
    onecat::detail::set_last_error(
        "onecat_kda_chunk_prefill_forward: workspace_bytes below "
        "onecat_kda_chunk_workspace_bytes()");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_kda_chunk_prefill_forward");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  char* ws = static_cast<char*>(desc->workspace);
  const unsigned int max_chunks =
      static_cast<unsigned int>((desc->num_tokens + kChunk - 1) / kChunk +
                                desc->num_seqs);
  const dim3 grid(max_chunks, static_cast<unsigned int>(desc->num_heads));
  kda_chunk_prep_kernel<<<grid, kPrepThreads, 0, cu_stream>>>(
      static_cast<const __half*>(desc->qkv),
      static_cast<const __half*>(desc->g_raw),
      static_cast<const __half*>(desc->beta_raw),
      static_cast<const float*>(desc->a_log),
      static_cast<const float*>(desc->dt_bias), desc->state_slots,
      desc->query_start_loc, reinterpret_cast<float*>(ws + layout.g_cum),
      reinterpret_cast<float*>(ws + layout.beta),
      reinterpret_cast<__half*>(ws + layout.q_norm),
      reinterpret_cast<__half*>(ws + layout.k_norm), desc->num_seqs,
      desc->num_heads, desc->qkv_row_stride, desc->beta_row_stride,
      desc->lower_bound, desc->scale);
  OnecatStatus launched = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_kda_chunk_prefill_forward");
  if (launched != ONECAT_OK) {
    return launched;
  }
  kda_chunk_intra_kernel<<<grid, kIntraThreads, 0, cu_stream>>>(
      reinterpret_cast<const float*>(ws + layout.g_cum),
      reinterpret_cast<const float*>(ws + layout.beta),
      reinterpret_cast<const __half*>(ws + layout.q_norm),
      reinterpret_cast<const __half*>(ws + layout.k_norm),
      reinterpret_cast<float*>(ws + layout.a_mat),
      reinterpret_cast<float*>(ws + layout.aqk_mat), desc->state_slots,
      desc->query_start_loc, desc->num_seqs, desc->num_heads,
      desc->num_tokens);
  launched = onecat::detail::check_cuda(cudaGetLastError(),
                                        "onecat_kda_chunk_prefill_forward");
  if (launched != ONECAT_OK) {
    return launched;
  }
  kda_chunk_inverse_kernel<<<grid, kInverseThreads, 0, cu_stream>>>(
      reinterpret_cast<const float*>(ws + layout.g_cum),
      reinterpret_cast<const float*>(ws + layout.beta),
      reinterpret_cast<const __half*>(ws + layout.q_norm),
      reinterpret_cast<const __half*>(ws + layout.k_norm),
      reinterpret_cast<const float*>(ws + layout.a_mat),
      reinterpret_cast<const float*>(ws + layout.aqk_mat),
      reinterpret_cast<__half*>(ws + layout.a_bar),
      reinterpret_cast<__half*>(ws + layout.p_mat),
      reinterpret_cast<__half*>(ws + layout.k_tilde),
      reinterpret_cast<__half*>(ws + layout.q_tilde),
      reinterpret_cast<__half*>(ws + layout.k_gate), desc->state_slots,
      desc->query_start_loc, desc->num_seqs, desc->num_heads,
      desc->num_tokens);
  launched = onecat::detail::check_cuda(cudaGetLastError(),
                                        "onecat_kda_chunk_prefill_forward");
  if (launched != ONECAT_OK) {
    return launched;
  }
  onecat::detail::set_last_error(
      "onecat_kda_chunk_prefill_forward: the recurrence after the prep stages is not implemented");
  return ONECAT_ERR_UNSUPPORTED;
}

}  // extern "C"
