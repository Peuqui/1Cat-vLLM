// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 SSM: KDA chunked prefill (WY form, chunk 64).
//
// Same maths as kda_recurrent.cu, evaluated per chunk of 64 tokens instead of token by token. The
// stages are: the prep kernel (gate cumsum, beta, L2 normalisation, intra-chunk matrices A and Aqk,
// inversion, A_bar, P and the FP16 tiles of the recurrence, one block per chunk and head) and the HMMA
// recurrence over the chunks (state in registers), all launched by onecat_kda_chunk_prefill_forward.
//
// Chunks restart at the first token of every sequence of the call. A continuation (a sequence that
// already has state) therefore does not align to multiples of 64 of its absolute position; the
// state carries the history.
//
// Gate floor: the launcher accepts lower_bound in [-5.4, 0] and rejects a lower floor rather than falling
// back to the recurrent kernel. This is the range the kernel is specified and tested for (the first
// formulation with 16-row sub-blocks overflowed the FP32 exponent below it); the prep kernel as it is now
// forms no positive exponent, so the bound is a contract of the caller, not a numeric need.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups. lmem == 0.

#include "kda_chunk_dispatch.hpp"
#include "chunk_wy_volta.cuh"
#include "kda_chunk_recurrent_common.cuh"
#include "kda_chunk_recurrent_sm75.h"

#include <cstddef>
#include <cstdint>

namespace {

using namespace onecat::chunk_wy;
using namespace onecat::kda_chunk;
using onecat::sm70::sigmoid_f32;
using onecat::sm70::warp_reduce_sum;

constexpr int kLanes = 32;
constexpr int kKeysPerLane = kHeadDim / kLanes;  // 4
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
  size_t a_bar;
  size_t p_mat;
  size_t k_tilde;
  size_t q_tilde;
  size_t k_gate;
  size_t total;
};

WorkspaceLayout workspace_layout(int64_t tokens, int64_t seqs, int64_t heads) {
  const size_t rows = static_cast<size_t>(tokens * heads);
  const size_t chunk_rows = static_cast<size_t>(chunk_capacity(tokens, seqs) * heads);
  WorkspaceLayout l;
  l.g_cum = 0;
  l.a_bar = l.g_cum + align_up(chunk_rows * kHeadDim * sizeof(float));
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

// Block x of the grid is one chunk of one sequence. The grid holds chunk_capacity() = ceil(T / 64) +
// num_seqs - 1 chunks, an upper bound of the real count (every further sequence adds at most one partial
// chunk, see chunk_index); surplus blocks find no chunk and leave. Resolving chunk -> sequence by walking query_start_loc costs num_seqs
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

// ---- Prep kernel: gate, normalisation, intra-chunk matrices, inversion, A_bar, P and the tiles ----
//
// One block per (chunk, head), 256 threads. It turns the raw gate, beta and the convolved q and k into the
// operands of the HMMA recurrence kernel, in the layouts that kernel reads without a transpose (the GDN
// recurrence, gdn_chunk_recurrent_sm70_kernel, loads the same shapes):
//   a_bar, p_mat   FP16 [H][T][64]: row-major 64-wide rows, loaded as 8-half vectors with
//                  (vh * T + token) * 64 + c0 (GDN a_bar / p_mat loads; store_a_bar writes this layout).
//   k_tilde, q_tilde, k_gate   FP16 [H][T][128], head-major: one (head, chunk) is a contiguous 16 KiB
//                  block that the recurrence stages with row = idx >> 4, column = (idx & 15) * 8
//                  (GDN load_qk_slot) into 136-half padded shared-memory rows, fully coalesced.
//   g_cum          FP32 [chunks][H][128], chunk = chunk_index(first token, sequence): the G of the last token
//                  of every chunk, the one value of the gate the recurrence still needs (the state decays
//                  by 2^G_last).
// Everything else stays in shared memory: nothing the kernel computes between the raw inputs and these
// outputs touches global memory, which is what bounds the stage (about 1 GB per call at 8687 tokens).
//
// Gate: G_i[c] = (sum over s <= i of lower_bound * sigmoid(exp(a_log) (g_raw[s][c] + dt_bias[c]))) / ln 2,
// chunk-local (the chunk restarts at its first token), in log2 units. The gates are all negative, so the
// sum has no cancellation. Each slice of channels is cumulated by one warp scan per channel; rows of a
// partial chunk past `len` add nothing and so repeat the last real G. q and k are L2-normalised over all
// 128 channels (q times `scale`) and rounded to FP16, the operand precision of everything below.
// K~ = k 2^G, Q~ = q 2^G and Kg = k 2^(G_last - G): the exponents are never positive, the products
// only underflow, and the FP16 values never exceed |k| and |q|, so no clamp is needed there. They are
// written while the slices of channels pass through shared memory for the intra-chunk matrices.
//
// The intra-chunk matrices A and Aqk are never stored: A goes straight into the inversion tile and Aqk
// straight to p_mat as FP16, clamped to the FP16 range like A_bar.
//
// Cutting of the matrices: the strictly lower 64 x 64 triangle is cut into 4 x 4 tiles of one thread
// each (16 outputs per matrix, 120 strictly lower tiles plus 16 diagonal tiles), so no thread works on a
// tile that the causal mask would discard:
//   diagonal tile    the decay 2^(G_i - G_j) is evaluated element by element, the exponent is masked BEFORE
//                    the exp2 (never positive, also in the discarded half)
//   lower tile (ti > tj)  2^(G_i - G_j) = 2^(G_i - gn) * 2^(gn - G_j) with gn = G of the LAST row of the column
//                    tile tj: G only falls, so both exponents are <= 0 and both factors stay <= 1. The column
//                    factor depends on the column tile alone and is formed once per row while staging
//                    (`kh`); the row factor costs four exp2 per channel and thread.
// The exponent of the larger distances reaches 63 rows * 7.2 bit and underflows; the true product is then
// below its other factor, so the underflow only drops terms that are already negligible. Warps 6 and 7 (the
// last kDiagonalThreads threads) hold the 16 diagonal tiles, each split into two row sets and two channel
// halves (one exp2 per product, the SFU is its limit); threads 0..kLowerTiles - 1 (120, warps 0..3) hold the
// lower tiles over all channels of the slice. The sum over the 128 channels runs in slices staged in shared
// memory. Rows of a partial chunk
// past `len` repeat the gate of the last real row (exponents stay <= 0) and have q = k = 0.
//
// A_bar = (I + A)^-1 diag(beta) reuses the GDN inversion: invert_unit_lower_64 inverts (I - X) for the
// strictly lower X in the tile, so the tile holds X = -A (beta is already part of A) and 1 on the
// diagonal; rows and columns past the chunk length stay the identity.
constexpr int kWyThreads = 256;
constexpr int kTile = 4;
constexpr int kTilesPerChunk = kChunk / kTile;
constexpr int kLowerTiles = kTilesPerChunk * (kTilesPerChunk - 1) / 2;
constexpr int kSliceChannels = 16;
constexpr int kSliceRowStride = kChunk + 4;  // floats per channel plane; a multiple of 4 for the float4 reads
constexpr int kSliceQuads = kSliceChannels / 4;
// Warps 6 and 7: the 16 diagonal tiles, each cut into two row sets (rows 0 and 3: 5 of the 10 products, rows 1
// and 2: 5) and two channel halves of every slice. One element keeps one chain over the channels of its half,
// so cutting by rows changes no sum.
constexpr int kDiagonalThreads = 64;
constexpr int kDiagonalFirstThread = kWyThreads - kDiagonalThreads;

// The slice is stored channel-major: plane [channel][row]. The intra-chunk tiles read the four consecutive
// rows 4 t .. 4 t + 3 of one channel, which are one 16-byte vector here (a [row][channel] layout needs four
// scalar loads whose addresses sit 4 x stride apart and meet in 2- to 4-way bank conflicts). The staging
// writes and the gate scan walk the rows of a channel, which are consecutive words. In the planes of the
// channels 8..15 the rows are exchanged in groups of 8 (slice_row): the staging threads hold 8 rows of 4
// channel quads, and without the exchange the quads 0 and 2 (and 1 and 3), 8 channels = 544 words apart,
// share their banks.
struct alignas(16) SliceBuffers {
  float g[kSliceChannels][kSliceRowStride];
  float q[kSliceChannels][kSliceRowStride];
  float k[kSliceChannels][kSliceRowStride];
  float kh[kSliceChannels][kSliceRowStride];  // k 2^(gn - G) with gn = G of the last row of the tile of the row
  float gn[kSliceChannels][kTilesPerChunk + 1];   // gn of every column tile: the G of its (clamped) last row
};

__device__ __forceinline__ int slice_row(int channel, int row) {
  return row ^ (((channel >> 3) & 1) << 3);
}

// The four rows 4 t .. 4 t + 3 of a channel plane; `row0` is a multiple of 4, which slice_row keeps.
__device__ __forceinline__ void load_rows4(const float (*plane)[kSliceRowStride], int channel, int row0,
                                           float (&out)[4]) {
  const float4 v = *reinterpret_cast<const float4*>(&plane[channel][slice_row(channel, row0)]);
  out[0] = v.x;
  out[1] = v.y;
  out[2] = v.z;
  out[3] = v.w;
}

// The inversion tile alone. Its scratch (32 x kInvStride, the s_tmp of invert_unit_lower_64) lives in the upper
// right 32 x 32 block of the tile itself: the inversion never reads or writes strictly above the diagonal,
// and rows 0..31 x columns 32..63 lie wholly above it. s_tmp[i][j] is tile[i][32 + j] at the same row stride,
// so the bank pattern of the scratch is unchanged. That saves 8320 B of shared memory per block, which is
// what lets three blocks (768 threads) share the 64 KiB of a Turing SM (2 + 1 KiB of reserved memory each).
struct InverseBuffers {
  float tile[kChunk][onecat::chunk_wy::kInvStride];
};

// The slices are dead when the inversion starts, so both share the memory.
union alignas(16) WyBuffers {
  SliceBuffers slice;
  InverseBuffers inverse;
};
// The block also holds s_beta, s_q_scale and s_k_scale (3 x 64 floats). Three blocks per Turing SM need
// 3 x (static + 1 KiB reserved) <= 64 KiB, i.e. at most 20 KiB of static shared memory each.
static_assert(sizeof(WyBuffers) + 3 * kChunk * sizeof(float) <= 20 * 1024, "the prep kernel must fit three blocks per Turing SM");

// Strictly lower tile number idx (0 .. 119) -> tile row ti > tile column tj.
__device__ __forceinline__ void lower_tile_of(int idx, int& ti, int& tj) {
  ti = static_cast<int>((1.0f + sqrtf(1.0f + 8.0f * static_cast<float>(idx))) * 0.5f);
  if (ti * (ti - 1) / 2 > idx) {
    --ti;
  } else if (ti * (ti + 1) / 2 <= idx) {
    ++ti;
  }
  tj = idx - ti * (ti - 1) / 2;
}

__device__ __forceinline__ float2 clamp_pair(float a, float b) {
  return make_float2(fminf(fmaxf(a, -65504.0f), 65504.0f), fminf(fmaxf(b, -65504.0f), 65504.0f));
}

struct PrepArgs {
  const __half* qkv;       // [T, 3 * H * 128] q | k | v, row stride qkv_row_stride
  const __half* g_raw;     // [T, H * 128]
  const __half* beta_raw;  // [T, H], row stride beta_row_stride
  const float* a_log;      // [H]
  const float* dt_bias;    // [H * 128]
  const int32_t* state_slots;
  const int32_t* query_start_loc;
  float* g_cum;            // [chunk_capacity][H][128]: the G of the last row of every chunk
  __half* a_bar;
  __half* p_mat;
  __half* k_tilde;
  __half* q_tilde;
  __half* k_gate;
  int32_t num_seqs;
  int32_t num_heads;
  int32_t num_tokens;
  int64_t qkv_row_stride;
  int64_t beta_row_stride;
  float lower_bound;
  float scale;
};

// 1 / ||x|| per row of q and k (q times `scale`), sigmoid(beta_raw) per row; rows past `len` get 0.
// One warp per row, four channels per lane (as kda_recurrent.cu).
__device__ __forceinline__ void prepare_rows(const PrepArgs& a, int64_t t_begin, int len, int head,
                                             float* q_scale, float* k_scale, float* beta) {
  const int warp = threadIdx.x / kLanes, lane = threadIdx.x % kLanes;
  const int64_t hd = static_cast<int64_t>(a.num_heads) * kHeadDim;
  for (int r = warp; r < kChunk; r += kWyThreads / kLanes) {
    float q_factor = 0.0f, k_factor = 0.0f;
    if (r < len) {
      const int64_t t = t_begin + r;
      const __half* row = a.qkv + t * a.qkv_row_stride + head * kHeadDim;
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
      q_factor = a.scale / sqrtf(q_sq + kL2Eps);
      k_factor = 1.0f / sqrtf(k_sq + kL2Eps);
      if (lane == 0) {
        beta[r] = sigmoid_f32(__half2float(a.beta_raw[t * a.beta_row_stride + head]));
      }
    } else if (lane == 0) {
      beta[r] = 0.0f;
    }
    if (lane == 0) {
      q_scale[r] = q_factor;
      k_scale[r] = k_factor;
    }
  }
}

// Slice, first pass: the gate step of every row (0 past `len`) and the normalised q and k as FP16 values.
__device__ __forceinline__ void stage_raw(SliceBuffers& sm, const PrepArgs& a, const float* q_scale,
                                          const float* k_scale, float gate_scale, int64_t t_begin, int len,
                                          int head, int slice) {
  const int64_t hd = static_cast<int64_t>(a.num_heads) * kHeadDim;
  for (int e = threadIdx.x; e < kChunk * kSliceQuads; e += kWyThreads) {
    const int r = e / kSliceQuads;
    const int c4 = (e % kSliceQuads) * 4;
    float step[4] = {0.0f, 0.0f, 0.0f, 0.0f}, qv[4] = {0.0f, 0.0f, 0.0f, 0.0f}, kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (r < len) {
      const int64_t t = t_begin + r;
      const int64_t col = head * kHeadDim + slice * kSliceChannels + c4;
      float raw[4];
      load_half4(a.g_raw + t * hd + col, raw);
      load_half4(a.qkv + t * a.qkv_row_stride + col, qv);
      load_half4(a.qkv + t * a.qkv_row_stride + hd + col, kv);
      const float4 bias = *reinterpret_cast<const float4*>(a.dt_bias + col);
      const float biases[4] = {bias.x, bias.y, bias.z, bias.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        step[i] = a.lower_bound * sigmoid_f32(gate_scale * (raw[i] + biases[i]));
        qv[i] = __half2float(__float2half(qv[i] * q_scale[r]));
        kv[i] = __half2float(__float2half(kv[i] * k_scale[r]));
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = c4 + i;
      sm.g[c][slice_row(c, r)] = step[i];
      sm.q[c][slice_row(c, r)] = qv[i];
      sm.k[c][slice_row(c, r)] = kv[i];
    }
  }
}

// Slice, second pass (after the scan): the column factor kh, the three FP16 tiles of the recurrence and,
// for the last row of the chunk, the G of the slice that the recurrence reads.
__device__ __forceinline__ void stage_tiles(SliceBuffers& sm, const PrepArgs& a, int64_t chunk,
                                            int64_t head_tok, int len, int head, int slice) {
  for (int e = threadIdx.x; e < kChunk * kSliceQuads; e += kWyThreads) {
    const int r = e / kSliceQuads;
    const int c4 = (e % kSliceQuads) * 4;
    const int ref = min(r - (r % kTile) + kTile - 1, len - 1);
    float g[4], kt[4], qt[4], kg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = c4 + i;
      g[i] = sm.g[c][slice_row(c, r)];
      const float k = sm.k[c][slice_row(c, r)], q = sm.q[c][slice_row(c, r)];
      const float gn = sm.g[c][slice_row(c, ref)];
      sm.kh[c][slice_row(c, r)] = k * exp2f(gn - g[i]);
      if (r % kTile == 0) {
        sm.gn[c][r / kTile] = gn;  // read once per channel by the lower tiles instead of a scalar row walk
      }
      const float decay = exp2f(g[i]);
      kt[i] = k * decay;
      qt[i] = q * decay;
      kg[i] = k * exp2f(sm.g[c][slice_row(c, len - 1)] - g[i]);
    }
    if (r < len) {
      const int64_t col = slice * kSliceChannels + c4;
      const int64_t out = (head_tok + r) * kHeadDim + col;
      store_half4(a.k_tilde + out, kt);
      store_half4(a.q_tilde + out, qt);
      store_half4(a.k_gate + out, kg);
      if (r == len - 1) {
        *reinterpret_cast<float4*>(a.g_cum + (chunk * a.num_heads + head) * kHeadDim + col) =
            make_float4(g[0], g[1], g[2], g[3]);
      }
    }
  }
}

// Slice, between the passes: the running sum of the gate steps down the 64 rows of every channel, one warp
// per channel (a row pair per lane, shuffle scan), in log2 units.
__device__ __forceinline__ void scan_gate(SliceBuffers& sm) {
  const int warp = threadIdx.x / kLanes, lane = threadIdx.x % kLanes;
  for (int c = warp; c < kSliceChannels; c += kWyThreads / kLanes) {
    float lo = sm.g[c][slice_row(c, lane)], hi = sm.g[c][slice_row(c, lane + kLanes)];
#pragma unroll
    for (int offset = 1; offset < kLanes; offset <<= 1) {
      const float from_lo = __shfl_up_sync(0xffffffffu, lo, offset);
      const float from_hi = __shfl_up_sync(0xffffffffu, hi, offset);
      if (lane >= offset) {
        lo += from_lo;
        hi += from_hi;
      }
    }
    hi += __shfl_sync(0xffffffffu, lo, kLanes - 1);
    sm.g[c][slice_row(c, lane)] = lo * kRcpLn2;
    sm.g[c][slice_row(c, lane + kLanes)] = hi * kRcpLn2;
  }
}

// The 8 channels of a slice from c_begin on, for the rows kRowA and kRowB of a diagonal tile (row tile ==
// column tile). The decay is evaluated element by element: the exponent is masked by never forming the
// discarded half.
template <int kRowA, int kRowB>
__device__ __forceinline__ void diagonal_channels(const SliceBuffers& sm, int row0, int c_begin,
                                                  float (&acc_a)[kTile][kTile], float (&acc_q)[kTile][kTile]) {
#pragma unroll 2
  for (int c = c_begin; c < c_begin + kSliceChannels / 2; ++c) {
    float gi[kTile], qi[kTile], ki[kTile];
    load_rows4(sm.g, c, row0, gi);
    load_rows4(sm.q, c, row0, qi);
    load_rows4(sm.k, c, row0, ki);
#pragma unroll
    for (int r : {kRowA, kRowB}) {
#pragma unroll
      for (int s = 0; s <= r; ++s) {
        const float kj_decayed = ki[s] * exp2f(gi[r] - gi[s]);
        acc_a[r][s] = fmaf(ki[r], kj_decayed, acc_a[r][s]);
        acc_q[r][s] = fmaf(qi[r], kj_decayed, acc_q[r][s]);
      }
    }
  }
}

__global__ __launch_bounds__(kWyThreads, 3) void kda_chunk_prep_kernel(const PrepArgs a) {
  __shared__ WyBuffers buf;
  __shared__ float s_beta[kChunk], s_q_scale[kChunk], s_k_scale[kChunk];
  const int head = blockIdx.y;
  const int chunk_id = blockIdx.x;
  int32_t seq = 0;
  int64_t t_begin = 0;
  int32_t len = 0;
  if (!find_chunk(a.query_start_loc, a.num_seqs, chunk_id, seq, t_begin, len) ||
      a.state_slots[seq] < 0) {
    return;
  }
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int64_t head_tok = static_cast<int64_t>(head) * a.num_tokens + t_begin;
  const float gate_scale = expf(a.a_log[head]);
  prepare_rows(a, t_begin, len, head, s_q_scale, s_k_scale, s_beta);

  const bool diagonal = tid >= kDiagonalFirstThread;
  int ti = 0, tj = 0;
  int c_begin = 0;
  bool inner_rows = false;
  bool active = true;
  if (diagonal) {
    ti = tj = lane & (kTilesPerChunk - 1);
    c_begin = (lane >> 4) * (kSliceChannels / 2);
    inner_rows = tid >= kDiagonalFirstThread + kLanes;
  } else {
    active = tid < kLowerTiles;
    if (active) {
      lower_tile_of(tid, ti, tj);
    }
  }
  const int row0 = ti * kTile;
  const int col0 = tj * kTile;

  float acc_a[kTile][kTile], acc_q[kTile][kTile];
#pragma unroll
  for (int r = 0; r < kTile; ++r) {
#pragma unroll
    for (int s = 0; s < kTile; ++s) {
      acc_a[r][s] = 0.0f;
      acc_q[r][s] = 0.0f;
    }
  }

  SliceBuffers& sm = buf.slice;
  for (int slice = 0; slice < kHeadDim / kSliceChannels; ++slice) {
    __syncthreads();  // the previous slice is consumed (and, in the first round, the row factors are set)
    stage_raw(sm, a, s_q_scale, s_k_scale, gate_scale, t_begin, len, head, slice);
    __syncthreads();
    scan_gate(sm);
    __syncthreads();
    stage_tiles(sm, a, chunk_index(t_begin, seq), head_tok, len, head, slice);
    __syncthreads();
    if (!active) {
      continue;
    }
    if (diagonal) {
      // The row set is warp-uniform; each set is its own code path so that the accumulators of the rows
      // the warp does not hold are never live.
      if (inner_rows) {
        diagonal_channels<1, 2>(sm, row0, c_begin, acc_a, acc_q);
      } else {
        diagonal_channels<0, 3>(sm, row0, c_begin, acc_a, acc_q);
      }
    } else {
#pragma unroll 2
      for (int c = 0; c < kSliceChannels; ++c) {
        const float gn = sm.gn[c][tj];
        float gi[kTile], qi[kTile], ki[kTile], qt[kTile], kt[kTile], kh[kTile];
        load_rows4(sm.g, c, row0, gi);
        load_rows4(sm.q, c, row0, qi);
        load_rows4(sm.k, c, row0, ki);
        load_rows4(sm.kh, c, col0, kh);
#pragma unroll
        for (int r = 0; r < kTile; ++r) {
          const float to_ref = exp2f(gi[r] - gn);
          qt[r] = qi[r] * to_ref;
          kt[r] = ki[r] * to_ref;
        }
#pragma unroll
        for (int r = 0; r < kTile; ++r) {
#pragma unroll
          for (int s = 0; s < kTile; ++s) {
            acc_a[r][s] = fmaf(kt[r], kh[s], acc_a[r][s]);
            acc_q[r][s] = fmaf(qt[r], kh[s], acc_q[r][s]);
          }
        }
      }
    }
  }
  __syncthreads();  // the slices give way to the inversion tile

  if (diagonal) {  // the two channel halves of a tile sit 16 lanes apart
#pragma unroll
    for (int r = 0; r < kTile; ++r) {
#pragma unroll
      for (int s = 0; s < kTile; ++s) {
        acc_a[r][s] += __shfl_xor_sync(0xffffffffu, acc_a[r][s], 16);
        acc_q[r][s] += __shfl_xor_sync(0xffffffffu, acc_q[r][s], 16);
      }
    }
  }
  float (*tile)[onecat::chunk_wy::kInvStride] = buf.inverse.tile;
  if (active && !(diagonal && lane >= kTilesPerChunk)) {
#pragma unroll
    for (int r = 0; r < kTile; ++r) {
      if (diagonal && (inner_rows ? (r == 0 || r == 3) : (r == 1 || r == 2))) {  // the rows of the other warp
        continue;
      }
      const int i = row0 + r;
      float p_vals[kTile];
#pragma unroll
      for (int s = 0; s < kTile; ++s) {
        const int j = col0 + s;
        const float a_ij = (i > j && i < len) ? s_beta[i] * acc_a[r][s] : 0.0f;
        tile[i][j] = (i == j) ? 1.0f : -a_ij;
        p_vals[s] = (i >= j) ? acc_q[r][s] : 0.0f;
      }
      if (i < len) {
        const float2 lo = clamp_pair(p_vals[0], p_vals[1]), hi = clamp_pair(p_vals[2], p_vals[3]);
        const __half2 h01 = __floats2half2_rn(lo.x, lo.y), h23 = __floats2half2_rn(hi.x, hi.y);
        *reinterpret_cast<uint2*>(a.p_mat + (head_tok + i) * kChunk + col0) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
      }
    }
  }
  // Tiles above the diagonal: zeros in P. The inversion tile needs no zeros there: the inversion reads only
  // the lower triangle and the diagonal 4 x 4 tiles written above (its scratch lives in the part above).
  for (int e = tid; e < kChunk * kTilesPerChunk; e += kWyThreads) {
    const int i = e / kTilesPerChunk;
    const int tile_col = e % kTilesPerChunk;
    if (tile_col > i / kTile && i < len) {
      *reinterpret_cast<uint2*>(a.p_mat + (head_tok + i) * kChunk + tile_col * kTile) = make_uint2(0u, 0u);
    }
  }
  __syncthreads();
  float (*scratch)[onecat::chunk_wy::kInvStride] =
      reinterpret_cast<float (*)[onecat::chunk_wy::kInvStride]>(&tile[0][kChunk / 2]);
  onecat::chunk_wy::invert_unit_lower_64(tile, scratch, tid);
  onecat::chunk_wy::store_a_bar(tile, s_beta, a.a_bar, head_tok, len, tid);
}

// ---- Recurrence over the chunks of one (head, V slice): Volta fragments (mma.m8n8k4) ----
//
// The chunk loop, the operand prefetch and the staging are shared with the Turing kernel
// (kda_chunk_recurrent_common.cuh); this policy holds what depends on the m8n8k4 fragment layouts. The
// channel gate is already inside the three FP16 tiles, so the only gate work left is the scale of the K
// rows of the register state by 2^G_last (GdnMma8x32::scale_rows) and there is no vn = vd * grev pass
// (unlike the GDN recurrence kernel, gdn_chunk_recurrent_sm70_kernel, whose software pipeline this follows).
//
// Shared memory: two tile buffers shared in time (Turing allows 64 KiB per block): `s_a` holds K~ for
// the u product and is overwritten by Q~ after it, `s_b` holds Kg. Three tiles would need 78 KiB.
// This kernel runs on Volta only; Turing and newer devices run the m16n8k8 kernel
// (kda_chunk_recurrent_sm75.cu, chosen by kda_chunk_dispatch.hpp).
struct VoltaMma {
  static constexpr bool kStaggerPrefetch = true;

  struct __align__(16) Smem {
    __half s_a[64][136];  // K~, then Q~ (136 = 128 + 8 halves of padding against bank conflicts)
    __half s_b[64][136];  // Kg
    __half s_ap[64][72];  // A_bar, then P
    __half s_h[128][32];  // H_old scaled to FP16, [K][V slice]; the three 32-column tiles are swizzled, see swz()
    __half s_v[64][32];   // V, then u
    __half s_vd[64][32];  // vd
    float s_decay[128];   // 2^G_last of the chunk per K channel
    float warp_max[8][4]; // max |H| per warp and 8-column quad, input of slice_q_scale
  };

  // Bank swizzle of the 32-column tiles (s_h, s_v, s_vd): the column index of row `row` is XORed with
  // swz(row). A row is 64 bytes, so rows two apart share their banks; the B fragments read four consecutive
  // rows (vk = 0..3) with the same columns and met in a 2-way conflict. Toggling the 8-byte slot of bit 1 of
  // the row index separates rows 0 and 2 (and 1 and 3) inside a half warp. Bit 2 of the row index (constant
  // inside one B-fragment load) separates the rows 0 and 4 that the half2 stores of the accumulators (r_off 0
  // and 4) put on the same banks. Every access of these tiles goes through it; only the position of a column
  // changes, never a value or the order of a sum.
  __device__ __forceinline__ static int32_t swz(int32_t row) { return (((row >> 1) ^ (row >> 2)) & 1) << 2; }

  // V of the CTA's 32 columns for token row tid >> 2: two 8-byte halves, because the swizzle can swap them.
  __device__ __forceinline__ static void stage_v(Smem& sm, int32_t tid, const uint4& v) {
    const int32_t row = tid >> 2, col = (tid & 3) * 8, s = swz(row);
    *reinterpret_cast<uint2*>(&sm.s_v[row][col ^ s]) = make_uint2(v.x, v.y);
    *reinterpret_cast<uint2*>(&sm.s_v[row][(col + 4) ^ s]) = make_uint2(v.z, v.w);
  }

  // Element (row, col) of a swizzled 32-column tile.
  template <class Half>
  __device__ __forceinline__ static Half* tile_at(Half (*tile)[32], int32_t row, int32_t col) {
    return &tile[row][col ^ swz(row)];
  }

  struct Lane {
    int32_t warp, lane, quad, mma_row, r_off, c_b, vn_col, vk, am, kb0, kb1, sb, sr0, sr2;
    __device__ Lane() {
      const int32_t tid = static_cast<int32_t>(threadIdx.x);
      warp = tid >> 5;
      lane = tid & 31;
      quad = (lane >> 2) & 3;
      mma_row = (lane & 3) + ((lane & 16) ? 4 : 0);
      r_off = ((lane & 16) ? 4 : 0) | (lane & 1);
      c_b = quad * 8 + (lane & 2);
      vn_col = quad * 8 + ((lane & 16) ? 4 : 0);
      vk = lane & 3;
      am = (lane & 16) ? 4 : 0;
      kb0 = warp * 16 + am;
      kb1 = warp * 16 + 8 + am;
      sb = warp * 8;
      sr0 = sb + r_off;
      sr2 = sr0 + 2;
    }
  };

  // The 8 V columns of a quad share one dynamic scale; has_h: any quad of the CTA holds a non-zero state.
  struct Scales {
    float s_scale = 0.0f, inv_s_scale = 0.0f;
    bool has_h = false;
    __device__ __forceinline__ void compute(const float (*warp_max)[4], const Lane& l) {
      slice_q_scale(warp_max, l.quad, s_scale, inv_s_scale, has_h);
    }
  };

  // State [V][K] of the slot: this thread holds K rows kr0 / kr2 of two 8-row tiles (h0, h1).
  struct State {
    GdnMma8x32 h0, h1;

    __device__ __forceinline__ void load(const float* st_head, int32_t col_start, const Lane& l) {
      auto load_h_tile = [&](GdnMma8x32& acc, int32_t kb) {
        const int32_t kr0 = kb + l.r_off, kr2 = kr0 + 2;
        auto rd = [&](int32_t kr, int32_t vc) -> float {
          return __ldg(st_head + static_cast<int64_t>(col_start + vc) * kHeadDim + kr);
        };
        acc.v0 = rd(kr0, l.c_b + 0); acc.v1 = rd(kr0, l.c_b + 1);
        acc.v2 = rd(kr2, l.c_b + 0); acc.v3 = rd(kr2, l.c_b + 1);
        acc.v4 = rd(kr0, l.c_b + 4); acc.v5 = rd(kr0, l.c_b + 5);
        acc.v6 = rd(kr2, l.c_b + 4); acc.v7 = rd(kr2, l.c_b + 5);
      };
      load_h_tile(h0, l.warp * 16);
      load_h_tile(h1, l.warp * 16 + 8);
    }

    __device__ __forceinline__ void store(float* st_head, int32_t col_start, const Lane& l) const {
      auto store_h_tile = [&](const GdnMma8x32& acc, int32_t kb) {
        const int32_t kr0 = kb + l.r_off, kr2 = kr0 + 2;
        auto wr = [&](int32_t kr, int32_t vc, float val) {
          st_head[static_cast<int64_t>(col_start + vc) * kHeadDim + kr] = val;
        };
        wr(kr0, l.c_b + 0, acc.v0); wr(kr0, l.c_b + 1, acc.v1);
        wr(kr2, l.c_b + 0, acc.v2); wr(kr2, l.c_b + 1, acc.v3);
        wr(kr0, l.c_b + 4, acc.v4); wr(kr0, l.c_b + 5, acc.v5);
        wr(kr2, l.c_b + 4, acc.v6); wr(kr2, l.c_b + 5, acc.v7);
      };
      store_h_tile(h0, l.warp * 16);
      store_h_tile(h1, l.warp * 16 + 8);
    }

    // Input of slice_q_scale for the next chunk.
    __device__ __forceinline__ void publish_max(Smem& sm, const Lane& l) const {
      const float qm = quad_reduce_max_abs(fmaxf(h0.max_abs(), h1.max_abs()));
      if ((l.lane & 19) == 0) {
        sm.warp_max[l.warp][l.quad] = qm;
      }
    }

    __device__ __forceinline__ void stage_half(Smem& sm, const Scales& sc, const Lane& l) const {
      auto store_tile = [&](const GdnMma8x32& acc, int32_t k0) {
        const int32_t r_e = k0 + l.r_off, r_o = r_e + 2;
        const float inv = sc.inv_s_scale;
        *reinterpret_cast<half2*>(tile_at(sm.s_h, r_e, l.c_b + 0)) = __floats2half2_rn(acc.v0 * inv, acc.v1 * inv);
        *reinterpret_cast<half2*>(tile_at(sm.s_h, r_e, l.c_b + 4)) = __floats2half2_rn(acc.v4 * inv, acc.v5 * inv);
        *reinterpret_cast<half2*>(tile_at(sm.s_h, r_o, l.c_b + 0)) = __floats2half2_rn(acc.v2 * inv, acc.v3 * inv);
        *reinterpret_cast<half2*>(tile_at(sm.s_h, r_o, l.c_b + 4)) = __floats2half2_rn(acc.v6 * inv, acc.v7 * inv);
      };
      store_tile(h0, l.warp * 16 + 0);
      store_tile(h1, l.warp * 16 + 8);
    }

    __device__ __forceinline__ void decay_rows(const Smem& sm, const Lane& l) {
      const int32_t kr0 = l.warp * 16 + l.r_off;
      h0.scale_rows(sm.s_decay[kr0], sm.s_decay[kr0 + 2]);
      h1.scale_rows(sm.s_decay[kr0 + 8], sm.s_decay[kr0 + 10]);
    }
  };

  // acc += sum over 128 K channels of A[rows of this warp][k] * s_h[k][cols], two independent chains.
  __device__ __forceinline__ static void times_state(const Smem& sm, const Lane& l, GdnMma8x32& acc,
                                                     const __half (*a_tile)[136]) {
    GdnMma8x32 acc1;
    acc1.zero();
#pragma unroll
    for (int32_t k_off = 0; k_off < kHeadDim; k_off += 8) {
      const uint4 ka = *reinterpret_cast<const uint4*>(&a_tile[l.sb + l.mma_row][k_off]);
      const uint2 hb0 = *reinterpret_cast<const uint2*>(tile_at(sm.s_h, k_off + l.vk, l.vn_col));
      const uint2 hb1 = *reinterpret_cast<const uint2*>(tile_at(sm.s_h, k_off + 4 + l.vk, l.vn_col));
      acc.mma_rr(ka.x, ka.y, hb0.x, hb0.y);
      acc1.mma_rr(ka.z, ka.w, hb1.x, hb1.y);
    }
    acc.v0 += acc1.v0; acc.v1 += acc1.v1; acc.v2 += acc1.v2; acc.v3 += acc1.v3;
    acc.v4 += acc1.v4; acc.v5 += acc1.v5; acc.v6 += acc1.v6; acc.v7 += acc1.v7;
  }

  // u = V - K~ H_old, in place in s_v.
  __device__ __forceinline__ static void u_step(Smem& sm, const Scales& sc, const Lane& l) {
    GdnMma8x32 u_acc;
    u_acc.zero();
    times_state(sm, l, u_acc, sm.s_a);
    half2* const p01 = reinterpret_cast<half2*>(tile_at(sm.s_v, l.sr0, l.c_b + 0));
    half2* const p23 = reinterpret_cast<half2*>(tile_at(sm.s_v, l.sr2, l.c_b + 0));
    half2* const p45 = reinterpret_cast<half2*>(tile_at(sm.s_v, l.sr0, l.c_b + 4));
    half2* const p67 = reinterpret_cast<half2*>(tile_at(sm.s_v, l.sr2, l.c_b + 4));
    const float2 v01 = __half22float2(*p01);
    const float2 v23 = __half22float2(*p23);
    const float2 v45 = __half22float2(*p45);
    const float2 v67 = __half22float2(*p67);
    *p01 = clamp_to_half2(v01.x - sc.s_scale * u_acc.v0, v01.y - sc.s_scale * u_acc.v1);
    *p23 = clamp_to_half2(v23.x - sc.s_scale * u_acc.v2, v23.y - sc.s_scale * u_acc.v3);
    *p45 = clamp_to_half2(v45.x - sc.s_scale * u_acc.v4, v45.y - sc.s_scale * u_acc.v5);
    *p67 = clamp_to_half2(v67.x - sc.s_scale * u_acc.v6, v67.y - sc.s_scale * u_acc.v7);
  }

  // acc += sum over the 64 tokens of P_or_Abar[rows of this warp][k] * rhs[k][cols].
  __device__ __forceinline__ static void times_chunk(const Smem& sm, const Lane& l, GdnMma8x32& acc,
                                                     const __half (*rhs)[32]) {
    GdnMma8x32 acc1;
    acc1.zero();
#pragma unroll
    for (int32_t k_off = 0; k_off < kChunk; k_off += 8) {
      const uint4 pa = *reinterpret_cast<const uint4*>(&sm.s_ap[l.sb + l.mma_row][k_off]);
      const uint2 b0 = *reinterpret_cast<const uint2*>(tile_at(rhs, k_off + l.vk, l.vn_col));
      const uint2 b1 = *reinterpret_cast<const uint2*>(tile_at(rhs, k_off + 4 + l.vk, l.vn_col));
      acc.mma_rr(pa.x, pa.y, b0.x, b0.y);
      acc1.mma_rr(pa.z, pa.w, b1.x, b1.y);
    }
    acc.v0 += acc1.v0; acc.v1 += acc1.v1; acc.v2 += acc1.v2; acc.v3 += acc1.v3;
    acc.v4 += acc1.v4; acc.v5 += acc1.v5; acc.v6 += acc1.v6; acc.v7 += acc1.v7;
  }

  using VdAcc = GdnMma8x32;

  __device__ __forceinline__ static VdAcc vd_step(const Smem& sm, const Lane& l) {
    VdAcc vd;
    vd.zero();
    times_chunk(sm, l, vd, sm.s_v);
    return vd;
  }

  __device__ __forceinline__ static void vd_store(Smem& sm, const VdAcc& vd, const Lane& l) {
    *reinterpret_cast<half2*>(tile_at(sm.s_vd, l.sr0, l.c_b + 0)) = clamp_to_half2(vd.v0, vd.v1);
    *reinterpret_cast<half2*>(tile_at(sm.s_vd, l.sr2, l.c_b + 0)) = clamp_to_half2(vd.v2, vd.v3);
    *reinterpret_cast<half2*>(tile_at(sm.s_vd, l.sr0, l.c_b + 4)) = clamp_to_half2(vd.v4, vd.v5);
    *reinterpret_cast<half2*>(tile_at(sm.s_vd, l.sr2, l.c_b + 4)) = clamp_to_half2(vd.v6, vd.v7);
  }

  using OAcc = GdnMma8x32;

  // O = s_scale (Q~ H_old) + P vd.
  __device__ __forceinline__ static OAcc o_step(const Smem& sm, const Scales& sc, const Lane& l) {
    OAcc o;
    o.zero();
    if (sc.has_h) {
      times_state(sm, l, o, sm.s_a);
      o.scale(sc.s_scale);
    }
    times_chunk(sm, l, o, sm.s_vd);
    return o;
  }

  __device__ __forceinline__ static void emit_output(const OAcc& o, float* output, int32_t num_heads, int32_t head,
                                                     int32_t col_start, int32_t left, int32_t valid_len,
                                                     const Lane& l) {
    auto emit_o2 = [&](int32_t sr, int32_t cb_off, float v0, float v1) {
      if (sr < valid_len) {
        __stcs(reinterpret_cast<float2*>(output + (static_cast<int64_t>(left + sr) * num_heads + head) * kHeadDim +
                                         col_start + cb_off),
               make_float2(v0, v1));
      }
    };
    emit_o2(l.sr0, l.c_b + 0, o.v0, o.v1);
    emit_o2(l.sr2, l.c_b + 0, o.v2, o.v3);
    emit_o2(l.sr0, l.c_b + 4, o.v4, o.v5);
    emit_o2(l.sr2, l.c_b + 4, o.v6, o.v7);
  }

  // H += Kg^T vd (MMA_884_CR: Kg is read without a transpose).
  __device__ __forceinline__ static void update_state(const Smem& sm, State& state, const Lane& l) {
#pragma unroll
    for (int32_t k_off = 0; k_off < kChunk; k_off += 4) {
      const uint2 vnb = *reinterpret_cast<const uint2*>(tile_at(sm.s_vd, k_off + l.vk, l.vn_col));
      const uint2 ka0 = *reinterpret_cast<const uint2*>(&sm.s_b[k_off + l.vk][l.kb0]);
      const uint2 ka1 = *reinterpret_cast<const uint2*>(&sm.s_b[k_off + l.vk][l.kb1]);
      state.h0.mma_cr(ka0.x, ka0.y, vnb.x, vnb.y);
      state.h1.mma_cr(ka1.x, ka1.y, vnb.x, vnb.y);
    }
  }
};
static_assert(sizeof(VoltaMma::Smem) <= 65536u, "the recurrence must fit the 64 KiB of a Turing block");

__global__ __launch_bounds__(kRecThreads, 1) void kda_chunk_recurrent_kernel(
    const __half* __restrict__ qkv, const __half* __restrict__ a_bar,
    const __half* __restrict__ p_mat, const __half* __restrict__ k_tilde,
    const __half* __restrict__ q_tilde, const __half* __restrict__ k_gate,
    const float* __restrict__ g_cum, float* __restrict__ ssm_state,
    float* __restrict__ output, const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ query_start_loc, int32_t num_tokens,
    int32_t num_heads, int64_t qkv_row_stride) {
  extern __shared__ __align__(16) char raw_smem[];
  const RecurrentArgs args{qkv, a_bar, p_mat, k_tilde, q_tilde, k_gate, g_cum, ssm_state, output,
                           state_slots, query_start_loc, 0, num_tokens, num_heads, qkv_row_stride};
  run_recurrence<VoltaMma>(args, *reinterpret_cast<VoltaMma::Smem*>(raw_smem));
}

OnecatStatus launch_volta_recurrence(const RecurrentArgs& args, cudaStream_t stream, int device) {
  static onecat::sm70::FuncAttrOnce opt_in;
  OnecatStatus st = opt_in.ensure(reinterpret_cast<const void*>(kda_chunk_recurrent_kernel), device,
                                  sizeof(VoltaMma::Smem), onecat::sm70::FuncAttrOnce::kNoCarveout,
                                  "onecat_kda_chunk_prefill_forward");
  if (st != ONECAT_OK) {
    return st;
  }
  kda_chunk_recurrent_kernel<<<recurrent_grid(args), kRecThreads, sizeof(VoltaMma::Smem), stream>>>(
      args.qkv, args.a_bar, args.p_mat, args.k_tilde, args.q_tilde, args.k_gate, args.g_cum, args.ssm_state,
      args.output, args.state_slots, args.query_start_loc, args.num_tokens, args.num_heads, args.qkv_row_stride);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_kda_chunk_prefill_forward");
}

}  // namespace

extern "C" {

size_t onecat_kda_chunk_workspace_bytes(int32_t num_tokens, int32_t num_seqs, int32_t num_heads) {
  if (num_tokens <= 0 || num_seqs <= 0 || num_heads <= 0) {
    return 0;
  }
  return workspace_layout(num_tokens, num_seqs, num_heads).total;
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
      desc->beta_row_stride < desc->num_heads || desc->qkv_row_stride % 8 != 0) {
    onecat::detail::set_last_error(
        "onecat_kda_chunk_prefill_forward: invalid dimensions (head_dim must be 128, qkv_row_stride a multiple of 8)");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!(desc->lower_bound >= kMinLowerBound && desc->lower_bound <= 0.0f)) {
    onecat::detail::set_last_error(
        "onecat_kda_chunk_prefill_forward: lower_bound must lie in [-5.4, 0], the range the chunk "
        "kernel is specified for (use the recurrent kernel for a lower floor)");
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
  if (reinterpret_cast<uintptr_t>(desc->qkv) % 16 != 0 || reinterpret_cast<uintptr_t>(desc->workspace) % 16 != 0) {
    onecat::detail::set_last_error(
        "onecat_kda_chunk_prefill_forward: qkv and workspace must be 16-byte aligned (V is read as 16-byte vectors)");
    return ONECAT_ERR_INVALID_ARG;
  }
  // The prep kernel reads dt_bias as float4 and g_raw as 4 halves (uint2).
  if (reinterpret_cast<uintptr_t>(desc->dt_bias) % 16 != 0 || reinterpret_cast<uintptr_t>(desc->g_raw) % 8 != 0) {
    onecat::detail::set_last_error(
        "onecat_kda_chunk_prefill_forward: dt_bias must be 16-byte and g_raw 8-byte aligned (read as float4 and "
        "4-half vectors)");
    return ONECAT_ERR_INVALID_ARG;
  }
  const WorkspaceLayout layout = workspace_layout(desc->num_tokens, desc->num_seqs, desc->num_heads);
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
  const dim3 grid(static_cast<unsigned int>(chunk_capacity(desc->num_tokens, desc->num_seqs)),
                  static_cast<unsigned int>(desc->num_heads));
  const PrepArgs prep{static_cast<const __half*>(desc->qkv),
                      static_cast<const __half*>(desc->g_raw),
                      static_cast<const __half*>(desc->beta_raw),
                      static_cast<const float*>(desc->a_log),
                      static_cast<const float*>(desc->dt_bias),
                      desc->state_slots,
                      desc->query_start_loc,
                      reinterpret_cast<float*>(ws + layout.g_cum),
                      reinterpret_cast<__half*>(ws + layout.a_bar),
                      reinterpret_cast<__half*>(ws + layout.p_mat),
                      reinterpret_cast<__half*>(ws + layout.k_tilde),
                      reinterpret_cast<__half*>(ws + layout.q_tilde),
                      reinterpret_cast<__half*>(ws + layout.k_gate),
                      desc->num_seqs,
                      desc->num_heads,
                      desc->num_tokens,
                      desc->qkv_row_stride,
                      desc->beta_row_stride,
                      desc->lower_bound,
                      desc->scale};
  kda_chunk_prep_kernel<<<grid, kWyThreads, 0, cu_stream>>>(prep);
  OnecatStatus launched = onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_kda_chunk_prefill_forward");
  if (launched != ONECAT_OK) {
    return launched;
  }
  int device = 0;
  launched = onecat::detail::check_cuda(cudaGetDevice(&device), "onecat_kda_chunk_prefill_forward");
  if (launched != ONECAT_OK) {
    return launched;
  }
  const RecurrentArgs recurrent{static_cast<const __half*>(desc->qkv),
                                reinterpret_cast<const __half*>(ws + layout.a_bar),
                                reinterpret_cast<const __half*>(ws + layout.p_mat),
                                reinterpret_cast<const __half*>(ws + layout.k_tilde),
                                reinterpret_cast<const __half*>(ws + layout.q_tilde),
                                reinterpret_cast<const __half*>(ws + layout.k_gate),
                                reinterpret_cast<const float*>(ws + layout.g_cum),
                                static_cast<float*>(desc->ssm_state),
                                static_cast<float*>(desc->output),
                                desc->state_slots,
                                desc->query_start_loc,
                                desc->num_seqs,
                                desc->num_tokens,
                                desc->num_heads,
                                desc->qkv_row_stride};
  // The kernel follows the architecture of the device the stream runs on (never device 0).
  if (onecat::kda_chunk::recurrence_arch(device) == onecat::sm70::KernelArch::kSm75) {
    return onecat::sm75::kda_chunk_recurrence_launch(recurrent, cu_stream, device);
  }
  return launch_volta_recurrence(recurrent, cu_stream, device);
}

}  // extern "C"
