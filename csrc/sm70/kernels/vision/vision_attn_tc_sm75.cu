// SPDX-License-Identifier: Apache-2.0
// Turing (sm_75) tensor-core varlen vision self-attention (head_dim 64, FP16; see vision_attn_tc.h):
// mma.sync.m16n8k8 + ldmatrix instead of the emulated m8n8k4 of vision_attn_tc.cu.
//
// One CTA = 4 warps = 64 query rows of one head; a warp owns 16 consecutive rows (g = lane / 4,
// t = lane % 4: rows g and g + 8). Per 32-key tile:
//   S (16 x 32) = Q K^T   A = Q fragments held in registers for the whole kernel, B = K through ldmatrix
//   O (16 x 64) += P V    A = P straight from the S accumulators (the C layout of m16n8k8 is the A layout
//                         of the next product), B = V through ldmatrix.trans
// Row statistics are over the four lanes of a row (shuffle over t); the sum l is kept per lane and
// reduced once in the epilogue. Attention is bidirectional and bounded per row to the image of that row
// (vision_common.cuh), a query tile may straddle images. The K/V tile of the next iteration is loaded into
// registers while the current one is computed (no cp.async on Turing).
// STRICT HYGIENE: Zero Torch / Python / getenv. lmem == 0.

#include "kernels/vision/vision_attn_tc.h"

#include "kernels/attention/paged_attn_common.cuh"
#include "kernels/common/ldmatrix_sm75.cuh"
#include "kernels/common/mma_sm75.cuh"
#include "kernels/vision/vision_common.cuh"

namespace onecat::sm75 {
namespace {

using onecat::vision::ImageSpan;
using onecat::vision::image_span_of_token;
using onecat::vision::kVarlenSdpaTcHeadDim;
using onecat::vision::VarlenSdpaTcArgs;

constexpr int kHeadDim = kVarlenSdpaTcHeadDim;
constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kBm = kWarps * 16;     // query rows per CTA
constexpr int kBn = 32;              // keys per tile
constexpr int kLd = kHeadDim + 8;    // padded tile row (halves): conflict-free ldmatrix rows
constexpr int kKSteps = kHeadDim / 8;  // k8 steps of the QK product
constexpr int kSTiles = kBn / 8;     // n8 tiles of S = k8 steps of the PV product
constexpr int kOTiles = kHeadDim / 8;  // n8 tiles of O
constexpr int kTileVecs = kBn * kHeadDim / 8 / kThreads;  // 16-byte loads per thread and matrix

// Warp-wide max / sum over the four lanes that share g = lane >> 2 (lane bits 0..1), the lanes that
// together hold one row of a C fragment.
__device__ __forceinline__ float max_over_t(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
}

__device__ __forceinline__ float sum_over_t(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v + __shfl_xor_sync(0xFFFFFFFFu, v, 2);
}

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}

// The keys [kv_tile, kv_tile + 32) of K and V into registers (rows behind kv_end: 0).
__device__ __forceinline__ void load_kv_tile(const VarlenSdpaTcArgs& a,
                                             int32_t head, int32_t kv_tile,
                                             int32_t kv_end, int32_t tid,
                                             uint4 (&k_reg)[kTileVecs],
                                             uint4 (&v_reg)[kTileVecs]) {
#pragma unroll
  for (int i = 0; i < kTileVecs; ++i) {
    const int idx = tid + i * kThreads;
    const int row = idx >> 3;
    const int c8 = idx & 7;
    const int32_t pos = kv_tile + row;
    k_reg[i] = make_uint4(0u, 0u, 0u, 0u);
    v_reg[i] = make_uint4(0u, 0u, 0u, 0u);
    if (pos < kv_end) {
      const int64_t off =
          (static_cast<int64_t>(pos) * a.num_heads + head) * kHeadDim + c8 * 8;
      k_reg[i] = __ldg(reinterpret_cast<const uint4*>(a.k + off));
      v_reg[i] = __ldg(reinterpret_cast<const uint4*>(a.v + off));
    }
  }
}

__global__ __launch_bounds__(kThreads, 4) void vision_varlen_sdpa_tc_sm75_kernel(
    const VarlenSdpaTcArgs a) {
  __shared__ alignas(16) __half s_k[kBn * kLd];
  __shared__ alignas(16) __half s_v[kBn * kLd];

  const int32_t tile_base = static_cast<int32_t>(blockIdx.x) * kBm;
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t g = lane >> 2;
  const int32_t t = lane & 3;

  const int32_t valid_end = onecat::vision::valid_token_end(
      a.total_tokens, a.cu_seqlens, a.num_images);
  if (tile_base >= valid_end) {
    return;
  }
  const ImageSpan keys = onecat::vision::key_span_of_tile(
      tile_base, kBm, valid_end, a.cu_seqlens, a.num_images);

  // This lane's two query rows and the images they attend.
  const int32_t row_a = tile_base + warp * 16 + g;
  const int32_t row_b = row_a + 8;
  const ImageSpan span_a =
      image_span_of_token(row_a, valid_end, a.cu_seqlens, a.num_images);
  const ImageSpan span_b =
      image_span_of_token(row_b, valid_end, a.cu_seqlens, a.num_images);

  // A fragments of Q (rows g and g + 8, d = 8 kk + 2 t, +1) straight from global memory; rows
  // behind the valid range are zero and fully masked below.
  uint32_t q_frag[kKSteps][2];
#pragma unroll
  for (int kk = 0; kk < kKSteps; ++kk) {
    q_frag[kk][0] = 0u;
    q_frag[kk][1] = 0u;
    if (row_a < valid_end) {
      q_frag[kk][0] = __ldg(reinterpret_cast<const uint32_t*>(
          a.q + (static_cast<int64_t>(row_a) * a.num_heads + head) * kHeadDim +
          kk * 8 + 2 * t));
    }
    if (row_b < valid_end) {
      q_frag[kk][1] = __ldg(reinterpret_cast<const uint32_t*>(
          a.q + (static_cast<int64_t>(row_b) * a.num_heads + head) * kHeadDim +
          kk * 8 + 2 * t));
    }
  }

  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_log2 = a.softmax_scale * kLog2E;

  float o_acc[kOTiles][4];
#pragma unroll
  for (int j = 0; j < kOTiles; ++j) {
#pragma unroll
    for (int c = 0; c < 4; ++c) o_acc[j][c] = 0.0f;
  }
  float m_a = -FLT_MAX, l_a = 0.0f, m_b = -FLT_MAX, l_b = 0.0f;

  uint4 k_reg[kTileVecs];
  uint4 v_reg[kTileVecs];
  load_kv_tile(a, head, keys.begin, keys.end, tid, k_reg, v_reg);

  for (int32_t kv_tile = keys.begin; kv_tile < keys.end; kv_tile += kBn) {
#pragma unroll
    for (int i = 0; i < kTileVecs; ++i) {
      const int idx = tid + i * kThreads;
      const int row = idx >> 3;
      const int c8 = idx & 7;
      *reinterpret_cast<uint4*>(s_k + row * kLd + c8 * 8) = k_reg[i];
      *reinterpret_cast<uint4*>(s_v + row * kLd + c8 * 8) = v_reg[i];
    }
    __syncthreads();
    if (kv_tile + kBn < keys.end) {
      load_kv_tile(a, head, kv_tile + kBn, keys.end, tid, k_reg, v_reg);
    }

    // S = Q K^T: lane i addresses key row i, so matrix m of the x4 load is the B fragment of the
    // 8-key tile m.
    float s[kSTiles][4];
#pragma unroll
    for (int m = 0; m < kSTiles; ++m) {
#pragma unroll
      for (int c = 0; c < 4; ++c) s[m][c] = 0.0f;
    }
#pragma unroll
    for (int kk = 0; kk < kKSteps; ++kk) {
      uint32_t r[4];
      ldmatrix_x4(r, s_k + lane * kLd + kk * 8);
#pragma unroll
      for (int m = 0; m < kSTiles; ++m) {
        mma_m16n8k8_f16_f32(s[m], q_frag[kk][0], q_frag[kk][1], r[m]);
      }
    }

    // Masked scores (log2 domain) and the row maxima of this tile: s[m][c] is row a for c < 2, row b
    // for c >= 2, key kv_tile + 8 m + 2 t + (c & 1).
    float tile_max_a = -FLT_MAX;
    float tile_max_b = -FLT_MAX;
#pragma unroll
    for (int m = 0; m < kSTiles; ++m) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const bool upper = (c >> 1) != 0;
        const ImageSpan& span = upper ? span_b : span_a;
        const int32_t key = kv_tile + m * 8 + 2 * t + (c & 1);
        const bool visible = (key >= span.begin) && (key < span.end);
        s[m][c] = visible ? (s[m][c] * scale_log2) : -FLT_MAX;
        if (upper) {
          tile_max_b = fmaxf(tile_max_b, s[m][c]);
        } else {
          tile_max_a = fmaxf(tile_max_a, s[m][c]);
        }
      }
    }
    tile_max_a = max_over_t(tile_max_a);
    tile_max_b = max_over_t(tile_max_b);
    // A row without a visible key in this tile keeps its statistics (alpha = 1, P = 0).
    const float m_new_a = (tile_max_a > -1e30f) ? fmaxf(m_a, tile_max_a) : m_a;
    const float m_new_b = (tile_max_b > -1e30f) ? fmaxf(m_b, tile_max_b) : m_b;
    const float alpha_a = fast_exp2(m_a - m_new_a);
    const float alpha_b = fast_exp2(m_b - m_new_b);
    m_a = m_new_a;
    m_b = m_new_b;

    // P (FP16 A fragments of the PV product) and the per-lane partial row sums.
    uint32_t p_frag[kSTiles][2];
    float sum_a = 0.0f;
    float sum_b = 0.0f;
#pragma unroll
    for (int m = 0; m < kSTiles; ++m) {
      float p[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float m_row = (c >> 1) ? m_b : m_a;
        p[c] = (s[m][c] > -1e30f) ? fast_exp2(s[m][c] - m_row) : 0.0f;
      }
      sum_a += p[0] + p[1];
      sum_b += p[2] + p[3];
      p_frag[m][0] = pack_half2(p[0], p[1]);
      p_frag[m][1] = pack_half2(p[2], p[3]);
    }
    l_a = l_a * alpha_a + sum_a;
    l_b = l_b * alpha_b + sum_b;
#pragma unroll
    for (int j = 0; j < kOTiles; ++j) {
      o_acc[j][0] *= alpha_a;
      o_acc[j][1] *= alpha_a;
      o_acc[j][2] *= alpha_b;
      o_acc[j][3] *= alpha_b;
    }

    // O += P V: matrix q of the x4.trans load is the B fragment of the 8-dimension tile 4 jp + q for
    // the 8 keys of k step kk (lane i addresses key row 8 kk + (i & 7), dimension block i >> 3).
#pragma unroll
    for (int kk = 0; kk < kSTiles; ++kk) {
#pragma unroll
      for (int jp = 0; jp < kOTiles / 4; ++jp) {
        uint32_t r[4];
        ldmatrix_x4_trans(r, s_v + (kk * 8 + (lane & 7)) * kLd +
                                 (jp * 4 + (lane >> 3)) * 8);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          mma_m16n8k8_f16_f32(o_acc[jp * 4 + q], p_frag[kk][0], p_frag[kk][1],
                              r[q]);
        }
      }
    }
    __syncthreads();
  }

  // Epilogue: normalize and store the two rows of this lane (4 B per lane and 8-dimension block).
  const float inv_a = 1.0f / sum_over_t(l_a);
  const float inv_b = 1.0f / sum_over_t(l_b);
#pragma unroll
  for (int j = 0; j < kOTiles; ++j) {
    if (row_a < valid_end) {
      *reinterpret_cast<uint32_t*>(
          a.output + (static_cast<int64_t>(row_a) * a.num_heads + head) * kHeadDim +
          j * 8 + 2 * t) =
          pack_half2(o_acc[j][0] * inv_a, o_acc[j][1] * inv_a);
    }
    if (row_b < valid_end) {
      *reinterpret_cast<uint32_t*>(
          a.output + (static_cast<int64_t>(row_b) * a.num_heads + head) * kHeadDim +
          j * 8 + 2 * t) =
          pack_half2(o_acc[j][2] * inv_b, o_acc[j][3] * inv_b);
    }
  }
}

}  // namespace

OnecatStatus launch_vision_varlen_sdpa_tc(const VarlenSdpaTcArgs& args,
                                          cudaStream_t stream) {
  const dim3 grid(
      static_cast<unsigned int>(onecat::sm70::ceil_div(args.total_tokens, kBm)),
      static_cast<unsigned int>(args.num_heads), 1u);
  vision_varlen_sdpa_tc_sm75_kernel<<<grid, kThreads, 0, stream>>>(args);
  return onecat::sm70::check_kernel_launch("vision_varlen_sdpa_tc_sm75_kernel");
}

}  // namespace onecat::sm75
