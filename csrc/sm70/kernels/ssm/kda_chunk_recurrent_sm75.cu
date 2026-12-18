// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 SSM: KDA chunk recurrence on Turing (sm_75), mma.sync.m16n8k8 + ldmatrix.
//
// The chunk loop, prefetch and staging are the shared ones of kda_chunk_recurrent_common.cuh (the
// Volta kernel in kda_chunk_prefill.cu runs the same loop); this policy maps the four products onto
// the m16n8k8 fragments of Turing, whose tensor cores run at full rate where the m8n8k4 of Volta does not.
//
// Mapping (8 warps, the 64 x 32 output tiles of u, vd and O are 4 x 4 tiles of 16 x 8):
//   u, vd, O   M = tokens, N = V columns: warp w owns token rows 16 (w & 3) .. +16 and the two
//              n-tiles 2 (w >> 2), 2 (w >> 2) + 1. A (K~, Q~, A_bar, P) comes from ldmatrix of the
//              row-major tile, B (H_old, u, vd: [k][n] in shared memory) from ldmatrix.trans.
//   H update   M = K channels, N = V columns, reduction over the 64 tokens: warp w owns the 16 K rows
//              16 w .. +16 and all four n-tiles, so the state stays in 16 registers of the lane. A is
//              Kg^T (ldmatrix.trans of the [token][k] tile Kg), B = vd (ldmatrix.trans).
// An 8-column n-tile is one dynamic-scale group of slice_q_scale, as the quad of the Volta kernel.
// Shared memory: the tiles read through ldmatrix.trans carry 40 halves per row (80 bytes: eight rows hit
// eight distinct 16-byte bank groups), the Volta layout needs 32; 65 152 bytes of the 64 KiB of a block.
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero env lookups. lmem == 0.

#include "kda_chunk_recurrent_sm75.h"

#include "../common/mma_sm75.cuh"

namespace onecat::sm75 {
namespace {

using namespace onecat::chunk_wy;
using namespace onecat::kda_chunk;

constexpr int kTiles = kRecBv / 8;  // n8 tiles of the V slice (= dynamic-scale groups)

// FP32 accumulators of the two n-tiles of a warp's 16 token rows: [n-tile][c0..c3].
struct TokenTiles {
  float c[2][4];
  __device__ __forceinline__ void zero() {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int i = 0; i < 4; ++i) c[j][i] = 0.0f;
    }
  }
  __device__ __forceinline__ void add(const TokenTiles& o) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int i = 0; i < 4; ++i) c[j][i] += o.c[j][i];
    }
  }
};

struct TuringMma {
  static constexpr bool kStaggerPrefetch = false;

  struct __align__(16) Smem {
    __half s_a[64][136];  // K~, then Q~ (136 = 128 + 8 halves of padding against bank conflicts)
    __half s_b[64][136];  // Kg
    __half s_ap[64][72];  // A_bar, then P
    __half s_h[128][40];  // H_old scaled to FP16, [K][V slice]
    __half s_v[64][40];   // V, then u
    __half s_vd[64][40];  // vd
    float s_decay[128];   // 2^G_last of the chunk per K channel
    float warp_max[8][4]; // max |H| per warp and 8-column n-tile, input of slice_q_scale
  };

  __device__ __forceinline__ static void stage_v(Smem& sm, int32_t tid, const uint4& v) {
    *reinterpret_cast<uint4*>(&sm.s_v[tid >> 2][(tid & 3) * 8]) = v;
  }

  struct Lane {
    int32_t warp, lane, g, t, token_tile, col_pair;
    __device__ Lane() {
      warp = static_cast<int32_t>(threadIdx.x) >> 5;
      lane = static_cast<int32_t>(threadIdx.x) & 31;
      g = lane >> 2;
      t = lane & 3;
      token_tile = warp & 3;
      col_pair = warp >> 2;
    }
    // First V column (within the slice) of this warp's n-tile j and the column pair of this lane.
    __device__ __forceinline__ int32_t col(int32_t j) const { return col_pair * 16 + j * 8 + 2 * t; }
    __device__ __forceinline__ int32_t row0() const { return token_tile * 16 + g; }
  };

  // The 8 V columns of an n-tile share one dynamic scale; has_h: any n-tile of the CTA holds a non-zero state.
  struct Scales {
    float s_scale[kTiles], inv_s_scale[kTiles];
    bool has_h = false;
    __device__ __forceinline__ void compute(const float (*warp_max)[4], const Lane&) {
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        bool tile_has_h = false;
        slice_q_scale(warp_max, j, s_scale[j], inv_s_scale[j], tile_has_h);
        has_h = has_h || tile_has_h;
      }
    }
    // Scale of n-tile j of this warp's column pair (the pair is warp-uniform: no dynamic register index).
    __device__ __forceinline__ float of_pair(int32_t col_pair, int32_t j) const {
      return col_pair == 0 ? s_scale[j] : s_scale[2 + j];
    }
  };

  // State [V][K] of the slot: this lane holds K rows 16 w + g and +8 of the four n-tiles
  // (c0,c1: row g, V columns 2t,2t+1; c2,c3: row g + 8).
  struct State {
    float h[kTiles][4];

    __device__ __forceinline__ void load(const float* st_head, int32_t col_start, const Lane& l) {
      const int32_t kr = l.warp * 16 + l.g;
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        const int32_t vc = col_start + j * 8 + 2 * l.t;
        auto rd = [&](int32_t k, int32_t v) -> float {
          return __ldg(st_head + static_cast<int64_t>(v) * kHeadDim + k);
        };
        h[j][0] = rd(kr, vc);
        h[j][1] = rd(kr, vc + 1);
        h[j][2] = rd(kr + 8, vc);
        h[j][3] = rd(kr + 8, vc + 1);
      }
    }

    __device__ __forceinline__ void store(float* st_head, int32_t col_start, const Lane& l) const {
      const int32_t kr = l.warp * 16 + l.g;
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        float* column = st_head + static_cast<int64_t>(col_start + j * 8 + 2 * l.t) * kHeadDim;
        column[kr] = h[j][0];
        column[kHeadDim + kr] = h[j][1];
        column[kr + 8] = h[j][2];
        column[kHeadDim + kr + 8] = h[j][3];
      }
    }

    // Input of slice_q_scale for the next chunk: max |H| of this warp per n-tile.
    __device__ __forceinline__ void publish_max(Smem& sm, const Lane& l) const {
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        float m = fmaxf(fmaxf(fabsf(h[j][0]), fabsf(h[j][1])), fmaxf(fabsf(h[j][2]), fabsf(h[j][3])));
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
          m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, mask));
        }
        if (l.lane == 0) {
          sm.warp_max[l.warp][j] = m;
        }
      }
    }

    __device__ __forceinline__ void stage_half(Smem& sm, const Scales& sc, const Lane& l) const {
      const int32_t kr = l.warp * 16 + l.g;
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        const float inv = sc.inv_s_scale[j];
        *reinterpret_cast<half2*>(&sm.s_h[kr][j * 8 + 2 * l.t]) = __floats2half2_rn(h[j][0] * inv, h[j][1] * inv);
        *reinterpret_cast<half2*>(&sm.s_h[kr + 8][j * 8 + 2 * l.t]) = __floats2half2_rn(h[j][2] * inv, h[j][3] * inv);
      }
    }

    __device__ __forceinline__ void decay_rows(const Smem& sm, const Lane& l) {
      const float lo = sm.s_decay[l.warp * 16 + l.g];
      const float hi = sm.s_decay[l.warp * 16 + l.g + 8];
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        h[j][0] *= lo;
        h[j][1] *= lo;
        h[j][2] *= hi;
        h[j][3] *= hi;
      }
    }
  };

  // Address of the ldmatrix row this lane supplies. Matrix index lane >> 3; rows are consecutive within a matrix.
  // A tile [token][k] (non-transposed A): matrices (rows 0-7, k), (rows 8-15, k), (rows 0-7, k+8), (rows 8-15, k+8).
  template <int kStride>
  __device__ __forceinline__ static void load_a(uint32_t (&a)[4], const __half (*tile)[kStride], int32_t row_base,
                                                int32_t k0, const Lane& l) {
    ldmatrix_x4(a, &tile[row_base + (l.lane & 7) + ((l.lane >> 3) & 1) * 8][k0 + (l.lane >> 4) * 8]);
  }

  // B from a row-major [k][n] tile: matrices (k, n-tile 0), (k, n-tile 1), (k+8, n-tile 0), (k+8, n-tile 1)
  // of this warp's column pair; b[0], b[1] serve k-step k, b[2], b[3] k-step k + 8.
  template <int kStride>
  __device__ __forceinline__ static void load_b(uint32_t (&b)[4], const __half (*tile)[kStride], int32_t k0,
                                                const Lane& l) {
    ldmatrix_x4_trans(b, &tile[k0 + (l.lane >> 4) * 8 + (l.lane & 7)][l.col_pair * 16 + ((l.lane >> 3) & 1) * 8]);
  }

  // acc += A[16 token rows][K steps of 16] * B, two independent accumulation chains (even / odd k-step).
  template <int kK, int kAStride, int kBStride>
  __device__ __forceinline__ static void times(const __half (*a_tile)[kAStride], const __half (*b_tile)[kBStride],
                                               TokenTiles& acc, const Lane& l) {
    TokenTiles odd;
    odd.zero();
#pragma unroll
    for (int32_t k0 = 0; k0 < kK; k0 += 16) {
      uint32_t a[4], b[4];
      load_a(a, a_tile, l.token_tile * 16, k0, l);
      load_b(b, b_tile, k0, l);
      mma_m16n8k8_f16_f32(acc.c[0], a[0], a[1], b[0]);
      mma_m16n8k8_f16_f32(acc.c[1], a[0], a[1], b[1]);
      mma_m16n8k8_f16_f32(odd.c[0], a[2], a[3], b[2]);
      mma_m16n8k8_f16_f32(odd.c[1], a[2], a[3], b[3]);
    }
    acc.add(odd);
  }

  // u = V - K~ H_old, in place in s_v.
  __device__ __forceinline__ static void u_step(Smem& sm, const Scales& sc, const Lane& l) {
    TokenTiles u;
    u.zero();
    times<kHeadDim>(sm.s_a, sm.s_h, u, l);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float s = sc.of_pair(l.col_pair, j);
      __half* top = &sm.s_v[l.row0()][l.col(j)];
      __half* bottom = &sm.s_v[l.row0() + 8][l.col(j)];
      const float2 v_top = __half22float2(*reinterpret_cast<const half2*>(top));
      const float2 v_bottom = __half22float2(*reinterpret_cast<const half2*>(bottom));
      *reinterpret_cast<half2*>(top) = clamp_to_half2(v_top.x - s * u.c[j][0], v_top.y - s * u.c[j][1]);
      *reinterpret_cast<half2*>(bottom) = clamp_to_half2(v_bottom.x - s * u.c[j][2], v_bottom.y - s * u.c[j][3]);
    }
  }

  using VdAcc = TokenTiles;

  __device__ __forceinline__ static VdAcc vd_step(const Smem& sm, const Lane& l) {
    VdAcc vd;
    vd.zero();
    times<kChunk>(sm.s_ap, sm.s_v, vd, l);
    return vd;
  }

  __device__ __forceinline__ static void vd_store(Smem& sm, const VdAcc& vd, const Lane& l) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      *reinterpret_cast<half2*>(&sm.s_vd[l.row0()][l.col(j)]) = clamp_to_half2(vd.c[j][0], vd.c[j][1]);
      *reinterpret_cast<half2*>(&sm.s_vd[l.row0() + 8][l.col(j)]) = clamp_to_half2(vd.c[j][2], vd.c[j][3]);
    }
  }

  using OAcc = TokenTiles;

  // O = s_scale (Q~ H_old) + P vd.
  __device__ __forceinline__ static OAcc o_step(const Smem& sm, const Scales& sc, const Lane& l) {
    OAcc o;
    o.zero();
    if (sc.has_h) {
      times<kHeadDim>(sm.s_a, sm.s_h, o, l);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float s = sc.of_pair(l.col_pair, j);
#pragma unroll
        for (int i = 0; i < 4; ++i) o.c[j][i] *= s;
      }
    }
    times<kChunk>(sm.s_ap, sm.s_vd, o, l);
    return o;
  }

  __device__ __forceinline__ static void emit_output(const OAcc& o, float* output, int32_t num_heads, int32_t head,
                                                     int32_t col_start, int32_t left, int32_t valid_len,
                                                     const Lane& l) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int half_rows = 0; half_rows < 2; ++half_rows) {
        const int32_t row = l.row0() + half_rows * 8;
        if (row < valid_len) {
          __stcs(reinterpret_cast<float2*>(output + (static_cast<int64_t>(left + row) * num_heads + head) * kHeadDim +
                                           col_start + l.col(j)),
                 make_float2(o.c[j][2 * half_rows], o.c[j][2 * half_rows + 1]));
        }
      }
    }
  }

  // H += Kg^T vd: A = Kg^T (the [token][k] tile read transposed), B = vd (token = k, V = n).
  __device__ __forceinline__ static void update_state(const Smem& sm, State& state, const Lane& l) {
#pragma unroll
    for (int32_t t0 = 0; t0 < kChunk; t0 += 16) {
      uint32_t a[4], b_lo[4], b_hi[4];
      // matrices (tokens t0.., k 16w..), (tokens t0.., k 16w+8..), (tokens t0+8.., k 16w..), (tokens t0+8.., k 16w+8..)
      ldmatrix_x4_trans(a, &sm.s_b[t0 + (l.lane >> 4) * 8 + (l.lane & 7)][l.warp * 16 + ((l.lane >> 3) & 1) * 8]);
      // the four n-tiles of one 8-token block
      ldmatrix_x4_trans(b_lo, &sm.s_vd[t0 + (l.lane & 7)][(l.lane >> 3) * 8]);
      ldmatrix_x4_trans(b_hi, &sm.s_vd[t0 + 8 + (l.lane & 7)][(l.lane >> 3) * 8]);
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        mma_m16n8k8_f16_f32(state.h[j], a[0], a[1], b_lo[j]);
      }
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        mma_m16n8k8_f16_f32(state.h[j], a[2], a[3], b_hi[j]);
      }
    }
  }
};
static_assert(sizeof(TuringMma::Smem) <= 65536u, "the recurrence must fit the 64 KiB of a Turing block");

// Name contains "kda_chunk_recurrent": the register allowlist of onecat audit-ptx covers it like the Volta kernel.
__global__ __launch_bounds__(kRecThreads, 1) void kda_chunk_recurrent_sm75_kernel(RecurrentArgs args) {
  extern __shared__ __align__(16) char raw_smem[];
  run_recurrence<TuringMma>(args, *reinterpret_cast<TuringMma::Smem*>(raw_smem));
}

}  // namespace

OnecatStatus kda_chunk_recurrence_launch(const RecurrentArgs& args, cudaStream_t stream, int device) {
  // The limit is that of the device the stream runs on: Turing offers 64 KiB per block.
  static onecat::sm70::FuncAttrOnce opt_in;
  OnecatStatus st = opt_in.ensure(reinterpret_cast<const void*>(kda_chunk_recurrent_sm75_kernel), device,
                                  sizeof(TuringMma::Smem), onecat::sm70::FuncAttrOnce::kNoCarveout,
                                  "onecat_kda_chunk_prefill_forward");
  if (st != ONECAT_OK) {
    return st;
  }
  kda_chunk_recurrent_sm75_kernel<<<recurrent_grid(args), kRecThreads, sizeof(TuringMma::Smem), stream>>>(args);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_kda_chunk_prefill_forward");
}

}  // namespace onecat::sm75
