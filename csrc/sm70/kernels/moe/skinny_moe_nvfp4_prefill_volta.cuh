// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Modified by 1CatAI. Incorporated vLLM portions retain Apache-2.0. See NOTICE.
// Volta (HMMA.884) NVFP4 MoE prefill kernels: the double-buffered shared-memory W13 + SwiGLU/GeGLU
// and W2 kernels and the A-tile helpers they share. Included by skinny_moe_nvfp4_prefill.cu inside
// its anonymous namespace, for lib1cat_sm70.so only; lib1cat_sm75.so runs the Turing kernels of
// skinny_moe_nvfp4_prefill_sm75.cu.
#pragma once

__device__ __forceinline__ void nvfp4_dequant16_to_smem(
    uint2 q_reg, uint8_t sc_reg, uint4& dst_lo, uint4& dst_hi) {
  const half2 sc7 = fp8_e4m3_to_half2_pow7_dup(sc_reg);
  half2 a0, a1, a2, a3, b0, b1, b2, b3;
  dequant_nvfp4_qpn2_x8(q_reg.x, sc7, a0, a1, a2, a3);
  dequant_nvfp4_qpn2_x8(q_reg.y, sc7, b0, b1, b2, b3);
  dst_lo = make_uint4(h2_bits(a0), h2_bits(a1), h2_bits(a2), h2_bits(a3));
  dst_hi = make_uint4(h2_bits(b0), h2_bits(b1), h2_bits(b2), h2_bits(b3));
}

__device__ __forceinline__ void nvfp4_pf_load_a_tile(
    const half* a_row_ptr0, const half* a_row_ptr1, int k_off, bool has_band2,
    int tid, uint4& a_reg0, uint4& a_reg1) {
  a_reg0 = a_row_ptr0
               ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr0 + k_off))
               : make_uint4(0u, 0u, 0u, 0u);
  if (has_band2 && tid < 128) {
    a_reg1 = a_row_ptr1
                 ? __ldg(reinterpret_cast<const uint4*>(a_row_ptr1 + k_off))
                 : make_uint4(0u, 0u, 0u, 0u);
  }
}

template <int kBM, int kAsStride>
__device__ __forceinline__ void nvfp4_pf_store_a_tile(
    half (&As)[kBM][kAsStride], int a_r0, int a_r1, int a_c, bool has_band2,
    int tid, const uint4& a_reg0, const uint4& a_reg1) {
  *reinterpret_cast<uint4*>(&As[a_r0][a_c]) = a_reg0;
  if (has_band2 && tid < 128) {
    *reinterpret_cast<uint4*>(&As[a_r1][a_c]) = a_reg1;
  }
}

// Band-striped HMMA884 k=16 step (1..3 bands, row stride kRowStep = 32 or 64).
// Interleaves .x/.y across all active bands before .z/.w to hide HMMA latency;
// all accumulator indices are compile-time constants -> guaranteed lmem == 0B.
template <int kBands, int kRowStep, int kMaxBands, int kBM, int kAsStride>
__device__ __forceinline__ void nvfp4_pf_mma_k16_bands(
    float (&c0)[kMaxBands][8], float (&c1)[kMaxBands][8],
    const half (&As)[kBM][kAsStride], const uint4 (&Bs_lo)[4][2][32],
    const uint4 (&Bs_hi)[4][2][32], int b0_idx, int b1_idx, int g, int lane,
    int rr0, int k_col) {
  static_assert(kBands >= 1 && kBands <= kMaxBands, "kBands out of range");
  static_assert(kBM == kNvfp4PfTileM, "As row count must match kNvfp4PfTileM");
  constexpr int kB1 = (kMaxBands >= 2) ? 1 : 0;
  constexpr int kB2 = (kMaxBands >= 3) ? 2 : 0;
  auto k8 = [&](const uint4& ba, const uint4& bb, int col) {
    const uint4 a0 = *reinterpret_cast<const uint4*>(&As[rr0][col]);
    [[maybe_unused]] uint4 a1{}, a2{};
    if constexpr (kBands >= 2)
      a1 = *reinterpret_cast<const uint4*>(&As[rr0 + kRowStep][col]);
    if constexpr (kBands >= 3)
      a2 = *reinterpret_cast<const uint4*>(&As[rr0 + 2 * kRowStep][col]);
    mma_m8n8k4_f32(c0[0], a0.x, a0.y, ba.x, ba.y);
    mma_m8n8k4_f32(c1[0], a0.x, a0.y, bb.x, bb.y);
    if constexpr (kBands >= 2) {
      mma_m8n8k4_f32(c0[kB1], a1.x, a1.y, ba.x, ba.y);
      mma_m8n8k4_f32(c1[kB1], a1.x, a1.y, bb.x, bb.y);
    }
    if constexpr (kBands >= 3) {
      mma_m8n8k4_f32(c0[kB2], a2.x, a2.y, ba.x, ba.y);
      mma_m8n8k4_f32(c1[kB2], a2.x, a2.y, bb.x, bb.y);
    }
    mma_m8n8k4_f32(c0[0], a0.z, a0.w, ba.z, ba.w);
    mma_m8n8k4_f32(c1[0], a0.z, a0.w, bb.z, bb.w);
    if constexpr (kBands >= 2) {
      mma_m8n8k4_f32(c0[kB1], a1.z, a1.w, ba.z, ba.w);
      mma_m8n8k4_f32(c1[kB1], a1.z, a1.w, bb.z, bb.w);
    }
    if constexpr (kBands >= 3) {
      mma_m8n8k4_f32(c0[kB2], a2.z, a2.w, ba.z, ba.w);
      mma_m8n8k4_f32(c1[kB2], a2.z, a2.w, bb.z, bb.w);
    }
  };
  {
    const uint4 ba = Bs_lo[b0_idx][g][lane], bb = Bs_lo[b1_idx][g][lane];
    k8(ba, bb, k_col);
  }
  {
    const uint4 ba = Bs_hi[b0_idx][g][lane], bb = Bs_hi[b1_idx][g][lane];
    k8(ba, bb, k_col + 8);
  }
}

template <int kBands, int kRowStep, int kMaxBands, int kBM, int kAsStride>
__device__ __forceinline__ void nvfp4_pf_mma_k32_bands(
    float (&c0)[kMaxBands][8], float (&c1)[kMaxBands][8],
    const half (&As)[kBM][kAsStride], const uint4 (&Bs_lo)[4][2][32],
    const uint4 (&Bs_hi)[4][2][32], int b0_idx, int b1_idx, int lane, int rr0,
    int k_col) {
  nvfp4_pf_mma_k16_bands<kBands, kRowStep>(c0, c1, As, Bs_lo, Bs_hi, b0_idx,
                                           b1_idx, 0, lane, rr0, k_col);
  nvfp4_pf_mma_k16_bands<kBands, kRowStep>(c0, c1, As, Bs_lo, Bs_hi, b0_idx,
                                           b1_idx, 1, lane, rr0, k_col + 16);
}


// ============================================================================
// W13: Double-Buffered SMEM HMMA884 W13 + SwiGLU/GeGLU (BM=96, BN=64x2, BK=32)
// ============================================================================

#include "skinny_moe_nvfp4_prefill_w13.cuh"

template <bool IsGeglu>
__device__ __forceinline__ void nvfp4_pf_w13_store_band(
    half (&s_out)[kNvfp4PfTileM][72], const float (&cg)[8],
    const float (&cu)[8], int base_row, int row_a, int nbase, int col_a,
    int rows_ep, float ep_sc, float swiglu_limit) {
  const int r0 = base_row + row_a;
  const int r2 = r0 + 2;
  if (r0 < rows_ep) {
    *reinterpret_cast<half2*>(&s_out[r0][nbase + col_a]) =
        nvfp4_pf_act_pair<IsGeglu>(cg[0], cg[1], cu[0], cu[1], ep_sc,
                                   swiglu_limit);
    *reinterpret_cast<half2*>(&s_out[r0][nbase + col_a + 4]) =
        nvfp4_pf_act_pair<IsGeglu>(cg[4], cg[5], cu[4], cu[5], ep_sc,
                                   swiglu_limit);
  }
  if (r2 < rows_ep) {
    *reinterpret_cast<half2*>(&s_out[r2][nbase + col_a]) =
        nvfp4_pf_act_pair<IsGeglu>(cg[2], cg[3], cu[2], cu[3], ep_sc,
                                   swiglu_limit);
    *reinterpret_cast<half2*>(&s_out[r2][nbase + col_a + 4]) =
        nvfp4_pf_act_pair<IsGeglu>(cg[6], cg[7], cu[6], cu[7], ep_sc,
                                   swiglu_limit);
  }
}

// S6: scales as six-bit planes (scale_format 1), VEC4 only.
template <bool Vec4, bool IsGeglu, bool S6>
__global__ __launch_bounds__(256, 2) void nvfp4_pf_w13_smem_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, float gscale_host,
    const half* __restrict__ x, half* __restrict__ act_sorted,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles, int inter, int K,
    float swiglu_limit) {
  static_assert(Vec4 || !S6, "scale planes exist for the VEC4 layout only");
  constexpr int BM = kNvfp4PfTileM;  // 96 (3 x 32-row bands)
  constexpr int BK = 32;
  constexpr int MB = 3;
  constexpr int AS_STRIDE = BK + 8;  // 40 halfs = 80 B (bank-conflict-free)

  const int half_tiles = inter >> 5;
  const int n_tiles = half_tiles << 1;
  const int n_y = (half_tiles + 1) >> 1;

  // 1D tile-outer, n_y-inner: all N-blocks of an M-tile co-execute and hit x in L2.
  const int bid = static_cast<int>(blockIdx.x);
  const int t_idx = bid / n_y;
  if (t_idx >= __ldg(num_tiles)) return;
  const int ny_idx = bid - t_idx * n_y;
  const int e = __ldg(tile_exp + t_idx);
  const int m_start = __ldg(tile_start + t_idx);
  const int rows = __ldg(tile_count + t_idx);
  if (rows <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const bool is_odd_tail = (ny_idx * 2 + 1 == half_tiles);
  const bool has_band2 = (rows > 64);

  union SharedW13Nvfp4 {
    struct {
      half As[2][BM][AS_STRIDE];  // 15,360 B (2 * 96 * 40 * 2)
      uint4 Bs_lo[2][4][2][32];   //  8,192 B (b_tile 0,2=gate, 1,3=up)
      uint4 Bs_hi[2][4][2][32];   //  8,192 B
    } ml;                         // 31,744 B <= 32 KiB -> 2 CTAs/SM @ 96 KiB
    half s_out[BM][72];           // 13,824 B (96 * 72 * 2)
  };
  static_assert(sizeof(SharedW13Nvfp4) == 31744,
                "SharedW13Nvfp4 expected 31,744 B");
  static_assert(sizeof(SharedW13Nvfp4) <= 32768,
                "SharedW13Nvfp4 exceeds 32 KiB SMEM budget");
  __shared__ __align__(16) SharedW13Nvfp4 smem;
  __shared__ int s_meta[4];  // [e, m_start, rows, ny_idx] frees 4 regs across K-loop
  if (tid == 0) {
    s_meta[0] = e;
    s_meta[1] = m_start;
    s_meta[2] = rows;
    s_meta[3] = ny_idx;
  }

  // Pass 0 (all 256 threads) covers rows 0..63; pass 1 (tid < 128) covers 64..95
  // and is completely skipped when rows <= 64.
  const int a_r0 = tid >> 2;
  const int a_r1 = 64 + a_r0;
  const int a_c = (tid & 3) * 8;
  const half* a_row_ptr0 =
      (a_r0 < rows)
          ? (x + static_cast<size_t>(__ldg(sorted_tok + m_start + a_r0)) * K +
             a_c)
          : nullptr;
  const half* a_row_ptr1 =
      (tid < 128 && a_r1 < rows)
          ? (x + static_cast<size_t>(__ldg(sorted_tok + m_start + a_r1)) * K +
             a_c)
          : nullptr;

  // Cooperative NVFP4 weight load+dequant across all 8 warps:
  // 4 logical tiles (g0, u0, g1, u1) x 2 K-groups (k+0..15, k+16..31).
  const int b_tile = wid >> 1;
  const int b_g = wid & 1;
  const int b_wn = b_tile >> 1;
  const int b_is_up = b_tile & 1;
  const int sc_shift = (b_g * 2 + b_is_up) * 8;
  const int b_tg = ny_idx * 2 + b_wn;
  const bool b_valid = (b_tg < half_tiles);
  const int b_tg_safe = b_valid ? b_tg : 0;

  const int G = K >> 4;
  const int n_ksteps = K >> 5;

  const uint4* cb_v4 = nullptr;
  const uint32_t* sb_v4 = nullptr;
  const uint2* cb_q2 = nullptr;
  const uint8_t* sb_q2 = nullptr;
  if constexpr (Vec4) {
    const size_t tb = static_cast<size_t>(e) * half_tiles + b_tg_safe;
    cb_v4 = reinterpret_cast<const uint4*>(qcodes) + tb * G * 32u + lane;
    sb_v4 = S6 ? reinterpret_cast<const uint32_t*>(qscales + tb * s6_w13_tile_bytes(G))
               : reinterpret_cast<const uint32_t*>(qscales) +
                     tb * n_ksteps * 32u + lane;
  } else {
    const int b_phys_tile = b_tg_safe + b_is_up * half_tiles;
    const size_t tb = static_cast<size_t>(e) * n_tiles + b_phys_tile;
    cb_q2 = reinterpret_cast<const uint2*>(qcodes) + tb * G * 32u + lane;
    sb_q2 = qscales + tb * G * 32u + lane;
  }

  uint32_t sc_chunk = 0u;  // S6: scale bytes of the current chunk of 4 steps
  auto load_b_raw = [&](int ks, uint2& q_out, uint8_t& sc_out) {
    if constexpr (Vec4) {
      const uint4 q4 =
          __ldg(cb_v4 + static_cast<size_t>(ks * 2 + b_g) * 32u);
      q_out = b_is_up ? make_uint2(q4.z, q4.w) : make_uint2(q4.x, q4.y);
      if constexpr (S6) {
        // Steps arrive in order: a new chunk of 4 steps is decoded at its first.
        if ((ks & 3) == 0)
          sc_chunk = s6_prefill_w13_decode(
              s6_prefill_w13_load(sb_v4, lane, ks >> 2), b_g, b_is_up);
        sc_out = static_cast<uint8_t>(sc_chunk >> (8 * (ks & 3)));
      } else {
        const uint32_t s4 = __ldg(sb_v4 + static_cast<size_t>(ks) * 32u);
        sc_out = static_cast<uint8_t>((s4 >> sc_shift) & 0xFFu);
      }
    } else {
      const size_t g_off = static_cast<size_t>(ks * 2 + b_g) * 32u;
      q_out = __ldg(cb_q2 + g_off);
      sc_out = __ldg(sb_q2 + g_off);
    }
  };

  {
    uint4 a_reg0{}, a_reg1{};
    nvfp4_pf_load_a_tile(a_row_ptr0, a_row_ptr1, 0, has_band2, tid, a_reg0,
                         a_reg1);
    uint2 q_reg0{};
    uint8_t sc_reg0 = 0u;
    if (b_valid) load_b_raw(0, q_reg0, sc_reg0);

    nvfp4_pf_store_a_tile(smem.ml.As[0], a_r0, a_r1, a_c, has_band2, tid,
                          a_reg0, a_reg1);
    if (b_valid) {
      nvfp4_dequant16_to_smem(q_reg0, sc_reg0,
                              smem.ml.Bs_lo[0][b_tile][b_g][lane],
                              smem.ml.Bs_hi[0][b_tile][b_g][lane]);
    }
  }
  __syncthreads();

  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);

  if (is_odd_tail) {
    // Full-8-warp odd-tail path (e.g. inter=160 -> half_tiles=5, ny_idx=2):
    // band 0 (wid*8) covers rows 0..63 across all 8 warps;
    // band 1 (64+wid*8, wid<4) covers rows 64..95 and is skipped if rows <= 64.
    const int m_off0 = wid * 8;
    const int m_off1 = 64 + m_off0;
    const bool valid0 = (m_off0 < rows);
    const bool valid1 = (wid < 4) && (m_off1 < rows);
    const int rr0 = m_off0 + r;

    float cg[2][8] = {};
    float cu[2][8] = {};

    auto run_odd_kloop = [&]<bool kHasBand2>() {
      uint4 a_reg0{}, a_reg1{};
      uint2 q_reg{};
      uint8_t sc_reg = 0u;
      int cur = 0;
      for (int ks = 0; ks < n_ksteps; ++ks) {
        const int nxt = cur ^ 1;
        const bool has_next = (ks + 1 < n_ksteps);
        if (has_next) {
          nvfp4_pf_load_a_tile(a_row_ptr0, a_row_ptr1, (ks + 1) * BK, kHasBand2,
                               tid, a_reg0, a_reg1);
          if (b_valid) load_b_raw(ks + 1, q_reg, sc_reg);
        }

        if constexpr (kHasBand2) {
          if (wid < 4) {
            nvfp4_pf_mma_k32_bands<2, 64>(cg, cu, smem.ml.As[cur],
                                          smem.ml.Bs_lo[cur],
                                          smem.ml.Bs_hi[cur], 0, 1, lane, rr0,
                                          0);
          } else {
            nvfp4_pf_mma_k32_bands<1, 64>(cg, cu, smem.ml.As[cur],
                                          smem.ml.Bs_lo[cur],
                                          smem.ml.Bs_hi[cur], 0, 1, lane, rr0,
                                          0);
          }
        } else {
          nvfp4_pf_mma_k32_bands<1, 64>(cg, cu, smem.ml.As[cur],
                                        smem.ml.Bs_lo[cur], smem.ml.Bs_hi[cur],
                                        0, 1, lane, rr0, 0);
        }

        if (has_next) {
          nvfp4_pf_store_a_tile(smem.ml.As[nxt], a_r0, a_r1, a_c, kHasBand2,
                                tid, a_reg0, a_reg1);
          if (b_valid) {
            nvfp4_dequant16_to_smem(q_reg, sc_reg,
                                    smem.ml.Bs_lo[nxt][b_tile][b_g][lane],
                                    smem.ml.Bs_hi[nxt][b_tile][b_g][lane]);
          }
          __syncthreads();
          cur = nxt;
        }
      }
    };
    if (has_band2) {
      run_odd_kloop.template operator()<true>();
    } else {
      run_odd_kloop.template operator()<false>();
    }

    __syncthreads();
    if (valid0) {
      const int e_ep = s_meta[0];
      const int rows_ep = s_meta[2];
      const float ep_sc =
          nvfp4_load_gscale(gscales, e_ep, gscale_host) * 128.0f;
      const int qp = (lane >> 2) & 3;
      const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
      const int col_a = (lane & 2);
      const int nbase = qp * 8;
      nvfp4_pf_w13_store_band<IsGeglu>(smem.s_out, cg[0], cu[0], m_off0, row_a,
                                       nbase, col_a, rows_ep, ep_sc,
                                       swiglu_limit);
      if (valid1) {
        nvfp4_pf_w13_store_band<IsGeglu>(smem.s_out, cg[1], cu[1], m_off1,
                                         row_a, nbase, col_a, rows_ep, ep_sc,
                                         swiglu_limit);
      }
    }
  } else {
    // Band-striped 4x2 warp layout: band mb in {0, 1, 2} maps wm to rows
    // mb * 32 + wm * 8 .. +7 so small tiles keep all 4 wm warps active and
    // skip unused bands cleanly (rows <= 32 -> 1 band, <= 64 -> 2 bands).
    const int wm = wid >> 1;
    const int wn = wid & 1;
    const int m_off0 = wm * 8;
    const bool valid0 = (m_off0 < rows);
    const bool valid1 = (m_off0 + 32 < rows);
    const bool valid2 = (m_off0 + 64 < rows);
    const int b0_idx = wn * 2;
    const int b1_idx = wn * 2 + 1;
    const int rr0 = m_off0 + r;

    float cg[MB][8] = {};
    float cu[MB][8] = {};

    auto run_main_kloop = [&]<int kBands>() {
      constexpr bool kB2 = (kBands == 3);
      uint4 a_reg0{}, a_reg1{};
      uint2 q_reg{};
      uint8_t sc_reg = 0u;
      int cur = 0;
      for (int ks = 0; ks < n_ksteps; ++ks) {
        const int nxt = cur ^ 1;
        const bool has_next = (ks + 1 < n_ksteps);
        if (has_next) {
          nvfp4_pf_load_a_tile(a_row_ptr0, a_row_ptr1, (ks + 1) * BK, kB2, tid,
                               a_reg0, a_reg1);
          load_b_raw(ks + 1, q_reg, sc_reg);
        }

        nvfp4_pf_mma_k32_bands<kBands, 32>(cg, cu, smem.ml.As[cur],
                                           smem.ml.Bs_lo[cur],
                                           smem.ml.Bs_hi[cur], b0_idx, b1_idx,
                                           lane, rr0, 0);

        if (has_next) {
          nvfp4_pf_store_a_tile(smem.ml.As[nxt], a_r0, a_r1, a_c, kB2, tid,
                                a_reg0, a_reg1);
          nvfp4_dequant16_to_smem(q_reg, sc_reg,
                                  smem.ml.Bs_lo[nxt][b_tile][b_g][lane],
                                  smem.ml.Bs_hi[nxt][b_tile][b_g][lane]);
          __syncthreads();
          cur = nxt;
        }
      }
    };
    if (rows > 64) {
      run_main_kloop.template operator()<3>();
    } else if (rows > 32) {
      run_main_kloop.template operator()<2>();
    } else {
      run_main_kloop.template operator()<1>();
    }

    __syncthreads();
    if (valid0) {
      const int e_ep = s_meta[0];
      const int rows_ep = s_meta[2];
      const float ep_sc =
          nvfp4_load_gscale(gscales, e_ep, gscale_host) * 128.0f;
      const int qp = (lane >> 2) & 3;
      const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
      const int col_a = (lane & 2);
      const int nbase = wn * 32 + qp * 8;
      nvfp4_pf_w13_store_band<IsGeglu>(smem.s_out, cg[0], cu[0], m_off0, row_a,
                                       nbase, col_a, rows_ep, ep_sc,
                                       swiglu_limit);
      if (valid1) {
        nvfp4_pf_w13_store_band<IsGeglu>(smem.s_out, cg[1], cu[1], m_off0 + 32,
                                         row_a, nbase, col_a, rows_ep, ep_sc,
                                         swiglu_limit);
      }
      if (valid2) {
        nvfp4_pf_w13_store_band<IsGeglu>(smem.s_out, cg[2], cu[2], m_off0 + 64,
                                         row_a, nbase, col_a, rows_ep, ep_sc,
                                         swiglu_limit);
      }
    }
  }
  __syncthreads();

  const int m_start_ep = s_meta[1];
  const int rows_ep = s_meta[2];
  const int base_col = s_meta[3] * 64;
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    if (i * 32 < rows_ep) {
      const int vid = tid + i * 256;
      const int orow = vid >> 3;
      const int ocol8 = (vid & 7) * 8;
      if (orow < rows_ep && base_col + ocol8 < inter) {
        *reinterpret_cast<uint4*>(
            act_sorted + static_cast<size_t>(m_start_ep + orow) * inter +
            base_col + ocol8) =
            *reinterpret_cast<const uint4*>(&smem.s_out[orow][ocol8]);
      }
    }
  }
}

// ============================================================================
// W2: Double-Buffered SMEM HMMA884 Zero-Atomic Strip W2 (BM=96, BN=128, BK=32)
// ============================================================================

// Flushes one 32-row band of W2 FP32 accumulators through smem s_out[32][136]
// into coalesced 16B streaming stores on y_slots.
__device__ __forceinline__ void nvfp4_pf_w2_flush_band(
    half (&s_out)[32][136], const float (&b0)[8], const float (&b1)[8],
    bool v0_col, bool v1_col, int wm, int row_a, int col_a, int nb0, int nb1,
    float ep_sc, int band, int rows, int tid, int m_start, int base_col,
    int y_base_col, int N, int y_stride, half* __restrict__ y_slots) {
  const int band_row0 = band * 32;
  const int lrow0 = wm * 8 + row_a;
  const int lrow2 = lrow0 + 2;
  const int grow0 = band_row0 + lrow0;
  const int grow2 = band_row0 + lrow2;
  auto st_tile = [&](const float (&b)[8], int nb) {
    if (grow0 < rows) {
      *reinterpret_cast<half2*>(&s_out[lrow0][nb + col_a]) =
          __floats2half2_rn(b[0] * ep_sc, b[1] * ep_sc);
      *reinterpret_cast<half2*>(&s_out[lrow0][nb + col_a + 4]) =
          __floats2half2_rn(b[4] * ep_sc, b[5] * ep_sc);
    }
    if (grow2 < rows) {
      *reinterpret_cast<half2*>(&s_out[lrow2][nb + col_a]) =
          __floats2half2_rn(b[2] * ep_sc, b[3] * ep_sc);
      *reinterpret_cast<half2*>(&s_out[lrow2][nb + col_a + 4]) =
          __floats2half2_rn(b[6] * ep_sc, b[7] * ep_sc);
    }
  };
  if (v0_col) st_tile(b0, nb0);
  if (v1_col) st_tile(b1, nb1);
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int vid = tid + i * 256;
    const int lrow = vid >> 4;
    const int ocol8 = (vid & 15) * 8;
    const int grow = band_row0 + lrow;
    if (grow < rows && base_col + ocol8 < N) {
      nvfp4_pf_stg_cs_u4(
          y_slots + static_cast<size_t>(m_start + grow) * y_stride +
              y_base_col + ocol8,
          *reinterpret_cast<const uint4*>(&s_out[lrow][ocol8]));
    }
  }
}

__device__ __forceinline__ void nvfp4_pf_w2_flush_all(
    half (&s_out)[32][136], const float (&c0)[3][8], const float (&c1)[3][8],
    bool v0_col, bool v1_col, int wm, int row_a, int col_a, int nb0, int nb1,
    float ep_sc, int rows, int tid, int m_start, int base_col, int y_base_col,
    int N, int y_stride, half* __restrict__ y_slots) {
  nvfp4_pf_w2_flush_band(s_out, c0[0], c1[0], v0_col, v1_col, wm, row_a, col_a,
                         nb0, nb1, ep_sc, 0, rows, tid, m_start, base_col,
                         y_base_col, N, y_stride, y_slots);
  if (rows > 32) {
    __syncthreads();
    nvfp4_pf_w2_flush_band(s_out, c0[1], c1[1], v0_col, v1_col, wm, row_a,
                           col_a, nb0, nb1, ep_sc, 1, rows, tid, m_start,
                           base_col, y_base_col, N, y_stride, y_slots);
  }
  if (rows > 64) {
    __syncthreads();
    nvfp4_pf_w2_flush_band(s_out, c0[2], c1[2], v0_col, v1_col, wm, row_a,
                           col_a, nb0, nb1, ep_sc, 2, rows, tid, m_start,
                           base_col, y_base_col, N, y_stride, y_slots);
  }
}

template <bool Vec4, bool S6>
__global__ __launch_bounds__(256, 2) void nvfp4_pf_w2_smem_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, float gscale_host,
    const float* __restrict__ per_expert_scale,
    const half* __restrict__ act_sorted, half* __restrict__ y_slots,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles, int N, int K, int n_blk_base,
    int cur_slices, int y_stride) {
  constexpr int BM = kNvfp4PfTileM;  // 96 (3 x 32-row bands)
  constexpr int BK = 32;
  constexpr int MB = 3;
  constexpr int kBandM = 32;
  constexpr int AS_STRIDE = BK + 8;  // 40 halfs = 80 B (bank-conflict-free)

  // 1D tile-outer, slice-inner: act_sorted stays L2-resident across slices.
  const int bid = static_cast<int>(blockIdx.x);
  const int t_idx = bid / cur_slices;
  if (t_idx >= __ldg(num_tiles)) return;
  const int local_n_blk = bid - t_idx * cur_slices;
  const int n_blk = n_blk_base + local_n_blk;
  const int e = __ldg(tile_exp + t_idx);
  const int m_start = __ldg(tile_start + t_idx);
  const int rows = __ldg(tile_count + t_idx);
  if (rows <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int wm = wid >> 1;
  const int wn = wid & 1;
  const bool has_band2 = (rows > 64);

  const int n_tiles = N >> 5;
  const int tn0 = (n_blk * 2 + wn) * 2;
  const int tn1 = tn0 + 1;
  const bool v0_col = (tn0 < n_tiles);
  const bool v1_col = (tn1 < n_tiles);
  const int m_off0 = wm * 8;

  union SharedW2Nvfp4 {
    struct {
      half As[2][BM][AS_STRIDE];  // 15,360 B (2 * 96 * 40 * 2)
      uint4 Bs_lo[2][4][2][32];   //  8,192 B
      uint4 Bs_hi[2][4][2][32];   //  8,192 B
    } ml;                         // 31,744 B <= 32 KiB -> 2 CTAs/SM @ 96 KiB
    half s_out[kBandM][136];      //  8,704 B (32 * 136 * 2)
  };
  static_assert(sizeof(SharedW2Nvfp4) == 31744,
                "SharedW2Nvfp4 expected 31,744 B");
  static_assert(sizeof(SharedW2Nvfp4) <= 32768,
                "SharedW2Nvfp4 exceeds 32 KiB SMEM budget");
  __shared__ __align__(16) SharedW2Nvfp4 smem;
  __shared__ int s_meta[4];  // [e, m_start, rows, local_n_blk]
  if (tid == 0) {
    s_meta[0] = e;
    s_meta[1] = m_start;
    s_meta[2] = rows;
    s_meta[3] = local_n_blk;
  }

  const int a_r0 = tid >> 2;
  const int a_r1 = 64 + a_r0;
  const int a_c = (tid & 3) * 8;
  const half* a_row_ptr0 =
      (a_r0 < rows)
          ? (act_sorted + static_cast<size_t>(m_start + a_r0) * K + a_c)
          : nullptr;
  const half* a_row_ptr1 =
      (tid < 128 && a_r1 < rows)
          ? (act_sorted + static_cast<size_t>(m_start + a_r1) * K + a_c)
          : nullptr;

  const int b_tile = wid >> 1;
  const int b_g = wid & 1;
  const int sc_shift = b_g * 8;
  const int b_tn = n_blk * 4 + b_tile;
  const bool b_valid = (b_tn < n_tiles);
  const int b_tn_safe = b_valid ? b_tn : 0;

  const int G = K >> 4;
  const int n_ksteps = K >> 5;

  const uint4* cb_v4 = nullptr;
  const uint16_t* sb_v4 = nullptr;
  const uint32_t* sb_s6 = nullptr;
  const uint2* cb_q2 = nullptr;
  const uint8_t* sb_q2 = nullptr;
  const size_t tb = static_cast<size_t>(e) * n_tiles + b_tn_safe;
  if constexpr (Vec4) {
    cb_v4 = reinterpret_cast<const uint4*>(qcodes) + tb * n_ksteps * 32u + lane;
    if constexpr (S6) {
      sb_s6 = reinterpret_cast<const uint32_t*>(qscales + tb * s6_w2_tile_bytes(G));
    } else {
      sb_v4 = reinterpret_cast<const uint16_t*>(qscales) + tb * n_ksteps * 32u +
              lane;
    }
  } else {
    cb_q2 = reinterpret_cast<const uint2*>(qcodes) + tb * G * 32u + lane;
    sb_q2 = qscales + tb * G * 32u + lane;
  }

  uint32_t sc_first = 0u, sc_second = 0u;  // S6: scale bytes of the current chunk
  auto load_b = [&](int ks, uint2& q_out, uint8_t& sc_out) {
    if (!b_valid) {
      q_out = make_uint2(0u, 0u);
      sc_out = 0u;
      return;
    }
    if constexpr (Vec4) {
      const uint4 q4 = __ldg(cb_v4 + static_cast<size_t>(ks) * 32u);
      q_out = (b_g == 0) ? make_uint2(q4.x, q4.y) : make_uint2(q4.z, q4.w);
      if constexpr (S6) {
        // Steps arrive in order: a new chunk of 8 steps is decoded at its first.
        if ((ks & 7) == 0)
          s6_prefill_w2_decode(s6_prefill_w2_load(sb_s6, lane, ks >> 3), b_g,
                               sc_first, sc_second);
        sc_out = static_cast<uint8_t>(((ks & 4) ? sc_second : sc_first) >>
                                      (8 * (ks & 3)));
      } else {
        const uint16_t s2 = __ldg(sb_v4 + static_cast<size_t>(ks) * 32u);
        sc_out = static_cast<uint8_t>((s2 >> sc_shift) & 0xFFu);
      }
    } else {
      const size_t g_off = static_cast<size_t>(ks * 2 + b_g) * 32u;
      q_out = __ldg(cb_q2 + g_off);
      sc_out = __ldg(sb_q2 + g_off);
    }
  };

  uint4 a_reg0{}, a_reg1{};
  nvfp4_pf_load_a_tile(a_row_ptr0, a_row_ptr1, 0, has_band2, tid, a_reg0,
                       a_reg1);
  uint2 q_reg{};
  uint8_t sc_reg = 0u;
  load_b(0, q_reg, sc_reg);

  nvfp4_pf_store_a_tile(smem.ml.As[0], a_r0, a_r1, a_c, has_band2, tid, a_reg0,
                        a_reg1);
  nvfp4_dequant16_to_smem(q_reg, sc_reg, smem.ml.Bs_lo[0][b_tile][b_g][lane],
                          smem.ml.Bs_hi[0][b_tile][b_g][lane]);
  __syncthreads();

  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b0_idx = wn * 2;
  const int b1_idx = wn * 2 + 1;
  const int rr0 = m_off0 + r;

  float c0[MB][8] = {};
  float c1[MB][8] = {};

  auto run_w2_kloop = [&]<int kBands>() {
    constexpr bool kB2 = (kBands == 3);
    int cur = 0;
    for (int ks = 0; ks < n_ksteps; ++ks) {
      const int nxt = cur ^ 1;
      const bool has_next = (ks + 1 < n_ksteps);
      if (has_next) {
        nvfp4_pf_load_a_tile(a_row_ptr0, a_row_ptr1, (ks + 1) * BK, kB2, tid,
                             a_reg0, a_reg1);
        load_b(ks + 1, q_reg, sc_reg);
      }

      nvfp4_pf_mma_k32_bands<kBands, 32>(c0, c1, smem.ml.As[cur],
                                         smem.ml.Bs_lo[cur], smem.ml.Bs_hi[cur],
                                         b0_idx, b1_idx, lane, rr0, 0);

      if (has_next) {
        nvfp4_pf_store_a_tile(smem.ml.As[nxt], a_r0, a_r1, a_c, kB2, tid,
                              a_reg0, a_reg1);
        nvfp4_dequant16_to_smem(q_reg, sc_reg,
                                smem.ml.Bs_lo[nxt][b_tile][b_g][lane],
                                smem.ml.Bs_hi[nxt][b_tile][b_g][lane]);
        __syncthreads();
        cur = nxt;
      }
    }
  };
  if (rows > 64) {
    run_w2_kloop.template operator()<3>();
  } else if (rows > 32) {
    run_w2_kloop.template operator()<2>();
  } else {
    run_w2_kloop.template operator()<1>();
  }

  __syncthreads();
  const int e_ep = s_meta[0];
  const int m_start_ep = s_meta[1];
  const int rows_ep = s_meta[2];
  const int local_n_blk_ep = s_meta[3];
  const float ep_sc = nvfp4_load_gscale(gscales, e_ep, gscale_host) * 128.0f *
                      nvfp4_load_expert_scale(per_expert_scale, e_ep);
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int col_a = (lane & 2);
  const int nb0 = (wn * 2) * 32 + qp * 8;
  const int nb1 = (wn * 2 + 1) * 32 + qp * 8;
  const int base_col = (n_blk_base + local_n_blk_ep) * 128;
  const int y_base_col = local_n_blk_ep * 128;

  nvfp4_pf_w2_flush_all(smem.s_out, c0, c1, v0_col, v1_col, wm, row_a, col_a,
                        nb0, nb1, ep_sc, rows_ep, tid, m_start_ep, base_col,
                        y_base_col, N, y_stride, y_slots);
}

// Resident-As multi-slice W2 fast path (K <= kMaxK, K % 32 == 0, cur_slices >= 4):
// Loads act_sorted[BM, K] ONCE per CTA into persistent SMEM As[BM][kMaxK + 8]
// (32,256 B for BM=96, kMaxK=160) and amortizes it across up to 4 consecutive
// BN=128 slices (5 CTAs/tile for H=2560, 4 CTAs/tile for H=2048; banded
// s_out[32][136] = 8,704 B aliases Bs[2] = 16,384 B -> 48,640 B <= 48 KiB ->
// 2 CTAs/SM @ 96 KiB, 128 regs/thread budget -> guaranteed lmem == 0B).
template <bool Vec4, int kMaxK>
__global__ __launch_bounds__(256, 2) void nvfp4_pf_w2_resident_as_kernel(
    const uint8_t* __restrict__ qcodes, const uint8_t* __restrict__ qscales,
    const float* __restrict__ gscales, float gscale_host,
    const float* __restrict__ per_expert_scale,
    const half* __restrict__ act_sorted, half* __restrict__ y_slots,
    const int32_t* __restrict__ tile_exp,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles, int N, int K, int n_blk_base,
    int cur_slices, int y_stride) {
  constexpr int BM = kNvfp4PfTileM;  // 96 (3 x 32-row bands)
  constexpr int BK = 32;
  constexpr int MB = 3;
  constexpr int kBandM = 32;
  constexpr int kSlicesPerCta = 4;
  constexpr int kMaxKSteps = kMaxK / BK;
  constexpr int AS_STRIDE = kMaxK + 8;  // 168 = 160 + 8 (bank-conflict-free)
  static_assert(kMaxK % BK == 0, "kMaxK must be a multiple of BK=32");
  static_assert(AS_STRIDE % 8 == 0, "AS_STRIDE must preserve 16B alignment");

  const int n_slice_groups = (cur_slices + kSlicesPerCta - 1) / kSlicesPerCta;
  const int bid = static_cast<int>(blockIdx.x);
  const int t_idx = bid / n_slice_groups;
  if (t_idx >= __ldg(num_tiles)) return;
  const int sg = bid - t_idx * n_slice_groups;
  const int local_n_blk0 = sg * kSlicesPerCta;
  if (local_n_blk0 >= cur_slices) return;
  const int e = __ldg(tile_exp + t_idx);
  const int m_start = __ldg(tile_start + t_idx);
  const int rows = __ldg(tile_count + t_idx);
  if (rows <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int wm = wid >> 1;
  const int wn = wid & 1;

  struct SharedW2ResidentAs {
    half As[BM][AS_STRIDE];        // 32,256 B (96 * 168 * 2)
    union {
      struct {
        uint4 Bs_lo[2][4][2][32];  //  8,192 B
        uint4 Bs_hi[2][4][2][32];  //  8,192 B
      } ml;                        // 16,384 B
      half s_out[kBandM][136];     //  8,704 B (32 * 136 * 2)
    } u;
  };  // Total = 48,640 B <= 49,152 B (48 KiB) -> 2 CTAs/SM @ 96 KiB
  static_assert(sizeof(SharedW2ResidentAs) ==
                    BM * AS_STRIDE * sizeof(half) + 16384,
                "SharedW2ResidentAs unexpected layout padding");
  static_assert(sizeof(SharedW2ResidentAs) <= 49152,
                "SharedW2ResidentAs exceeds 48 KiB static SMEM limit");
  __shared__ __align__(16) SharedW2ResidentAs smem;

  const int G = K >> 4;
  const int n_ksteps = K >> 5;
  const int n_tiles = N >> 5;
  const int b_tile = wid >> 1;
  const int b_g = wid & 1;
  const int sc_shift = b_g * 8;
  const int b_tn0 = (n_blk_base + local_n_blk0) * 4 + b_tile;
  const int b_tn0_safe = (b_tn0 < n_tiles) ? b_tn0 : 0;

  const uint4* cb_v4 = nullptr;
  const uint16_t* sb_v4 = nullptr;
  const uint2* cb_q2 = nullptr;
  const uint8_t* sb_q2 = nullptr;
  const size_t tb0 = static_cast<size_t>(e) * n_tiles + b_tn0_safe;
  if constexpr (Vec4) {
    cb_v4 =
        reinterpret_cast<const uint4*>(qcodes) + tb0 * n_ksteps * 32u + lane;
    sb_v4 = reinterpret_cast<const uint16_t*>(qscales) + tb0 * n_ksteps * 32u +
            lane;
  } else {
    cb_q2 = reinterpret_cast<const uint2*>(qcodes) + tb0 * G * 32u + lane;
    sb_q2 = qscales + tb0 * G * 32u + lane;
  }

  auto load_b_sl = [&](int sl_idx, int ks, uint2& q_out, uint8_t& sc_out) {
    if (b_tn0 + sl_idx * 4 >= n_tiles) {
      q_out = make_uint2(0u, 0u);
      sc_out = 0u;
      return;
    }
    if constexpr (Vec4) {
      const size_t off =
          static_cast<size_t>(sl_idx * 4 * n_ksteps + ks) * 32u;
      const uint4 q4 = __ldg(cb_v4 + off);
      q_out = (b_g == 0) ? make_uint2(q4.x, q4.y) : make_uint2(q4.z, q4.w);
      const uint16_t s2 = __ldg(sb_v4 + off);
      sc_out = static_cast<uint8_t>((s2 >> sc_shift) & 0xFFu);
    } else {
      const size_t g_off =
          static_cast<size_t>(sl_idx * 4 * G + ks * 2 + b_g) * 32u;
      q_out = __ldg(cb_q2 + g_off);
      sc_out = __ldg(sb_q2 + g_off);
    }
  };

  // Load act_sorted[BM, K] ONCE per CTA into resident smem.As with full MLP,
  // overlapped with sl=0, ks=0 weight prefetch.
  uint2 q_reg{};
  uint8_t sc_reg = 0u;
  {
    const int a_r0 = tid >> 2;
    const int a_c = (tid & 3) * 8;
    auto load_ksteps = [&](int row, uint4 (&buf)[kMaxKSteps]) {
      const half* ptr =
          (row < rows)
              ? (act_sorted + static_cast<size_t>(m_start + row) * K + a_c)
              : nullptr;
#pragma unroll
      for (int ks = 0; ks < kMaxKSteps; ++ks) {
        buf[ks] = (ks < n_ksteps && ptr != nullptr)
                      ? __ldg(reinterpret_cast<const uint4*>(ptr + ks * BK))
                      : make_uint4(0u, 0u, 0u, 0u);
      }
    };
    uint4 a_buf0[kMaxKSteps];
    load_ksteps(a_r0, a_buf0);
    if (rows > 64 && tid < 128) {
      const int a_r1 = 64 + a_r0;
      uint4 a_buf1[kMaxKSteps];
      load_ksteps(a_r1, a_buf1);
      load_b_sl(0, 0, q_reg, sc_reg);
#pragma unroll
      for (int ks = 0; ks < kMaxKSteps; ++ks) {
        if (ks < n_ksteps) {
          *reinterpret_cast<uint4*>(&smem.As[a_r0][ks * BK + a_c]) = a_buf0[ks];
          *reinterpret_cast<uint4*>(&smem.As[a_r1][ks * BK + a_c]) = a_buf1[ks];
        }
      }
    } else {
      load_b_sl(0, 0, q_reg, sc_reg);
#pragma unroll
      for (int ks = 0; ks < kMaxKSteps; ++ks) {
        if (ks < n_ksteps) {
          *reinterpret_cast<uint4*>(&smem.As[a_r0][ks * BK + a_c]) = a_buf0[ks];
        }
      }
    }
  }

  const int m_off0 = wm * 8;
  const int qp = (lane >> 2) & 3;
  const int r = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int b0_idx = wn * 2;
  const int b1_idx = wn * 2 + 1;
  const int rr0 = m_off0 + r;
  const int row_a = (lane & 1) + ((lane & 16) ? 4 : 0);
  const int col_a = (lane & 2);
  const int nb0 = (wn * 2) * 32 + qp * 8;
  const int nb1 = (wn * 2 + 1) * 32 + qp * 8;
  const float ep_sc = nvfp4_load_gscale(gscales, e, gscale_host) * 128.0f *
                      nvfp4_load_expert_scale(per_expert_scale, e);

#pragma unroll 1
  for (int sl = 0; sl < kSlicesPerCta; ++sl) {
    const int local_n_blk = local_n_blk0 + sl;
    if (local_n_blk >= cur_slices) break;
    const int n_blk = n_blk_base + local_n_blk;
    const bool has_next_sl =
        (sl + 1 < kSlicesPerCta) && (local_n_blk + 1 < cur_slices);

    const int tn0 = (n_blk * 2 + wn) * 2;
    const int tn1 = tn0 + 1;
    const bool v0_col = (tn0 < n_tiles);
    const bool v1_col = (tn1 < n_tiles);

    nvfp4_dequant16_to_smem(q_reg, sc_reg,
                            smem.u.ml.Bs_lo[0][b_tile][b_g][lane],
                            smem.u.ml.Bs_hi[0][b_tile][b_g][lane]);
    __syncthreads();

    float c0[MB][8] = {};
    float c1[MB][8] = {};

    auto run_res_kloop = [&]<int kBands>() {
      int cur = 0;
      for (int ks = 0; ks < n_ksteps; ++ks) {
        const int nxt = cur ^ 1;
        const bool has_next_k = (ks + 1 < n_ksteps);
        if (has_next_k) {
          load_b_sl(sl, ks + 1, q_reg, sc_reg);
        }

        const int k_base = ks * BK;
        nvfp4_pf_mma_k32_bands<kBands, 32>(c0, c1, smem.As,
                                           smem.u.ml.Bs_lo[cur],
                                           smem.u.ml.Bs_hi[cur], b0_idx, b1_idx,
                                           lane, rr0, k_base);

        if (has_next_k) {
          nvfp4_dequant16_to_smem(q_reg, sc_reg,
                                  smem.u.ml.Bs_lo[nxt][b_tile][b_g][lane],
                                  smem.u.ml.Bs_hi[nxt][b_tile][b_g][lane]);
          __syncthreads();
          cur = nxt;
        }
      }
    };
    if (rows > 64) {
      run_res_kloop.template operator()<3>();
    } else if (rows > 32) {
      run_res_kloop.template operator()<2>();
    } else {
      run_res_kloop.template operator()<1>();
    }

    // Pipeline sl -> sl + 1: prefetch next slice's ks=0 weights before
    // epilogue flush so HBM2 latency overlaps y_slots streaming stores.
    if (has_next_sl) {
      load_b_sl(sl + 1, 0, q_reg, sc_reg);
    }

    __syncthreads();
    const int base_col = n_blk * 128;
    const int y_base_col = local_n_blk * 128;
    nvfp4_pf_w2_flush_all(smem.u.s_out, c0, c1, v0_col, v1_col, wm, row_a,
                          col_a, nb0, nb1, ep_sc, rows, tid, m_start, base_col,
                          y_base_col, N, y_stride, y_slots);
    if (has_next_sl) {
      __syncthreads();
    }
  }
}

