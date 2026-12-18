// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 exact full-vocabulary Top-K over a block-scaled FP8 LM head
// (onecat_lm_head_fp8_topk). Volta stage (mma.m8n8k4: input rows as A, code rows as B), the
// list merge and the C ABI entry; Turing runs its own stage (fp8_lm_head_topk_sm75.cu), chosen
// by the kernel_arch of the stream's device. Shared work split: fp8_lm_head_topk_common.cuh.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "fp8_lm_head_topk_common.cuh"
#include "fp8_lm_head_topk_sm75.h"

#include "../common/device_caps.hpp"
#include "runtime/internal.hpp"

#include <algorithm>
#include <array>
#include <mutex>

namespace {

using onecat::lm_topk::kKSlice;
using onecat::lm_topk::kMaxCtas;
using onecat::lm_topk::kMaxM;
using onecat::lm_topk::kMaxTopK;
using onecat::lm_topk::kRows;
using onecat::lm_topk::kThreads;
using onecat::lm_topk::kTileN;
using onecat::lm_topk::kWarps;
using onecat::lm_topk::PartialTile;
using onecat::lm_topk::Stage1Args;
using onecat::lm_topk::WarpTopk;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::fp8x4_linear_to_half2x2_unscaled;
using onecat::sm70::MmaAcc8;

// Volta: per 32-wide K slice a lane holds 32 consecutive input halves of row `j` (A) and the
// 32 code bytes of vocabulary row `j` of its quad pair (B) for both 32-row halves of the tile.
// The FP32 accumulator of the slice is scaled by the row's FP32 scale (times 256, the
// unscaled FP8 -> FP16 conversion divides by 256) before it joins the total.
__global__ __launch_bounds__(kThreads, 2) void lm_head_fp8_topk_stage1_sm70_kernel(
    Stage1Args a) {
  __shared__ PartialTile part;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int quad_pair = (lane >> 2) & 3;
  const int j = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int row_base = static_cast<int>(blockIdx.y) * kRows;
  const int num_slices = a.k / kKSlice;
  const int scale_cols = a.k / a.block_k;
  const int slices_per_scale = a.block_k / kKSlice;
  const half* x_row =
      (row_base + j < a.m) ? a.input + static_cast<size_t>(row_base + j) * a.k : nullptr;
  // Columns of this lane's C fragment within its quad pair: c, c + 1, c + 4, c + 5.
  const int c_base = ((lane >> 1) & 1) << 1;
  const int src0 = (quad_pair << 2) + (c_base & 3);
  const int src1 = src0 + 1;
  const int src4 = src0 + 16;
  const int src5 = src0 + 17;

  auto fill = [&](PartialTile& p, int tile_base) {
    MmaAcc8 total[2];
    total[0].zero();
    total[1].zero();
    const uint8_t* w_row[2];
    const float* s_row[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int vocab_row = tile_base + h * 32 + quad_pair * 8 + j;
      const bool valid = vocab_row < a.n;
      w_row[h] = valid ? a.codes + static_cast<size_t>(vocab_row) * a.k : nullptr;
      s_row[h] = valid ? a.scales + static_cast<size_t>(vocab_row / a.block_n) * scale_cols
                       : nullptr;
    }
    // Two slices per pass keep twice the code bytes in flight; with two CTAs per SM this
    // measured faster than three CTAs and one slice (the stage is DRAM-bound).
#pragma unroll 2
    for (int slice = warp; slice < num_slices; slice += kWarps) {
      const int k0 = slice * kKSlice;
      uint4 xa[4] = {};
      if (x_row != nullptr) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          xa[q] = __ldg(reinterpret_cast<const uint4*>(x_row + k0) + q);
        }
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint4 wc[2] = {};
        float sc = 0.0f;
        if (w_row[h] != nullptr) {
          // Cached loads: the two halves of a row's 32-byte sector come from two instructions,
          // streaming (__ldcs) loads fetched them twice from DRAM (ncu: +29 % bytes).
          wc[0] = __ldg(reinterpret_cast<const uint4*>(w_row[h] + k0));
          wc[1] = __ldg(reinterpret_cast<const uint4*>(w_row[h] + k0) + 1);
          sc = __ldg(s_row[h] + slice / slices_per_scale) * 256.0f;
        }
        MmaAcc8 blk;
        blk.zero();
#pragma unroll
        for (int step = 0; step < 8; ++step) {
          half2 b01, b23;
          fp8x4_linear_to_half2x2_unscaled(onecat::lm_topk::word(wc[step >> 2], step & 3), b01,
                                           b23);
          const uint4& xq = xa[step >> 1];
          blk.mma((step & 1) ? xq.z : xq.x, (step & 1) ? xq.w : xq.y,
                  *reinterpret_cast<const uint32_t*>(&b01),
                  *reinterpret_cast<const uint32_t*>(&b23));
        }
        const float s0 = __shfl_sync(onecat::lm_topk::kFull, sc, src0);
        const float s1 = __shfl_sync(onecat::lm_topk::kFull, sc, src1);
        const float s4 = __shfl_sync(onecat::lm_topk::kFull, sc, src4);
        const float s5 = __shfl_sync(onecat::lm_topk::kFull, sc, src5);
        total[h].v0 = fmaf(blk.v0, s0, total[h].v0);
        total[h].v1 = fmaf(blk.v1, s1, total[h].v1);
        total[h].v2 = fmaf(blk.v2, s0, total[h].v2);
        total[h].v3 = fmaf(blk.v3, s1, total[h].v3);
        total[h].v4 = fmaf(blk.v4, s4, total[h].v4);
        total[h].v5 = fmaf(blk.v5, s5, total[h].v5);
        total[h].v6 = fmaf(blk.v6, s4, total[h].v6);
        total[h].v7 = fmaf(blk.v7, s5, total[h].v7);
      }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      total[h].store_smem(&p[warp][0][h * 32], 0, kTileN + onecat::lm_topk::kTilePad, lane);
    }
  };
  onecat::lm_topk::run_stage1(a, part, fill);
}

// One CTA per input row: each warp folds a strided share of the CTA lists into its own list,
// warp 0 folds the eight warp lists and writes the result, best first.
__global__ __launch_bounds__(kThreads) void lm_head_fp8_topk_merge_kernel(
    const float* __restrict__ part_vals, const int32_t* __restrict__ part_ids,
    int32_t num_ctas, int32_t top_k, float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids) {
  __shared__ float s_v[kWarps][kMaxTopK];
  __shared__ int32_t s_id[kWarps][kMaxTopK];
  const int row = static_cast<int>(blockIdx.x);
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int total = num_ctas * top_k;
  const float* vals = part_vals + static_cast<size_t>(row) * total;
  const int32_t* ids = part_ids + static_cast<size_t>(row) * total;

  WarpTopk list;
  list.init();
  for (int base = warp * 32; base < total; base += kThreads) {
    const int i = base + lane;
    const float cv = (i < total) ? vals[i] : -INFINITY;
    const int32_t cid = (i < total) ? ids[i] : INT32_MAX;
    list.offer(cv, cid, top_k, lane);
  }
  s_v[warp][lane] = list.v;
  s_id[warp][lane] = list.id;
  __syncthreads();
  if (warp != 0) return;
  list.init();
  for (int w = 0; w < kWarps; ++w) {
    list.offer(s_v[w][lane], s_id[w][lane], top_k, lane);
  }
  if (lane < top_k) {
    out_vals[static_cast<size_t>(row) * top_k + lane] = list.v;
    out_ids[static_cast<size_t>(row) * top_k + lane] = list.id;
  }
}

// Resident CTAs of the Volta stage per SM, queried once per device.
int volta_ctas_per_sm(int device) {
  static std::mutex mu;
  static std::array<int, onecat::sm70::kMaxCapsDevices> table{};
  std::lock_guard<std::mutex> lock(mu);
  int& per_sm = table[static_cast<size_t>(device)];
  if (per_sm == 0 && cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                         &per_sm, lm_head_fp8_topk_stage1_sm70_kernel, kThreads, 0) !=
                         cudaSuccess) {
    per_sm = 0;
  }
  return per_sm;
}

bool desc_valid(const OnecatLmHeadFp8TopkDesc& d) {
  return d.input != nullptr && d.weight_codes != nullptr && d.weight_scales != nullptr &&
         d.out_vals != nullptr && d.out_ids != nullptr && d.workspace != nullptr &&
         d.m >= 1 && d.m <= kMaxM && d.n >= 1 && d.top_k >= 1 && d.top_k <= kMaxTopK &&
         d.top_k <= d.n && d.k >= kKSlice && d.k % kKSlice == 0 && d.block_n >= 1 &&
         d.block_k >= kKSlice && d.block_k % kKSlice == 0 && d.k % d.block_k == 0 &&
         d.n % d.block_n == 0 &&
         (reinterpret_cast<uintptr_t>(d.input) & 15u) == 0u &&
         (reinterpret_cast<uintptr_t>(d.weight_codes) & 15u) == 0u &&
         d.workspace_bytes >= onecat_lm_head_fp8_topk_workspace_bytes(d.m, d.top_k);
}

}  // namespace

extern "C" size_t onecat_lm_head_fp8_topk_workspace_bytes(int32_t m, int32_t top_k) {
  if (m < 1 || top_k < 1) return 0;
  return static_cast<size_t>(m) * kMaxCtas * static_cast<size_t>(top_k) *
         (sizeof(float) + sizeof(int32_t));
}

extern "C" OnecatStatus onecat_lm_head_fp8_topk(const OnecatLmHeadFp8TopkDesc* desc,
                                                OnecatStream stream) {
  if (desc == nullptr || !desc_valid(*desc)) {
    onecat::detail::set_last_error("onecat_lm_head_fp8_topk: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const OnecatLmHeadFp8TopkDesc& d = *desc;
  const int device = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(device);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_lm_head_fp8_topk");
  }
  const onecat::sm70::DeviceCaps& caps = onecat::sm70::device_caps(device);
  if (!caps.valid) {
    onecat::detail::set_last_error("onecat_lm_head_fp8_topk: device query failed");
    return ONECAT_ERR_CUDA;
  }
  // `caps.valid` bounds `device` to the per-device occupancy tables.
  const bool turing =
      onecat::sm70::kernel_arch(caps) == onecat::sm70::KernelArch::kSm75;
  const int per_sm = turing ? onecat::sm75::lm_head_fp8_topk_ctas_per_sm(device)
                            : volta_ctas_per_sm(device);
  if (per_sm <= 0) {
    onecat::detail::set_last_error("onecat_lm_head_fp8_topk: device query failed");
    return ONECAT_ERR_CUDA;
  }
  const int num_tiles = (d.n + kTileN - 1) / kTileN;
  const int num_ctas = std::min({caps.sm_count * per_sm, num_tiles, kMaxCtas});
  const size_t list_entries = static_cast<size_t>(d.m) * num_ctas * d.top_k;
  auto* part_vals = static_cast<float*>(d.workspace);
  auto* part_ids = reinterpret_cast<int32_t*>(part_vals + list_entries);
  const Stage1Args args{static_cast<const half*>(d.input),
                        static_cast<const uint8_t*>(d.weight_codes),
                        d.weight_scales,
                        part_vals,
                        part_ids,
                        d.m,
                        d.n,
                        d.k,
                        d.block_n,
                        d.block_k,
                        d.vocab_offset,
                        d.top_k,
                        num_ctas};
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const dim3 grid(static_cast<unsigned int>(num_ctas),
                  static_cast<unsigned int>((d.m + kRows - 1) / kRows));
  OnecatStatus st = ONECAT_OK;
  if (turing) {
    st = onecat::sm75::lm_head_fp8_topk_stage1(args, grid, cu_stream);
  } else {
    lm_head_fp8_topk_stage1_sm70_kernel<<<grid, kThreads, 0, cu_stream>>>(args);
    st = check_kernel_launch("lm_head_fp8_topk_stage1_sm70");
  }
  if (st != ONECAT_OK) return st;
  lm_head_fp8_topk_merge_kernel<<<static_cast<unsigned int>(d.m), kThreads, 0, cu_stream>>>(
      part_vals, part_ids, num_ctas, d.top_k, d.out_vals, d.out_ids);
  return check_kernel_launch("lm_head_fp8_topk_merge");
}
