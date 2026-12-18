// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.1.0 — Schedule kernels of the NVFP4 prefill (histogram, tile schedule,
// scatter). Included by skinny_moe_nvfp4_prefill.cu inside its anonymous namespace.
#pragma once

// ============================================================================
// 1. Parallel Histogram, 256-Thread Warp-Scan Schedule & Scatter
//    (tile rows: 96 for the Volta kernels, kPrefillTileRows for Turing)
// ============================================================================

__global__ __launch_bounds__(256) void nvfp4_pf_hist_kernel(
    const int32_t* __restrict__ topk_ids, int32_t* __restrict__ counts, int S,
    int E) {
  extern __shared__ int s_hist[];
  const bool use_smem = (E <= 1024);
  if (use_smem) {
    for (int i = threadIdx.x; i < E; i += blockDim.x) s_hist[i] = 0;
    __syncthreads();
  }
  const int stride = static_cast<int>(gridDim.x) * blockDim.x;
  for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x; i < S;
       i += stride) {
    const int e = __ldg(topk_ids + i);
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
      if (use_smem) {
        atomicAdd(&s_hist[e], 1);
      } else {
        atomicAdd(&counts[e], 1);
      }
    }
  }
  if (use_smem) {
    __syncthreads();
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
      const int v = s_hist[i];
      if (v > 0) atomicAdd(&counts[i], v);
    }
  }
}

__global__ __launch_bounds__(256) void nvfp4_pf_scan_schedule_kernel(
    const int32_t* __restrict__ counts, int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursors, int32_t* __restrict__ tile_exp,
    int32_t* __restrict__ tile_start, int32_t* __restrict__ tile_count,
    int32_t* __restrict__ num_tiles, int E, int tile_rows) {
  __shared__ int s_wc[8];
  __shared__ int s_wt[8];
  const int tx = static_cast<int>(threadIdx.x);
  const int lane = tx & 31;
  const int warp = tx >> 5;

  int run_off = 0;
  int run_tile = 0;
  for (int base = 0; base < E; base += 256) {
    const int e = base + tx;
    const int c = (e < E) ? counts[e] : 0;
    const int nt = (c + tile_rows - 1) / tile_rows;

    int vc = c;
    int vt = nt;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int pc = __shfl_up_sync(0xffffffffu, vc, d);
      const int pt = __shfl_up_sync(0xffffffffu, vt, d);
      if (lane >= d) {
        vc += pc;
        vt += pt;
      }
    }
    if (lane == 31) {
      s_wc[warp] = vc;
      s_wt[warp] = vt;
    }
    __syncthreads();

    if (warp == 0) {
      int wc = (lane < 8) ? s_wc[lane] : 0;
      int wt = (lane < 8) ? s_wt[lane] : 0;
#pragma unroll
      for (int d = 1; d < 8; d <<= 1) {
        const int pwc = __shfl_up_sync(0xffffffffu, wc, d);
        const int pwt = __shfl_up_sync(0xffffffffu, wt, d);
        if (lane >= d) {
          wc += pwc;
          wt += pwt;
        }
      }
      if (lane < 8) {
        s_wc[lane] = wc;
        s_wt[lane] = wt;
      }
    }
    __syncthreads();

    const int warp_off_c = (warp > 0) ? s_wc[warp - 1] : 0;
    const int warp_off_t = (warp > 0) ? s_wt[warp - 1] : 0;
    const int off_e = run_off + warp_off_c + (vc - c);
    const int toff_e = run_tile + warp_off_t + (vt - nt);

    if (e < E) {
      offsets[e] = off_e;
      cursors[e] = off_e;
      for (int i = 0; i < nt; ++i) {
        tile_exp[toff_e + i] = e;
        tile_start[toff_e + i] = off_e + i * tile_rows;
        const int rem = c - i * tile_rows;
        tile_count[toff_e + i] = (rem < tile_rows) ? rem : tile_rows;
      }
    }
    run_off += s_wc[7];
    run_tile += s_wt[7];
    __syncthreads();
  }
  if (tx == 0) {
    offsets[E] = run_off;
    num_tiles[0] = run_tile;
  }
}

__global__ __launch_bounds__(256) void nvfp4_pf_scatter_kernel(
    const int32_t* __restrict__ topk_ids, int32_t* __restrict__ cursors,
    int32_t* __restrict__ sorted_tok, int32_t* __restrict__ inv_perm, int S,
    int E, int top_k) {
  const int stride = static_cast<int>(gridDim.x) * blockDim.x;
  for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x; i < S;
       i += stride) {
    const int e = __ldg(topk_ids + i);
    if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
      const int pos = atomicAdd(&cursors[e], 1);
      sorted_tok[pos] = i / top_k;
      inv_perm[i] = pos;
    } else {
      inv_perm[i] = -1;
    }
  }
}
