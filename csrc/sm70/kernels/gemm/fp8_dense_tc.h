// SPDX-License-Identifier: Apache-2.0
// Tensor-core decode GEMM for FP8 E4M3 weights stored row-major [N, K] with
// per-block scales:
//   ONECAT_LAYOUT_FP8_MX32     one E8M0 byte per row and 32 K (scale =
//                              2^(e - 127)), read natively, no FP32 or FP16
//                              copy of the scales;
//   ONECAT_LAYOUT_FP8_BLOCK32  FP32 scales on a [ceil(N / block_n),
//                              ceil(K / block_k)] grid (block_k a power of two
//                              and a multiple of 32, e.g. 128 x 128).
// The weight is the MMA operand A (rows = output columns), the activations the
// operand B (columns = tokens), so one warp instruction serves 8 tokens at the
// price of one; the time of M = 2 and M = 8 is the weight traffic. The scale of
// a block is applied as an exact FP32 factor to the sum of its MMAs.
//
//   Volta   (fp8_dense_tc.cu)       mma.m8n8k4 (HMMA.884)
//   Turing  (fp8_dense_tc_sm75.cu)  mma.m16n8k8 (HMMA.1688)
//
// One selection point: `select_fp8_decode_path`, called by
// `launch_fp8_direct_kernel`. M up to 16 runs in one CTA column, larger M walks
// grid.y in token groups. M = 1 stays on the CUDA-core GEMV
// (`launch_fp8_gemv`): over the 11 GLM shapes the geometric mean of tc/gemv at
// M = 1 is 1.06 (E8M0) and 1.05 (FP32 block) on the RTX 8000 and 1.00 and 0.98
// on the V100 (bench_fp8_dense_decode), the MMA wastes seven of eight token
// columns and pays the epilogue reduction.
#pragma once

#include "../common/device_caps.hpp"
#include "fp8_gemm_common.cuh"

namespace onecat::sm70::fp8_detail {

enum class Fp8DecodePath {
  kGemv,            // CUDA-core GEMV (fp8_gemm_decode.cu), M = 1
  kTensorCoreSm70,  // mma.m8n8k4
  kTensorCoreSm75,  // mma.m16n8k8
};

// The path for the call `desc` on `arch`. A call at M >= 2 with E8M0 scales
// always takes a tensor-core path (the descriptor check of onecat_gemm_fp8
// guarantees what the kernels read: k % 32 == 0 and 16-byte aligned codes and
// input); a block-scaled call takes it when it is readable the same way and its
// block_k is a power of two, otherwise it stays on the GEMV.
Fp8DecodePath select_fp8_decode_path(KernelArch arch,
                                     const OnecatGemmFp8Desc* desc);

// Geometry of a tensor-core launch: warps per CTA (splitting K), row tiles per
// CTA (8 weight rows each on Volta, 16 on Turing) and, on Turing with FP32
// block scales, whether a lane reads 16 contiguous weight bytes per 64 K
// instead of 8 per 32 K.
struct Fp8TcShape {
  int warps;
  int row_tiles;
  bool wide_loads = true;
};

// The CTA shape the library uses for the call (one rule for both
// architectures).
Fp8TcShape select_fp8_tc_shape(KernelArch arch, const OnecatGemmFp8Desc* desc,
                               int sm_count);

// The CUDA-core GEMV (any M, FP32 or E8M0 block scales, any block size): the
// path of M = 1 and of the block-scaled calls the tensor-core kernels do not
// read.
OnecatStatus launch_fp8_gemv(const OnecatGemmFp8Desc* desc,
                             cudaStream_t stream);

// Launches a tensor-core path (`path` != kGemv) with an explicit CTA shape;
// INVALID_ARG for a shape no kernel is instantiated for.
OnecatStatus launch_fp8_tc(const OnecatGemmFp8Desc* desc, Fp8DecodePath path,
                           const Fp8TcShape& shape, cudaStream_t stream);

}  // namespace onecat::sm70::fp8_detail

namespace onecat::sm75 {

OnecatStatus launch_fp8_tc(const OnecatGemmFp8Desc* desc,
                           const onecat::sm70::fp8_detail::Fp8TcShape& shape,
                           cudaStream_t stream);

}  // namespace onecat::sm75
