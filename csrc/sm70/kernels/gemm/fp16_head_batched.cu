// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 FP16 head-batched GEMM, FP32 accumulation: cuBLAS strided batched for
// any shape, and the skinny tensor-core kernels (fp16_head_batched_skinny*.cu) for a few rows.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "../common/device_caps.hpp"
#include "fp16_gemm_common.cuh"
#include "fp16_head_batched_skinny.h"

namespace {

using onecat::sm70::DeviceCaps;
using onecat::sm70::KernelArch;
using onecat::sm70::head_batched::SkinnyRange;

// One skinny kernel of a device family: its row/tile range and its launcher, so the range that
// admits a shape and the kernel that runs it cannot come from different architectures.
struct SkinnyKernel {
  const SkinnyRange& range;
  OnecatStatus (*launch)(const half* x, const half* w, half* out, int32_t m, int32_t heads,
                         int32_t k, int32_t n, cudaStream_t stream);
};

const SkinnyKernel& skinny_kernel(int device) {
  static const SkinnyKernel kVolta{onecat::sm70::head_batched::kSkinnySm70,
                                   onecat::sm70::head_batched::launch_skinny_sm70};
  static const SkinnyKernel kTuring{onecat::sm70::head_batched::kSkinnySm75,
                                    onecat::sm75::head_batched_skinny};
  const DeviceCaps& caps = onecat::sm70::device_caps(device);
  return onecat::sm70::kernel_arch(caps) == KernelArch::kSm75 ? kTuring : kVolta;
}

bool shape_is_valid(OnecatSession sess, const OnecatGemmFp16HeadBatchedDesc* desc) {
  return sess != nullptr && desc != nullptr && desc->heads > 0 && desc->k > 0 && desc->n > 0;
}

bool desc_is_valid(OnecatSession sess, const OnecatGemmFp16HeadBatchedDesc* desc) {
  return shape_is_valid(sess, desc) && desc->x != nullptr && desc->w != nullptr &&
         desc->out != nullptr;
}

}  // namespace

// out[t, h, :n] = x[t, h, :k] @ w[h], w[h] a row-major [k, n] matrix. In cuBLAS' column-major
// view, out^T[n, M] = w[h]^T[n, k] @ x_h^T[k, M] per head h: the weight is the left operand with
// leading dimension n, the activations are the right operand with leading dimension heads * k.
extern "C" OnecatStatus onecat_gemm_fp16_head_batched(
    OnecatSession sess, const OnecatGemmFp16HeadBatchedDesc* desc,
    OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_fp16_head_batched: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m <= 0) {
    return ONECAT_OK;
  }
  if (!desc_is_valid(sess, desc)) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_head_batched: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_device(sess));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_gemm_fp16_head_batched");
  }
  cublasHandle_t cublas = onecat::detail::unwrap_cublas(sess);
  OnecatStatus st = onecat::sm70::check_cublas(
      cublasSetStream(cublas, onecat::detail::unwrap_stream(stream)),
      "onecat_gemm_fp16_head_batched cublasSetStream");
  if (st != ONECAT_OK) {
    return st;
  }
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const int64_t heads = desc->heads;
  const int64_t k = desc->k;
  const int64_t n = desc->n;
  return onecat::sm70::check_cublas(
      cublasGemmStridedBatchedEx(
          cublas, CUBLAS_OP_N, CUBLAS_OP_N, desc->n, desc->m, desc->k, &alpha,
          desc->w, CUDA_R_16F, desc->n, k * n, desc->x, CUDA_R_16F,
          static_cast<int>(heads * k), k, &beta, desc->out, CUDA_R_16F,
          static_cast<int>(heads * n), n, desc->heads, CUBLAS_COMPUTE_32F,
          CUBLAS_GEMM_DEFAULT_TENSOR_OP),
      "onecat_gemm_fp16_head_batched cublasGemmStridedBatchedEx");
}

// The single rule that sends a shape to the skinny kernels (true) or to cuBLAS (false): few rows
// enough to be bound by the weights, and n, k whole multiples of the kernel's tile. Only the shape
// of `desc` counts; its pointers are not read.
extern "C" OnecatStatus onecat_gemm_fp16_head_batched_skinny_supported(
    OnecatSession sess, const OnecatGemmFp16HeadBatchedDesc* desc, bool* out_supported) {
  if (desc == nullptr || out_supported == nullptr) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_head_batched_skinny_supported: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m <= 0) {
    // An empty product is a no-op of the cuBLAS entry, whatever else `desc` holds.
    *out_supported = false;
    return ONECAT_OK;
  }
  if (!shape_is_valid(sess, desc)) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_head_batched_skinny_supported: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_supported = onecat::sm70::head_batched::skinny_in_range(
      skinny_kernel(onecat::detail::unwrap_device(sess)).range, desc->m, desc->k, desc->n);
  return ONECAT_OK;
}

// Same product as onecat_gemm_fp16_head_batched; a shape the rule above rejects, or an operand
// that is not 16-byte aligned, is an error.
extern "C" OnecatStatus onecat_gemm_fp16_head_batched_skinny(
    OnecatSession sess, const OnecatGemmFp16HeadBatchedDesc* desc,
    OnecatStream stream) {
  if (!desc_is_valid(sess, desc)) {
    onecat::detail::set_last_error("onecat_gemm_fp16_head_batched_skinny: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int device = onecat::detail::unwrap_device(sess);
  const SkinnyKernel& kernel = skinny_kernel(device);
  if (!onecat::sm70::head_batched::skinny_in_range(kernel.range, desc->m, desc->k, desc->n)) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_head_batched_skinny: shape outside the skinny range");
    return ONECAT_ERR_INVALID_ARG;
  }
  const auto misaligned = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 16 != 0; };
  if (misaligned(desc->x) || misaligned(desc->w) || misaligned(desc->out)) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_head_batched_skinny: operands must be 16-byte aligned");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(device);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_fp16_head_batched_skinny");
  }
  const auto* x = static_cast<const half*>(desc->x);
  const auto* w = static_cast<const half*>(desc->w);
  auto* out = static_cast<half*>(desc->out);
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  return kernel.launch(x, w, out, desc->m, desc->heads, desc->k, desc->n, cu_stream);
}
