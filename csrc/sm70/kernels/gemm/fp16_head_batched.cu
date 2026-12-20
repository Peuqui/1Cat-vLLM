// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 FP16 head-batched GEMM (cuBLAS strided batched, FP32 accumulation).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups.

#include "fp16_gemm_common.cuh"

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
  if (sess == nullptr || desc->x == nullptr || desc->w == nullptr || desc->out == nullptr ||
      desc->heads <= 0 || desc->k <= 0 || desc->n <= 0) {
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
  // Same rule as the other cuBLAS GEMMs: retry with the default algorithm when the tensor-op one
  // is not supported for these shapes.
  auto gemm = [&](cublasGemmAlgo_t algo) {
    return cublasGemmStridedBatchedEx(
        cublas, CUBLAS_OP_N, CUBLAS_OP_N, desc->n, desc->m, desc->k, &alpha, desc->w,
        CUDA_R_16F, desc->n, k * n, desc->x, CUDA_R_16F, static_cast<int>(heads * k), k,
        &beta, desc->out, CUDA_R_16F, static_cast<int>(heads * n), n, desc->heads,
        CUBLAS_COMPUTE_32F, algo);
  };
  cublasStatus_t cb_st = gemm(CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if (cb_st == CUBLAS_STATUS_NOT_SUPPORTED) {
    cb_st = gemm(CUBLAS_GEMM_DEFAULT);
  }
  return onecat::sm70::check_cublas(
      cb_st, "onecat_gemm_fp16_head_batched cublasGemmStridedBatchedEx");
}
