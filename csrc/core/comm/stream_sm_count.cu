// SPDX-License-Identifier: Apache-2.0
// Contributed by Peuqui. License header updated by 1CatAI. See NOTICE.
// 1Cat-vLLM 2.0.0 — L1 SM count visible to a stream, shared by the NVLink fused-collective launchers.
#include "comm/nvlink_comm_common.cuh"
#include "runtime/internal.hpp"

#include <cuda.h>
#include <dlfcn.h>

#include <mutex>

namespace onecat::comm {

// Query the exact hardware SM count visible to `cu_stream` (supports CUDA 12.5+
// Green Context SM partitions via dlopen("libcuda.so.1"), zero link-time
// dependency on libcuda.so). The device's full SM count comes from the device
// query; a device that cannot be queried is an error, not a guessed count.
OnecatStatus query_stream_sm_count(int32_t device_id, cudaStream_t cu_stream,
                                   int32_t* out_sms) {
  int32_t dev_sms = 0;
  const OnecatStatus status =
      onecat::detail::device_sm_count(device_id, &dev_sms);
  if (status != ONECAT_OK) {
    return status;
  }
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12050
  using StreamGetGreenCtxFn = CUresult (*)(CUstream, CUgreenCtx*);
  using GreenCtxGetDevResourceFn =
      CUresult (*)(CUgreenCtx, CUdevResource*, CUdevResourceType);
  using StreamGetIdFn = CUresult (*)(CUstream, unsigned long long*);
  struct GreenQueryApi {
    StreamGetGreenCtxFn stream_get_green_ctx = nullptr;
    GreenCtxGetDevResourceFn green_ctx_get_dev_resource = nullptr;
    StreamGetIdFn stream_get_id = nullptr;
  };
  static std::once_flag once;
  static GreenQueryApi api;
  std::call_once(once, []() {
    void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (h == nullptr) {
      h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    }
    if (h != nullptr) {
      api.stream_get_green_ctx = reinterpret_cast<StreamGetGreenCtxFn>(
          dlsym(h, "cuStreamGetGreenCtx"));
      api.green_ctx_get_dev_resource =
          reinterpret_cast<GreenCtxGetDevResourceFn>(
              dlsym(h, "cuGreenCtxGetDevResource"));
      api.stream_get_id =
          reinterpret_cast<StreamGetIdFn>(dlsym(h, "cuStreamGetId"));
    }
  });
  if (cu_stream != nullptr && api.stream_get_green_ctx != nullptr &&
      api.green_ctx_get_dev_resource != nullptr &&
      api.stream_get_id != nullptr) {
    CUgreenCtx gctx = nullptr;
    if (api.stream_get_green_ctx(reinterpret_cast<CUstream>(cu_stream),
                                 &gctx) == CUDA_SUCCESS) {
      if (gctx != nullptr) {
        // The resource query is the slow part (0.3 us) and a launcher asks on
        // every call: each thread remembers the count of the last partition
        // stream. The driver never reuses a stream id, unlike a handle, and a
        // stream keeps its partition.
        struct Known {
          unsigned long long stream_id;
          int32_t sms;  // 0: nothing remembered yet
        };
        static thread_local Known known{};
        unsigned long long stream_id = 0;
        const bool has_id =
            api.stream_get_id(reinterpret_cast<CUstream>(cu_stream),
                              &stream_id) == CUDA_SUCCESS;
        if (has_id && known.sms > 0 && known.stream_id == stream_id) {
          *out_sms = known.sms;
          return ONECAT_OK;
        }
        CUdevResource res{};
        if (api.green_ctx_get_dev_resource(gctx, &res,
                                           CU_DEV_RESOURCE_TYPE_SM) ==
                CUDA_SUCCESS &&
            res.sm.smCount > 0u) {
          *out_sms = static_cast<int32_t>(res.sm.smCount);
          if (has_id) known = {stream_id, *out_sms};
          return ONECAT_OK;
        }
        *out_sms = std::min<int32_t>(dev_sms, 16);
        return ONECAT_OK;
      }
      *out_sms = dev_sms;
      return ONECAT_OK;
    }
    *out_sms = std::min<int32_t>(dev_sms, 16);
    return ONECAT_OK;
  }
#else
  (void)cu_stream;
#endif
  *out_sms = dev_sms;
  return ONECAT_OK;
}

OnecatStatus query_onecat_stream_sm_count(int32_t device_id,
                                          OnecatStream stream,
                                          int32_t* out_sms) {
  int32_t sms = 0;
  const OnecatStatus st = query_stream_sm_count(
      device_id, onecat::detail::unwrap_stream(stream), &sms);
  if (st != ONECAT_OK) return st;
  const int32_t cap = onecat::detail::unwrap_stream_exec_sm_cap(stream);
  if (cap > 0 && cap < sms) sms = cap;
  *out_sms = sms;
  return ONECAT_OK;
}

}  // namespace onecat::comm
