// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — L2 FP16 cuBLASLt GEMM with FP32 accumulation (SM70), the prefill and
// large-N engine behind onecat_gemm_fp16 (moved out of fp16_cublas.cu).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "kernels/gemm/fp16_gemm_core.cuh"

#include <cublasLt.h>

#include <algorithm>
#include <mutex>
#include <unordered_map>

namespace {

using onecat::sm70::check_cublas;

// ============================================================================
// Autotuned cuBLASLt FP32-Accumulation GEMM for Large-N FP16 (lm_head M>16 &
// Prefill). Zero Torch, zero getenv, graph-capture safe: autotunes during eager
// warmup before CUDA Graph capture and caches optimal algo by (dev, m_bucket,
// k, n).
// ============================================================================

// Rows up to which a call is a decode / verify step: no row invariance against the prefill
// chunks is promised, so the heuristic's fastest algo within the FP32-partial reduction schemes
// is used (see the cache key and `use_lt` below).
constexpr int kFp16LtDecodeMaxRows = 8;

struct Fp16LtAlgoKey {
  int dev;
  int m_bucket;
  int k;
  int n;
  int has_beta;
  bool operator==(const Fp16LtAlgoKey& o) const {
    return dev == o.dev && m_bucket == o.m_bucket && k == o.k && n == o.n &&
           has_beta == o.has_beta;
  }
};
struct Fp16LtAlgoKeyHash {
  size_t operator()(const Fp16LtAlgoKey& s) const noexcept {
    size_t h = static_cast<size_t>(s.dev);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.m_bucket);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.k);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.n);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.has_beta);
    return h;
  }
};

struct Fp16LtDescKey {
  int dev;
  int m;
  int k;
  int n;
  bool operator==(const Fp16LtDescKey& o) const {
    return dev == o.dev && m == o.m && k == o.k && n == o.n;
  }
};
struct Fp16LtDescKeyHash {
  size_t operator()(const Fp16LtDescKey& s) const noexcept {
    size_t h = static_cast<size_t>(s.dev);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.m);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.k);
    h = h * 1315423911ULL ^ static_cast<size_t>(s.n);
    return h;
  }
};

struct Fp16LtCachedAlgo {
  cublasLtMatmulAlgo_t algo;
  bool valid = false;
};

struct Fp16LtCachedDescs {
  cublasLtMatmulDesc_t opDesc = nullptr;
  cublasLtMatrixLayout_t layA = nullptr;
  cublasLtMatrixLayout_t layB = nullptr;
  cublasLtMatrixLayout_t layC = nullptr;
};

static std::mutex g_fp16_lt_mu;
static std::unordered_map<Fp16LtAlgoKey, Fp16LtCachedAlgo, Fp16LtAlgoKeyHash>
    g_fp16_lt_algo_cache;
static std::unordered_map<Fp16LtDescKey, Fp16LtCachedDescs, Fp16LtDescKeyHash>
    g_fp16_lt_desc_cache;

static void destroy_fp16_lt_descs(Fp16LtCachedDescs& d) {
  if (d.layA) cublasLtMatrixLayoutDestroy(d.layA);
  if (d.layB) cublasLtMatrixLayoutDestroy(d.layB);
  if (d.layC) cublasLtMatrixLayoutDestroy(d.layC);
  if (d.opDesc) cublasLtMatmulDescDestroy(d.opDesc);
  d = Fp16LtCachedDescs{};
}

static bool create_fp16_lt_descs(int m, int k, int n, Fp16LtCachedDescs& d) {
  d = Fp16LtCachedDescs{};
  if (cublasLtMatmulDescCreate(&d.opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
      CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  cublasOperation_t opT = CUBLAS_OP_T;
  cublasOperation_t opN = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(d.opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT,
                                 sizeof(opT));
  cublasLtMatmulDescSetAttribute(d.opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                 sizeof(opN));
  if (cublasLtMatrixLayoutCreate(&d.layA, CUDA_R_16F, k, n, k) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&d.layB, CUDA_R_16F, k, m, k) !=
          CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&d.layC, CUDA_R_16F, n, m, n) !=
          CUBLAS_STATUS_SUCCESS) {
    destroy_fp16_lt_descs(d);
    return false;
  }
  return true;
}

static bool get_fp16_lt_descs_locked(int dev, int m, int k, int n,
                                     Fp16LtCachedDescs& out, bool& transient) {
  const Fp16LtDescKey key{dev, m, k, n};
  auto it = g_fp16_lt_desc_cache.find(key);
  if (it != g_fp16_lt_desc_cache.end()) {
    out = it->second;
    transient = false;
    return true;
  }
  Fp16LtCachedDescs d{};
  if (!create_fp16_lt_descs(m, k, n, d)) {
    return false;
  }
  if (g_fp16_lt_desc_cache.size() >= 512) {
    // Never destroy cached descriptors while sibling TP threads may still use
    // them; return caller-owned transient descriptors instead.
    out = d;
    transient = true;
    return true;
  }
  g_fp16_lt_desc_cache[key] = d;
  out = d;
  transient = false;
  return true;
}

struct Fp16LtTransientDescGuard {
  Fp16LtCachedDescs* descs;
  bool active;
  ~Fp16LtTransientDescGuard() {
    if (active && descs != nullptr) {
      destroy_fp16_lt_descs(*descs);
    }
  }
};

struct Fp16LtTileCand {
  int tile_id;
  int stages_id;
};

// Selects an M-invariant Volta SM70 HMMA884 (`algo_id = 21`) configuration whose
// K-reduction order (`split_k` fixed by `(n, k)`) is identical across all tile
// shapes (`tile_id` 5/11/15/17/18/20), guaranteeing 0-bit-diff row invariance
// across `M = 9..65536` (eliminating prefix-chunk divergence) while preserving
// peak V100 TensorCore latency at every batch width.
//
// `m` is the upper bound of the row bucket, so the choice is the same for every
// row count of the bucket, on every rank and in every run. The tiles give
// bit-identical results, so the choice only moves speed: for N <= 512 the
// 128x128 tile (20) pays once one wave of it covers at least half of the SMs;
// below that the 64x64 tile (15) is faster (measured on V100, 80 SMs, for
// N 128..512, K 2048..10240, M 512..16384).
static bool try_init_batch_invariant_lt_algo(
    cublasLtHandle_t lt, const Fp16LtCachedDescs& d, int dev, int n, int m,
    int k, size_t ws_bytes, cublasLtMatmulAlgo_t* out_algo) {
  const int want_sk =
      (n >= 256 && n <= 384 && k >= 4096 && ws_bytes >= 16ULL * 1024ULL * 1024ULL)
          ? 2
          : 1;
  const uint32_t red_scheme = (want_sk > 1)
                                  ? CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE
                                  : CUBLASLT_REDUCTION_SCHEME_NONE;

  static constexpr Fp16LtTileCand kSmallM[] = {
      {5, 14}, {11, 14}, {15, 0}, {17, 0}, {20, 0}};
  static constexpr Fp16LtTileCand kMidM[] = {
      {11, 14}, {15, 0}, {17, 0}, {20, 0}};
  static constexpr Fp16LtTileCand kMedM[] = {{15, 0}, {17, 0}, {20, 0}};
  static constexpr Fp16LtTileCand kLargeM[] = {
      {20, 0}, {18, 0}, {17, 0}, {15, 0}};

  const Fp16LtTileCand* cands = kLargeM;
  int num_cands = 4;
  if (m <= 16) {
    cands = kSmallM;
    num_cands = 5;
  } else if (m <= 64 && n < 16384) {
    cands = kMidM;
    num_cands = 4;
  } else if (m <= 128) {
    cands = kMedM;
    num_cands = 3;
  } else if (n <= 512) {
    int sms = 80;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const long large_ctas =
        static_cast<long>((n + 127) / 128) * ((m + 127) / 128) * want_sk;
    if (2 * large_ctas < sms) {
      cands = kMedM;
      num_cands = 3;
    }
  }

  cublasLtMatmulAlgo_t base{};
  if (cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F,
                             CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, 21,
                             &base) != CUBLAS_STATUS_SUCCESS) {
    return false;
  }
  for (int i = 0; i < num_cands; ++i) {
    cublasLtMatmulAlgo_t cand = base;
    int tile_id = cands[i].tile_id;
    int stages_id = cands[i].stages_id;
    int sk = want_sk;
    if (cublasLtMatmulAlgoConfigSetAttribute(
            &cand, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile_id, sizeof(tile_id)) !=
        CUBLAS_STATUS_SUCCESS) {
      continue;
    }
    if (stages_id > 0) {
      cublasLtMatmulAlgoConfigSetAttribute(
          &cand, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages_id, sizeof(stages_id));
    }
    cublasLtMatmulHeuristicResult_t chk{};
    if (cublasLtMatmulAlgoConfigSetAttribute(
            &cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk)) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulAlgoConfigSetAttribute(
            &cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red_scheme,
            sizeof(red_scheme)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulAlgoCheck(lt, d.opDesc, d.layA, d.layB, d.layC, d.layC,
                                &cand, &chk) == CUBLAS_STATUS_SUCCESS &&
        chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_bytes) {
      *out_algo = cand;
      return true;
    }
  }
  return false;
}

}  // namespace

// `*handled` is false when cublasLt is unavailable for the call (the caller then uses
// cublasGemmEx). Every algorithm cublasLt runs here is chosen under the reduction mask of the
// heuristic below (FP32 partial sums only): when none is left, or the chosen one fails, the call
// fails with an error; it never runs an algorithm the mask excluded (FP16 split-K reduction).
OnecatStatus onecat::sm70::fp16_detail::try_fp16_cublaslt_tn(
    OnecatSession sess, int dev, int n, int m, int k, float alpha, float beta,
    const void* b_ptr, const void* a_ptr, void* c_ptr, cudaStream_t stream,
    bool* handled) {
  *handled = false;
  cublasLtHandle_t lt = onecat::detail::unwrap_cublaslt(sess);
  size_t raw_ws_bytes = 0;
  void* ws = onecat::detail::unwrap_cublas_ws(sess, &raw_ws_bytes);
  if (lt == nullptr) {
    return ONECAT_OK;
  }
  const size_t ws_bytes =
      std::min<size_t>(raw_ws_bytes, 16ULL * 1024ULL * 1024ULL);

  Fp16LtCachedDescs d{};
  bool transient_descs = false;
  Fp16LtCachedAlgo cached{};
  bool from_cache = false;
  const int has_beta = (beta != 0.0f) ? 1 : 0;
  // Decode rows (M <= 8) keep one cached algo per M: they take the heuristic below, whose
  // pick depends on M, while M >= 9 shares the M-invariant algo of its bucket.
  const int m_bucket = (m <= kFp16LtDecodeMaxRows) ? m
                       : (m <= 16)  ? 16
                       : (m <= 64)  ? 64
                       : (m <= 128) ? 128
                       : (m <= 512)  ? 512
                       : (m <= 1024) ? 1024
                       : (m <= 2048) ? 2048
                       : (m <= 4096) ? 4096
                                     : 8192;
  const Fp16LtAlgoKey algo_key{dev, m_bucket, k, n, has_beta};
  {
    std::lock_guard<std::mutex> lk(g_fp16_lt_mu);
    if (!get_fp16_lt_descs_locked(dev, m, k, n, d, transient_descs)) {
      return ONECAT_OK;
    }
    auto it = g_fp16_lt_algo_cache.find(algo_key);
    if (it != g_fp16_lt_algo_cache.end()) {
      cached = it->second;
      from_cache = cached.valid;
    }
  }
  Fp16LtTransientDescGuard desc_guard{&d, transient_descs};

  if (!cached.valid && m > kFp16LtDecodeMaxRows &&
      try_init_batch_invariant_lt_algo(lt, d, dev, n, m_bucket, k, ws_bytes,
                                       &cached.algo)) {
    cached.valid = true;
  }

  if (!cached.valid) {
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
      return ONECAT_OK;
    }
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
        sizeof(ws_bytes));
    const uint32_t red_mask =
        CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask,
        sizeof(red_mask));
    constexpr int kMax = 64;
    cublasLtMatmulHeuristicResult_t res[kMax];
    int nFound = 0;
    if (cublasLtMatmulAlgoGetHeuristic(lt, d.opDesc, d.layA, d.layB, d.layC,
                                       d.layC, pref, kMax, res, &nFound) !=
        CUBLAS_STATUS_SUCCESS) {
      nFound = 0;
    }
    cublasLtMatmulPreferenceDestroy(pref);

    if (nFound > 0) {
      // Deterministic SM70 TN tile selection with ZERO runtime
      // cudaEventSynchronize autotuning (safe for concurrent Green Context
      // streams & CUDA Graph capture, zero cold-start stall).
      int picked = -1;
      int best_sk = 1 << 30;
      int picked_alt = -1;
      int best_alt_sk = 1 << 30;
      int first_valid = -1;
      for (int i = 0; i < nFound; ++i) {
        if (res[i].state != CUBLAS_STATUS_SUCCESS ||
            res[i].workspaceSize > ws_bytes) {
          continue;
        }
        if (has_beta != 0) {
          uint32_t rscheme = CUBLASLT_REDUCTION_SCHEME_NONE;
          size_t rsz = 0;
          cublasLtMatmulAlgoConfigGetAttribute(
              &res[i].algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &rscheme,
              sizeof(rscheme), &rsz);
          if (rscheme == CUBLASLT_REDUCTION_SCHEME_INPLACE) {
            continue;
          }
        }
        if (first_valid < 0) first_valid = i;
        if (m > 128 && n >= 512) {
          int algo_id = 0, tile_id = 0, split_k = 1;
          size_t sz = 0;
          cublasLtMatmulAlgoConfigGetAttribute(
              &res[i].algo, CUBLASLT_ALGO_CONFIG_ID, &algo_id, sizeof(algo_id),
              &sz);
          cublasLtMatmulAlgoConfigGetAttribute(
              &res[i].algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile_id,
              sizeof(tile_id), &sz);
          cublasLtMatmulAlgoConfigGetAttribute(
              &res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split_k,
              sizeof(split_k), &sz);
          if (algo_id == 21 && tile_id == 20 && split_k < best_sk) {
            picked = i;
            best_sk = split_k;
          } else if (algo_id == 21 && (tile_id == 19 || tile_id == 18) &&
                     split_k < best_alt_sk) {
            picked_alt = i;
            best_alt_sk = split_k;
          }
        } else if (m >= 256 && n >= 256 && n < 512 && k >= 4096) {
          // Tall-K skinny-N (e.g. HC down M=512..1024, N=256..320, K=8192..10240):
          // split_k=1 under-populates V100's 80 SMs (~24-40 CTAs); prefer split_k in [2, 4].
          int algo_id = 0, split_k = 1;
          size_t sz = 0;
          cublasLtMatmulAlgoConfigGetAttribute(
              &res[i].algo, CUBLASLT_ALGO_CONFIG_ID, &algo_id, sizeof(algo_id),
              &sz);
          cublasLtMatmulAlgoConfigGetAttribute(
              &res[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split_k,
              sizeof(split_k), &sz);
          if (algo_id == 21 && split_k >= 2 && split_k <= 4 &&
              (picked < 0 || split_k > best_sk)) {
            picked = i;
            best_sk = split_k;
          } else if (split_k >= 2 && split_k <= 4 &&
                     (picked_alt < 0 || split_k > best_alt_sk)) {
            picked_alt = i;
            best_alt_sk = split_k;
          }
        }
      }
      if (picked < 0) picked = (picked_alt >= 0) ? picked_alt : first_valid;
      if (picked >= 0) {
        cached.algo = res[picked].algo;
        // If heuristic returned split_k=1 for tall-K skinny-N, promote split_k=4 when supported.
        if (m >= 256 && n >= 256 && n < 512 && k >= 4096 && ws != nullptr &&
            ws_bytes >= static_cast<size_t>(m) * n * 4u) {
          int cur_sk = 1;
          size_t sz = 0;
          cublasLtMatmulAlgoConfigGetAttribute(
              &cached.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &cur_sk,
              sizeof(cur_sk), &sz);
          if (cur_sk < 2) {
            for (int try_sk : {4, 3, 2}) {
              cublasLtMatmulAlgo_t cand = cached.algo;
              uint32_t red_scheme = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
              cublasLtMatmulHeuristicResult_t chk{};
              if (cublasLtMatmulAlgoConfigSetAttribute(
                      &cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &try_sk,
                      sizeof(try_sk)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulAlgoConfigSetAttribute(
                      &cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red_scheme,
                      sizeof(red_scheme)) == CUBLAS_STATUS_SUCCESS &&
                  cublasLtMatmulAlgoCheck(lt, d.opDesc, d.layA, d.layB, d.layC,
                                          d.layC, &cand, &chk) ==
                      CUBLAS_STATUS_SUCCESS &&
                  chk.state == CUBLAS_STATUS_SUCCESS &&
                  chk.workspaceSize <= ws_bytes) {
                cached.algo = cand;
                break;
              }
            }
          }
        }
        cached.valid = true;
      }
    }
  }

  *handled = true;
  if (!cached.valid) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16: cublasLt offers no algorithm with an FP32 "
        "reduction scheme for this call");
    return ONECAT_ERR_UNSUPPORTED;
  }

  cublasStatus_t status = cublasLtMatmul(
      lt, d.opDesc, &alpha, b_ptr, d.layA, a_ptr, d.layB, &beta, c_ptr, d.layC,
      c_ptr, d.layC, &cached.algo, ws, ws_bytes, stream);
  if (status == CUBLAS_STATUS_SUCCESS && !from_cache) {
    std::lock_guard<std::mutex> lk(g_fp16_lt_mu);
    if (g_fp16_lt_algo_cache.size() < 512) {
      g_fp16_lt_algo_cache[algo_key] = cached;
    }
  }
  return check_cublas(status, "onecat_gemm_fp16 cublasLtMatmul");
}
