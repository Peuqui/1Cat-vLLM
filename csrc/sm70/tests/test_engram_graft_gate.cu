// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Standalone SM70 CTest for `onecat_ngram_sparse_gate_add_fp16`:
// interior + tail widths (H=128, H=130, H=258), valid_mask (0 and 1 rows),
// null valid_mask, gate == 0 early-exit, and API validation.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "onecat/ops_norm_quant.h"
#include "onecat/runtime.h"

namespace {

#define REQUIRE(cond, ...)                                      \
  do {                                                          \
    if (!(cond)) {                                              \
      std::printf("[FAIL] line %d: ", __LINE__);                \
      std::printf(__VA_ARGS__);                                 \
      std::printf(" (last_error='%s')\n", onecat_last_error()); \
      return false;                                             \
    }                                                           \
  } while (0)

struct DevBuf {
  OnecatSession sess = nullptr;
  void* ptr = nullptr;

  DevBuf() = default;
  ~DevBuf() {
    if (ptr != nullptr && sess != nullptr) {
      onecat_vram_free(sess, ptr);
    }
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  bool alloc(OnecatSession s, size_t nbytes) {
    sess = s;
    return onecat_vram_alloc(s, nbytes, &ptr) == ONECAT_OK;
  }
};

uint16_t half_bits(__half h) {
  uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

float det_val(int idx, float scale) {
  uint32_t h = static_cast<uint32_t>(idx) * 2654435761u ^ 0x9E3779B9u;
  h ^= h >> 16;
  return (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

struct RowRef {
  std::vector<__half> expected;
  float eff = 0.0f;
};

RowRef cpu_reference_row(const __half* h, const __half* k, const __half* v,
                         const __half* norm_h_w, const __half* norm_k_w,
                         int32_t hidden_size, float eps, float gate_bias,
                         float tau, float scale, bool valid) {
  RowRef r;
  r.expected.assign(h, h + hidden_size);
  r.eff = 0.0f;
  if (!valid || scale == 0.0f) {
    return r;
  }
  double sum_h2 = 0.0;
  double sum_k2 = 0.0;
  for (int32_t j = 0; j < hidden_size; ++j) {
    const double hv = static_cast<double>(__half2float(h[j]));
    const double kv = static_cast<double>(__half2float(k[j]));
    sum_h2 += hv * hv;
    sum_k2 += kv * kv;
  }
  const double inv_h =
      1.0 / std::sqrt(sum_h2 / static_cast<double>(hidden_size) +
                      static_cast<double>(eps));
  const double inv_k =
      1.0 / std::sqrt(sum_k2 / static_cast<double>(hidden_size) +
                      static_cast<double>(eps));
  double dot = 0.0;
  for (int32_t j = 0; j < hidden_size; ++j) {
    const double hn = static_cast<double>(__half2float(h[j])) * inv_h *
                      static_cast<double>(__half2float(norm_h_w[j]));
    const double kn = static_cast<double>(__half2float(k[j])) * inv_k *
                      static_cast<double>(__half2float(norm_k_w[j]));
    dot += hn * kn;
  }
  const double z = dot / std::sqrt(static_cast<double>(hidden_size)) +
                   static_cast<double>(gate_bias);
  const double g = std::fmax(1.0 / (1.0 + std::exp(-z)) - tau, 0.0);
  r.eff = static_cast<float>(static_cast<double>(scale) * g);
  if (r.eff == 0.0f) {
    return r;
  }
  for (int32_t j = 0; j < hidden_size; ++j) {
    const float val = __half2float(h[j]) + r.eff * __half2float(v[j]);
    r.expected[j] = __float2half_rn(val);
  }
  return r;
}

bool run_case(OnecatSession sess, OnecatStream stream, int32_t hidden_size,
              bool use_mask, float scale) {
  const int32_t num_tokens = use_mask ? 4 : 2;
  const float eps = 1e-5f;
  const float gate_bias = 0.15f;
  const float tau = 0.40f;

  const size_t mat_elems =
      static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden_size);
  std::vector<__half> h_orig(mat_elems);
  std::vector<__half> h_k(mat_elems);
  std::vector<__half> h_v(mat_elems);
  std::vector<__half> h_nh(static_cast<size_t>(hidden_size));
  std::vector<__half> h_nk(static_cast<size_t>(hidden_size));
  std::vector<uint8_t> h_mask =
      use_mask ? std::vector<uint8_t>{1, 0, 1, 0} : std::vector<uint8_t>{1, 1};

  for (int32_t j = 0; j < hidden_size; ++j) {
    h_nh[j] = __float2half_rn(0.90f + det_val(j + 11, 0.20f));
    h_nk[j] = __float2half_rn(0.90f + det_val(j + 37, 0.20f));
  }

  // Row layout:
  //   use_mask=true:
  //     row 0: valid=1, positively correlated k -> active gate > 0
  //     row 1: valid=0, aligned k=h             -> masked out (bit-exact)
  //     row 2: valid=1, anti-aligned k=-h       -> gate == 0 early-exit (bit-exact)
  //     row 3: valid=0, aligned k=h             -> masked out (bit-exact)
  //   use_mask=false (valid_mask=nullptr):
  //     row 0: positively correlated k          -> active gate > 0 (or scale==0)
  //     row 1: anti-aligned k=-h                -> gate == 0 early-exit (bit-exact)
  const int32_t zero_gate_row = use_mask ? 2 : 1;
  for (int32_t t = 0; t < num_tokens; ++t) {
    for (int32_t j = 0; j < hidden_size; ++j) {
      const size_t idx =
          static_cast<size_t>(t) * static_cast<size_t>(hidden_size) +
          static_cast<size_t>(j);
      const float hv = 0.25f + det_val(static_cast<int>(idx) + 101, 0.85f);
      const float vv = 0.30f + det_val(static_cast<int>(idx) + 503, 0.70f);
      float kv = hv;
      if (t == 0) {
        kv = (j % 5 == 0) ? hv : det_val(static_cast<int>(idx) + 1009, 0.80f);
      } else if (t == zero_gate_row) {
        kv = -hv;
      }
      h_orig[idx] = __float2half_rn(hv);
      h_k[idx] = __float2half_rn(kv);
      h_v[idx] = __float2half_rn(vv);
    }
  }

  DevBuf d_h, d_k, d_v, d_nh, d_nk, d_mask;
  REQUIRE(d_h.alloc(sess, mat_elems * sizeof(__half)) &&
              d_k.alloc(sess, mat_elems * sizeof(__half)) &&
              d_v.alloc(sess, mat_elems * sizeof(__half)) &&
              d_nh.alloc(sess, static_cast<size_t>(hidden_size) * sizeof(__half)) &&
              d_nk.alloc(sess, static_cast<size_t>(hidden_size) * sizeof(__half)),
          "alloc device buffers (H=%d)", hidden_size);
  if (use_mask) {
    REQUIRE(d_mask.alloc(sess, h_mask.size()), "alloc valid_mask (H=%d)",
            hidden_size);
    REQUIRE(onecat_memcpy_h2d_async(d_mask.ptr, h_mask.data(), h_mask.size(),
                                    stream) == ONECAT_OK,
            "upload valid_mask");
  }

  REQUIRE(onecat_memcpy_h2d_async(d_h.ptr, h_orig.data(),
                                  mat_elems * sizeof(__half),
                                  stream) == ONECAT_OK &&
              onecat_memcpy_h2d_async(d_k.ptr, h_k.data(),
                                      mat_elems * sizeof(__half),
                                      stream) == ONECAT_OK &&
              onecat_memcpy_h2d_async(d_v.ptr, h_v.data(),
                                      mat_elems * sizeof(__half),
                                      stream) == ONECAT_OK &&
              onecat_memcpy_h2d_async(
                  d_nh.ptr, h_nh.data(),
                  static_cast<size_t>(hidden_size) * sizeof(__half),
                  stream) == ONECAT_OK &&
              onecat_memcpy_h2d_async(
                  d_nk.ptr, h_nk.data(),
                  static_cast<size_t>(hidden_size) * sizeof(__half),
                  stream) == ONECAT_OK,
          "upload inputs (H=%d)", hidden_size);

  OnecatNgramSparseGateDesc desc{};
  desc.hidden_inout = d_h.ptr;
  desc.k_proj = d_k.ptr;
  desc.v_proj = d_v.ptr;
  desc.norm_h_w = d_nh.ptr;
  desc.norm_k_w = d_nk.ptr;
  desc.valid_mask =
      use_mask ? static_cast<const uint8_t*>(d_mask.ptr) : nullptr;
  desc.num_tokens = num_tokens;
  desc.hidden_size = hidden_size;
  desc.eps = eps;
  desc.gate_bias = gate_bias;
  desc.tau = tau;
  desc.scale = scale;

  REQUIRE(onecat_ngram_sparse_gate_add_fp16(&desc, stream) == ONECAT_OK,
          "launch onecat_ngram_sparse_gate_add_fp16 (H=%d, mask=%d, scale=%.2f)",
          hidden_size, use_mask ? 1 : 0, scale);
  REQUIRE(onecat_stream_sync(stream) == ONECAT_OK, "stream sync");

  std::vector<__half> h_got(mat_elems);
  REQUIRE(onecat_memcpy_d2h_async(h_got.data(), d_h.ptr,
                                  mat_elems * sizeof(__half),
                                  stream) == ONECAT_OK &&
              onecat_stream_sync(stream) == ONECAT_OK,
          "download output");

  for (int32_t t = 0; t < num_tokens; ++t) {
    const size_t row_off =
        static_cast<size_t>(t) * static_cast<size_t>(hidden_size);
    const bool valid = !use_mask || (h_mask[static_cast<size_t>(t)] != 0);
    const RowRef ref = cpu_reference_row(
        h_orig.data() + row_off, h_k.data() + row_off, h_v.data() + row_off,
        h_nh.data(), h_nk.data(), hidden_size, eps, gate_bias, tau, scale,
        valid);

    if (t == 0 && scale > 0.0f) {
      REQUIRE(ref.eff > 0.05f,
              "expected positive active gate on row 0 (H=%d), got eff=%.6f",
              hidden_size, ref.eff);
    }
    if (t == zero_gate_row) {
      REQUIRE(ref.eff == 0.0f,
              "expected gate == 0 early-exit on row %d (H=%d), got eff=%.6f",
              t, hidden_size, ref.eff);
    }

    if (!valid || ref.eff == 0.0f) {
      for (int32_t j = 0; j < hidden_size; ++j) {
        const uint16_t got_b = half_bits(h_got[row_off + j]);
        const uint16_t orig_b = half_bits(h_orig[row_off + j]);
        REQUIRE(got_b == orig_b,
                "H=%d row=%d col=%d expected bit-exact preserve (0x%04x != 0x%04x)",
                hidden_size, t, j, got_b, orig_b);
      }
      continue;
    }

    float max_err = 0.0f;
    float max_delta = 0.0f;
    for (int32_t j = 0; j < hidden_size; ++j) {
      const float got_f = __half2float(h_got[row_off + j]);
      const float exp_f = __half2float(ref.expected[static_cast<size_t>(j)]);
      const float orig_f = __half2float(h_orig[row_off + j]);
      const float err = std::fabs(got_f - exp_f);
      if (err > max_err) max_err = err;
      const float delta = std::fabs(got_f - orig_f);
      if (delta > max_delta) max_delta = delta;
    }
    REQUIRE(max_err <= 5e-3f,
            "H=%d row=%d numerical mismatch: max_err=%.6f > 5e-3 (eff=%.4f)",
            hidden_size, t, max_err, ref.eff);
    REQUIRE(max_delta > 0.02f,
            "H=%d row=%d active gate had negligible effect: max_delta=%.6f",
            hidden_size, t, max_delta);
  }
  return true;
}

bool test_api_guards(OnecatStream stream) {
  REQUIRE(onecat_ngram_sparse_gate_add_fp16(nullptr, stream) ==
              ONECAT_ERR_INVALID_ARG,
          "null desc must fail");

  OnecatNgramSparseGateDesc noop{};
  noop.num_tokens = 0;
  noop.scale = 1.0f;
  REQUIRE(onecat_ngram_sparse_gate_add_fp16(&noop, stream) == ONECAT_OK,
          "num_tokens == 0 must return ONECAT_OK");

  OnecatNgramSparseGateDesc bad{};
  bad.num_tokens = 1;
  bad.hidden_size = 0;
  bad.scale = 1.0f;
  REQUIRE(onecat_ngram_sparse_gate_add_fp16(&bad, stream) ==
              ONECAT_ERR_INVALID_ARG,
          "null pointers / zero hidden_size must fail");
  return true;
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::printf("no GPU: %s\n", onecat_last_error());
    return 77;
  }
  OnecatStream stream = nullptr;
  if (onecat_stream_create(sess, 0, &stream) != ONECAT_OK) {
    std::printf("[FAIL] onecat_stream_create failed: %s\n",
                onecat_last_error());
    onecat_session_destroy(sess);
    return 1;
  }

  bool ok = true;
  ok &= test_api_guards(stream);
  ok &= run_case(sess, stream, /*hidden_size=*/128, /*use_mask=*/true,
                 /*scale=*/0.75f);
  ok &= run_case(sess, stream, /*hidden_size=*/130, /*use_mask=*/true,
                 /*scale=*/0.75f);
  ok &= run_case(sess, stream, /*hidden_size=*/258, /*use_mask=*/true,
                 /*scale=*/0.75f);
  ok &= run_case(sess, stream, /*hidden_size=*/130, /*use_mask=*/false,
                 /*scale=*/0.75f);
  ok &= run_case(sess, stream, /*hidden_size=*/130, /*use_mask=*/false,
                 /*scale=*/0.0f);

  onecat_stream_destroy(stream);
  onecat_session_destroy(sess);
  std::printf("%s\n",
              ok ? "[PASS] test_engram_graft_gate: H=128/130/258, mask, gate==0"
                 : "[FAIL] test_engram_graft_gate");
  return ok ? 0 : 1;
}
