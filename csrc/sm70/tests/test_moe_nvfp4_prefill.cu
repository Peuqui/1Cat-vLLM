// SPDX-License-Identifier: Apache-2.0
// NVFP4 grouped MoE prefill (`onecat_moe_nvfp4_grouped_forward`, tiled prefill
// path) against a strict FP64 host reference, for the weight format of the device (FRAG75 on Turing, QPN2 and VEC4 on Volta). The
// launcher picks the kernel family for the device it runs on (Volta generic or
// Turing sm75), so running this test on each architecture covers that
// architecture's kernels with the same reference. Token counts are above the
// skinny-path limit of every architecture.
//
// Cases cover partial 64/96-row tiles, empty experts, a hidden size that is not
// a multiple of 128 (partial W2 strip), odd 32-column tile counts, GeGLU, the
// SwiGLU clamp, per-expert output scales and the gated shared expert.
//
//   test_moe_nvfp4_prefill                  run all cases against the reference
//   test_moe_nvfp4_prefill --dump <file>    also write all outputs (fp16) to <file>
//   test_moe_nvfp4_prefill --compare a b    compare two dump files (max |diff|,
//                                           bit-identical element count)

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

// Weight formats under test: the native Turing kernels read only FRAG75, the
// Volta kernels QPN2 and VEC4.
enum class Format { kQpn2, kVec4, kFrag75 };
std::vector<Format> g_formats;
const char* format_name(Format f) {
  return f == Format::kQpn2 ? "QPN2" : (f == Format::kVec4 ? "VEC4" : "FRAG75");
}
std::vector<half> g_dump;

#define CHECK_OK(expr)                                                       \
  do {                                                                       \
    OnecatStatus _st = (expr);                                               \
    if (_st != ONECAT_OK) {                                                  \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n",       \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),         \
                   onecat_last_error());                                     \
      ++g_failures;                                                          \
      return false;                                                          \
    }                                                                        \
  } while (0)

constexpr double kE2M1[16] = {0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
                              -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0};

double fp8_e4m3_to_f64(uint8_t b) {
  const uint32_t exp = (b >> 3) & 0x0Fu;
  const uint32_t man = b & 0x07u;
  const double mag =
      exp == 0u ? static_cast<double>(man) * std::ldexp(1.0, -9)
                : (1.0 + static_cast<double>(man) / 8.0) *
                      std::ldexp(1.0, static_cast<int>(exp) - 7);
  return (b & 0x80u) ? -mag : mag;
}

double silu(double v) { return v / (1.0 + std::exp(-v)); }
double gelu_tanh(double v) {
  return 0.5 * v *
         (1.0 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
}
double from_half(half v) { return static_cast<double>(__half2float(v)); }

struct DevBuf {
  OnecatSession sess = nullptr;
  void* ptr = nullptr;
  DevBuf(OnecatSession s, size_t nbytes) : sess(s) {
    if (onecat_vram_alloc(sess, nbytes, &ptr) != ONECAT_OK) {
      std::fprintf(stderr, "vram_alloc(%zu) failed: %s\n", nbytes,
                   onecat_last_error());
      std::exit(2);
    }
  }
  ~DevBuf() { onecat_vram_free(sess, ptr); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

template <typename T>
OnecatStatus upload(void* dst, const std::vector<T>& src, OnecatStream s) {
  return onecat_memcpy_h2d_async(dst, src.data(), src.size() * sizeof(T), s);
}

template <typename T>
OnecatStatus download(std::vector<T>& dst, const void* src, OnecatStream s) {
  OnecatStatus st =
      onecat_memcpy_d2h_async(dst.data(), src, dst.size() * sizeof(T), s);
  return st != ONECAT_OK ? st : onecat_stream_sync(s);
}

struct Case {
  const char* name;
  int tokens, experts, top_k, hidden, inter;
  int active_experts;  // experts [0, active) receive tokens
  bool geglu;
  float swiglu_limit;
  bool per_expert_scale;
  bool shared;
};

bool run_case(OnecatSession sess, OnecatStream stream, const Case& c,
              uint32_t seed) {
  const int M = c.tokens, E = c.experts, K = c.top_k, H = c.hidden,
            I = c.inter;
  const int S = M * K;
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> act_dist(-1.0f, 1.0f);
  std::uniform_real_distribution<float> wgt_dist(0.1f, 1.0f);

  // Raw checkpoint format: E2M1 nibble pairs and FP8 E4M3 block scales (16 k).
  std::vector<uint8_t> w13(static_cast<size_t>(E) * 2 * I * (H / 2));
  std::vector<uint8_t> s13(static_cast<size_t>(E) * 2 * I * (H / 16));
  std::vector<uint8_t> w2(static_cast<size_t>(E) * H * (I / 2));
  std::vector<uint8_t> s2(static_cast<size_t>(E) * H * (I / 16));
  for (auto& b : w13) b = static_cast<uint8_t>(rng());
  for (auto& b : w2) b = static_cast<uint8_t>(rng());
  auto make_scale = [&]() { return static_cast<uint8_t>(0x28u + rng() % 16u); };
  for (auto& b : s13) b = make_scale();
  for (auto& b : s2) b = make_scale();
  std::vector<float> gs13(E), gs2(E), pes(E);
  for (int e = 0; e < E; ++e) {
    gs13[e] = 0.02f + 0.13f * wgt_dist(rng);
    gs2[e] = 0.02f + 0.13f * wgt_dist(rng);
    pes[e] = 0.5f + wgt_dist(rng);
  }
  std::vector<half> x(static_cast<size_t>(M) * H);
  for (auto& v : x) v = __float2half(act_dist(rng));
  std::vector<half> shared_out(static_cast<size_t>(M) * H), shared_gate(M);
  for (auto& v : shared_out) v = __float2half(act_dist(rng));
  for (auto& v : shared_gate) v = __float2half(act_dist(rng) * 4.0f);
  std::vector<int32_t> ids(S);
  std::vector<float> wts(S);
  for (int t = 0; t < M; ++t) {
    std::vector<int> pool(c.active_experts);
    std::iota(pool.begin(), pool.end(), 0);
    std::shuffle(pool.begin(), pool.end(), rng);
    for (int k = 0; k < K; ++k) {
      ids[t * K + k] = pool[k];
      wts[t * K + k] = wgt_dist(rng);
    }
  }

  const size_t ws_bytes = (8u << 20) +
                          static_cast<size_t>(S) * (I + H) * sizeof(half) * 2 +
                          static_cast<size_t>(S + E) * 64u;
  DevBuf d_x(sess, x.size() * 2), d_w13(sess, w13.size()), d_s13(sess, s13.size());
  DevBuf d_w2(sess, w2.size()), d_s2(sess, s2.size());
  DevBuf d_gs13(sess, E * 4), d_gs2(sess, E * 4), d_pes(sess, E * 4);
  DevBuf d_ids(sess, S * 4), d_wts(sess, S * 4);
  DevBuf d_sh(sess, shared_out.size() * 2), d_shg(sess, M * 2);
  DevBuf d_out(sess, static_cast<size_t>(M) * H * 2), d_ws(sess, ws_bytes);
  CHECK_OK(upload(d_x.ptr, x, stream));
  CHECK_OK(upload(d_w13.ptr, w13, stream));
  CHECK_OK(upload(d_s13.ptr, s13, stream));
  CHECK_OK(upload(d_w2.ptr, w2, stream));
  CHECK_OK(upload(d_s2.ptr, s2, stream));
  CHECK_OK(upload(d_gs13.ptr, gs13, stream));
  CHECK_OK(upload(d_gs2.ptr, gs2, stream));
  CHECK_OK(upload(d_pes.ptr, pes, stream));
  CHECK_OK(upload(d_ids.ptr, ids, stream));
  CHECK_OK(upload(d_wts.ptr, wts, stream));
  CHECK_OK(upload(d_sh.ptr, shared_out, stream));
  CHECK_OK(upload(d_shg.ptr, shared_gate, stream));

  // FP64 reference for a sample of tokens (first, last, tile edges, random).
  std::vector<int> sample = {0, M - 1, std::min(M - 1, 63),
                             std::min(M - 1, 64), M / 2};
  for (int i = 0; i < 4; ++i) sample.push_back(static_cast<int>(rng() % M));
  std::sort(sample.begin(), sample.end());
  sample.erase(std::unique(sample.begin(), sample.end()), sample.end());
  auto weight = [&](const std::vector<uint8_t>& codes,
                    const std::vector<uint8_t>& scales, double gscale, int e,
                    int rows, int row, int cols, int col) {
    const size_t base = (static_cast<size_t>(e) * rows + row);
    const uint8_t byte = codes[base * (cols / 2) + col / 2];
    const uint8_t nib = (col & 1) ? (byte >> 4) : (byte & 0x0F);
    return kE2M1[nib] * fp8_e4m3_to_f64(scales[base * (cols / 16) + col / 16]) *
           gscale;
  };
  std::vector<std::vector<double>> ref(sample.size(), std::vector<double>(H));
  for (size_t si = 0; si < sample.size(); ++si) {
    const int t = sample[si];
    std::vector<double> acc(H, 0.0);
    for (int k = 0; k < K; ++k) {
      const int e = ids[t * K + k];
      std::vector<double> inter(I);
      for (int j = 0; j < I; ++j) {
        double g = 0.0, u = 0.0;
        for (int p = 0; p < H; ++p) {
          const double xv = from_half(x[static_cast<size_t>(t) * H + p]);
          g += xv * weight(w13, s13, gs13[e], e, 2 * I, j, H, p);
          u += xv * weight(w13, s13, gs13[e], e, 2 * I, I + j, H, p);
        }
        if (c.swiglu_limit > 0.0f) {
          g = std::min(g, static_cast<double>(c.swiglu_limit));
          u = std::min(std::max(u, -static_cast<double>(c.swiglu_limit)),
                       static_cast<double>(c.swiglu_limit));
        }
        inter[j] = (c.geglu ? gelu_tanh(g) : silu(g)) * u;
      }
      for (int o = 0; o < H; ++o) {
        double y = 0.0;
        for (int j = 0; j < I; ++j)
          y += inter[j] * weight(w2, s2, gs2[e], e, H, o, I, j);
        acc[o] += wts[t * K + k] * y * (c.per_expert_scale ? pes[e] : 1.0);
      }
    }
    if (c.shared) {
      const double gate = 1.0 / (1.0 + std::exp(-from_half(shared_gate[t])));
      for (int o = 0; o < H; ++o)
        acc[o] += gate * from_half(shared_out[static_cast<size_t>(t) * H + o]);
    }
    ref[si] = acc;
  }

  bool all_ok = true;
  for (const Format format : g_formats) {
    const bool vec4 = format == Format::kVec4;
    const OnecatQuantLayout layout = format == Format::kFrag75
                                         ? ONECAT_LAYOUT_NVFP4_FRAG75
                                         : ONECAT_LAYOUT_NVFP4_QPN2;
    DevBuf q13(sess, w13.size()), qs13(sess, s13.size());
    DevBuf q2(sess, w2.size()), qs2(sess, s2.size());
    OnecatMoeNvfp4PrepackDesc p13{d_w13.ptr, d_s13.ptr, q13.ptr, qs13.ptr, E,
                                  2 * I,     H,         vec4, true, layout, ONECAT_LAYOUT_NVFP4_RAW};
    OnecatMoeNvfp4PrepackDesc p2{d_w2.ptr, d_s2.ptr, q2.ptr, qs2.ptr, E,
                                 H,        I,        vec4, false, layout, ONECAT_LAYOUT_NVFP4_RAW};
    CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&p13, stream));
    CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&p2, stream));

    OnecatMoeNvfp4GroupedDesc gd{};
    gd.hidden_states = d_x.ptr;
    gd.w13_codes = q13.ptr;
    gd.w13_scales = qs13.ptr;
    gd.w13_gscales = static_cast<const float*>(d_gs13.ptr);
    gd.w2_codes = q2.ptr;
    gd.w2_scales = qs2.ptr;
    gd.w2_gscales = static_cast<const float*>(d_gs2.ptr);
    gd.expert_ids = static_cast<const int32_t*>(d_ids.ptr);
    gd.expert_weights = static_cast<const float*>(d_wts.ptr);
    gd.shared_out = c.shared ? d_sh.ptr : nullptr;
    gd.shared_gate_logits = c.shared ? d_shg.ptr : nullptr;
    gd.output = d_out.ptr;
    gd.workspace = d_ws.ptr;
    gd.workspace_bytes = ws_bytes;
    gd.num_tokens = M;
    gd.num_experts = E;
    gd.top_k = K;
    gd.hidden_size = H;
    gd.intermediate_size = I;
    gd.swiglu_limit = c.swiglu_limit;
    gd.layout = layout;
    gd.vec4_interleaved = vec4;
    gd.per_expert_scale =
        c.per_expert_scale ? static_cast<const float*>(d_pes.ptr) : nullptr;
    gd.activation = c.geglu ? ONECAT_MOE_ACT_GEGLU : ONECAT_MOE_ACT_SWIGLU;
    CHECK_OK(onecat_moe_nvfp4_grouped_forward(sess, &gd, stream));

    std::vector<half> out(static_cast<size_t>(M) * H);
    CHECK_OK(download(out, d_out.ptr, stream));
    g_dump.insert(g_dump.end(), out.begin(), out.end());

    double max_abs = 0.0, ref_max = 1.0, dot = 0.0, n_ref = 0.0, n_got = 0.0,
           sq = 0.0;
    int nans = 0;
    size_t count = 0;
    for (size_t si = 0; si < sample.size(); ++si) {
      for (int o = 0; o < H; ++o) {
        const double got = from_half(out[static_cast<size_t>(sample[si]) * H + o]);
        if (std::isnan(got) || std::isinf(got)) ++nans;
        const double d = ref[si][o] - got;
        max_abs = std::max(max_abs, std::abs(d));
        ref_max = std::max(ref_max, std::abs(ref[si][o]));
        dot += ref[si][o] * got;
        n_ref += ref[si][o] * ref[si][o];
        n_got += got * got;
        sq += d * d;
        ++count;
      }
    }
    const double cosine = dot / (std::sqrt(n_ref) * std::sqrt(n_got) + 1e-30);
    const double tol = 8e-3 * ref_max + 2e-2;
    const bool ok = nans == 0 && max_abs <= tol && cosine >= 0.9998;
    std::printf("[%s] nvfp4_prefill %-12s %s M=%d E=%d(active %d) K=%d H=%d I=%d "
                "max_abs=%.5f (tol %.5f) rms=%.6f cos=%.7f nans=%d\n",
                ok ? "PASS" : "FAIL", c.name, format_name(format), M, E,
                c.active_experts, K, H, I, max_abs, tol,
                std::sqrt(sq / static_cast<double>(count)), cosine, nans);
    if (!ok) {
      ++g_failures;
      all_ok = false;
    }
  }
  return all_ok;
}

// FRAG75 packed from the QPN2 layout of a .1cw file must equal FRAG75 packed from
// the RAW checkpoint bytes (0 differing bytes in codes and scales).
bool check_frag75_from_qpn2(OnecatSession sess, OnecatStream stream,
                            int E, int N, int K, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> raw(static_cast<size_t>(E) * N * (K / 2));
  std::vector<uint8_t> raw_scales(static_cast<size_t>(E) * N * (K / 16));
  for (auto& b : raw) b = static_cast<uint8_t>(rng());
  for (auto& b : raw_scales) b = static_cast<uint8_t>(rng());
  DevBuf d_raw(sess, raw.size()), d_raw_s(sess, raw_scales.size());
  DevBuf d_qpn(sess, raw.size()), d_qpn_s(sess, raw_scales.size());
  DevBuf d_a(sess, raw.size()), d_a_s(sess, raw_scales.size());
  DevBuf d_b(sess, raw.size()), d_b_s(sess, raw_scales.size());
  CHECK_OK(upload(d_raw.ptr, raw, stream));
  CHECK_OK(upload(d_raw_s.ptr, raw_scales, stream));
  OnecatMoeNvfp4PrepackDesc to_qpn{d_raw.ptr, d_raw_s.ptr, d_qpn.ptr, d_qpn_s.ptr,
                                   E,         N,           K,         false,
                                   false,     ONECAT_LAYOUT_NVFP4_QPN2,
                                   ONECAT_LAYOUT_NVFP4_RAW};
  OnecatMoeNvfp4PrepackDesc from_raw{d_raw.ptr, d_raw_s.ptr, d_a.ptr, d_a_s.ptr,
                                     E,         N,           K,        false,
                                     false,     ONECAT_LAYOUT_NVFP4_FRAG75,
                                     ONECAT_LAYOUT_NVFP4_RAW};
  OnecatMoeNvfp4PrepackDesc from_qpn{d_qpn.ptr, d_qpn_s.ptr, d_b.ptr, d_b_s.ptr,
                                     E,         N,           K,         false,
                                     false,     ONECAT_LAYOUT_NVFP4_FRAG75,
                                     ONECAT_LAYOUT_NVFP4_QPN2};
  CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&to_qpn, stream));
  CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&from_raw, stream));
  CHECK_OK(onecat_moe_nvfp4_qpn_prepack(&from_qpn, stream));
  std::vector<uint8_t> a(raw.size()), b(raw.size());
  std::vector<uint8_t> as(raw_scales.size()), bs(raw_scales.size());
  CHECK_OK(download(a, d_a.ptr, stream));
  CHECK_OK(download(b, d_b.ptr, stream));
  CHECK_OK(download(as, d_a_s.ptr, stream));
  CHECK_OK(download(bs, d_b_s.ptr, stream));
  size_t diff = 0;
  for (size_t i = 0; i < a.size(); ++i) diff += a[i] != b[i];
  for (size_t i = 0; i < as.size(); ++i) diff += as[i] != bs[i];
  std::printf("[%s] frag75_from_qpn2 E=%d N=%d K=%d differing bytes=%zu\n",
              diff == 0 ? "PASS" : "FAIL", E, N, K, diff);
  if (diff != 0) ++g_failures;
  return diff == 0;
}

int compare_dumps(const char* a, const char* b) {
  auto read = [](const char* path) {
    std::vector<uint16_t> v;
    FILE* f = std::fopen(path, "rb");
    if (!f) {
      std::fprintf(stderr, "cannot open %s\n", path);
      std::exit(2);
    }
    uint16_t buf[4096];
    size_t n;
    while ((n = std::fread(buf, 2, 4096, f)) > 0) v.insert(v.end(), buf, buf + n);
    std::fclose(f);
    return v;
  };
  const auto va = read(a), vb = read(b);
  if (va.size() != vb.size()) {
    std::printf("size mismatch: %zu vs %zu\n", va.size(), vb.size());
    return 1;
  }
  size_t identical = 0;
  double max_diff = 0.0;
  for (size_t i = 0; i < va.size(); ++i) {
    if (va[i] == vb[i]) ++identical;
    half ha, hb;
    std::memcpy(&ha, &va[i], 2);
    std::memcpy(&hb, &vb[i], 2);
    max_diff = std::max(max_diff, std::abs(from_half(ha) - from_half(hb)));
  }
  std::printf("elements=%zu bit-identical=%zu (%.4f%%) max|diff|=%.6f\n",
              va.size(), identical, 100.0 * identical / va.size(), max_diff);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 4 && std::strcmp(argv[1], "--compare") == 0)
    return compare_dumps(argv[2], argv[3]);
  const char* dump_path =
      (argc == 3 && std::strcmp(argv[1], "--dump") == 0) ? argv[2] : nullptr;

  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) == ONECAT_OK)
    std::printf("Device 0: %s (sm_%d%d)\n", info.name, info.sm_major,
                info.sm_minor);
  g_formats = info.sm_major * 10 + info.sm_minor >= 75
                   ? std::vector<Format>{Format::kFrag75}
                   : std::vector<Format>{Format::kQpn2, Format::kVec4};
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "onecat_session_create failed: %s\n",
                 onecat_last_error());
    return 1;
  }
  OnecatStream stream = onecat_session_compute_stream(sess);

  const Case cases[] = {
      // name tokens E k H I active geglu limit per_expert_scale shared
      {"base", 600, 8, 2, 256, 128, 8, false, 0.0f, false, false},
      {"limit+pes", 700, 6, 3, 160, 96, 6, false, 10.0f, true, false},
      {"geglu_i160", 520, 16, 8, 128, 160, 16, true, 0.0f, false, true},
      {"empty_exp", 900, 5, 2, 96, 64, 3, false, 0.0f, true, true},
      {"wide", 1200, 32, 4, 512, 256, 32, false, 10.0f, false, false},
      // Skinny route (M <= 384 on Volta 512 / Turing 416, a few tokens per expert group): decode sizes,
      // one and two token blocks per pass, several chunks per group, empty
      // experts, GLM-like (k 8) and a Qwen4-like shape (H 2048, I 512, k 8).
      {"skinny_m1", 1, 16, 8, 256, 128, 16, false, 0.0f, false, false},
      {"skinny_m4_limit", 4, 16, 8, 256, 128, 16, false, 10.0f, true, true},
      {"skinny_m8_geglu_i160", 8, 16, 8, 128, 160, 16, true, 0.0f, false, true},
      {"skinny_m16_empty", 16, 12, 6, 96, 64, 6, false, 10.0f, true, false},
      {"skinny_m64_k10", 64, 24, 10, 160, 96, 12, false, 0.0f, false, false},
      {"skinny_m256_chunks", 256, 16, 8, 256, 128, 16, false, 0.0f, true, false},
      {"skinny_m384_empty", 384, 24, 8, 128, 64, 10, true, 0.0f, false, true},
      {"skinny_m416_limit", 416, 24, 8, 128, 64, 10, false, 10.0f, true, false},
      {"prefill_m432", 432, 24, 8, 128, 64, 10, false, 0.0f, true, true},
      {"skinny_qwen4_m4", 4, 64, 8, 2048, 512, 64, false, 0.0f, false, false},
      {"skinny_qwen4_m64", 64, 64, 8, 2048, 512, 64, false, 0.0f, true, true},
  };
  uint32_t seed = 9090;
  if (g_formats[0] == Format::kFrag75) {
    check_frag75_from_qpn2(sess, stream, 3, 96, 48, 77);
    check_frag75_from_qpn2(sess, stream, 4, 1024, 2048, 78);
  }
  for (const Case& c : cases) run_case(sess, stream, c, seed++);

  if (dump_path) {
    FILE* f = std::fopen(dump_path, "wb");
    std::fwrite(g_dump.data(), 2, g_dump.size(), f);
    std::fclose(f);
  }
  onecat_session_destroy(sess);
  std::printf(g_failures == 0 ? "ALL PASSED\n" : "FAILURES: %d\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
