// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Standalone test of `onecat_attn_mla_latent_int8` (GLM latent
// attention over the per-64-group INT8 cache) against a CPU attention over the
// dequantised rows it reads, and against the FP16 latent entry on the same rows.
// Shapes: 64 heads, top-k list with -1 and future positions, shuffled physical
// blocks, decode (split-K) and prefill. STRICT HYGIENE: no Torch, no getenv.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kLatent = 512;
constexpr int kGroups = kLatent / 64;
constexpr int kBlock = 16;
constexpr int kHeads = 64;
constexpr int kSeqLen = 200;
constexpr int kMaxBlocks = 13;
constexpr int kTopk = 220;
constexpr float kScale = 1.0f / 16.0f;

#define REQUIRE_OK(expr)                                                      \
  do {                                                                        \
    const OnecatStatus st_ = (expr);                                          \
    if (st_ != ONECAT_OK) {                                                   \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> %d '%s'\n", __FILE__,        \
                   __LINE__, #expr, static_cast<int>(st_),                    \
                   onecat_last_error());                                      \
      return false;                                                           \
    }                                                                         \
  } while (0)

struct Dev {
  OnecatSession sess;
  void* ptr = nullptr;
  Dev(OnecatSession s, size_t bytes) : sess(s) {
    if (onecat_vram_alloc(sess, bytes, &ptr) != ONECAT_OK) {
      std::fprintf(stderr, "vram_alloc(%zu) failed\n", bytes);
      std::exit(2);
    }
  }
  ~Dev() { onecat_vram_free(sess, ptr); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
};

template <typename T>
void upload(Dev& dev, const std::vector<T>& host, OnecatStream stream) {
  onecat_memcpy_h2d_async(dev.ptr, host.data(), host.size() * sizeof(T), stream);
}

template <typename T>
std::vector<T> download(const Dev& dev, size_t count, OnecatStream stream) {
  std::vector<T> host(count);
  onecat_memcpy_d2h_async(host.data(), dev.ptr, count * sizeof(T), stream);
  onecat_stream_sync(stream);
  return host;
}

float half_round(float x) { return __half2float(__float2half_rn(x)); }

double rel_rms(const std::vector<float>& got, const std::vector<float>& want) {
  double err = 0.0, norm = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double d = got[i] - want[i];
    err += d * d;
    norm += static_cast<double>(want[i]) * want[i];
  }
  return std::sqrt(err / norm);
}

std::vector<float> halves(const std::vector<__half>& v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = __half2float(v[i]);
  return out;
}

bool run(OnecatSession sess, int num_tokens) {
  const OnecatStream stream = onecat_session_compute_stream(sess);
  std::mt19937 rng(1234u + static_cast<unsigned>(num_tokens));
  std::normal_distribution<float> gauss(0.0f, 1.0f);

  // One sequence; logical block b lives in physical block kMaxBlocks-1-b.
  const int blocks = kMaxBlocks;
  std::vector<int32_t> table(kMaxBlocks);
  for (int b = 0; b < kMaxBlocks; ++b) table[b] = kMaxBlocks - 1 - b;
  const auto row_of = [&](int pos) {
    return table[pos / kBlock] * kBlock + pos % kBlock;
  };

  // Source rows: Gaussian, every fourth 64-group with one x20 outlier.
  std::vector<__half> rows(static_cast<size_t>(kSeqLen) * kLatent);
  for (auto& v : rows) v = __float2half_rn(gauss(rng));
  for (int g = 0; g < kSeqLen * kGroups; g += 4) {
    __half& v = rows[static_cast<size_t>(g) * 64 + rng() % 64];
    v = __float2half_rn(20.0f * __half2float(v));
  }
  std::vector<__half> fp16_cache(static_cast<size_t>(blocks) * kBlock * kLatent);
  std::vector<int32_t> write_seq(kSeqLen, 0), write_pos(kSeqLen);
  for (int pos = 0; pos < kSeqLen; ++pos) {
    write_pos[pos] = pos;
    std::memcpy(&fp16_cache[static_cast<size_t>(row_of(pos)) * kLatent],
                &rows[static_cast<size_t>(pos) * kLatent],
                kLatent * sizeof(__half));
  }

  Dev d_src(sess, rows.size() * 2), d_i8(sess, fp16_cache.size()),
      d_scales(sess, static_cast<size_t>(blocks) * kBlock * kGroups * 4),
      d_fp16(sess, fp16_cache.size() * 2), d_table(sess, table.size() * 4),
      d_wseq(sess, kSeqLen * 4), d_wpos(sess, kSeqLen * 4);
  upload(d_src, rows, stream);
  upload(d_fp16, fp16_cache, stream);
  upload(d_table, table, stream);
  upload(d_wseq, write_seq, stream);
  upload(d_wpos, write_pos, stream);
  OnecatPagedLatentInt8WriteDesc write{};
  write.src_fp16 = d_src.ptr;
  write.kv_cache_i8 = d_i8.ptr;
  write.kv_scales_fp32 = static_cast<float*>(d_scales.ptr);
  write.block_table = static_cast<const int32_t*>(d_table.ptr);
  write.token_to_seq = static_cast<const int32_t*>(d_wseq.ptr);
  write.positions = static_cast<const int32_t*>(d_wpos.ptr);
  write.num_tokens = kSeqLen;
  write.max_blocks_per_seq = kMaxBlocks;
  write.block_size = kBlock;
  write.ratio = 1;
  write.dim = kLatent;
  write.dcp_size = 1;
  write.virtual_dummy_block = -1;
  write.phys_dummy_block = -1;
  REQUIRE_OK(onecat_attn_paged_latent_write_int8(&write, stream));

  // The rows the kernel reads: INT8 code times scale, rounded to FP16.
  const auto codes = download<int8_t>(d_i8, fp16_cache.size(), stream);
  const auto scales = download<float>(d_scales, static_cast<size_t>(blocks) * kBlock * kGroups, stream);
  std::vector<float> deq(rows.size());
  for (int pos = 0; pos < kSeqLen; ++pos)
    for (int d = 0; d < kLatent; ++d)
      deq[static_cast<size_t>(pos) * kLatent + d] = half_round(
          static_cast<float>(codes[static_cast<size_t>(row_of(pos)) * kLatent + d]) *
          scales[static_cast<size_t>(row_of(pos)) * kGroups + d / 64]);

  // Tokens are the last `num_tokens` positions; top-k holds scrambled visible
  // positions, then -1 and positions in the future.
  std::vector<int32_t> tok_seq(num_tokens, 0), tok_pos(num_tokens),
      topk(static_cast<size_t>(num_tokens) * kTopk, -1);
  for (int t = 0; t < num_tokens; ++t) {
    const int pos = kSeqLen - num_tokens + t;
    tok_pos[t] = pos;
    std::vector<int32_t> list(pos + 1);
    for (int i = 0; i <= pos; ++i) list[i] = i;
    std::shuffle(list.begin(), list.end(), rng);
    list.resize(std::min<size_t>(list.size(), kTopk - 4));
    for (int32_t extra : {-1, pos + 1, pos + 5, -1}) list.push_back(extra);
    std::copy(list.begin(), list.end(), topk.begin() + static_cast<size_t>(t) * kTopk);
  }
  std::vector<__half> q(static_cast<size_t>(num_tokens) * kHeads * kLatent);
  for (auto& v : q) v = __float2half_rn(2.0f * gauss(rng));

  // CPU attention over the dequantised rows.
  std::vector<float> want(q.size(), 0.0f);
  for (int t = 0; t < num_tokens; ++t) {
    for (int h = 0; h < kHeads; ++h) {
      std::vector<int> visible;
      for (int i = 0; i < kTopk; ++i) {
        const int k = topk[static_cast<size_t>(t) * kTopk + i];
        if (k >= 0 && k <= tok_pos[t]) visible.push_back(k);
      }
      std::vector<float> score(visible.size());
      float peak = -1e30f;
      for (size_t i = 0; i < visible.size(); ++i) {
        float dot = 0.0f;
        for (int d = 0; d < kLatent; ++d)
          dot += __half2float(q[(static_cast<size_t>(t) * kHeads + h) * kLatent + d]) *
                 deq[static_cast<size_t>(visible[i]) * kLatent + d];
        score[i] = dot * kScale;
        peak = std::max(peak, score[i]);
      }
      float norm = 0.0f;
      for (auto& s : score) norm += (s = std::exp(s - peak));
      float* dst = &want[(static_cast<size_t>(t) * kHeads + h) * kLatent];
      for (size_t i = 0; i < visible.size(); ++i)
        for (int d = 0; d < kLatent; ++d)
          dst[d] += score[i] / norm * deq[static_cast<size_t>(visible[i]) * kLatent + d];
    }
  }

  Dev d_q(sess, q.size() * 2), d_seq(sess, tok_seq.size() * 4),
      d_pos(sess, tok_pos.size() * 4), d_topk(sess, topk.size() * 4),
      d_out(sess, q.size() * 2), d_ws(sess, 16u << 20);
  upload(d_q, q, stream);
  upload(d_seq, tok_seq, stream);
  upload(d_pos, tok_pos, stream);
  upload(d_topk, topk, stream);

  OnecatMlaLatentInt8Desc desc{};
  desc.q_fp16 = d_q.ptr;
  desc.comp_cache_i8 = d_i8.ptr;
  desc.comp_scales_fp32 = static_cast<const float*>(d_scales.ptr);
  desc.block_table = static_cast<const int32_t*>(d_table.ptr);
  desc.token_to_seq = static_cast<const int32_t*>(d_seq.ptr);
  desc.positions = static_cast<const int32_t*>(d_pos.ptr);
  desc.topk_indices = static_cast<const int32_t*>(d_topk.ptr);
  desc.out_fp16 = d_out.ptr;
  desc.workspace = d_ws.ptr;
  desc.workspace_bytes = 16u << 20;
  desc.num_tokens = num_tokens;
  desc.num_q_heads = kHeads;
  desc.head_dim = kLatent;
  desc.max_blocks_per_seq = kMaxBlocks;
  desc.block_size = kBlock;
  desc.topk = kTopk;
  desc.softmax_scale = kScale;
  REQUIRE_OK(onecat_attn_mla_latent_int8(sess, &desc, stream));
  const auto got_int8 = halves(download<__half>(d_out, q.size(), stream));

  OnecatMlaAttnDesc ref{};
  ref.q_fp16 = d_q.ptr;
  ref.comp_cache_fp16 = d_fp16.ptr;
  ref.block_table = desc.block_table;
  ref.token_to_seq = desc.token_to_seq;
  ref.positions = desc.positions;
  ref.topk_indices = desc.topk_indices;
  ref.out_fp16 = d_out.ptr;
  ref.workspace = d_ws.ptr;
  ref.workspace_bytes = 16u << 20;
  ref.num_tokens = num_tokens;
  ref.num_q_heads = kHeads;
  ref.head_dim = kLatent;
  ref.max_blocks_per_seq = kMaxBlocks;
  ref.block_size = kBlock;
  ref.ratio = 1;
  ref.topk = kTopk;
  ref.softmax_scale = kScale;
  REQUIRE_OK(onecat_attn_mla_latent_fp16(sess, &ref, stream));
  const auto got_fp16 = halves(download<__half>(d_out, q.size(), stream));

  // Kernel error must be at FP16 level; the INT8 format itself costs a few percent on
  // this outlier-heavy data, hence the wide bound against the FP16 entry.
  const double kernel_err = rel_rms(got_int8, want);
  const double vs_fp16 = rel_rms(got_int8, got_fp16);
  std::printf("T=%d: INT8 kernel vs CPU on read rows %.2e, INT8 vs FP16 kernel %.2e\n",
              num_tokens, kernel_err, vs_fp16);
  if (!(kernel_err < 2e-3) || !(vs_fp16 < 8e-2)) {
    std::fprintf(stderr, "[FAIL] T=%d: error above limit (2e-3 / 8e-2)\n", num_tokens);
    return false;
  }

  desc.head_dim = 256;
  if (onecat_attn_mla_latent_int8(sess, &desc, stream) != ONECAT_ERR_INVALID_ARG) {
    std::fprintf(stderr, "[FAIL] head_dim 256 must be rejected\n");
    return false;
  }
  return true;
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "onecat_session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  const bool ok = run(sess, 1) && run(sess, 4) && run(sess, 40);
  onecat_session_sync(sess);
  onecat_session_destroy(sess);
  std::printf(ok ? "[PASS] test_mla_latent_int8\n" : "[FAIL] test_mla_latent_int8\n");
  return ok ? 0 : 1;
}
