// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Standalone test of `onecat_attn_mla_latent_int8` (GLM latent
// attention over the per-64-group INT8 cache) against a CPU attention over the
// dequantised rows it reads, against the FP16 latent entry on the same rows and
// against the scalar kernel, run token by token.
// Scenes: 64 and 12 heads, top-k list with -1 and future positions, shuffled
// physical blocks, decode (split-K) and prefill (tensor-core kernels from
// two tokens on), one list and one longer than a compaction segment. A masked
// scene holds the cases the kernels must skip: several sequences, a token with
// a negative sequence or position, a list without a valid entry, entries in
// unmapped blocks (-1 in the block table) and beyond the table width.
// Every scene also runs both Volta kernels (one and two head groups per CTA)
// directly: which of them the entry picks depends on the SM count.
// STRICT HYGIENE: no Torch, no getenv.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include "kernels/attention/mla_latent_int8_tc.cuh"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kLatent = 512;
constexpr int kGroups = kLatent / 64;
constexpr int kBlock = 16;
constexpr float kScale = 1.0f / 16.0f;
// Relative RMS error against the CPU attention over the rows the cache holds (FP16 level), per
// scene and per token; the INT8 format itself costs a few percent against the FP16 entry.
constexpr double kCpuLimit = 2e-3;
constexpr double kScalarLimit = 5e-4;
constexpr double kFp16Limit = 8e-2;
constexpr uint16_t kPoison = 0x7e7e;  // an FP16 NaN: an element no kernel wrote stays one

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

template <typename T>
std::vector<T> download_at(const void* device, size_t count, OnecatStream stream) {
  std::vector<T> host(count);
  onecat_memcpy_d2h_async(host.data(), device, count * sizeof(T), stream);
  onecat_stream_sync(stream);
  return host;
}

float half_round(float x) { return __half2float(__float2half_rn(x)); }

// Relative RMS error; 0 when both are zero (a token that attends to nothing).
double rel_rms(const float* got, const float* want, size_t count) {
  double err = 0.0, norm = 0.0;
  for (size_t i = 0; i < count; ++i) {
    const double d = got[i] - want[i];
    err += d * d;
    norm += static_cast<double>(want[i]) * want[i];
  }
  return norm > 0.0 ? std::sqrt(err / norm) : (err > 0.0 ? INFINITY : 0.0);
}

std::vector<float> halves(const std::vector<__half>& v) {
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) out[i] = __half2float(v[i]);
  return out;
}

// Sequences with their block tables and the tokens of one launch. `tok_seq` and `tok_pos` may be
// negative; a table entry of -1 is an unmapped block; positions past `max_blocks` blocks are not
// stored (the kernels skip them as well).
struct Scene {
  std::string name;
  int heads;
  int max_blocks;
  int topk;
  std::vector<int> seq_len;
  std::vector<int32_t> table;  // [seqs, max_blocks]
  std::vector<int32_t> tok_seq, tok_pos;
  std::vector<int32_t> topk_list;  // [tokens, topk]

  int tokens() const { return static_cast<int>(tok_seq.size()); }
  int seqs() const { return static_cast<int>(seq_len.size()); }
  // Cache row of position `pos` of sequence `seq`, or -1 when the kernels cannot reach it.
  int row_of(int seq, int pos) const {
    const int block = pos / kBlock;
    if (seq < 0 || pos < 0 || block >= max_blocks) return -1;
    const int phys = table[static_cast<size_t>(seq) * max_blocks + block];
    return phys < 0 ? -1 : phys * kBlock + pos % kBlock;
  }
  // The positions a token reads: list entries that are visible, mapped and in range.
  std::vector<int> visible(int t) const {
    std::vector<int> out;
    if (tok_seq[t] < 0 || tok_pos[t] < 0) return out;
    for (int i = 0; i < topk; ++i) {
      const int k = topk_list[static_cast<size_t>(t) * topk + i];
      if (k >= 0 && k <= tok_pos[t] && row_of(tok_seq[t], k) >= 0) out.push_back(k);
    }
    return out;
  }
};

// Scrambled positions 0..pos (at most topk - 4), then -1 and positions in the future.
std::vector<int32_t> scrambled_list(int pos, int topk, std::mt19937& rng) {
  std::vector<int32_t> list(pos + 1);
  for (int i = 0; i <= pos; ++i) list[i] = i;
  std::shuffle(list.begin(), list.end(), rng);
  list.resize(std::min<size_t>(list.size(), topk - 4));
  for (int32_t extra : {-1, pos + 1, pos + 5, -1}) list.push_back(extra);
  return list;
}

void set_list(Scene& s, int t, std::vector<int32_t> list) {
  list.resize(s.topk, -1);
  std::copy(list.begin(), list.end(),
            s.topk_list.begin() + static_cast<size_t>(t) * s.topk);
}

void add_token(Scene& s, int seq, int pos, const std::vector<int32_t>& list) {
  s.tok_seq.push_back(seq);
  s.tok_pos.push_back(pos);
  s.topk_list.resize(s.topk_list.size() + s.topk, -1);
  set_list(s, s.tokens() - 1, list);
}

// Logical block b of sequence s lives in physical block (s + 1) * max_blocks - 1 - b.
std::vector<int32_t> reversed_table(int seqs, int max_blocks) {
  std::vector<int32_t> table(static_cast<size_t>(seqs) * max_blocks);
  for (int s = 0; s < seqs; ++s)
    for (int b = 0; b < max_blocks; ++b)
      table[static_cast<size_t>(s) * max_blocks + b] = (s + 1) * max_blocks - 1 - b;
  return table;
}

// One sequence; the tokens are its last `num_tokens` positions.
Scene single_sequence(int seq_len, int max_blocks, int topk, int heads, int num_tokens,
                      std::mt19937& rng) {
  Scene s{"single sequence", heads, max_blocks, topk, {seq_len},
          reversed_table(1, max_blocks), {}, {}, {}};
  for (int t = 0; t < num_tokens; ++t) {
    const int pos = seq_len - num_tokens + t;
    add_token(s, 0, pos, scrambled_list(pos, topk, rng));
  }
  return s;
}

// Three sequences and the cases a kernel must skip. The table is 20 blocks wide (320 rows):
// sequences 0 and 2 reach beyond it, block 7 of sequence 0 and blocks 3 and 4 (positions
// 48..79) of sequence 1 are unmapped.
Scene masked(int heads, std::mt19937& rng) {
  constexpr int kWidth = 20, kTopk = 600;
  Scene s{"masked", heads, kWidth, kTopk, {400, 300, 500},
          reversed_table(3, kWidth), {}, {}, {}};
  s.table[0 * kWidth + 7] = -1;
  s.table[1 * kWidth + 3] = -1;
  s.table[1 * kWidth + 4] = -1;
  const auto range = [](int first, int last) {
    std::vector<int32_t> list;
    for (int i = first; i <= last; ++i) list.push_back(i);
    return list;
  };
  add_token(s, 0, 399, scrambled_list(399, kTopk, rng));  // reaches past the table, a hole
  add_token(s, 1, 299, scrambled_list(299, kTopk, rng));  // two unmapped blocks
  add_token(s, 2, 499, scrambled_list(499, kTopk, rng));  // reaches past the table
  add_token(s, 1, 40, scrambled_list(40, kTopk, rng));    // nothing skipped
  add_token(s, -1, 100, scrambled_list(100, kTopk, rng));  // no sequence: zero output
  add_token(s, 0, -1, range(0, 30));                       // no position: zero output
  add_token(s, 1, 120, {});                                // list without an entry
  add_token(s, 1, 80, range(48, 79));                      // every entry in an unmapped block
  add_token(s, 0, 0, {0});                                 // one key
  add_token(s, 2, 330, range(320, 330));                   // every entry past the table
  add_token(s, 2, 200, {5, 5, 5, 7, 200, 200, 9, 7});      // repeated entries
  add_token(s, 2, 40, scrambled_list(40, kTopk, rng));
  return s;
}

// Largest relative error of one token, over the tokens that have visible keys; `zero_ok` is set
// when every token without one is exactly zero.
struct TokenErrors {
  double worst = 0.0;
  bool zero_ok = true;
};

TokenErrors token_errors(const Scene& s, const std::vector<float>& got,
                         const std::vector<float>& want) {
  TokenErrors out;
  const size_t width = static_cast<size_t>(s.heads) * kLatent;
  for (int t = 0; t < s.tokens(); ++t) {
    const float* g = &got[t * width];
    const float* w = &want[t * width];
    if (s.visible(t).empty()) {
      for (size_t i = 0; i < width; ++i) out.zero_ok = out.zero_ok && g[i] == 0.0f;
    } else {
      out.worst = std::max(out.worst, rel_rms(g, w, width));
    }
  }
  return out;
}

// How one arm of a scene launches the tensor-core kernel: the entry (0) or a Volta kernel with
// one or two head groups per CTA.
struct Arm {
  const char* name;
  int head_groups;
};

bool run(OnecatSession sess, const Scene& scene) {
  const OnecatStream stream = onecat_session_compute_stream(sess);
  const int device = onecat_session_device_id(sess);
  const int heads = scene.heads, num_tokens = scene.tokens();
  std::mt19937 rng(1234u + static_cast<unsigned>(num_tokens));
  std::normal_distribution<float> gauss(0.0f, 1.0f);

  // Source rows: Gaussian, every fourth 64-group with one x20 outlier. The rows the kernels can
  // reach are written to the cache, in one call.
  std::vector<std::vector<__half>> source(scene.seqs());
  std::vector<int32_t> write_seq, write_pos;
  std::vector<__half> written;
  const int rows = scene.seqs() * scene.max_blocks * kBlock;
  std::vector<__half> fp16_cache(static_cast<size_t>(rows) * kLatent);
  for (int seq = 0; seq < scene.seqs(); ++seq) {
    source[seq].resize(static_cast<size_t>(scene.seq_len[seq]) * kLatent);
    for (auto& v : source[seq]) v = __float2half_rn(gauss(rng));
    for (int g = 0; g < scene.seq_len[seq] * kGroups; g += 4) {
      __half& v = source[seq][static_cast<size_t>(g) * 64 + rng() % 64];
      v = __float2half_rn(20.0f * __half2float(v));
    }
    for (int pos = 0; pos < scene.seq_len[seq]; ++pos) {
      const int row = scene.row_of(seq, pos);
      if (row < 0) continue;
      const __half* src = &source[seq][static_cast<size_t>(pos) * kLatent];
      write_seq.push_back(seq);
      write_pos.push_back(pos);
      written.insert(written.end(), src, src + kLatent);
      std::memcpy(&fp16_cache[static_cast<size_t>(row) * kLatent], src,
                  kLatent * sizeof(__half));
    }
  }
  const int num_written = static_cast<int>(write_pos.size());
  // One row of mapped entries (block 0) on each side of the table: a kernel that reads the row of
  // sequence -1 or of a sequence past the end, or an entry past the table width, finds valid rows
  // there instead of unmapped ones, so its output differs from the empty result.
  std::vector<int32_t> padded_table(scene.max_blocks, 0);
  padded_table.insert(padded_table.end(), scene.table.begin(), scene.table.end());
  padded_table.insert(padded_table.end(), scene.max_blocks, 0);
  // The INT8 cache and its scales sit between guard rows, and every row nobody wrote holds a valid
  // nonzero code with scale 1: a kernel that reads an unmapped row, or the row of a negative block,
  // gets data that changes its output instead of zeros that would hide the mistake.
  constexpr int kGuardRows = 2 * kBlock;
  const size_t cache_rows = static_cast<size_t>(rows) + 2 * kGuardRows;
  Dev d_src(sess, written.size() * 2), d_i8_all(sess, cache_rows * kLatent),
      d_scales_all(sess, cache_rows * kGroups * 4),
      d_fp16(sess, fp16_cache.size() * 2), d_table(sess, padded_table.size() * 4),
      d_wseq(sess, num_written * 4), d_wpos(sess, num_written * 4);
  const int32_t* const table_ptr = static_cast<const int32_t*>(d_table.ptr) + scene.max_blocks;
  upload(d_i8_all, std::vector<int8_t>(cache_rows * kLatent, 0x37), stream);
  upload(d_scales_all, std::vector<float>(cache_rows * kGroups, 1.0f), stream);
  void* const i8_base = static_cast<int8_t*>(d_i8_all.ptr) + kGuardRows * kLatent;
  void* const scales_base = static_cast<float*>(d_scales_all.ptr) + kGuardRows * kGroups;
  upload(d_src, written, stream);
  upload(d_fp16, fp16_cache, stream);
  upload(d_table, padded_table, stream);
  upload(d_wseq, write_seq, stream);
  upload(d_wpos, write_pos, stream);
  OnecatPagedLatentInt8WriteDesc write{};
  write.src_fp16 = d_src.ptr;
  write.kv_cache_i8 = i8_base;
  write.kv_scales_fp32 = static_cast<float*>(scales_base);
  write.block_table = table_ptr;
  write.token_to_seq = static_cast<const int32_t*>(d_wseq.ptr);
  write.positions = static_cast<const int32_t*>(d_wpos.ptr);
  write.num_tokens = num_written;
  write.max_blocks_per_seq = scene.max_blocks;
  write.block_size = kBlock;
  write.ratio = 1;
  write.dim = kLatent;
  write.dcp_size = 1;
  write.virtual_dummy_block = -1;
  write.phys_dummy_block = -1;
  REQUIRE_OK(onecat_attn_paged_latent_write_int8(&write, stream));

  // The rows the kernel reads: INT8 code times scale, rounded to FP16.
  const auto codes = download_at<int8_t>(i8_base, fp16_cache.size(), stream);
  const auto scales = download_at<float>(scales_base, static_cast<size_t>(rows) * kGroups, stream);
  const auto dequantised = [&](int seq, int pos, int d) {
    const size_t row = static_cast<size_t>(scene.row_of(seq, pos));
    return half_round(static_cast<float>(codes[row * kLatent + d]) *
                      scales[row * kGroups + d / 64]);
  };

  std::vector<__half> q(static_cast<size_t>(num_tokens) * heads * kLatent);
  for (auto& v : q) v = __float2half_rn(2.0f * gauss(rng));

  // CPU attention over the dequantised rows each token reads.
  std::vector<float> want(q.size(), 0.0f);
  for (int t = 0; t < num_tokens; ++t) {
    const std::vector<int> visible = scene.visible(t);
    for (int h = 0; h < heads && !visible.empty(); ++h) {
      std::vector<float> score(visible.size());
      float peak = -1e30f;
      for (size_t i = 0; i < visible.size(); ++i) {
        float dot = 0.0f;
        for (int d = 0; d < kLatent; ++d)
          dot += __half2float(q[(static_cast<size_t>(t) * heads + h) * kLatent + d]) *
                 dequantised(scene.tok_seq[t], visible[i], d);
        score[i] = dot * kScale;
        peak = std::max(peak, score[i]);
      }
      float norm = 0.0f;
      for (auto& s : score) norm += (s = std::exp(s - peak));
      float* dst = &want[(static_cast<size_t>(t) * heads + h) * kLatent];
      for (size_t i = 0; i < visible.size(); ++i)
        for (int d = 0; d < kLatent; ++d)
          dst[d] += score[i] / norm * dequantised(scene.tok_seq[t], visible[i], d);
    }
  }

  Dev d_q(sess, q.size() * 2), d_seq(sess, scene.tok_seq.size() * 4),
      d_pos(sess, scene.tok_pos.size() * 4), d_topk(sess, scene.topk_list.size() * 4),
      d_out(sess, q.size() * 2), d_ws(sess, 16u << 20);
  upload(d_q, q, stream);
  upload(d_seq, scene.tok_seq, stream);
  upload(d_pos, scene.tok_pos, stream);
  upload(d_topk, scene.topk_list, stream);
  const std::vector<uint16_t> poison(q.size(), kPoison);
  const auto clear_out = [&] { upload(d_out, poison, stream); };

  OnecatMlaLatentInt8Desc desc{};
  desc.q_fp16 = d_q.ptr;
  desc.comp_cache_i8 = i8_base;
  desc.comp_scales_fp32 = static_cast<const float*>(scales_base);
  desc.block_table = table_ptr;
  desc.token_to_seq = static_cast<const int32_t*>(d_seq.ptr);
  desc.positions = static_cast<const int32_t*>(d_pos.ptr);
  desc.topk_indices = static_cast<const int32_t*>(d_topk.ptr);
  desc.out_fp16 = d_out.ptr;
  desc.workspace = d_ws.ptr;
  desc.workspace_bytes = 16u << 20;
  desc.num_tokens = num_tokens;
  desc.num_q_heads = heads;
  desc.head_dim = kLatent;
  desc.max_blocks_per_seq = scene.max_blocks;
  desc.block_size = kBlock;
  desc.topk = scene.topk;
  desc.softmax_scale = kScale;

  // The scalar kernel: one call per token, without split-K workspace. A single token is the
  // scalar kernel in every arm, so there is nothing to compare it with.
  std::vector<float> got_scalar;
  if (num_tokens > 1) {
    OnecatMlaLatentInt8Desc one = desc;
    one.workspace = nullptr;
    one.workspace_bytes = 0;
    one.num_tokens = 1;
    clear_out();
    for (int t = 0; t < num_tokens; ++t) {
      const size_t row = static_cast<size_t>(t) * heads * kLatent;
      one.q_fp16 = static_cast<const __half*>(d_q.ptr) + row;
      one.out_fp16 = static_cast<__half*>(d_out.ptr) + row;
      one.token_to_seq = desc.token_to_seq + t;
      one.positions = desc.positions + t;
      one.topk_indices = desc.topk_indices + static_cast<size_t>(t) * scene.topk;
      REQUIRE_OK(onecat_attn_mla_latent_int8(sess, &one, stream));
    }
    got_scalar = halves(download<__half>(d_out, q.size(), stream));
  }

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
  ref.num_q_heads = heads;
  ref.head_dim = kLatent;
  ref.max_blocks_per_seq = scene.max_blocks;
  ref.block_size = kBlock;
  ref.ratio = 1;
  ref.topk = scene.topk;
  ref.softmax_scale = kScale;
  clear_out();
  REQUIRE_OK(onecat_attn_mla_latent_fp16(sess, &ref, stream));
  const auto got_fp16 = halves(download<__half>(d_out, q.size(), stream));

  if (!got_scalar.empty()) {
    const TokenErrors scalar = token_errors(scene, got_scalar, want);
    if (!(scalar.worst < kCpuLimit) || !scalar.zero_ok) {
      std::fprintf(stderr, "[FAIL] %s: scalar kernel worst token %.2e (limit %.0e), "
                           "empty tokens zero: %d\n",
                   scene.name.c_str(), scalar.worst, kCpuLimit, scalar.zero_ok);
      return false;
    }
  }

  const onecat::mla_detail::MlaLatentTcArgs tc_args = onecat::mla_detail::make_latent_tc_args(desc);
  REQUIRE_OK(onecat_session_bind_thread(sess));
  for (const Arm& arm : {Arm{"entry", 0}, Arm{"volta 1 group", 1}, Arm{"volta 2 groups", 2}}) {
    clear_out();
    if (arm.head_groups == 0) {
      REQUIRE_OK(onecat_attn_mla_latent_int8(sess, &desc, stream));
    } else {
      REQUIRE_OK(onecat::mla_detail::mla_latent_int8_tc_launch_groups(
          tc_args, arm.head_groups, device, onecat::detail::unwrap_stream(stream)));
    }
    const auto got = halves(download<__half>(d_out, q.size(), stream));
    const TokenErrors cpu = token_errors(scene, got, want);
    const double aggregate = rel_rms(got.data(), want.data(), got.size());
    const double vs_scalar =
        got_scalar.empty() ? 0.0 : rel_rms(got.data(), got_scalar.data(), got.size());
    const double vs_fp16 = rel_rms(got.data(), got_fp16.data(), got.size());
    std::printf("%s, top-k %d, %d heads, T=%d, %s: vs CPU on read rows %.2e (worst token %.2e), "
                "vs scalar per token %.2e, vs FP16 kernel %.2e\n",
                scene.name.c_str(), scene.topk, heads, num_tokens, arm.name, aggregate,
                cpu.worst, vs_scalar, vs_fp16);
    if (!(aggregate < kCpuLimit) || !(cpu.worst < kCpuLimit) || !cpu.zero_ok ||
        !(vs_scalar < kScalarLimit) || !(vs_fp16 < kFp16Limit)) {
      std::fprintf(stderr,
                   "[FAIL] %s, T=%d, %s: limits vs CPU %.0e, vs scalar %.0e, vs FP16 %.0e "
                   "(empty tokens must be exactly zero: %d)\n",
                   scene.name.c_str(), num_tokens, arm.name, kCpuLimit, kScalarLimit,
                   kFp16Limit, cpu.zero_ok);
      return false;
    }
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
  std::mt19937 rng(20261218u);
  const auto short_list = [&](int heads, int tokens) {
    return single_sequence(200, 13, 220, heads, tokens, rng);
  };
  const auto long_list = [&](int heads, int tokens) {  // three compaction segments
    return single_sequence(1500, 94, 1100, heads, tokens, rng);
  };
  const bool ok = run(sess, short_list(64, 1)) && run(sess, short_list(64, 4)) &&
                  run(sess, short_list(64, 40)) && run(sess, short_list(12, 40)) &&
                  run(sess, long_list(64, 24)) && run(sess, long_list(12, 17)) &&
                  run(sess, masked(64, rng)) && run(sess, masked(12, rng));
  onecat_session_sync(sess);
  onecat_session_destroy(sess);
  std::printf(ok ? "[PASS] test_mla_latent_int8\n" : "[FAIL] test_mla_latent_int8\n");
  return ok ? 0 : 1;
}
