// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — pooled indexer keys and the head-batched FP16 GEMM (SM70/SM75 real silicon).
//
//   T1  onecat_hadamard128_fp16 against a double precision host transform.
//   T2  onecat_pooled_key_update_fp16 over chunks that start inside a pool, a chunk longer than the
//       ring, decode tokens and two sequences with ring slots that are not the sequence numbers:
//       every closed pool against a host reference computed from the complete history.
//   T3  onecat_pooled_key_expand_topk: pool ids to token positions, the tail after the last pool,
//       an idle row.
//   T4  onecat_gemm_fp16_head_batched against a host reference (64 and 12 heads, the two
//       absorbed-projection shapes of an MLA layer, 1, 7 and 90 rows).
//   T5  onecat_attn_paged_latent_write_fp16 with ratio 4 (pooled rows of dim 128 into a paged
//       cache, one row per closed pool, other positions untouched).
// STRICT HYGIENE: no Torch, no getenv.

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

constexpr int kDim = 128;
constexpr int kPool = 4;
constexpr int kRing = 16;

#define REQUIRE_OK(expr)                                                                   \
  do {                                                                                     \
    const OnecatStatus st_ = (expr);                                                       \
    if (st_ != ONECAT_OK) {                                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> %d '%s'\n", __FILE__, __LINE__, #expr,   \
                   static_cast<int>(st_), onecat_last_error());                            \
      return false;                                                                        \
    }                                                                                      \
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

std::vector<__half> random_half(std::mt19937& rng, size_t count) {
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  std::vector<__half> out(count);
  for (auto& v : out) v = __float2half_rn(gauss(rng));
  return out;
}

std::vector<double> to_double(const __half* v, size_t count) {
  std::vector<double> out(count);
  for (size_t i = 0; i < count; ++i) out[i] = __half2float(v[i]);
  return out;
}

double rel_rms(const std::vector<double>& got, const std::vector<double>& want) {
  double err = 0.0, norm = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    err += (got[i] - want[i]) * (got[i] - want[i]);
    norm += want[i] * want[i];
  }
  return norm > 0.0 ? std::sqrt(err / norm) : (err > 0.0 ? INFINITY : 0.0);
}

// Unnormalized Sylvester Hadamard transform: H[i][j] = (-1)^popcount(i & j).
std::vector<double> hadamard(const std::vector<double>& x) {
  std::vector<double> out(x.size(), 0.0);
  for (size_t i = 0; i < x.size(); ++i)
    for (size_t j = 0; j < x.size(); ++j)
      out[i] += (__builtin_popcountll(i & j) % 2 == 0) ? x[j] : -x[j];
  return out;
}

bool test_hadamard(OnecatSession sess, OnecatStream stream) {
  std::mt19937 rng(1);
  constexpr int rows = 37;
  const float scale = 1.0f / std::sqrt(static_cast<float>(kDim));
  const auto input = random_half(rng, static_cast<size_t>(rows) * kDim);
  Dev d_in(sess, input.size() * 2), d_out(sess, input.size() * 2);
  upload(d_in, input, stream);
  OnecatHadamard128Desc desc{};
  desc.input_fp16 = d_in.ptr;
  desc.output_fp16 = d_out.ptr;
  desc.num_rows = rows;
  desc.scale = scale;
  REQUIRE_OK(onecat_hadamard128_fp16(&desc, stream));
  const auto got_h = download<__half>(d_out, input.size(), stream);
  std::vector<double> got = to_double(got_h.data(), got_h.size()), want;
  for (int r = 0; r < rows; ++r) {
    const auto row = to_double(&input[static_cast<size_t>(r) * kDim], kDim);
    for (double v : hadamard(row)) want.push_back(v * scale);
  }
  const double err = rel_rms(got, want);
  std::printf("hadamard128: relative RMS error %.2e\n", err);
  if (!(err < 1e-3)) {
    std::fprintf(stderr, "[FAIL] hadamard128 error %.2e\n", err);
    return false;
  }
  return true;
}

// Pooled key of the pool that ends at `pos`, from the complete history of a sequence.
std::vector<double> pooled_reference(const std::vector<__half>& key, const std::vector<__half>& gate,
                                     const std::vector<__half>& ape, int pos) {
  std::vector<double> pooled(kDim);
  for (int d = 0; d < kDim; ++d) {
    double scores[kPool], peak = -1e300, norm = 0.0, acc = 0.0;
    for (int slot = 0; slot < kPool; ++slot) {
      const int q = pos + 1 - kPool + slot;
      scores[slot] = static_cast<double>(__half2float(gate[static_cast<size_t>(q) * kDim + d]) +
                                         __half2float(ape[static_cast<size_t>(slot) * kDim + d]));
      peak = std::max(peak, scores[slot]);
    }
    for (double& s : scores) norm += (s = std::exp(s - peak));
    for (int slot = 0; slot < kPool; ++slot) {
      const int q = pos + 1 - kPool + slot;
      acc += scores[slot] / norm * __half2float(key[static_cast<size_t>(q) * kDim + d]);
    }
    pooled[d] = acc;
  }
  std::vector<double> out = hadamard(pooled);
  for (double& v : out) v /= std::sqrt(static_cast<double>(kDim));
  return out;
}

struct Run {
  int seq, start, len;
};

bool test_pooled_keys(OnecatSession sess, OnecatStream stream) {
  std::mt19937 rng(2);
  const int total[2] = {61, 40};
  std::vector<__half> keys[2], gates[2];
  for (int s = 0; s < 2; ++s) {
    keys[s] = random_half(rng, static_cast<size_t>(total[s]) * kDim);
    gates[s] = random_half(rng, static_cast<size_t>(total[s]) * kDim);
  }
  const auto ape = random_half(rng, static_cast<size_t>(kPool) * kDim);
  Dev d_ape(sess, ape.size() * 2), d_slots(sess, 2 * 4);
  upload(d_ape, ape, stream);
  upload(d_slots, std::vector<int32_t>{1, 0}, stream);  // ring slots are not the sequence numbers
  Dev d_ring_k(sess, 2 * kRing * kDim * 2), d_ring_g(sess, 2 * kRing * kDim * 2);
  // Chunks that start inside a pool, a long chunk beyond the ring, decode tokens, and a chunk of
  // one sequence next to a decode token of the other.
  const std::vector<std::vector<Run>> steps = {
      {{0, 0, 10}, {1, 0, 6}}, {{0, 10, 6}, {1, 6, 1}},  {{0, 16, 40}},
      {{0, 56, 3}, {1, 7, 30}}, {{0, 59, 1}, {1, 37, 1}}, {{0, 60, 1}, {1, 38, 2}}};
  int compared = 0;
  for (size_t step = 0; step < steps.size(); ++step) {
    std::vector<__half> key_rows, gate_rows;
    std::vector<int32_t> positions, token_to_seq;
    for (const Run& run : steps[step]) {
      for (int pos = run.start; pos < run.start + run.len; ++pos) {
        const auto k0 = keys[run.seq].begin() + static_cast<long>(pos) * kDim;
        const auto g0 = gates[run.seq].begin() + static_cast<long>(pos) * kDim;
        key_rows.insert(key_rows.end(), k0, k0 + kDim);
        gate_rows.insert(gate_rows.end(), g0, g0 + kDim);
        positions.push_back(pos);
        token_to_seq.push_back(run.seq);
      }
    }
    const int tokens = static_cast<int>(positions.size());
    Dev d_k(sess, key_rows.size() * 2), d_g(sess, gate_rows.size() * 2),
        d_pos(sess, positions.size() * 4), d_seq(sess, token_to_seq.size() * 4),
        d_pooled(sess, static_cast<size_t>(tokens) * kDim * 2);
    upload(d_k, key_rows, stream);
    upload(d_g, gate_rows, stream);
    upload(d_pos, positions, stream);
    upload(d_seq, token_to_seq, stream);
    OnecatPooledKeyDesc desc{};
    desc.k_fp16 = d_k.ptr;
    desc.gate_fp16 = d_g.ptr;
    desc.ape_fp16 = d_ape.ptr;
    desc.positions = static_cast<const int32_t*>(d_pos.ptr);
    desc.token_to_seq = static_cast<const int32_t*>(d_seq.ptr);
    desc.state_slots = static_cast<const int32_t*>(d_slots.ptr);
    desc.ring_k_fp16 = d_ring_k.ptr;
    desc.ring_gate_fp16 = d_ring_g.ptr;
    desc.pooled_fp16 = d_pooled.ptr;
    desc.num_tokens = tokens;
    desc.pool_size = kPool;
    desc.ring_size = kRing;
    REQUIRE_OK(onecat_pooled_key_update_fp16(&desc, stream));
    const auto got = download<__half>(d_pooled, static_cast<size_t>(tokens) * kDim, stream);
    for (int t = 0; t < tokens; ++t) {
      if ((positions[t] + 1) % kPool != 0) continue;
      const int seq = token_to_seq[t];
      const auto want = pooled_reference(keys[seq], gates[seq], ape, positions[t]);
      const double err = rel_rms(to_double(&got[static_cast<size_t>(t) * kDim], kDim), want);
      if (!(err < 1e-3)) {
        std::fprintf(stderr, "[FAIL] step %zu sequence %d position %d: error %.2e\n", step, seq,
                     positions[t], err);
        return false;
      }
      ++compared;
    }
  }
  std::printf("pooled keys: %d pools match the reference\n", compared);
  // Sequence 0 closes pools at 3, 7, .. 59 (15), sequence 1 at 3, 7, .. 39 (10).
  if (compared != 25) {
    std::fprintf(stderr, "[FAIL] expected 25 closed pools, compared %d\n", compared);
    return false;
  }
  return true;
}

bool test_expand(OnecatSession sess, OnecatStream stream) {
  constexpr int topk_pools = 5;
  constexpr int width = (topk_pools + 1) * kPool - 1;
  // Position 14: pools 0..2 are complete, tokens 12..14 are the tail. Position 15: pool 3 closes,
  // the tail is empty. Position 2: no pool yet. A negative position is an idle row.
  const std::vector<int32_t> positions = {14, 15, 2, -1};
  const std::vector<int32_t> pool_topk = {2, 0, -1, 1, -1, 3, 1, 0, -1, -1,
                                          -1, -1, -1, -1, -1, 0, 1, 2, 3, 4};
  const int rows = static_cast<int>(positions.size());
  Dev d_topk(sess, pool_topk.size() * 4), d_pos(sess, positions.size() * 4),
      d_out(sess, static_cast<size_t>(rows) * width * 4);
  upload(d_topk, pool_topk, stream);
  upload(d_pos, positions, stream);
  OnecatPooledKeyExpandDesc desc{};
  desc.pool_topk = static_cast<const int32_t*>(d_topk.ptr);
  desc.positions = static_cast<const int32_t*>(d_pos.ptr);
  desc.out_topk = static_cast<int32_t*>(d_out.ptr);
  desc.num_rows = rows;
  desc.topk_pools = topk_pools;
  desc.pool_size = kPool;
  REQUIRE_OK(onecat_pooled_key_expand_topk(&desc, stream));
  const auto got = download<int32_t>(d_out, static_cast<size_t>(rows) * width, stream);
  for (int row = 0; row < rows; ++row) {
    const int pos = positions[row];
    std::vector<int32_t> want;
    for (int j = 0; j < topk_pools; ++j) {
      const int pool = pool_topk[row * topk_pools + j];
      for (int o = 0; o < kPool; ++o) want.push_back(pos >= 0 && pool >= 0 ? pool * kPool + o : -1);
    }
    const int tail_start = pos >= 0 ? (pos + 1) / kPool * kPool : 0;
    for (int t = 0; t < kPool - 1; ++t)
      want.push_back(pos >= 0 && tail_start + t <= pos ? tail_start + t : -1);
    for (int i = 0; i < width; ++i) {
      if (got[static_cast<size_t>(row) * width + i] != want[i]) {
        std::fprintf(stderr, "[FAIL] expand row %d slot %d: got %d, want %d\n", row, i,
                     got[static_cast<size_t>(row) * width + i], want[i]);
        return false;
      }
    }
  }
  std::printf("pooled key expansion: %d rows match\n", rows);
  return true;
}

bool test_head_batched(OnecatSession sess, OnecatStream stream) {
  std::mt19937 rng(3);
  struct Shape {
    int heads, k, n;
  };
  for (const Shape sh : {Shape{64, 256, 512}, Shape{64, 512, 256}, Shape{12, 256, 512}}) {
    for (const int m : {1, 7, 90}) {
      const auto x = random_half(rng, static_cast<size_t>(m) * sh.heads * sh.k);
      const auto w = random_half(rng, static_cast<size_t>(sh.heads) * sh.k * sh.n);
      const size_t out_count = static_cast<size_t>(m) * sh.heads * sh.n;
      Dev d_x(sess, x.size() * 2), d_w(sess, w.size() * 2), d_out(sess, out_count * 2);
      upload(d_x, x, stream);
      upload(d_w, w, stream);
      OnecatGemmFp16HeadBatchedDesc desc{};
      desc.x = d_x.ptr;
      desc.w = d_w.ptr;
      desc.out = d_out.ptr;
      desc.m = m;
      desc.heads = sh.heads;
      desc.k = sh.k;
      desc.n = sh.n;
      REQUIRE_OK(onecat_gemm_fp16_head_batched(sess, &desc, stream));
      const auto got_h = download<__half>(d_out, out_count, stream);
      std::vector<double> want(out_count, 0.0);
      for (int t = 0; t < m; ++t)
        for (int h = 0; h < sh.heads; ++h)
          for (int i = 0; i < sh.k; ++i) {
            const double xv = __half2float(x[(static_cast<size_t>(t) * sh.heads + h) * sh.k + i]);
            const __half* wr = &w[(static_cast<size_t>(h) * sh.k + i) * sh.n];
            double* dst = &want[(static_cast<size_t>(t) * sh.heads + h) * sh.n];
            for (int d = 0; d < sh.n; ++d) dst[d] += xv * __half2float(wr[d]);
          }
      const double err = rel_rms(to_double(got_h.data(), out_count), want);
      std::printf("head-batched GEMM m=%d heads=%d k=%d n=%d: relative RMS error %.2e\n", m,
                  sh.heads, sh.k, sh.n, err);
      if (!(err < 1e-3)) {
        std::fprintf(stderr, "[FAIL] head-batched GEMM m=%d heads=%d k=%d n=%d: %.2e\n", m,
                     sh.heads, sh.k, sh.n, err);
        return false;
      }
    }
  }
  return true;
}

bool test_ratio4_write(OnecatSession sess, OnecatStream stream) {
  constexpr int block_size = 16, comp_bs = block_size / kPool, tokens = 40, max_blocks = 4;
  std::mt19937 rng(5);
  const auto src = random_half(rng, static_cast<size_t>(tokens) * kDim);
  std::vector<int32_t> table = {3, 1, 0, 2}, positions(tokens), token_to_seq(tokens, 0);
  for (int t = 0; t < tokens; ++t) positions[t] = t;
  const size_t cache_rows = static_cast<size_t>(max_blocks) * comp_bs;
  Dev d_src(sess, src.size() * 2), d_cache(sess, cache_rows * kDim * 2), d_table(sess, 16),
      d_seq(sess, tokens * 4), d_pos(sess, tokens * 4);
  upload(d_src, src, stream);
  upload(d_cache, std::vector<__half>(cache_rows * kDim, __float2half_rn(-7.0f)), stream);
  upload(d_table, table, stream);
  upload(d_seq, token_to_seq, stream);
  upload(d_pos, positions, stream);
  OnecatPagedLatentWriteDesc desc{};
  desc.src_fp16 = d_src.ptr;
  desc.kv_cache_fp16 = d_cache.ptr;
  desc.block_table = static_cast<const int32_t*>(d_table.ptr);
  desc.token_to_seq = static_cast<const int32_t*>(d_seq.ptr);
  desc.positions = static_cast<const int32_t*>(d_pos.ptr);
  desc.num_tokens = tokens;
  desc.max_blocks_per_seq = max_blocks;
  desc.block_size = block_size;
  desc.ratio = kPool;
  desc.dim = kDim;
  REQUIRE_OK(onecat_attn_paged_latent_write_fp16(&desc, stream));
  const auto got = download<__half>(d_cache, cache_rows * kDim, stream);
  std::vector<bool> written(cache_rows, false);
  for (int pos = kPool - 1; pos < tokens; pos += kPool) {
    const size_t row = static_cast<size_t>(table[pos / block_size]) * comp_bs +
                       (pos % block_size) / kPool;
    written[row] = true;
    for (int d = 0; d < kDim; ++d) {
      if (__half2float(got[row * kDim + d]) != __half2float(src[static_cast<size_t>(pos) * kDim + d])) {
        std::fprintf(stderr, "[FAIL] ratio 4 write: position %d dim %d differs\n", pos, d);
        return false;
      }
    }
  }
  for (size_t row = 0; row < cache_rows; ++row) {
    if (written[row]) continue;
    for (int d = 0; d < kDim; ++d) {
      if (__half2float(got[row * kDim + d]) != -7.0f) {
        std::fprintf(stderr, "[FAIL] ratio 4 write: untouched row %zu was written\n", row);
        return false;
      }
    }
  }
  std::printf("ratio 4 latent write: %d pool rows match\n", tokens / kPool);
  return true;
}

}  // namespace

int main() {
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "onecat_session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  const OnecatStream stream = onecat_session_compute_stream(sess);
  const bool ok = test_hadamard(sess, stream) && test_pooled_keys(sess, stream) &&
                  test_expand(sess, stream) && test_head_batched(sess, stream) && test_ratio4_write(sess, stream);
  onecat_session_sync(sess);
  onecat_session_destroy(sess);
  std::printf(ok ? "[PASS] test_pooled_key_head_batched\n" : "[FAIL] test_pooled_key_head_batched\n");
  return ok ? 0 : 1;
}
