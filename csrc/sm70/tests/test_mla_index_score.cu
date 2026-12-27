// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — contract test of `onecat_attn_mla_index_score_int8_dcp`.
//
// Runs the entry point on the device it finds and compares every cell of the score buffer (and of
// `out_blk_max_fp16`) with a host reference of the contract:
//   * Mode A and Mode B, 32, 8 and 4 heads, ratios 1/2, flat, all-gathered and packed Q/W
//     layouts, DCP sharding (owned blocks, physical = virtual >> shift), the dummy block, several
//     sequences, chunks of a longer step (`num_seqs` larger than the sequences with rows), rows
//     with a negative sequence or position, decode steps of 1 to 4 rows of one
//     sequence, steps of more than 64 rows (one sequence, many, and many of one or two rows), more
//     rows than the grid has CTA rows, score_stride that is not a multiple of the 128-column tile
//     or of 8, Mode B pages that are not a power of two and more candidates per CTA than one
//     compaction pass takes, INT8 code -128 and negative scales;
//   * cells the kernel must not write keep their poison, cells nothing is visible in hold -inf,
//     visible cells agree with the reference within FP16 rounding plus the FP32 accumulation error
//     (the reference sums in double over the same FP16 key values);
//   * `out_blk_max_fp16` is the max of its 8 cells, +inf for the newest 8-key block of a row;
//   * Mode A with the owned-block lists of an earlier pass (flag 0x10) gives the same bits.
// The regrouped scorer writes the bytes of the scorer it replaces. The choice between the Mode A
// scorers is therefore checked on its own, on captured (not run) graphs: kernel name on both sides
// of every limit of the rule, and the CTA rows of the regrouped kernel.
// STRICT HYGIENE: no Torch, no getenv.

#include "mla_index_score_ref.hpp"
#include "runtime/internal.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using mla_ref::kDim;

int g_failures = 0;

#define EXPECT(cond, ...)                                          \
  do {                                                             \
    if (!(cond)) {                                                 \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);  \
      std::fprintf(stderr, __VA_ARGS__);                           \
      std::fprintf(stderr, "\n");                                  \
      ++g_failures;                                                \
    }                                                              \
  } while (0)

#define MUST_OK(expr)                                                                  \
  do {                                                                                 \
    const OnecatStatus st_ = (expr);                                                   \
    if (st_ != ONECAT_OK) {                                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> %d '%s'\n", __FILE__, __LINE__, #expr, \
                   static_cast<int>(st_), onecat_last_error());                        \
      ++g_failures;                                                                    \
      return;                                                                          \
    }                                                                                  \
  } while (0)

constexpr uint16_t kPoison = 0x7E7E;
constexpr uint16_t kNegInf = 0xFC00;

struct Ctx {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
};

struct DevBuf {
  OnecatSession sess = nullptr;
  void* ptr = nullptr;
  DevBuf() = default;
  DevBuf(OnecatSession s, size_t bytes) : sess(s) {
    if (onecat_vram_alloc(sess, std::max<size_t>(bytes, 16), &ptr) != ONECAT_OK) {
      std::fprintf(stderr, "vram_alloc(%zu) failed: %s\n", bytes, onecat_last_error());
      std::exit(2);
    }
  }
  ~DevBuf() {
    if (ptr != nullptr) onecat_vram_free(sess, ptr);
  }
  DevBuf(DevBuf&& o) noexcept : sess(o.sess), ptr(o.ptr) { o.ptr = nullptr; }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

template <typename T>
DevBuf upload(const Ctx& c, const std::vector<T>& v) {
  DevBuf b(c.sess, v.size() * sizeof(T));
  if (onecat_memcpy_h2d_async(b.ptr, v.data(), v.size() * sizeof(T), c.stream) != ONECAT_OK ||
      onecat_stream_sync(c.stream) != ONECAT_OK) {
    std::fprintf(stderr, "h2d failed: %s\n", onecat_last_error());
    std::exit(2);
  }
  return b;
}

template <typename T>
std::vector<T> download(const Ctx& c, const DevBuf& b, size_t count) {
  std::vector<T> out(count);
  if (onecat_memcpy_d2h_async(out.data(), b.ptr, count * sizeof(T), c.stream) != ONECAT_OK ||
      onecat_stream_sync(c.stream) != ONECAT_OK) {
    std::fprintf(stderr, "d2h failed: %s\n", onecat_last_error());
    std::exit(2);
  }
  return out;
}

struct Spec {
  const char* name;
  bool mode_b;
  int heads, ratio, page, dcp_size, dcp_rank, q_layout;  // q_layout: 0 flat, 1 all-gathered, 2 packed
  bool emit_bm;
  std::vector<int> lens;  // tokens per sequence, multiples of page * ratio
  int stride_delta;       // Mode A: score_stride = max_pools + delta; Mode B: num_cand * 8 + delta
  int num_cand;           // Mode B candidate blocks per row
  int decode_rows;        // > 0: only the last `decode_rows` positions of sequence 0 (a decode step)
  bool dummy;             // one table entry is the dummy block (mapped to physical block 0)
  uint64_t seed;
  int tail_rows =
      0;  // > 0: the rows are the last `tail_rows` positions of every sequence
  // Sequences of the step without rows in this call (a chunk of a longer step): `num_seqs` counts
  // them.
  int idle_seqs = 0;
};

enum class Kind : uint8_t { kUntouched, kNegInf, kScore };

struct Cell {
  Kind kind = Kind::kUntouched;
  int gcol = -1;  // compressed key of a scored cell
  float ref = 0.0f;
  float mag = 0.0f;
};

struct Problem {
  Spec spec;
  int block_size, max_blocks, max_pools, score_stride, num_rows, shift, mask;
  int virtual_dummy = -1, phys_dummy = -1;
  std::vector<int32_t> block_table, row_seq, row_pos, cand;
  std::vector<int8_t> codes;
  std::vector<float> scales;
  std::vector<__half> q;   // canonical [row][head][128]
  std::vector<float> w;    // canonical [row][head]
  std::vector<float> key;  // dequantised [phys_row][128]
  std::vector<std::vector<int>> owned;  // per sequence: owned logical blocks in order
  int vis(int r) const {
    return (row_seq[r] >= 0 && row_pos[r] >= 0) ? (row_pos[r] + 1) / spec.ratio : 0;
  }
  // Physical block a rank reads for logical block `lb`, -1 when another rank owns it.
  int phys_block(int seq, int lb) const {
    const int vb = block_table[static_cast<size_t>(seq) * max_blocks + lb];
    if (vb < 0) return -1;
    if (vb == virtual_dummy) return phys_dummy;
    return ((vb & mask) == spec.dcp_rank) ? (vb >> shift) : -1;
  }
};

Problem make_problem(const Spec& spec) {
  std::mt19937_64 rng(spec.seed);
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  Problem p;
  p.spec = spec;
  p.block_size = spec.page * spec.ratio;
  const int num_seqs = static_cast<int>(spec.lens.size());
  p.shift = 0;
  while ((1 << p.shift) < spec.dcp_size) ++p.shift;
  p.mask = spec.dcp_size - 1;
  std::vector<int> nb;
  int total_blocks = 0;
  p.max_blocks = 0;
  for (int len : spec.lens) {
    nb.push_back(len / p.block_size);
    total_blocks += nb.back();
    p.max_blocks = std::max(p.max_blocks, nb.back());
  }
  p.max_pools = p.max_blocks * spec.page;
  p.score_stride = spec.mode_b ? spec.num_cand * 8 + spec.stride_delta : p.max_pools + spec.stride_delta;

  // Virtual block ids: a permutation; a rank owns the ones with (id & mask) == rank.
  std::vector<int32_t> ids(total_blocks + 5);
  std::iota(ids.begin(), ids.end(), 0);
  std::shuffle(ids.begin(), ids.end(), rng);
  p.block_table.assign(static_cast<size_t>(num_seqs) * p.max_blocks, -1);
  int next = 0, max_id = 0;
  for (int s = 0; s < num_seqs; ++s) {
    for (int lb = 0; lb < nb[s]; ++lb) {
      const int vb = ids[next++];
      p.block_table[static_cast<size_t>(s) * p.max_blocks + lb] = vb;
      max_id = std::max(max_id, vb);
    }
  }
  if (spec.dummy) {
    // The last block of sequence 0 is the dummy: Mode A never owns it, Mode B reads physical
    // block 0 for it on every rank.
    p.virtual_dummy = total_blocks + 5;
    p.phys_dummy = 0;
    p.block_table[static_cast<size_t>(nb[0] - 1)] = p.virtual_dummy;
  }
  p.owned.assign(num_seqs, {});
  for (int s = 0; s < num_seqs; ++s) {
    for (int lb = 0; lb < nb[s]; ++lb) {
      const int vb = p.block_table[static_cast<size_t>(s) * p.max_blocks + lb];
      if (vb != p.virtual_dummy && (vb & p.mask) == spec.dcp_rank) p.owned[s].push_back(lb);
    }
  }

  // Keys of every physical row: INT8 codes over the whole range (also -128) with per-64 scales;
  // one group in 30 has a scale below the range the fast dequantisation covers, one in 8 a
  // negative scale.
  const size_t phys_rows = static_cast<size_t>((max_id >> p.shift) + 1) * spec.page;
  p.codes.resize(phys_rows * kDim);
  p.scales.resize(phys_rows * 2);
  std::uniform_int_distribution<int> code_dist(-128, 127);
  std::uniform_real_distribution<float> log_scale(-3.0f, -1.3f);
  for (auto& c : p.codes) c = static_cast<int8_t>(code_dist(rng));
  for (size_t i = 0; i < p.scales.size(); ++i) {
    const float magnitude = (rng() % 30 == 0) ? 2e-5f : std::pow(10.0f, log_scale(rng));
    p.scales[i] = (rng() % 8 == 0) ? -magnitude : magnitude;
  }
  p.key.resize(phys_rows * kDim);
  for (size_t r = 0; r < phys_rows; ++r) {
    mla_ref::dequant_row(&p.codes[r * kDim], &p.scales[r * 2], &p.key[r * kDim]);
  }

  // Rows: the tail of every sequence, a few random and early positions, rows that must not
  // count (negative sequence / position), padded to a multiple of 4.
  auto add = [&](int s, int pos) {
    p.row_seq.push_back(s);
    p.row_pos.push_back(pos);
  };
  if (spec.decode_rows > 0) {
    for (int i = 0; i < spec.decode_rows; ++i) add(0, spec.lens[0] - spec.decode_rows + i);
  } else if (spec.tail_rows > 0) {
    for (int s = 0; s < num_seqs; ++s) {
      for (int i = 0; i < spec.tail_rows; ++i) add(s, spec.lens[s] - spec.tail_rows + i);
    }
  } else {
    for (int s = 0; s < num_seqs; ++s) {
      const int len = spec.lens[s];
      add(s, 0);
      add(s, len / 2);
      for (int i = 0; i < 6; ++i) add(s, len - 6 + i);
      for (int i = 0; i < 3; ++i) add(s, static_cast<int>(rng() % len));
    }
    add(-1, 5);
    add(0, -1);
    add(num_seqs - 1, spec.lens.back() - 1);
    add(0, spec.lens[0] / 3);
    while (p.row_seq.size() % 4 != 0) add(-1, 0);
  }
  p.num_rows = static_cast<int>(p.row_seq.size());

  p.q.resize(static_cast<size_t>(p.num_rows) * spec.heads * kDim);
  for (auto& v : p.q) v = __float2half_rn(gauss(rng));
  p.w.resize(static_cast<size_t>(p.num_rows) * spec.heads);
  for (auto& v : p.w) v = 0.1f * gauss(rng);

  if (spec.mode_b) {
    p.cand.assign(static_cast<size_t>(p.num_rows) * spec.num_cand, -1);
    const int blocks8 = p.max_pools / 8;
    for (int r = 0; r < p.num_rows; ++r) {
      const int visible_blocks = std::max(1, p.vis(r) / 8);
      for (int i = 0; i < spec.num_cand; ++i) {
        const uint64_t pick = rng() % 10;
        const int cb = (pick < 6) ? static_cast<int>(rng() % visible_blocks)
                                  : ((pick < 8) ? static_cast<int>(rng() % blocks8) : -1);
        p.cand[static_cast<size_t>(r) * spec.num_cand + i] = cb;
      }
    }
  }
  return p;
}

// The Q and W buffers in the layout of the descriptor. Layout 2 is one buffer holding, per rank
// block, the Q rows followed by the weights.
struct QwBuffers {
  std::vector<__half> q_halves;
  std::vector<float> w_floats;
  bool shared = false;  // layout 2: one allocation, W behind Q
};

QwBuffers pack_qw(const Problem& p) {
  const Spec& s = p.spec;
  QwBuffers out;
  const int local_h = s.q_layout == 0 ? s.heads : s.heads / s.dcp_size;
  const int ranks = s.q_layout == 0 ? 1 : s.dcp_size;
  const size_t rows_local = static_cast<size_t>(p.num_rows) * local_h;
  auto canonical_q = [&](int row, int h) { return &p.q[(static_cast<size_t>(row) * s.heads + h) * kDim]; };
  auto canonical_w = [&](int row, int h) { return p.w[static_cast<size_t>(row) * s.heads + h]; };
  if (s.q_layout == 2) {
    out.shared = true;
    out.q_halves.assign(ranks * rows_local * (kDim + 2), __float2half_rn(0.0f));
    auto* wf = reinterpret_cast<float*>(out.q_halves.data());
    for (int rg = 0; rg < ranks; ++rg) {
      for (int row = 0; row < p.num_rows; ++row) {
        for (int lh = 0; lh < local_h; ++lh) {
          const int h = rg * local_h + lh;
          std::memcpy(&out.q_halves[rg * rows_local * (kDim + 2) + (static_cast<size_t>(row) * local_h + lh) * kDim],
                      canonical_q(row, h), kDim * sizeof(__half));
          wf[rg * rows_local * (kDim / 2 + 1) + rows_local * (kDim / 2) + static_cast<size_t>(row) * local_h + lh] =
              canonical_w(row, h);
        }
      }
    }
    return out;
  }
  out.q_halves.resize(ranks * rows_local * kDim);
  out.w_floats.resize(ranks * rows_local);
  for (int rg = 0; rg < ranks; ++rg) {
    for (int row = 0; row < p.num_rows; ++row) {
      for (int lh = 0; lh < local_h; ++lh) {
        const int h = rg * local_h + lh;
        std::memcpy(&out.q_halves[(rg * rows_local + static_cast<size_t>(row) * local_h + lh) * kDim],
                    canonical_q(row, h), kDim * sizeof(__half));
        out.w_floats[rg * rows_local + static_cast<size_t>(row) * local_h + lh] = canonical_w(row, h);
      }
    }
  }
  return out;
}

// Q of one row as floats [heads][128].
std::vector<float> row_q_floats(const Problem& p, int row) {
  const size_t count = static_cast<size_t>(p.spec.heads) * kDim;
  std::vector<float> qf(count);
  for (size_t i = 0; i < count; ++i) qf[i] = __half2float(p.q[static_cast<size_t>(row) * count + i]);
  return qf;
}

void score_cell(const Problem& p, const std::vector<float>& qf, int row, int phys_row, Cell* cell) {
  double mag = 0.0;
  const double v = mla_ref::score_key(qf.data(), &p.w[static_cast<size_t>(row) * p.spec.heads], p.spec.heads,
                                      &p.key[static_cast<size_t>(phys_row) * kDim], &mag);
  cell->kind = Kind::kScore;
  cell->ref = static_cast<float>(v);
  cell->mag = static_cast<float>(mag);
}

// Expected state of every cell of the score buffer, Mode A.
std::vector<Cell> expect_mode_a(const Problem& p) {
  const Spec& s = p.spec;
  std::vector<Cell> cells(static_cast<size_t>(p.num_rows) * p.score_stride);
  mla_ref::parallel_for(p.num_rows, 12, [&](int r) {
    const int seq = p.row_seq[r], vis = p.vis(r);
    const int ocnt = seq >= 0 ? static_cast<int>(p.owned[seq].size()) : 0;
    const int total_local = std::min(ocnt * s.page, p.score_stride);
    const std::vector<float> qf = row_q_floats(p, r);
    for (int c = 0; c < p.score_stride; ++c) {
      Cell& cell = cells[static_cast<size_t>(r) * p.score_stride + c];
      const int col0 = (c / 128) * 128;
      const int next_valid = std::max(0, std::min(128, total_local - col0));
      if (next_valid <= 0) continue;  // stays untouched
      cell.kind = Kind::kNegInf;
      if (c - col0 >= next_valid) continue;
      const int lb = p.owned[seq][c / s.page];
      const int gcol = lb * s.page + c % s.page;
      if (gcol >= vis) continue;
      score_cell(p, qf, r, p.phys_block(seq, lb) * s.page + c % s.page, &cell);
      cell.gcol = gcol;
    }
  });
  return cells;
}

// Mode B: candidate slot i of a row owns the columns 8 i .. 8 i + 7; the buffer is filled with
// -inf first.
std::vector<Cell> expect_mode_b(const Problem& p) {
  const Spec& s = p.spec;
  std::vector<Cell> cells(static_cast<size_t>(p.num_rows) * p.score_stride);
  mla_ref::parallel_for(p.num_rows, 12, [&](int r) {
    const int seq = p.row_seq[r], vis = p.vis(r);
    const std::vector<float> qf = row_q_floats(p, r);
    for (int i = 0; i < s.num_cand; ++i) {
      for (int off = 0; off < 8; ++off) {
        const int col = i * 8 + off;
        if (col >= p.score_stride) continue;
        Cell& cell = cells[static_cast<size_t>(r) * p.score_stride + col];
        cell.kind = Kind::kNegInf;
        const int cb = p.cand[static_cast<size_t>(r) * s.num_cand + i];
        if (seq < 0 || vis <= 0 || cb < 0 || cb * 8 >= vis) continue;
        const int pb = p.phys_block(seq, (cb * 8) / s.page);
        if (pb < 0) continue;
        const int gcol = cb * 8 + off;
        if (gcol >= vis) continue;
        score_cell(p, qf, r, pb * s.page + gcol % s.page, &cell);
        cell.gcol = gcol;
      }
    }
  });
  return cells;
}

double half_ulp(double v) {
  int exponent = 0;
  std::frexp(std::fabs(v), &exponent);
  return std::ldexp(1.0, std::max(exponent - 11, -24));
}

// Compares a score buffer with the expected cells; returns the number of mismatches and counts
// the exact-reference cells.
size_t compare_scores(const char* name, const Problem& p, const std::vector<Cell>& cells,
                      const std::vector<uint16_t>& got, double* worst_rel) {
  size_t bad = 0, scored = 0;
  *worst_rel = 0.0;
  for (int r = 0; r < p.num_rows; ++r) {
    for (int c = 0; c < p.score_stride; ++c) {
      const size_t at = static_cast<size_t>(r) * p.score_stride + c;
      const Cell& cell = cells[at];
      const uint16_t bits = got[at];
      bool ok = true;
      if (cell.kind == Kind::kUntouched) {
        ok = (bits == kPoison);
      } else if (cell.kind == Kind::kNegInf) {
        ok = (bits == kNegInf);
      } else {
        ++scored;
        __half h;
        std::memcpy(&h, &bits, 2);
        const double dev = __half2float(h);
        // FP16 rounding of the result plus the FP32 accumulation error of 128 products per head.
        const double tol = 0.51 * half_ulp(cell.ref) + 3e-7 * cell.mag + 1e-7;
        ok = std::isfinite(dev) && std::fabs(dev - cell.ref) <= tol;
        *worst_rel = std::max(*worst_rel, std::fabs(dev - cell.ref) / std::max<double>(cell.mag, 1e-30));
      }
      if (!ok && ++bad <= 5) {
        std::fprintf(stderr, "  %s: row %d col %d kind %d dev bits 0x%04x ref %.6g mag %.6g\n", name, r, c,
                     static_cast<int>(cell.kind), bits, cell.ref, cell.mag);
      }
    }
  }
  EXPECT(scored > 0, "%s: no visible cell scored, the case tests nothing", name);
  return bad;
}

// Expected out_blk_max_fp16 from the device scores: the max of the 8 cells of a block (cells past
// the stride count as -inf) where the 128-column tile was touched, +inf where a scored cell holds
// a key of the row's newest 8-key block; the poison elsewhere.
size_t compare_blk_max(const char* name, const Problem& p, const std::vector<Cell>& cells,
                       const std::vector<uint16_t>& scores, const std::vector<uint16_t>& got) {
  const int blocks = p.score_stride >> 3;
  size_t bad = 0;
  for (int r = 0; r < p.num_rows; ++r) {
    const int newest = (p.vis(r) - 1) >> 3;
    for (int b = 0; b < blocks; ++b) {
      const int col0 = (b * 8 / 128) * 128;
      const bool touched = cells[static_cast<size_t>(r) * p.score_stride + col0].kind != Kind::kUntouched;
      uint16_t want = kPoison;
      if (touched) {
        float best = -INFINITY;
        bool pinned = false;
        for (int k = 0; k < 8; ++k) {
          const int c = b * 8 + k;
          if (c >= p.score_stride) continue;
          const Cell& cell = cells[static_cast<size_t>(r) * p.score_stride + c];
          pinned = pinned || (cell.kind == Kind::kScore && (cell.gcol >> 3) == newest);
          __half h;
          std::memcpy(&h, &scores[static_cast<size_t>(r) * p.score_stride + c], 2);
          best = std::max(best, __half2float(h));
        }
        const __half hb = pinned                 ? __ushort_as_half(0x7C00u)
                          : std::isfinite(best) ? __float2half_rn(best)
                                                : __ushort_as_half(kNegInf);
        std::memcpy(&want, &hb, 2);
      }
      const uint16_t have = got[static_cast<size_t>(r) * blocks + b];
      if (have != want && ++bad <= 5) {
        std::fprintf(stderr, "  %s blk_max: row %d block %d have 0x%04x want 0x%04x\n", name, r, b, have, want);
      }
    }
  }
  return bad;
}

void run_spec(const Ctx& c, const Spec& spec) {
  const Problem p = make_problem(spec);
  const QwBuffers qw = pack_qw(p);
  DevBuf d_q = upload(c, qw.q_halves);
  DevBuf d_w = qw.shared ? DevBuf() : upload(c, qw.w_floats);
  DevBuf d_codes = upload(c, p.codes), d_scales = upload(c, p.scales);
  const size_t step_seqs = spec.lens.size() + static_cast<size_t>(spec.idle_seqs);
  // The idle sequences come last and repeat the blocks of sequence 0: only the compaction reads them.
  std::vector<int32_t> step_table = p.block_table;
  for (int s = 0; s < spec.idle_seqs; ++s) {
    step_table.insert(step_table.end(), p.block_table.begin(), p.block_table.begin() + p.max_blocks);
  }
  DevBuf d_bt = upload(c, step_table), d_seq = upload(c, p.row_seq), d_pos = upload(c, p.row_pos);
  DevBuf d_cand = spec.mode_b ? upload(c, p.cand) : DevBuf();
  const size_t cells = static_cast<size_t>(p.num_rows) * p.score_stride;
  const size_t blk_cells = static_cast<size_t>(p.num_rows) * (p.score_stride >> 3);
  const std::vector<uint16_t> poison(cells, kPoison), blk_poison(blk_cells, kPoison);
  DevBuf d_out = upload(c, poison), d_bm = upload(c, blk_poison);
  DevBuf d_lb(c.sess, std::max<size_t>(1, step_seqs * p.max_blocks) * 4);
  DevBuf d_cnt(c.sess, step_seqs * 4);

  OnecatMlaIndexInt8Desc d{};
  d.q_idx_fp16 = d_q.ptr;
  d.k_idx_cache_i8 = d_codes.ptr;
  d.k_idx_scales_fp32 = static_cast<const float*>(d_scales.ptr);
  d.q_weights_fp32 = qw.shared ? static_cast<const float*>(d_q.ptr) : static_cast<const float*>(d_w.ptr);
  d.block_table = static_cast<const int32_t*>(d_bt.ptr);
  d.token_to_seq = static_cast<const int32_t*>(d_seq.ptr);
  d.positions = static_cast<const int32_t*>(d_pos.ptr);
  d.cand_blocks = spec.mode_b ? static_cast<const int32_t*>(d_cand.ptr) : nullptr;
  d.out_scores_fp16 = d_out.ptr;
  d.out_blk_max_fp16 = spec.emit_bm ? d_bm.ptr : nullptr;
  d.out_owned_lb = spec.mode_b ? nullptr : static_cast<int32_t*>(d_lb.ptr);
  d.out_owned_counts = spec.mode_b ? nullptr : static_cast<int32_t*>(d_cnt.ptr);
  d.num_seqs = static_cast<int32_t>(step_seqs);
  d.num_rows = p.num_rows;
  d.idx_heads = spec.heads;
  d.page_size_comp = spec.page;
  d.max_blocks_per_seq = p.max_blocks;
  d.max_owned_blocks = p.max_blocks;
  d.ratio = spec.ratio;
  d.max_comp_len = p.max_pools;
  d.score_stride = p.score_stride;
  d.num_cand_blocks = spec.mode_b ? spec.num_cand : 0;
  d.dcp_size = spec.dcp_size;
  d.dcp_rank = spec.dcp_rank;
  d.virtual_dummy_block = p.virtual_dummy;
  d.phys_dummy_block = p.phys_dummy;
  d.q_is_ag_layout = spec.q_layout;
  MUST_OK(onecat_attn_mla_index_score_int8_dcp(c.sess, &d, c.stream));
  MUST_OK(onecat_stream_sync(c.stream));

  const std::vector<Cell> expected = spec.mode_b ? expect_mode_b(p) : expect_mode_a(p);
  const std::vector<uint16_t> got = download<uint16_t>(c, d_out, cells);
  double worst = 0.0;
  const size_t bad = compare_scores(spec.name, p, expected, got, &worst);
  EXPECT(bad == 0, "%s: %zu cells differ from the reference", spec.name, bad);
  size_t bm_bad = 0;
  if (spec.emit_bm) {
    bm_bad = compare_blk_max(spec.name, p, expected, got, download<uint16_t>(c, d_bm, blk_cells));
    EXPECT(bm_bad == 0, "%s: %zu out_blk_max cells differ", spec.name, bm_bad);
  }

  // Mode A with the owned-block lists of the first pass: same bits, out_blk_max
  // too.
  size_t reuse_bad = 0;
  if (!spec.mode_b) {
    const std::vector<uint16_t> blk_got =
        spec.emit_bm ? download<uint16_t>(c, d_bm, blk_cells) : std::vector<uint16_t>();
    MUST_OK(onecat_memcpy_h2d_async(d_out.ptr, poison.data(), cells * 2, c.stream));
    MUST_OK(onecat_memcpy_h2d_async(d_bm.ptr, blk_poison.data(), blk_cells * 2, c.stream));
    d.q_is_ag_layout = spec.q_layout | 0x10;
    MUST_OK(onecat_attn_mla_index_score_int8_dcp(c.sess, &d, c.stream));
    MUST_OK(onecat_stream_sync(c.stream));
    reuse_bad = std::memcmp(got.data(), download<uint16_t>(c, d_out, cells).data(), cells * 2) != 0;
    if (spec.emit_bm && blk_got != download<uint16_t>(c, d_bm, blk_cells)) reuse_bad = 1;
    EXPECT(reuse_bad == 0, "%s: reused owned-block lists change the output", spec.name);
  }
  std::printf("[%s] %-34s rows %3d stride %5d | cells off %zu, blk_max off %zu, reuse %s | worst |err|/mag %.2e\n",
              (bad == 0 && bm_bad == 0 && reuse_bad == 0) ? "ok" : "FAIL", spec.name, p.num_rows,
              p.score_stride, bad, bm_bad, reuse_bad == 0 ? "same" : "DIFF", worst);
}

// Kernel and grid of the Mode A scorer follow the row count and `num_seqs`, the sequences of the
// step, of which a chunk holds only some. A row does not depend on the other rows, so the first
// `rows` rows of a 128-row call must hold the same bytes whatever the kernel and grid. Checks 1, 2,
// 8, 64, 65 and 128 rows of one sequence (ratio 2, rows the tail of the sequence), alone in the step
// and, from 8 rows on, as a chunk of a step of 64 sequences, with 8 and 4 heads. The page sizes keep
// 4 heads off the H=4 kernel, whose sums differ.
void run_row_grid(const Ctx& c, int len, int heads, int page) {
  constexpr int kRatio = 2, kMaxRows = 128, kStepSeqs = 64;
  const int block_size = page * kRatio;
  const int blocks = len / block_size;
  const int max_pools = blocks * page;
  const int stride = (max_pools + 7) / 8 * 8;
  std::mt19937_64 rng(static_cast<uint64_t>(len));
  std::normal_distribution<float> gauss(0.0f, 1.0f);
  std::vector<int32_t> block_table(blocks);
  std::iota(block_table.begin(), block_table.end(), 0);
  std::shuffle(block_table.begin(), block_table.end(), rng);
  // The other sequences of the step repeat the blocks of sequence 0: only the compaction reads them.
  const std::vector<int32_t> one_table = block_table;
  for (int s = 1; s < kStepSeqs; ++s) block_table.insert(block_table.end(), one_table.begin(), one_table.end());
  const size_t phys_rows = static_cast<size_t>(blocks) * page;
  std::vector<int8_t> codes(phys_rows * kDim);
  std::vector<float> scales(phys_rows * 2);
  std::uniform_int_distribution<int> code_dist(-127, 127);
  std::uniform_real_distribution<float> log_scale(-3.0f, -1.3f);
  for (auto& v : codes) v = static_cast<int8_t>(code_dist(rng));
  for (auto& v : scales) v = std::pow(10.0f, log_scale(rng));
  std::vector<__half> q(static_cast<size_t>(kMaxRows) * heads * kDim);
  for (auto& v : q) v = __float2half_rn(gauss(rng));
  std::vector<float> w(static_cast<size_t>(kMaxRows) * heads);
  for (auto& v : w) v = 0.1f * gauss(rng);
  std::vector<int32_t> row_seq(kMaxRows, 0), row_pos(kMaxRows);
  for (int r = 0; r < kMaxRows; ++r) row_pos[r] = len - kMaxRows + r;

  DevBuf d_q = upload(c, q), d_w = upload(c, w), d_codes = upload(c, codes);
  DevBuf d_scales = upload(c, scales), d_bt = upload(c, block_table);
  DevBuf d_seq = upload(c, row_seq), d_pos = upload(c, row_pos);
  DevBuf d_lb(c.sess, static_cast<size_t>(blocks) * kStepSeqs * 4), d_cnt(c.sess, kStepSeqs * 4);
  std::vector<uint16_t> reference;
  const std::vector<std::pair<int, int>> calls = {{kMaxRows, 1}, {65, 1}, {64, 1}, {8, 1}, {2, 1}, {1, 1},
                                                  {kMaxRows, kStepSeqs}, {65, kStepSeqs},
                                                  {64, kStepSeqs}, {8, kStepSeqs}};
  for (const auto& [rows, step_seqs] : calls) {
    const size_t cells = static_cast<size_t>(rows) * stride;
    DevBuf d_out = upload(c, std::vector<uint16_t>(cells, kPoison));
    OnecatMlaIndexInt8Desc d{};
    d.q_idx_fp16 = d_q.ptr;
    d.k_idx_cache_i8 = d_codes.ptr;
    d.k_idx_scales_fp32 = static_cast<const float*>(d_scales.ptr);
    d.q_weights_fp32 = static_cast<const float*>(d_w.ptr);
    d.block_table = static_cast<const int32_t*>(d_bt.ptr);
    d.token_to_seq = static_cast<const int32_t*>(d_seq.ptr);
    d.positions = static_cast<const int32_t*>(d_pos.ptr);
    d.out_scores_fp16 = d_out.ptr;
    d.out_owned_lb = static_cast<int32_t*>(d_lb.ptr);
    d.out_owned_counts = static_cast<int32_t*>(d_cnt.ptr);
    d.num_seqs = step_seqs;
    d.num_rows = rows;
    d.idx_heads = heads;
    d.page_size_comp = page;
    d.max_blocks_per_seq = blocks;
    d.max_owned_blocks = blocks;
    d.ratio = kRatio;
    d.max_comp_len = max_pools;
    d.score_stride = stride;
    d.dcp_size = 1;
    d.virtual_dummy_block = -1;
    d.phys_dummy_block = -1;
    MUST_OK(onecat_attn_mla_index_score_int8_dcp(c.sess, &d, c.stream));
    MUST_OK(onecat_stream_sync(c.stream));
    const std::vector<uint16_t> got = download<uint16_t>(c, d_out, cells);
    if (reference.empty()) {
      reference = got;
      continue;
    }
    const bool same = std::memcmp(got.data(), reference.data(), cells * 2) == 0;
    EXPECT(same, "row grid: %d heads, %d rows, %d sequences in the step, %d tokens differ from the first "
                 "rows of the 128-row call", heads, rows, step_seqs, len);
    std::printf("[%s] row grid %2d heads %3d rows, %2d sequences in the step, context %6d tokens, stride %6d: "
                "%s the 128-row call\n",
                same ? "ok" : "FAIL", heads, rows, step_seqs, len, stride, same ? "bytes equal to" : "DIFFER from");
  }
}

// The Mode A scorers the choice check tells apart: the regrouped one, the general one, and the
// prefill and the other page-16 ones for 32 heads.
enum class Scorer : uint8_t { kNone, kRegrouped, kGeneral, kP16, kPrefill };

const char* scorer_name(Scorer s) {
  switch (s) {
    case Scorer::kRegrouped: return "regrouped";
    case Scorer::kGeneral: return "general";
    case Scorer::kP16: return "page-16";
    case Scorer::kPrefill: return "prefill";
    default: return "no";
  }
}

// The Mode A scorer node of one call, captured and never run (so the pointers need no data).
struct Launch {
  Scorer scorer = Scorer::kNone;
  unsigned cta_rows = 0;
};

Launch capture_scorer(const Ctx& c, const OnecatMlaIndexInt8Desc& d) {
  Launch out;
  const cudaStream_t cs = onecat::detail::unwrap_stream(c.stream);
  cudaGraph_t graph = nullptr;
  if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return out;
  const OnecatStatus st = onecat_attn_mla_index_score_int8_dcp(c.sess, &d, c.stream);
  if (cudaStreamEndCapture(cs, &graph) != cudaSuccess || st != ONECAT_OK) return out;
  size_t n = 0;
  cudaGraphGetNodes(graph, nullptr, &n);
  std::vector<cudaGraphNode_t> nodes(n);
  cudaGraphGetNodes(graph, nodes.data(), &n);
  for (cudaGraphNode_t node : nodes) {
    cudaGraphNodeType type;
    cudaGraphNodeGetType(node, &type);
    if (type != cudaGraphNodeTypeKernel) continue;
    CUDA_KERNEL_NODE_PARAMS params{};
    const char* name = nullptr;
    if (cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(node), &params) != CUDA_SUCCESS ||
        cuFuncGetName(&name, params.func) != CUDA_SUCCESS) {
      continue;
    }
    const std::string kernel(name);
    if (kernel.find("mla_index_score_int8_mode_a_grouped") != std::string::npos) {
      out.scorer = Scorer::kRegrouped;
    } else if (kernel.find("mla_index_score_int8_mode_a") != std::string::npos) {
      out.scorer = Scorer::kGeneral;
    } else if (kernel.find("idx_p16_prefill") != std::string::npos) {
      out.scorer = Scorer::kPrefill;
    } else if (kernel.find("idx_p16") != std::string::npos) {
      out.scorer = Scorer::kP16;
    } else {
      continue;
    }
    out.cta_rows = params.gridDimY;
  }
  cudaGraphDestroy(graph);
  return out;
}

// Which Mode A scorer the entry point launches. 32 heads: always one of main's. 8 heads: always the
// regrouped one. 4 heads (where the H=4 kernel does not apply): the regrouped one, except with
// blk_max, at most as many rows as `num_seqs` and at most 4096 keys on this rank. The CTA rows of the
// regrouped kernel follow the rows per sequence of the step, with a floor of 4 above 64 rows.
void run_kernel_choice(const Ctx& c) {
  struct Choice {
    int heads, dcp, q_layout, page, seqs, rows;
    Scorer with_bm, without_bm;
    unsigned cta_rows;  // of the regrouped kernel
    int comp_len = 960;
  };
  constexpr Scorer R = Scorer::kRegrouped, G = Scorer::kGeneral, P = Scorer::kP16,
                   F = Scorer::kPrefill;
  const std::vector<Choice> choices = {
      // 32 heads never take the regrouped kernel: any row count, gathered and packed Q/W, long
      // sequences and chunks of a step of many sequences.
      {32, 1, 0, 12, 1, 1, G, G, 0},
      {32, 1, 0, 12, 1, 65, G, G, 0},
      {32, 1, 0, 12, 35, 70, G, G, 0, 65536},
      {32, 1, 0, 12, 64, 256, G, G, 0},
      {32, 1, 0, 16, 1, 32, G, P, 0},
      {32, 1, 0, 16, 1, 65, F, F, 0},
      {32, 1, 0, 8, 1, 65, G, F, 0},
      {32, 4, 1, 16, 10, 79, F, F, 0},
      {32, 4, 2, 16, 1, 65, G, G, 0},
      {32, 4, 2, 16, 64, 256, G, G, 0},
      // 8 heads at any row count; 4 heads (without blk_max a page that is no power of two) except a
      // short decode step with blk_max: rows, sequences and keys on this rank.
      {8, 1, 0, 16, 1, 1, R, R, 1},
      {4, 1, 0, 12, 1, 1, G, R, 1},
      {4, 1, 0, 12, 4, 4, G, R, 4, 4096},
      {4, 1, 0, 12, 4, 4, R, R, 4, 4097},
      {4, 1, 0, 12, 4, 5, R, R, 3, 4096},
      {4, 2, 1, 12, 1, 1, G, R, 1, 8192},
      {4, 2, 1, 12, 1, 1, R, R, 1, 8194},
      // A CTA row of the regrouped kernel takes at most 32 rows and about one sequence (the mean
      // number of rows, rounded up).
      {8, 1, 0, 16, 1, 32, R, R, 1},
      {8, 1, 0, 16, 1, 33, R, R, 2},
      {4, 1, 0, 12, 1, 33, R, R, 2},
      {8, 1, 0, 16, 2, 9, R, R, 2},
      // Above 64 rows it takes at least 4: many short sequences, and a chunk of a step of more
      // sequences than it holds. Up to 64 rows there is no floor.
      {8, 1, 0, 16, 64, 64, R, R, 64},
      {8, 1, 0, 16, 64, 65, R, R, 17},
      {8, 1, 0, 16, 70, 70, R, R, 18},
      {8, 1, 0, 16, 33, 165, R, R, 33},
      {8, 1, 0, 16, 64, 128, R, R, 32},
      {4, 1, 0, 12, 64, 256, R, R, 64},
      {4, 1, 0, 12, 33, 8, G, R, 8},
  };
  DevBuf dummy(c.sess, 16);
  int bad = 0;
  for (const Choice& k : choices) {
    for (const bool emit_bm : {false, true}) {
      OnecatMlaIndexInt8Desc d{};
      d.q_idx_fp16 = dummy.ptr;
      d.k_idx_cache_i8 = dummy.ptr;
      d.k_idx_scales_fp32 = static_cast<const float*>(dummy.ptr);
      d.q_weights_fp32 = static_cast<const float*>(dummy.ptr);
      d.block_table = static_cast<const int32_t*>(dummy.ptr);
      d.token_to_seq = static_cast<const int32_t*>(dummy.ptr);
      d.positions = static_cast<const int32_t*>(dummy.ptr);
      d.out_scores_fp16 = dummy.ptr;
      d.out_blk_max_fp16 = emit_bm ? dummy.ptr : nullptr;
      d.out_owned_lb = static_cast<int32_t*>(dummy.ptr);
      d.out_owned_counts = static_cast<int32_t*>(dummy.ptr);
      d.num_seqs = k.seqs;
      d.num_rows = k.rows;
      d.idx_heads = k.heads;
      d.page_size_comp = k.page;
      d.q_is_ag_layout = k.q_layout;
      d.max_comp_len = k.comp_len;
      d.max_blocks_per_seq = (d.max_comp_len + k.page - 1) / k.page;
      d.max_owned_blocks = d.max_blocks_per_seq;
      d.ratio = 1;
      d.score_stride = d.max_comp_len;
      d.dcp_size = k.dcp;
      d.virtual_dummy_block = -1;
      d.phys_dummy_block = -1;
      const Scorer want = emit_bm ? k.with_bm : k.without_bm;
      const Launch got = capture_scorer(c, d);
      const bool ok = got.scorer == want && (want != R || got.cta_rows == k.cta_rows);
      EXPECT(ok,
             "kernel choice: %d heads, dcp %d, layout %d, page %d, %d rows of %d sequences, blk_max "
             "%d: %s kernel, %u CTA rows (expected %s, %u)",
             k.heads, k.dcp, k.q_layout, k.page, k.rows, k.seqs, emit_bm, scorer_name(got.scorer),
             got.cta_rows, scorer_name(want), k.cta_rows);
      bad += ok ? 0 : 1;
    }
  }
  std::printf("[%s] kernel choice: %zu launches, %d wrong\n", bad == 0 ? "ok" : "FAIL",
              choices.size() * 2, bad);
}

// `n` sequence lengths that end in different key tiles.
std::vector<int> cycle_lens(int n) {
  std::vector<int> lens(n);
  for (int s = 0; s < n; ++s) lens[s] = 2000 + 1008 * (s % 4);
  return lens;
}

}  // namespace

int main() {
  OnecatDeviceInfo info{};
  if (onecat_device_query(0, &info) != ONECAT_OK) {
    std::fprintf(stderr, "no CUDA device: %s\n", onecat_last_error());
    return 1;
  }
  std::printf("Device 0: %s (SM%d%d)\n", info.name, info.sm_major, info.sm_minor);
  Ctx c;
  if (onecat_session_create(0, &c.sess) != ONECAT_OK) {
    std::fprintf(stderr, "session_create failed: %s\n", onecat_last_error());
    return 1;
  }
  c.stream = onecat_session_compute_stream(c.sess);

  // name, mode_b, heads, ratio, page, dcp_size, dcp_rank, q_layout, emit_bm, lens, stride_delta,
  // num_cand, decode_rows, dummy, seed
  const std::vector<Spec> specs = {
      // 32 heads, ratio 2, 8-key pages; tails not a multiple of 128 or 8.
      {"A 32h r2 p8", false, 32, 2, 8, 1, 0, 0, false, {6000, 3008, 20000}, 0, 0, 0, false, 1},
      {"A 32h r2 p8 stride-3", false, 32, 2, 8, 1, 0, 0, false, {6000, 3008, 20000}, -3, 0, 0, false, 2},
      {"A 32h r2 p8 blk_max", false, 32, 2, 8, 1, 0, 0, true, {6000, 3008, 20000}, 0, 0, 0, false, 3},
      {"A 32h r2 p8 decode 2 blk_max", false, 32, 2, 8, 1, 0, 0, true, {20000}, 0, 0, 2, false, 15},
      {"A 8h r2 p8", false, 8, 2, 8, 1, 0, 0, false, {5008, 12000}, 0, 0, 0, false, 4},
      {"A 8h r2 p8 blk_max stride+5", false, 8, 2, 8, 1, 0, 0, true, {5008, 12000}, 5, 0, 0, false, 5},
      {"A 8h r1 p4 blk_max", false, 8, 1, 4, 1, 0, 0, true, {6000, 3008}, 0, 0, 0, false, 16},
      {"A 8h r1 p12 blk_max", false, 8, 1, 12, 1, 0, 0, true, {6000, 3000}, 0, 0, 0, false, 17},
      {"A 32h r1 p16 dcp4/2 gathered", false, 32, 1, 16, 4, 2, 1, true, {9008, 4000}, 0, 0, 0, false, 6},
      {"A 8h r1 p8 dcp8/5 gathered", false, 8, 1, 8, 8, 5, 1, false, {7000, 3000, 8000}, 0, 0, 0, false, 7},
      {"A 32h r2 p8 dcp2/1 packed", false, 32, 2, 8, 2, 1, 2, true, {6000, 9008}, 0, 0, 0, false, 8},
      {"A 8h r2 p8 dcp2/0 packed", false, 8, 2, 8, 2, 0, 2, false, {6000, 9008}, 0, 0, 0, false, 9},
      {"A 8h r1 p8 dcp2/0 dummy blk_max", false, 8, 1, 8, 2, 0, 0, true, {7000, 3000}, 0, 0, 0, true, 18},
      // 4 heads: flat Q/W without blk_max, a power-of-two page and a stride of whole 32 columns
      // take the H=4 kernel; blk_max, another stride and gathered or packed Q/W the general one.
      {"A 4h r1 p16 blk_max", false, 4, 1, 16, 1, 0, 0, true, {9008, 4000, 12000}, 0, 0, 0, false, 19},
      {"A 4h r1 p16 decode 1 blk_max", false, 4, 1, 16, 1, 0, 0, true, {12000}, 0, 0, 1, false, 20},
      {"A 4h r1 p16 decode 2", false, 4, 1, 16, 1, 0, 0, false, {12000}, 0, 0, 2, false, 21},
      {"A 4h r1 p16 decode 3 blk_max", false, 4, 1, 16, 1, 0, 0, true, {12000}, 0, 0, 3, false, 22},
      {"A 4h r1 p16 decode 4 stride+5", false, 4, 1, 16, 1, 0, 0, false, {12000}, 5, 0, 4, false, 23},
      {"A 4h r2 p8 dcp2/1 gathered blk_max", false, 4, 2, 8, 2, 1, 1, true, {6000, 9008}, 0, 0, 0, false, 24},
      {"A 4h r1 p16 dcp4/3 packed", false, 4, 1, 16, 4, 3, 2, false, {9008, 4000}, 0, 0, 0, false, 25},
      // More than 64 rows (a step above a decode step): rows of one sequence, odd and even counts,
      // and rows of many sequences.
      {"A 32h r2 p8 decode 65 blk_max", false, 32, 2, 8, 1, 0, 0, true, {20000}, 0, 0, 65, false, 30},
      {"A 8h r2 p8 decode 139 blk_max", false, 8, 2, 8, 1, 0, 0, true, {16000}, 0, 0, 139, false, 31},
      {"A 8h r1 p16 decode 240", false, 8, 1, 16, 1, 0, 0, false, {16000}, 3, 0, 240, false, 32},
      {"A 32h r1 p16 dcp4/1 gathered 7 seqs", false, 32, 1, 16, 4, 1, 1, true,
       {9008, 4000, 3008, 6000, 2000, 5008, 7008}, 0, 0, 0, false, 33},
      {"A 32h r2 p8 dcp2/0 packed 6 seqs", false, 32, 2, 8, 2, 0, 2, false,
       {6000, 9008, 3008, 4000, 5008, 2000}, 0, 0, 0, false, 34},
      {"A 4h r2 p8 dcp2/1 gathered decode 99", false, 4, 2, 8, 2, 1, 1, true, {12000}, 0, 0, 99, false,
       35},
      // Decode steps of short contexts (the general kernel with 32 heads).
      {"A 32h r2 p8 decode 3", false, 32, 2, 8, 1, 0, 0, false, {20000}, 0, 0, 3, false, 41},
      {"A 32h r1 p16 dcp4/2 gathered 2x2 blk_max", false, 32, 1, 16, 4, 2, 1, true, {9008, 4000},
       0, 0, 0, false, 42, 2},
      {"A 32h r2 p8 dcp2/0 packed decode 2", false, 32, 2, 8, 2, 0, 2, false, {12000}, 0, 0, 2,
       false, 43},
      {"A 4h r2 p8 dcp2/1 gathered decode 2 blk_max", false, 4, 2, 8, 2, 1, 1, true, {12000}, 0, 0,
       2, false, 44},
      // More than 64 rows out of short sequences (one and two rows each), whose
      // lengths differ.
      {"A 8h r1 p16 70 seqs x 1 blk_max", false, 8, 1, 16, 1, 0, 0, true,
       cycle_lens(70), 0, 0, 0, false, 38, 1},
      {"A 32h r1 p16 dcp4/1 gathered 35x2 blk_max", false, 32, 1, 16, 4, 1, 1,
       true, cycle_lens(35), 0, 0, 0, false, 39, 2},
      // Several sequences of more rows than one CTA row takes.
      {"A 32h r1 p16 dcp4/1 gathered 3x40 blk_max", false, 32, 1, 16, 4, 1, 1,
       true, cycle_lens(3), 0, 0, 0, false, 40, 40},
      // Chunks of a longer step: fewer sequences with rows than `num_seqs`.
      {"A 8h r2 p8 139 rows, 40 in step blk_max", false, 8, 2, 8, 1, 0, 0, true, {16000}, 0, 0, 139, false,
       45, 0, 39},
      {"A 8h r1 p16 4x18 rows, 64 in step", false, 8, 1, 16, 1, 0, 0, false, {9008, 4000, 3008, 6000}, 0, 0,
       0, false, 46, 18, 60},
      {"A 4h r2 p8 dcp2/1 gathered 99 rows, 33 in step", false, 4, 2, 8, 2, 1, 1, true, {12000}, 0, 0, 99,
       false, 47, 0, 32},
      {"A 4h r1 p16 2x4 rows, 10 in step blk_max", false, 4, 1, 16, 1, 0, 0, true, {12000, 9008}, 0, 0, 0,
       false, 48, 4, 8},
      // Mode B: 8-token candidate blocks, page a multiple of 8, ratios 1 and 2.
      {"B 32h r2 p16", true, 32, 2, 16, 1, 0, 0, false, {8000, 3008}, 0, 300, 0, false, 11},
      {"B 8h r1 p8", true, 8, 1, 8, 1, 0, 0, false, {4000, 9000}, 0, 100, 0, false, 12},
      {"B 32h r1 p16 dcp4/3 gathered", true, 32, 1, 16, 4, 3, 1, false, {9008, 5008}, 3, 513, 0, false, 13},
      {"B 8h r2 p8 dcp2/1 packed", true, 8, 2, 8, 2, 1, 2, false, {8000, 6000}, 0, 64, 0, false, 14},
      {"B 8h r1 p8 dcp2/1 dummy", true, 8, 1, 8, 2, 1, 0, false, {7000, 3000}, 0, 200, 0, true, 26},
      {"B 4h r1 p16", true, 4, 1, 16, 1, 0, 0, false, {8000, 3008}, 0, 300, 0, false, 27},
      {"B 4h r2 p8 dcp2/0 gathered", true, 4, 2, 8, 2, 0, 1, false, {8000, 6000}, 0, 100, 0, false, 28},
      // A page that is not a power of two; 2048 candidates over 70 rows (4 CTA columns, so a CTA
      // compacts its 512 candidates in two passes of 256).
      {"B 8h r1 p24 dcp2/1", true, 8, 1, 24, 2, 1, 0, false, {7200, 3000}, 0, 200, 0, false, 36},
      {"B 8h r2 p8 dcp2/0 2048 cand", true, 8, 2, 8, 2, 0, 0, false,
       {16000, 9008, 12000, 5008, 20000, 3008}, 0, 2048, 0, false, 37},
      // More rows than the 65535 CTA rows of the grid: the CTAs loop over the rows.
      {"B 4h r1 p16 65540 rows", true, 4, 1, 16, 1, 0, 0, false, {65600}, 0, 1, 65540, false, 29},
  };
  for (const Spec& spec : specs) run_spec(c, spec);

  run_kernel_choice(c);

  // Contexts of 2k, 62k, 168k, 283k and 480k tokens (480k: more than 656 tiles).
  for (const int k_tokens : {2, 62, 168, 283, 480}) {
    run_row_grid(c, k_tokens * 1024, 8, 8);
    run_row_grid(c, k_tokens * 1024, 4, 12);
  }

  onecat_session_sync(c.sess);
  onecat_session_destroy(c.sess);
  if (g_failures != 0) {
    std::fprintf(stderr, "test_mla_index_score: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_mla_index_score: PASS\n");
  return 0;
}
