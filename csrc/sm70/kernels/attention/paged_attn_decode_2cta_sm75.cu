// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Turing (sm_75) head_dim 256 grouped paged decode / verify, 8, 16, 32 or
// 48 query rows per CTA (FP16, INT8, FP8 KV).
//
// The algorithm is the one of the Volta kernels paged_attn_decode_2cta_hmma.cu
// (32 rows) and paged_attn_decode_2cta_rt6.cu (48 rows), here for every row count:
// same tile, phases, barriers, double-buffered K / V stages with the loads of the
// next tile overlapping the math of the current one, Q in registers, shared
// memory layout, block resolver, softmax and epilogue. The tensor-core steps
// differ: mma.m16n8k8 with ldmatrix instead of the emulated mma.m8n8k4. So does
// the content of the INT8 / FP8 stages. The V stage always holds the stored bytes
// (INT8 biased by 128), and a warp converts its ldmatrix fragments to FP16 where
// it consumes them, which halves the stores and the shared-memory traffic of the
// stage. The K stage holds bytes only when a single warp consumes each K byte
// (one row tile). With more row tiles two row groups read the same keys, so the
// K tile is converted once, before the store, and the stage holds FP16.
//   S^T = K . Q^T:     M = 16 keys, N = 8 queries, k = head dim. The warp split
//                      is unchanged: row group x 16-key half x 128-dim half.
//   O^T += V^T . P^T:  M = 16 head dims, N = 8 queries, k = 8 keys; every warp
//                      owns 32 head dims of all rows.
// One m16n8k8 step does the work of the four m8n8k4 batches of one Volta step,
// so the number of mma instructions in PTX is the same; the Q fragments are no
// longer held twice and the in-warp reduction of S is gone. Q reaches the registers
// through shared memory (ldmatrix, word loads for a byte K stage) instead of
// 4-byte loads from global memory.
//
// Shared memory swizzles (the loop accesses are bank-conflict free):
//   K / V stage: 16-byte unit u of a token at u ^ (token & 7) ^ (u >> 3 & 1)
//                (16-byte stores of one token, ldmatrix over eight tokens); a
//                unit is 8 head dims of an FP16 stage, 16 of a byte stage.
//   scores:      float of (row, token) at pack(token) ^ ((row >> 1 & 3) << 3),
//                pack = hm_scale_pack_idx, so the softmax reads float4.
//   P:           as in the Volta kernels; eight keys of a row are contiguous.

#include <type_traits>

#include "../common/func_attr_once.hpp"
#include "../common/ldmatrix_sm75.cuh"
#include "../common/mma_sm75.cuh"
#include "paged_attn_2cta_common.cuh"
#include "paged_attn_decode_2cta_sm75.h"

namespace onecat::sm75 {
namespace {

using namespace onecat::paged_attn_hm_detail;

// Position of the 16-byte unit u of a token within the token's stage row.
__device__ __forceinline__ int32_t kv_unit(int32_t tok, int32_t u) {
  return u ^ (tok & 7) ^ ((u >> 3) & 1);
}

// 16-byte units of a token's stage row: 256 head dims of stored bytes or FP16.
template <bool kByteStage>
constexpr int32_t kTokenUnits = kByteStage ? 16 : 32;

// Bytes lo and hi (0 .. 3) of a word of stage bytes as FP16x2, FP8 / 256.
template <OnecatKvCodec kCodec>
__device__ __forceinline__ uint32_t stage_bytes_to_half2(uint32_t w, uint32_t lo,
                                                         uint32_t hi) {
  if constexpr (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) {
    return hm_i8_biased_u8x2_to_half2(w, 0x4040u | (hi << 8) | lo);
  } else {
    // Each half gets its byte and, above it, eight copies of the byte's sign
    // (selector bit 3). The shift then puts exponent and mantissa at bit 7 and
    // the sign at bit 15.
    const uint32_t sel = 0x8080u | (hi << 12) | (hi << 8) | (lo << 4) | lo;
    uint32_t x;
    asm("prmt.b32 %0, %1, 0, %2;" : "=r"(x) : "r"(w), "r"(sel));
    return (x << 7) & 0xBF80BF80u;
  }
}

// E4M3 NaN bytes (0x7F, 0xFF) of a word as zero, the value the KV codec gives
// them.
__device__ __forceinline__ uint32_t e4m3x4_zero_nan(uint32_t w) {
  const uint32_t nan = ((w & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u;
  return w & ~((nan << 1) - (nan >> 7));
}

// Stored bytes as stage_bytes_to_half2 takes them: INT8 biased by 128, FP8
// without NaN.
__device__ __forceinline__ void to_stage_bytes(
    HmByteKvBuf<ONECAT_KV_INT8_PER_TOKEN_HEAD>& buf) {
  constexpr uint32_t kBias = 0x80808080u;
  for (uint4* v : {&buf.r0, &buf.r1}) {
    *v = make_uint4(v->x ^ kBias, v->y ^ kBias, v->z ^ kBias, v->w ^ kBias);
  }
}

__device__ __forceinline__ void to_stage_bytes(
    HmByteKvBuf<ONECAT_KV_FP8_E4M3>& buf) {
  // Adding one to every byte flips the top bit of the lowest NaN byte of a
  // word, and of no byte if the word has none.
  uint32_t flips = 0u;
  for (const uint4* v : {&buf.r0, &buf.r1}) {
    flips |= (v->x + 0x01010101u) ^ v->x;
    flips |= (v->y + 0x01010101u) ^ v->y;
    flips |= (v->z + 0x01010101u) ^ v->z;
    flips |= (v->w + 0x01010101u) ^ v->w;
  }
  if ((flips & 0x80808080u) != 0u) {
    for (uint4* v : {&buf.r0, &buf.r1}) {
      *v = make_uint4(e4m3x4_zero_nan(v->x), e4m3x4_zero_nan(v->y),
                      e4m3x4_zero_nan(v->z), e4m3x4_zero_nan(v->w));
    }
  }
}

__device__ __forceinline__ void store_kv_stage(const HmFp16KvBuf& buf,
                                               __half* stage, int32_t tok,
                                               int32_t ld_sub) {
  uint4* row = reinterpret_cast<uint4*>(stage) + tok * kTokenUnits<false>;
  row[kv_unit(tok, ld_sub)] = buf.r0;
  row[kv_unit(tok, 8 + ld_sub)] = buf.r1;
  row[kv_unit(tok, 16 + ld_sub)] = buf.r2;
  row[kv_unit(tok, 24 + ld_sub)] = buf.r3;
}

template <OnecatKvCodec kCodec>
__device__ __forceinline__ void store_kv_stage(HmByteKvBuf<kCodec> buf,
                                               __half* stage, int32_t tok,
                                               int32_t ld_sub) {
  to_stage_bytes(buf);
  uint4* row = reinterpret_cast<uint4*>(stage) + tok * kTokenUnits<true>;
  row[kv_unit(tok, ld_sub)] = buf.r0;
  row[kv_unit(tok, 8 + ld_sub)] = buf.r1;
}

// Eight stage bytes as FP16.
template <OnecatKvCodec kCodec>
__device__ __forceinline__ uint4 stage_bytes_to_half8(uint32_t w0, uint32_t w1) {
  return make_uint4(stage_bytes_to_half2<kCodec>(w0, 0, 1),
                    stage_bytes_to_half2<kCodec>(w0, 2, 3),
                    stage_bytes_to_half2<kCodec>(w1, 0, 1),
                    stage_bytes_to_half2<kCodec>(w1, 2, 3));
}

// The same stored bytes, converted to an FP16 stage.
template <OnecatKvCodec kCodec>
__device__ __forceinline__ void store_kv_stage_fp16(HmByteKvBuf<kCodec> buf,
                                                    __half* stage, int32_t tok,
                                                    int32_t ld_sub) {
  to_stage_bytes(buf);
  uint4* row = reinterpret_cast<uint4*>(stage) + tok * kTokenUnits<false>;
  const int32_t c8 = ld_sub << 1;
  row[kv_unit(tok, c8)] = stage_bytes_to_half8<kCodec>(buf.r0.x, buf.r0.y);
  row[kv_unit(tok, c8 + 1)] = stage_bytes_to_half8<kCodec>(buf.r0.z, buf.r0.w);
  row[kv_unit(tok, 16 + c8)] = stage_bytes_to_half8<kCodec>(buf.r1.x, buf.r1.y);
  row[kv_unit(tok, 16 + c8 + 1)] =
      stage_bytes_to_half8<kCodec>(buf.r1.z, buf.r1.w);
}

// Eight consecutive FP16 values of Q for any alignment of Q.
__device__ __forceinline__ uint4 load_q_u4(const __half* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
    return __ldg(reinterpret_cast<const uint4*>(p));
  }
  const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
  uint32_t w[4];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    w[i] = static_cast<uint32_t>(__ldg(p16 + 2 * i)) |
           (static_cast<uint32_t>(__ldg(p16 + 2 * i + 1)) << 16);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

// The eight warps of the QK product: row groups x 16-key halves x head dim
// parts. One block of eight rows has one row group and four head dim parts.
template <int kRowTiles>
constexpr int32_t kRowGroups = (kRowTiles == 1) ? 1 : 2;
template <int kRowTiles>
constexpr int32_t kDimParts = (kRowTiles == 1) ? 4 : 2;

// Byte stages: V always, K only when one row group reads each K byte.
template <OnecatKvCodec kCodec>
constexpr bool kByteV = kCodec != ONECAT_KV_FP16;
template <int kRowTiles, OnecatKvCodec kCodec>
constexpr bool kByteK = kByteV<kCodec> && kRowGroups<kRowTiles> == 1;

template <int kRowTiles, OnecatKvCodec kCodec>
constexpr int32_t kCtasPerSm =
    paged_gqa_decode_2cta_ctas_per_sm(kRowTiles, kByteV<kCodec>);

// The split rule on 72 SMs: CTAs per split, query rows, query tiles per KV head,
// row tiles, byte codec, keys, most splits.
constexpr int32_t splits_on_72_sms(int64_t ctas, int64_t rows, int32_t q_tiles,
                                   int32_t row_tiles, bool byte_kv,
                                   int32_t kv_len, int32_t max_splits) {
  return paged_gqa_decode_2cta_splits(ctas, rows, q_tiles, row_tiles, byte_kv,
                                      kv_len, max_splits, 72);
}
// One CTA takes the whole card, a full wave stays unsplit.
static_assert(splits_on_72_sms(1, 8, 1, 1, true, 32768, 240) == 72);
static_assert(splits_on_72_sms(72, 1152, 1, 2, false, 32768, 240) == 1);
static_assert(splits_on_72_sms(144, 1152, 1, 1, true, 8192, 240) == 1);
// A quarter of a wave over 256 keys (16 FP16 sequences of 4 rows) stays
// unsplit: the combine step costs more than the splits save.
static_assert(splits_on_72_sms(16, 64, 1, 1, false, 256, 8) == 1);
// Half a wave: splits, if the KV is long enough to pay for the combine step.
static_assert(splits_on_72_sms(30, 960, 1, 4, false, 1024, 240) == 1);
static_assert(splits_on_72_sms(30, 960, 1, 4, false, 8192, 240) == 2);
static_assert(splits_on_72_sms(18, 864, 1, 6, true, 1024, 240) == 4);
// A second wave that is nearly empty: splits fill it.
static_assert(splits_on_72_sms(80, 2560, 1, 4, true, 8192, 240) == 5);
static_assert(splits_on_72_sms(80, 640, 1, 1, false, 8192, 240) == 5);
static_assert(splits_on_72_sms(80, 480, 1, 1, false, 1024, 240) == 4);
static_assert(splits_on_72_sms(160, 1920, 1, 2, true, 1024, 240) == 1);
// Two CTAs of a KV head read its keys once.
static_assert(splits_on_72_sms(40, 1280, 2, 4, false, 8192, 240) == 5);
// Few splits: the count that fills the SMs, also where the memory limits a wave.
static_assert(splits_on_72_sms(18, 576, 1, 4, false, 8192, 240) == 4);
static_assert(splits_on_72_sms(20, 640, 1, 4, false, 8192, 240) == 3);
// The workspace and the KV length bound the count.
static_assert(splits_on_72_sms(80, 2560, 1, 4, true, 8192, 2) == 2);
// A sliding window of 1500 keys is 47 tiles: 24 splits read two each, as 36 do.
static_assert(paged_gqa_decode_2cta_keys(32768, 1500, 1) == 1500);
static_assert(paged_gqa_decode_2cta_keys(32768, 0, 8) == 32768);
static_assert(paged_gqa_decode_2cta_keys(1024, 1500, 4) == 1024);
static_assert(paged_gqa_decode_2cta_keys(8192, 512, 8) == 519);
static_assert(paged_gqa_decode_2cta_window_splits(36, 1500, 32768) == 24);
static_assert(paged_gqa_decode_2cta_window_splits(72, 512, 8192) == 16);
static_assert(paged_gqa_decode_2cta_window_splits(3, 1500, 32768) == 3);
static_assert(paged_gqa_decode_2cta_window_splits(72, 32768, 32768) == 72);
// An FP16 CTA past the last full wave: two splits, not one.
static_assert(splits_on_72_sms(104, 520, 1, 1, false, 53298, 240) == 2);

// Shared memory of a CTA: the layout of HmRt4QRegSmem / HmRt6QRegSmem for any
// number of row tiles. Where two CTAs share an SM, a byte stage takes the size
// of its 32 x 256 bytes, otherwise that of an FP16 stage.
template <int kRowTiles, OnecatKvCodec kCodec>
struct QRegSmem {
  static constexpr int32_t kRows = kRowTiles * 8;
  static constexpr bool kCompact = kCtasPerSm<kRowTiles, kCodec> > 1;
  static constexpr int32_t kHalfsK =
      (kCompact && kByteK<kRowTiles, kCodec>) ? 4096 : 8192;
  static constexpr int32_t kHalfsV =
      (kCompact && kByteV<kCodec>) ? 4096 : 8192;
  union {
    struct {
      alignas(16) __half k[kHalfsK];
      alignas(16) __half v[kHalfsV];
      alignas(16) float scores[kDimParts<kRowTiles> * kRows * 32];
      alignas(16) __half p[kRows * 32];
    } loop;
    struct {
      alignas(16) __half k[kHalfsK];      // K of the first tile
      alignas(16) __half q[kRows * 256];  // until the fragments are loaded
    } first;
    alignas(16) __half out_buf[kRows * 256];  // epilogue only
  } u;
  alignas(16) float row_max[kRows];
  alignas(16) float row_sum[kRows];
  alignas(16) float row_scale[kRows];
  alignas(16) int64_t q_row[kRows];
  alignas(16) int32_t q_lo[kRows];
  alignas(16) int32_t q_hi[kRows];
  alignas(16) int64_t next_sh[32];
  HmScaleSmem sc;
  alignas(16) uint8_t valid[2][32];
  alignas(8) uint8_t p_nz_w[8];
  uint8_t tile_ok[2];
};

// kRowTiles 1, 2, 4 or 6 blocks of eight query rows. kOneTile is for calls
// whose splits read one tile each: it has no second K stage and loads nothing
// ahead. A split that holds more tiles all the same (a sequence of up to 256
// keys is one split, however many the call has) reads them one by one.
template <int kRowTiles, OnecatKvCodec kCodec, bool kBlk16Aligned,
          bool kOneTile = false>
__global__ __launch_bounds__(256, (kCtasPerSm<kRowTiles, kCodec>)) void
paged_gqa_decode_2cta_qreg_sm75_kernel(
    PagedGqaDecode2ctaArgs a, const __half* __restrict__ gate,
    int32_t block_size_shift) {
  static_assert(kRowTiles == 1 || kRowTiles == 2 || kRowTiles == 4 ||
                kRowTiles == 6);
  constexpr bool kHasScales = (kCodec != ONECAT_KV_FP16);
  constexpr int32_t kRows = kRowTiles * 8;
  constexpr int32_t kParts = kDimParts<kRowTiles>;
  constexpr int32_t kSteps = 32 / kParts;  // 8-dim steps of a QK warp
  constexpr bool kByteStageV = kByteV<kCodec>;
  constexpr bool kByteStageK = kByteK<kRowTiles, kCodec>;
  // 8-dim steps in one 16-byte unit of the K stage.
  constexpr int32_t kUnitSteps = kByteStageK ? 2 : 1;
  constexpr int32_t kWarpTiles =
      kRowTiles / kRowGroups<kRowTiles>;        // row tiles of a QK warp
  constexpr int32_t kScoreStride = kRows * 32;  // floats per head dim part
  using KvBuf = std::conditional_t<kCodec == ONECAT_KV_FP16, HmFp16KvBuf,
                                   HmByteKvBuf<kCodec>>;
  using Smem = QRegSmem<kRowTiles, kCodec>;
  static_assert(sizeof(Smem) * kCtasPerSm<kRowTiles, kCodec> <= 64u * 1024u,
                "shared memory of an SM");
  extern __shared__ uint4 smem_raw[];
  auto& smem = *reinterpret_cast<Smem*>(smem_raw);
  const int32_t num_kv_heads = a.num_kv_heads;
  const int32_t num_splits = a.num_splits;
  const int32_t kv_tile_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t seq_kv = kv_tile_idx / a.num_q_tiles;
  const int32_t seq = seq_kv / num_kv_heads;
  const int32_t kv_head = seq_kv - seq * num_kv_heads;
  const int32_t q_tile_base = (kv_tile_idx - seq_kv * a.num_q_tiles) * kRows;
  const int32_t split_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const int32_t kv_len = __ldg(a.seq_lens + seq);
  const int32_t q_start = __ldg(a.query_start_loc + seq);
  const int32_t q_len = __ldg(a.query_start_loc + seq + 1) - q_start;
  const int32_t gqa_ratio = a.num_q_heads / num_kv_heads;
  const int32_t num_group_queries = q_len * gqa_ratio;
  if (q_tile_base >= num_group_queries) return;

  int32_t total_kv = 0, active_splits = 0, sp_kv_begin = 0, sp_kv_end = 0,
          q_hi_min = 0;
  // A one-tile CTA with aligned tiles starts its first split at the multiple of
  // kOneTileKeyAlign at or before the window. Splits and tiles are counted as
  // for a window that many keys less one wider, which covers that range and
  // which the combine step is given.
  constexpr int32_t kKeyAlign =
      (kOneTile && kBlk16Aligned) ? kOneTileKeyAlign : 1;
  hm_compute_split_range(kv_len, q_len, q_tile_base, kRows, num_group_queries,
                         gqa_ratio, a.sliding_window + kKeyAlign - 1,
                         a.is_causal, num_splits, split_idx, total_kv,
                         active_splits, sp_kv_begin, sp_kv_end, q_hi_min);
  // Such a CTA serves one token: its window starts at `window_lo`.
  int32_t window_lo = 0;
  if constexpr (kKeyAlign > 1) {
    window_lo = max(0, kv_len - a.sliding_window);
    hm_split_tiles(window_lo & -kKeyAlign, kv_len, active_splits, split_idx,
                   sp_kv_begin, sp_kv_end);
  }
  if (split_idx >= active_splits) {
    if (num_splits == 1 && total_kv == 0) {
      if (tid < kRows) {
        const int32_t gq = q_tile_base + tid;
        if (gq < num_group_queries) {
          const int32_t qi = gq / gqa_ratio;
          smem.q_row[tid] = static_cast<int64_t>(q_start + qi) * a.num_q_heads +
                            kv_head * gqa_ratio + (gq - qi * gqa_ratio);
        } else {
          smem.q_row[tid] = -1;
        }
      }
      __syncthreads();
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      for (int32_t idx = tid; idx < kRows * 32; idx += 256) {
        const int64_t qr = smem.q_row[idx >> 5];
        if (qr >= 0) {
          hm_store_u4_safe(a.output + qr * 256 + ((idx & 31) << 3), z4);
        }
      }
    }
    return;
  }

  const int32_t prefix_len = kv_len - q_len;
  if (tid < kRows) {
    const int32_t gq = q_tile_base + tid;
    smem.row_max[tid] = -FLT_MAX;
    smem.row_sum[tid] = 0.0f;
    smem.row_scale[tid] = 1.0f;
    if (gq < num_group_queries) {
      const int32_t qi = gq / gqa_ratio;
      const int32_t q_pos = prefix_len + qi;
      smem.q_row[tid] = static_cast<int64_t>(q_start + qi) * a.num_q_heads +
                        kv_head * gqa_ratio + (gq - qi * gqa_ratio);
      smem.q_lo[tid] =
          (a.sliding_window > 0) ? max(0, q_pos - a.sliding_window + 1) : 0;
      smem.q_hi[tid] = a.is_causal
                           ? min(kv_len, q_pos + 1)
                           : ((a.sliding_window > 0)
                                  ? min(kv_len, q_pos + a.sliding_window)
                                  : kv_len);
    } else {
      smem.q_row[tid] = -1;
      smem.q_lo[tid] = 0;
      smem.q_hi[tid] = 0;
    }
  }
  __syncthreads();

  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_log2 = a.softmax_scale * kLog2E;
  const int32_t g = lane >> 2;          // row group of the fragments
  const int32_t t = lane & 3;           // position within the group
  const int32_t lm = lane & 7;          // row this lane addresses in ldmatrix
  const int32_t lmi = lane >> 3;        // matrix this lane addresses
  const int32_t ld_tok = tid >> 3;
  const int32_t ld_sub = tid & 7;
  const int32_t* seq_blocks =
      a.block_table + static_cast<int64_t>(seq) * a.max_blocks_per_seq;

  const int32_t rg = warp / (2 * kParts);    // row group of the QK product
  const int32_t nh = (warp / kParts) & 1;    // 16-key half
  const int32_t dw = warp & (kParts - 1);    // head dim part
  const int32_t c8_base = dw * kSteps;

  // Q^T fragments of the QK product, [row tile][8-dim step]. An FP16 K stage
  // gives step s the head dims 8 (c8_base + s) + 2 t, + 1. A 32-bit ldmatrix
  // element of a byte K stage holds the head dims 4 t .. 4 t + 3 of a 16-dim
  // unit, so there the pair of step s is 4 t + 2 (s & 1), + 1 of the unit.
  uint32_t q_frag[kWarpTiles][kSteps];

  constexpr int32_t kSoftmaxRounds = (kRowTiles == 6) ? 2 : 1;
  float r_max[kSoftmaxRounds], r_sum[kSoftmaxRounds];
#pragma unroll
  for (int32_t it = 0; it < kSoftmaxRounds; ++it) {
    r_max[it] = -FLT_MAX;
    r_sum[it] = 0.0f;
  }
  // O^T, [row tile][16-dim block][fragment]: element c of row tile * 8 + 2 t +
  // (c & 1) is head dim warp * 32 + block * 16 + (c >> 1) * 8 + g after an FP16
  // V stage, and warp * 32 + block * 16 + 2 g + (c >> 1) after a byte V stage.
  float o[kRowTiles][2][4];
#pragma unroll
  for (int32_t rt = 0; rt < kRowTiles; ++rt) {
#pragma unroll
    for (int32_t c = 0; c < 8; ++c) o[rt][c >> 2][c & 3] = 0.0f;
  }

  auto run_qkt = [&]() {
    const int32_t tok = (nh << 4) + ((lmi & 1) << 3) + lm;
    const uint4* k_row =
        reinterpret_cast<const uint4*>(smem.u.loop.k) +
        tok * kTokenUnits<kByteStageK>;
    float s[kWarpTiles][4];
#pragma unroll
    for (int32_t i = 0; i < kWarpTiles; ++i) {
#pragma unroll
      for (int32_t c = 0; c < 4; ++c) s[i][c] = 0.0f;
    }
    // One ldmatrix.x4 (two units) holds the A operands of this many steps.
    constexpr int32_t kLoadSteps = 2 * kUnitSteps;
#pragma unroll
    for (int32_t j = 0; j < kSteps; j += kLoadSteps) {
      uint32_t k[4];
      ldmatrix_x4(
          k, k_row + kv_unit(tok, (c8_base + j) / kUnitSteps + (lmi >> 1)));
#pragma unroll
      for (int32_t h = 0; h < kLoadSteps; ++h) {
        uint32_t a0, a1;  // the 16 keys' two halves of this step
        if constexpr (kByteStageK) {
          const uint32_t lo = 2 * (h & 1);
          a0 = stage_bytes_to_half2<kCodec>(k[h & 2], lo, lo + 1);
          a1 = stage_bytes_to_half2<kCodec>(k[(h & 2) + 1], lo, lo + 1);
        } else {
          a0 = k[2 * h];
          a1 = k[2 * h + 1];
        }
#pragma unroll
        for (int32_t i = 0; i < kWarpTiles; ++i) {
          mma_m16n8k8_f16_f32(s[i], a0, a1, q_frag[i][j + h]);
        }
      }
    }
    const int32_t col = hm_scale_pack_idx((nh << 4) + g) ^ (t << 3);
#pragma unroll
    for (int32_t i = 0; i < kWarpTiles; ++i) {
      const int32_t row = (rg * kWarpTiles + i) * 8 + 2 * t;
      float* dst = smem.u.loop.scores + dw * kScoreStride + row * 32;
      dst[col] = s[i][0];
      dst[32 + col] = s[i][1];
      dst[col ^ 8] = s[i][2];
      dst[32 + (col ^ 8)] = s[i][3];
    }
  };

  auto softmax_4 = [&](int32_t sm_w, int32_t kv_tile, int32_t cur, float& rm,
                       float& rs) -> bool {
    const int32_t sm_row = (sm_w << 2) | (lane >> 3);
    const int32_t sm_sub = lane & 7;
    const int32_t sm_c0 = ((sm_sub >> 1) << 3) | ((sm_sub & 1) << 1);
    const float4* src = reinterpret_cast<const float4*>(smem.u.loop.scores) +
                        sm_row * 8 + (sm_sub ^ (sm_row & 6));
    float4 d4 = src[0];
#pragma unroll
    for (int32_t part = 1; part < kParts; ++part) {
      const float4 d = src[part * (kScoreStride / 4)];
      d4.x += d.x;
      d4.y += d.y;
      d4.z += d.z;
      d4.w += d.w;
    }
    const float4 ks =
        kHasScales
            ? reinterpret_cast<const float4*>(smem.sc.k_scales[cur])[sm_sub]
            : make_float4(scale_log2, scale_log2, scale_log2, scale_log2);
    const float4 vs =
        kHasScales
            ? reinterpret_cast<const float4*>(smem.sc.v_scales[cur])[sm_sub]
            : ks;
    const bool tile_interior = (kBlk16Aligned || a.sliding_window <= 0) &&
                               (smem.tile_ok[cur] != 0u) &&
                               (kv_tile + 32 <= q_hi_min);
    return hm_softmax_4rows<kBlk16Aligned, kHasScales>(
        d4, ks, vs, tile_interior, smem.q_row[sm_row] >= 0, kv_tile, sm_c0,
        smem.q_lo[sm_row], smem.q_hi[sm_row], smem.valid[cur], sm_sub, rm, rs,
        smem.u.loop.p + sm_row * 32 + ((sm_sub ^ (sm_row & 6)) << 2),
        &smem.row_scale[sm_row]);
  };

  auto run_softmax = [&](int32_t kv_tile, int32_t cur) {
    bool nz = false;
#pragma unroll
    for (int32_t it = 0; it < kSoftmaxRounds; ++it) {
      if (it * 8 + warp < kRowTiles * 2) {
        const bool nz_it =
            softmax_4(it * 8 + warp, kv_tile, cur, r_max[it], r_sum[it]);
        nz = nz || nz_it;
      }
    }
    if (lane == 0) smem.p_nz_w[warp] = nz ? 1u : 0u;
  };

  auto run_pv = [&]() {
#pragma unroll
    for (int32_t rt = 0; rt < kRowTiles; ++rt) {
      const float s0 = smem.row_scale[rt * 8 + 2 * t];
      const float s1 = smem.row_scale[rt * 8 + 2 * t + 1];
      if (s0 != 1.0f || s1 != 1.0f) {
#pragma unroll
        for (int32_t c = 0; c < 8; ++c) {
          o[rt][c >> 2][c & 3] *= (c & 1) ? s1 : s0;
        }
      }
    }
    if (*reinterpret_cast<const uint64_t*>(smem.p_nz_w) == 0ULL) return;
    const uint4* v_stage = reinterpret_cast<const uint4*>(smem.u.loop.v);
    const uint4* p_u4 = reinterpret_cast<const uint4*>(smem.u.loop.p);
    // The two units of this warp's 32 head dims that this lane addresses.
    const int32_t v_unit =
        kByteStageV ? warp * 2 + (lmi & 1) : warp * 4 + lmi;
    const int32_t p_sw = (lm >> 1) & 3;
    // One 8-key step: x is the A operand pair of the first 16 head dims, y of
    // the second.
    auto pv_step = [&](int32_t k8, uint32_t x0, uint32_t x1, uint32_t y0,
                       uint32_t y1) {
      // P^T fragments of up to four row tiles per ldmatrix.
#pragma unroll
      for (int32_t rt0 = 0; rt0 < kRowTiles; rt0 += 4) {
        constexpr int32_t kLast = (kRowTiles - 1) % 4 + 1;
        const int32_t count = (rt0 + 4 <= kRowTiles) ? 4 : kLast;
        const uint4* p_row =
            p_u4 + ((rt0 * 8 + (lmi % count) * 8 + lm) << 2) + (k8 ^ p_sw);
        uint32_t p[4];
        if (count > 2) {
          ldmatrix_x4(p, p_row);
        } else {
          uint32_t p2[2];
          ldmatrix_x2(p2, p_row);
          p[0] = p2[0];
          p[1] = p2[1];
        }
#pragma unroll
        for (int32_t rt = 0; rt < count; ++rt) {
          mma_m16n8k8_f16_f32(o[rt0 + rt][0], x0, x1, p[rt]);
        }
#pragma unroll
        for (int32_t rt = 0; rt < count; ++rt) {
          mma_m16n8k8_f16_f32(o[rt0 + rt][1], y0, y1, p[rt]);
        }
      }
    };
    // One ldmatrix.x4.trans holds the A operands of this many 8-key steps.
    constexpr int32_t kLoadKeys = kByteStageV ? 2 : 1;
#pragma unroll
    for (int32_t k8 = 0; k8 < 4; k8 += kLoadKeys) {
      const int32_t tok = ((k8 + (kByteStageV ? lmi >> 1 : 0)) << 3) + lm;
      uint32_t v[4];
      ldmatrix_x4_trans(
          v, v_stage + tok * kTokenUnits<kByteStageV> + kv_unit(tok, v_unit));
      if constexpr (kByteStageV) {
#pragma unroll
        for (int32_t e = 0; e < 2; ++e) {
          pv_step(k8 + e, stage_bytes_to_half2<kCodec>(v[2 * e], 0, 2),
                  stage_bytes_to_half2<kCodec>(v[2 * e], 1, 3),
                  stage_bytes_to_half2<kCodec>(v[2 * e + 1], 0, 2),
                  stage_bytes_to_half2<kCodec>(v[2 * e + 1], 1, 3));
        }
      } else {
        pv_step(k8, v[0], v[1], v[2], v[3]);
      }
    }
  };

  auto load_q_frag = [&]() {
    const uint4* q_u4 = reinterpret_cast<const uint4*>(smem.u.first.q);
#pragma unroll
    for (int32_t i = 0; i < kWarpTiles; ++i) {
      if constexpr (kByteStageK) {
        // The head dim pairs of a byte stage straddle the 8-dim units that
        // ldmatrix delivers: load them as words.
        const int32_t row = (rg * kWarpTiles + i) * 8 + g;
#pragma unroll
        for (int32_t s = 0; s < kSteps; ++s) {
          const int32_t d = 8 * (c8_base + (s & ~1)) + 4 * t + 2 * (s & 1);
          q_frag[i][s] = *reinterpret_cast<const uint32_t*>(
              smem.u.first.q + row * 256 + kv_unit(row, d >> 3) * 8 + (d & 7));
        }
      } else {
        const int32_t row = (rg * kWarpTiles + i) * 8 + lm;
#pragma unroll
        for (int32_t j = 0; j < kSteps; j += 4) {
          uint32_t f[4];
          ldmatrix_x4(f, q_u4 + row * 32 + kv_unit(row, c8_base + j + lmi));
#pragma unroll
          for (int32_t m = 0; m < 4; ++m) q_frag[i][j + m] = f[m];
        }
      }
    }
  };

  auto resolve = [&](int32_t tile_base, int32_t slot, bool store_next_sh,
                     bool& valid, int64_t& sh, float& ks, float& vs,
                     bool& deferred) {
    hm_resolve_tile_issue<kCodec, kBlk16Aligned>(
        smem, seq_blocks, a.k_scales, a.v_scales, a.max_blocks_per_seq,
        num_kv_heads, kv_head, a.block_size, block_size_shift, a.softmax_scale,
        sp_kv_end, tid, lane, tile_base, slot, store_next_sh, valid, sh, ks, vs,
        deferred);
    if constexpr (kKeyAlign > 1) {
      // Keys of the first tile in front of the window are not read and are not
      // valid, and the softmax takes no shortcut over that tile.
      const int32_t ahead = window_lo - tile_base;
      if (ahead > 0) {
        valid = valid && ld_tok >= ahead;
        if (tid < ahead) smem.valid[slot][tid] = 0u;
        if (tid == 0) smem.tile_ok[slot] = 0u;
      }
    }
  };
  auto commit = [&](int32_t slot, float ks, float vs, bool deferred) {
    hm_commit_scales<kCodec, kBlk16Aligned>(smem, a.softmax_scale, tid, slot,
                                            ks, vs, deferred);
  };

  auto store_k = [&](const KvBuf& buf) {
    if constexpr (kByteStageV && !kByteStageK) {
      store_kv_stage_fp16(buf, smem.u.loop.k, ld_tok, ld_sub);
    } else {
      store_kv_stage(buf, smem.u.loop.k, ld_tok, ld_sub);
    }
  };

  if (sp_kv_begin < sp_kv_end) {
    KvBuf v_buf, nk_buf;
    {
      // Q goes through shared memory: one coalesced load per split, where
      // loading the fragments directly takes eight lines per warp and step.
      uint4 q_buf[kRowTiles];
#pragma unroll
      for (int32_t rt = 0; rt < kRowTiles; ++rt) {
        const int64_t qr = smem.q_row[rt * 8 + warp];
        q_buf[rt] = (qr >= 0) ? load_q_u4(a.q + qr * 256 + (lane << 3))
                              : make_uint4(0u, 0u, 0u, 0u);
      }
      bool v0 = false, def0 = false;
      int64_t sh0 = 0;
      float ks0 = 0.0f, vs0 = 0.0f;
      resolve(sp_kv_begin, 0, false, v0, sh0, ks0, vs0, def0);
      KvBuf k0_buf;
      k0_buf.load(a.k_cache, sh0 << 8, ld_sub, v0);
      v_buf.load(a.v_cache, sh0 << 8, ld_sub, v0);
      store_k(k0_buf);
      commit(0, ks0, vs0, def0);
      uint4* q_u4 = reinterpret_cast<uint4*>(smem.u.first.q);
#pragma unroll
      for (int32_t rt = 0; rt < kRowTiles; ++rt) {
        q_u4[(rt * 8 + warp) * 32 + kv_unit(warp, lane)] = q_buf[rt];
      }
    }
    __syncthreads();
    load_q_frag();
    // Q of more than 32 rows reaches into the scores the QK product writes.
    if (sizeof(smem.u.first) > sizeof(smem.u.loop.k) + sizeof(smem.u.loop.v)) {
      __syncthreads();
    }
    float ks1 = 0.0f, vs1 = 0.0f;
    bool def1 = false;
    if (!kOneTile && sp_kv_begin + 32 < sp_kv_end) {
      bool v1 = false;
      int64_t sh1 = 0;
      resolve(sp_kv_begin + 32, 1, true, v1, sh1, ks1, vs1, def1);
      nk_buf.load(a.k_cache, sh1 << 8, ld_sub, v1);
    }
    run_qkt();
    if (!kOneTile && sp_kv_begin + 32 < sp_kv_end) commit(1, ks1, vs1, def1);
    __syncthreads();

    int32_t cur = 0;
    for (int32_t kv_tile = sp_kv_begin; kv_tile < sp_kv_end; kv_tile += 32) {
      const int32_t next_tile = kv_tile + 32;
      const int32_t nxt = cur ^ 1;
      store_kv_stage(v_buf, smem.u.loop.v, ld_tok, ld_sub);
      if (!kOneTile && next_tile < sp_kv_end) {
        store_k(nk_buf);
        v_buf.load(a.v_cache, smem.next_sh[ld_tok] << 8, ld_sub,
                   smem.valid[nxt][ld_tok] != 0u);
      }
      run_softmax(kv_tile, cur);
      __syncthreads();

      float ks2 = 0.0f, vs2 = 0.0f;
      bool def2 = false;
      if (!kOneTile && next_tile + 32 < sp_kv_end) {
        bool v2 = false;
        int64_t sh2 = 0;
        resolve(next_tile + 32, cur, true, v2, sh2, ks2, vs2, def2);
        nk_buf.load(a.k_cache, sh2 << 8, ld_sub, v2);
      }
      run_pv();
      if constexpr (kOneTile) {
        if (next_tile >= sp_kv_end) break;
        bool v = false, def = false;
        int64_t sh = 0;
        float ks = 0.0f, vs = 0.0f;
        resolve(next_tile, nxt, false, v, sh, ks, vs, def);
        nk_buf.load(a.k_cache, sh << 8, ld_sub, v);
        v_buf.load(a.v_cache, sh << 8, ld_sub, v);
        store_k(nk_buf);
        commit(nxt, ks, vs, def);
        __syncthreads();
        run_qkt();
        __syncthreads();
        cur = nxt;
      } else if (next_tile < sp_kv_end) {
        run_qkt();
        if (next_tile + 32 < sp_kv_end) commit(cur, ks2, vs2, def2);
        __syncthreads();
        cur = nxt;
      }
    }
  }

  if ((lane & 7) == 0) {
#pragma unroll
    for (int32_t it = 0; it < kSoftmaxRounds; ++it) {
      const int32_t sm_row = it * 32 + ((warp << 2) | (lane >> 3));
      if (sm_row < kRows) {
        smem.row_max[sm_row] = r_max[it];
        smem.row_sum[sm_row] = r_sum[it];
      }
    }
  }
  __syncthreads();

  constexpr float kVDiv =
      (kCodec == ONECAT_KV_INT8_PER_TOKEN_HEAD) ? 128.0f : 1.0f;
#pragma unroll
  for (int32_t rt = 0; rt < kRowTiles; ++rt) {
    const int32_t row = rt * 8 + 2 * t;
    const float l0 = smem.row_sum[row], l1 = smem.row_sum[row + 1];
    const float inv0 = (l0 > 0.0f) ? (1.0f / (l0 * kVDiv)) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / (l1 * kVDiv)) : 0.0f;
#pragma unroll
    for (int32_t c = 0; c < 8; ++c) {
      const int32_t dim = kByteStageV
                              ? (c >> 2) * 16 + 2 * g + ((c >> 1) & 1)
                              : (c >> 1) * 8 + g;
      smem.u.out_buf[(row + (c & 1)) * 256 + warp * 32 + dim] =
          __float2half_rn(o[rt][c >> 2][c & 3] * ((c & 1) ? inv1 : inv0));
    }
  }
  if (num_splits > 1 && tid < kRows) {
    const int64_t qr = smem.q_row[tid];
    if (qr >= 0) {
      constexpr float kLn2 = 0.69314718055994530942f;
      const float l = smem.row_sum[tid], m = smem.row_max[tid];
      a.partial_lse[qr * num_splits + split_idx] =
          (l > 0.0f) ? ((m + __log2f(l)) * kLn2) : -FLT_MAX;
    }
  }
  __syncthreads();
  for (int32_t idx = tid; idx < kRows * 32; idx += 256) {
    const int32_t r = idx >> 5, c8 = idx & 31;
    const int64_t qr = smem.q_row[r];
    if (qr >= 0) {
      __half* dst =
          (num_splits == 1)
              ? (a.output + qr * 256 + (c8 << 3))
              : (a.partial_o + (qr * num_splits + split_idx) * 256 + (c8 << 3));
      uint4 val = *reinterpret_cast<const uint4*>(smem.u.out_buf + r * 256 +
                                                  (c8 << 3));
      if (num_splits == 1 && gate != nullptr) {
        val = hm_apply_gate_u4(val, gate + qr * 256 + (c8 << 3));
      }
      hm_store_u4_safe(dst, val);
    }
  }
}

template <int kRowTiles, OnecatKvCodec kCodec, bool kBlk16Aligned,
          bool kOneTile = false>
OnecatStatus launch_qreg(dim3 grid, const PagedGqaDecode2ctaArgs& args,
                         const __half* gate, int32_t block_size_shift,
                         cudaStream_t stream) {
  constexpr const char* kOp = "onecat_paged_attention(gqa_decode_2cta_sm75)";
  constexpr size_t kSmemBytes = sizeof(QRegSmem<kRowTiles, kCodec>);
  const auto kernel =
      paged_gqa_decode_2cta_qreg_sm75_kernel<kRowTiles, kCodec, kBlk16Aligned,
                                             kOneTile>;
  static onecat::sm70::FuncAttrOnce smem_limit;
  int device = 0;
  const OnecatStatus dev_status =
      onecat::detail::check_cuda(cudaGetDevice(&device), kOp);
  if (dev_status != ONECAT_OK) return dev_status;
  const OnecatStatus attr_status = smem_limit.ensure_max_dynamic_smem(
      reinterpret_cast<const void*>(kernel), device,
      static_cast<int>(kSmemBytes), kOp);
  if (attr_status != ONECAT_OK) return attr_status;
  paged_gqa_decode_2cta_qreg_sm75_kernel<kRowTiles, kCodec, kBlk16Aligned,
                                         kOneTile>
      <<<grid, 256, kSmemBytes, stream>>>(args, gate, block_size_shift);
  return onecat::detail::check_cuda(cudaGetLastError(), kOp);
}

}  // namespace

template <OnecatKvCodec kCodec>
OnecatStatus launch_paged_gqa_decode_2cta(
    const OnecatPagedAttnDesc* desc, int32_t row_tiles, int32_t num_q_tiles,
    const __half* gate, __half* partial_o, float* partial_lse,
    int32_t block_size_shift, int32_t num_splits, int32_t one_tile_align,
    cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned int>(desc->num_seqs) *
                      static_cast<unsigned int>(desc->num_kv_heads) *
                      static_cast<unsigned int>(num_q_tiles),
                  static_cast<unsigned int>(num_splits));
  PagedGqaDecode2ctaArgs args{};
  args.q = static_cast<const __half*>(desc->q);
  args.k_cache = desc->k_cache;
  args.v_cache = desc->v_cache;
  args.k_scales = static_cast<const float*>(desc->k_scales);
  args.v_scales = static_cast<const float*>(desc->v_scales);
  args.block_table = desc->block_table;
  args.seq_lens = desc->seq_lens;
  args.query_start_loc = desc->query_start_loc;
  args.output = static_cast<__half*>(desc->output);
  args.partial_o = partial_o;
  args.partial_lse = partial_lse;
  args.max_blocks_per_seq = desc->max_blocks_per_seq;
  args.num_q_heads = desc->num_q_heads;
  args.num_kv_heads = desc->num_kv_heads;
  args.block_size = desc->block_size;
  args.sliding_window = desc->sliding_window;
  args.softmax_scale = desc->softmax_scale;
  args.is_causal = desc->is_causal;
  args.num_splits = num_splits;
  args.num_q_tiles = num_q_tiles;
  const bool blk16_aligned =
      desc->block_size == 16 && desc->sliding_window <= 0;
  if constexpr (kCodec == ONECAT_KV_FP16) {
    if (one_tile_align == kOneTileKeyAlign) {
      return launch_qreg<1, kCodec, true, true>(grid, args, gate,
                                                block_size_shift, stream);
    }
    if (one_tile_align == 1) {
      return launch_qreg<1, kCodec, false, true>(grid, args, gate,
                                                 block_size_shift, stream);
    }
  }
  auto launch = [&]<int kRowTiles>() {
    return blk16_aligned
               ? launch_qreg<kRowTiles, kCodec, true>(grid, args, gate,
                                                      block_size_shift, stream)
               : launch_qreg<kRowTiles, kCodec, false>(
                     grid, args, gate, block_size_shift, stream);
  };
  switch (row_tiles) {
    case 1:
      return launch.template operator()<1>();
    case 2:
      return launch.template operator()<2>();
    case 4:
      return launch.template operator()<4>();
    case 6:
      return launch.template operator()<6>();
    default:
      onecat::detail::set_last_error(
          "onecat_paged_attention(gqa_decode_2cta_sm75): unsupported row tiles");
      return ONECAT_ERR_UNSUPPORTED;
  }
}

template OnecatStatus launch_paged_gqa_decode_2cta<ONECAT_KV_FP16>(
    const OnecatPagedAttnDesc*, int32_t, int32_t, const __half*, __half*, float*,
    int32_t, int32_t, int32_t, cudaStream_t);
template OnecatStatus launch_paged_gqa_decode_2cta<ONECAT_KV_INT8_PER_TOKEN_HEAD>(
    const OnecatPagedAttnDesc*, int32_t, int32_t, const __half*, __half*, float*,
    int32_t, int32_t, int32_t, cudaStream_t);
template OnecatStatus launch_paged_gqa_decode_2cta<ONECAT_KV_FP8_E4M3>(
    const OnecatPagedAttnDesc*, int32_t, int32_t, const __half*, __half*, float*,
    int32_t, int32_t, int32_t, cudaStream_t);

}  // namespace onecat::sm75
