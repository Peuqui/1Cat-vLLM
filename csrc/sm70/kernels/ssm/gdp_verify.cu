// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//
// A round that checks drafts, over the GDP recurrence (onecat_gdp_verify).
//
// onecat_gdp_forward leaves the state after every token of a round in a slot
// of its own, because the round does not know yet how many drafts will hold.
// Here the round keeps the tokens' inputs instead, a twentieth of the bytes,
// and the next round starts by going over those that held. A sequence so has
// one state, the one after the first token of its last round: that token is no
// draft and always holds.
//
//  - What is kept of a sequence, for every channel of the convolution: its
//    three tokens before the round and the round's own, 16 bytes together. The
//    decays and betas lie in the same way behind the channels.
//  - A round reads what the one before kept and writes its own beside it (two
//    sides), so the blocks that share a head need not wait for one another.
//  - Decay, convolution and recurrence are the steps of gdp_decode.cuh in the
//    same order, so states and outputs are the same bits.
//
// Key heads of 128, as many value heads of 64, rank 3, a convolution over 4
// tokens. lmem == 0.
#include "kernels/ssm/gdp_decode.cuh"

namespace onecat::sm70::gdp_detail {
namespace {

inline constexpr int kMostNew = 5;    // tokens of a round
inline constexpr int kColumns = kDecChannels + 4;  // and decay, three betas

struct GdpVerifyArgs {
  GdpDecodeArgs d;
  __half* kept;            // [2 sides, seats, columns, 8]
  const int32_t* plan;     // see OnecatGdpReplayDesc
  const int32_t* to_slots; // where the states go; null: to `slots`
  int32_t seats;
};

// The three numbers before token `n` of a kept channel, in the low 48 bits.
__device__ __forceinline__ uint64_t gdp_ver_past(const uint4 kept, int n) {
  const uint64_t lo = (static_cast<uint64_t>(kept.y) << 32) | kept.x;
  const uint64_t hi = (static_cast<uint64_t>(kept.w) << 32) | kept.z;
  if (n == 0) return lo;
  if (n < 4) return (lo >> (16 * n)) | (hi << (64 - 16 * n));
  return hi >> (16 * (n - 4));
}

// Grid: [heads, parts, sequences]. Without `d.starts` a sequence has no tokens
// of its own: its state goes on over the kept ones and is stored.
__global__ __launch_bounds__(kDecThreads, 1) void gdp_verify_kernel(
    const GdpVerifyArgs v) {
  const GdpDecodeArgs& d = v.d;
  __shared__ float key[kDecTokens][kDecKeys];
  __shared__ float val[kDecTokens][kDecRank][kDecDv];
  // The channels' three tokens before the state, the kept ones that held and
  // the new ones; decay and betas in the last columns.
  __shared__ __align__(16) __half raw[3 + 2 * kMostNew][kColumns];
  __shared__ float factors[kDecTokens][8];
  __shared__ float gate[kDecTokens][kDecDv];
  __shared__ float out[kMostNew][kDecDv];  // used if one part has all rows
  __shared__ int s_last;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int vh = blockIdx.x, part = blockIdx.y, seq = blockIdx.z;
  const int rows = 1 << d.row_shift, parts = gridDim.y;
  const int q_dim = d.heads * kDecDk, conv_dim = d.heads * kDecChannels;
  const int first_row = part * rows, channels = kDecKeys + kDecRank * rows;
  auto channel = [&](int c) {
    if (c < kDecDk) return vh * kDecDk + c;
    if (c < kDecKeys) return q_dim + vh * kDecRank * kDecDk + c - kDecDk;
    const int w = c - kDecKeys;
    return q_dim * (1 + kDecRank) +
           (vh * kDecRank + (w >> d.row_shift)) * kDecDv + first_row +
           (w & (rows - 1));
  };
  const int ch = channel(tid < channels ? tid : 0);
  const uint2 w4 = __ldg(reinterpret_cast<const uint2*>(d.conv_w) + ch);
  const __half b =
      d.conv_b != nullptr ? __ldg(d.conv_b + ch) : __ushort_as_half(0);
  const bool flush = d.starts == nullptr;
  const int bos = flush ? 0 : __ldg(d.starts + seq);
  const int eos = flush ? 0 : __ldg(d.starts + seq + 1);
  const int slot = __ldg(d.slots + seq), plan = __ldg(v.plan + seq);
  const int fresh = eos - bos;

  // Rows of no sequence and of a sequence without a state are zero.
  if (!flush && part == 0 && tid < kDecDv) {
    const int from = seq == 0 ? 0 : bos;
    const int to = seq == d.num_seqs - 1 ? d.num_tokens : eos;
#pragma unroll 1
    for (int t = from; t < to; ++t) {
      if (slot >= 0 && t >= bos && t < eos) {
        t = eos - 1;
      } else {
        d.output[static_cast<int64_t>(t) * d.out_stride + vh * kDecDv + tid] =
            __ushort_as_half(0);
      }
    }
  }
  if (slot < 0 || (!flush && fresh <= 0)) return;
  const int held = plan & 15, seat = (plan >> 5) - 1, side = (plan >> 4) & 1;
  if (flush && held == 0) return;
  // The tokens to go over: the held ones without the first, then the new ones.
  const int first = held > 0 ? 1 : 0, again = held - first;
  const int total = again + fresh;
  const int goes_to = v.to_slots != nullptr ? __ldg(v.to_slots + seq) : slot;
  const bool alone = parts == 1;

  const int a = lane & 15, row = warp * 2 + (lane >> 4);
  const int64_t seq_floats = static_cast<int64_t>(kDecDv * kDecDk) * d.heads;
  float* const mine =
      d.state + (vh * kDecDv + first_row + row) * kDecDk + a * 4;
  float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), s1 = s0;
  if (row < rows) {
    const float4* from =
        reinterpret_cast<const float4*>(mine + slot * seq_floats);
    s0 = __ldcs(from);
    s1 = __ldcs(from + 16);
  }

  auto store = [&]() {
    float4* dst = reinterpret_cast<float4*>(mine + goes_to * seq_floats);
    __stcs(dst, s0);
    __stcs(dst + 16, s1);
  };

  // All inputs, a thread for each column. What this round keeps goes to its
  // side at once.
  if (tid < channels + 4) {
    const int extra = tid - channels;
    const int column = extra < 0 ? tid : kDecChannels + extra;
    const int64_t columns = conv_dim + d.heads * 4;
    const int64_t at_column = extra < 0 ? ch : conv_dim + vh * 4 + extra;
    auto of_side = [&](int s) {
      return reinterpret_cast<uint4*>(v.kept) +
             (static_cast<int64_t>(s * v.seats + seat) * columns + at_column);
    };
    uint4 before = make_uint4(0u, 0u, 0u, 0u);
    uint64_t past = 0u;
    if (held > 0) {
      before = __ldcs(of_side(side ^ 1));
      past = gdp_ver_past(before, held);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t two = j == 0   ? before.x
                             : j == 1 ? before.y
                             : j == 2 ? before.z
                                      : before.w;
        raw[2 * j][column] = __ushort_as_half(two & 0xFFFFu);
        raw[2 * j + 1][column] = __ushort_as_half(two >> 16);
      }
    } else if (extra < 0) {
      const uint16_t* p =
          reinterpret_cast<const uint16_t*>(d.conv_state) +
          (static_cast<int64_t>(slot) * conv_dim + ch) * 3;
      past = p[0] | (static_cast<uint64_t>(p[1]) << 16) |
             (static_cast<uint64_t>(p[2]) << 32);
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        raw[j][column] =
            __ushort_as_half(static_cast<unsigned short>(past >> (16 * j)));
      }
    }
    past &= 0xFFFFFFFFFFFFull;
    if (!flush) {
      const __half* from = extra < 0    ? d.qkv + ch
                           : extra == 0 ? d.decay + vh
                                        : d.beta + vh * kDecRank + extra - 1;
      const int64_t stride = extra < 0    ? d.qkv_stride
                             : extra == 0 ? d.decay_stride
                                          : d.beta_stride;
      from += bos * stride;
      uint64_t lo = past, hi = 0u;
#pragma unroll
      for (int j = 0; j < kMostNew; ++j) {
        if (j < fresh) {
          const __half x = from[j * stride];
          raw[3 + held + j][column] = x;
          const uint64_t bits = __half_as_ushort(x);
          if (j == 0) {
            lo |= bits << 48;
          } else {
            hi |= bits << (16 * (j - 1));
          }
        }
      }
      if (seat >= 0 && (part == 0 || (tid >= kDecKeys && extra < 0))) {
        __stcs(of_side(side),
               make_uint4(static_cast<uint32_t>(lo),
                          static_cast<uint32_t>(lo >> 32),
                          static_cast<uint32_t>(hi),
                          static_cast<uint32_t>(hi >> 32)));
      }
    } else if (extra < 0 && (part == 0 || tid >= kDecKeys)) {
      uint16_t* p = reinterpret_cast<uint16_t*>(d.conv_state) +
                    (static_cast<int64_t>(goes_to) * conv_dim + ch) * 3;
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        p[j] = static_cast<uint16_t>(past >> (16 * j));
      }
    }
  }
  __syncthreads();

#pragma unroll 1
  for (int at = 0; at < total; at += kDecTokens) {
    const int tokens = min(kDecTokens, total - at);
    if (tid < channels) {
      const float2 w01 = __half22float2(*reinterpret_cast<const half2*>(&w4.x));
      const float2 w23 = __half22float2(*reinterpret_cast<const half2*>(&w4.y));
      const float bias = __half2float(b);
      const int w = tid - kDecKeys;
      float* to =
          w < 0 ? &key[0][tid] : &val[0][w >> d.row_shift][w & (rows - 1)];
      const int next = w < 0 ? kDecKeys : kDecRank * kDecDv;
      float x0 = __half2float(raw[first + at][tid]);
      float x1 = __half2float(raw[first + at + 1][tid]);
      float x2 = __half2float(raw[first + at + 2][tid]);
#pragma unroll 1
      for (int t = 0; t < tokens; ++t, to += next) {
        const float x3 = __half2float(raw[3 + first + at + t][tid]);
        const float acc = fmaf(
            x0, w01.x, fmaf(x1, w01.y, fmaf(x2, w23.x, fmaf(x3, w23.y, bias))));
        *to = __half2float(__float2half_rn(silu_f32(acc)));
        x0 = x1;
        x1 = x2;
        x2 = x3;
      }
    } else if (tid >= kDecThreads - 4 * kDecTokens) {
      const int i = tid - (kDecThreads - 4 * kDecTokens);
      const int t = i >> 2, which = i & 3;
      if (t < tokens) {
        float value =
            __half2float(raw[3 + first + at + t][kDecChannels + which]);
        if (which == 0) {
          const float x = value + __ldg(d.dt_bias + vh);
          const float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
          value = expf(-expf(__ldg(d.a_log + vh)) * sp);
        } else {
          value = sigmoid_f32(value);
        }
        factors[t][which] = value;
      }
    } else if (tid - channels < tokens * rows) {
      const int i = tid - channels, t = i >> d.row_shift, g = i & (rows - 1);
      if (at + t >= again) {
        const int64_t z_at =
            static_cast<int64_t>(bos + at + t - again) * d.z_stride;
        gate[t][g] = silu_f32(
            __half2float(__ldg(d.z + z_at + vh * kDecDv + first_row + g)));
      }
    }
    __syncthreads();

    if (row < 4 * tokens) {
      const int t = row >> 2, which = row & 3;
      const float4* k =
          reinterpret_cast<const float4*>(&key[t][which * kDecDk]) + a;
      const float4 k0 = k[0], k1 = k[16];
      const float sq =
          gdp_dec_sum16(gdp_dec_dot4(k0, k0) + gdp_dec_dot4(k1, k1));
      const float inv = rsqrtf(sq + d.qk_eps);
      if (a == 0) {
        factors[t][which == 0 ? 7 : 3 + which] =
            which == 0 ? inv * kDecInvSqrtDk : inv;
      }
    }
    __syncthreads();

    if (warp * 2 < rows) {
#pragma unroll 1
      for (int t = 0; t < tokens; ++t) {
        const float decay = factors[t][0];
        s0 = gdp_dec_scale(decay, s0);
        s1 = gdp_dec_scale(decay, s1);
#pragma unroll 1
        for (int r = 0; r < kDecRank; ++r) {
          const float4* k =
              reinterpret_cast<const float4*>(&key[t][kDecDk * (1 + r)]) + a;
          const float4 k0 = k[0], k1 = k[16];
          const float beta = factors[t][1 + r], inv = factors[t][4 + r];
          const float x = val[t][r][row];
          const float dot =
              gdp_dec_sum16(gdp_dec_dot4(s0, k0) + gdp_dec_dot4(s1, k1));
          const float delta = beta * (x - dot * inv) * inv;
          s0 = gdp_dec_add(delta, k0, s0);
          s1 = gdp_dec_add(delta, k1, s1);
        }
        const int token = at + t - again;
        if (token >= 0) {
          const float4* q = reinterpret_cast<const float4*>(&key[t][0]) + a;
          const float4 q0 = q[0], q1 = q[16];
          const float o =
              gdp_dec_sum16(gdp_dec_dot4(s0, q0) + gdp_dec_dot4(s1, q1)) *
              factors[t][7] * gate[t][row];
          if (a == 0) {
            if (alone) {
              out[token][row] = o;
            } else {
              d.gated[(static_cast<int64_t>(bos + token) * d.heads + vh) *
                          kDecDv +
                      first_row + row] = o;
            }
          }
        }
        if (token == 0 && seat >= 0) store();
      }
    }
    if (at + kDecTokens < total) __syncthreads();
  }
  if (flush) {
    if (row < rows && (total > 0 || goes_to != slot)) store();
    return;
  }

  // The norm over a head's outputs, as in gdp_decode_kernel.
  if (!alone && a == 0 && row < rows) __threadfence();
  __syncthreads();
  if (parts > 1) {
    if (tid == 0) {
      const uint32_t done = atomicAdd(
          g_gdp_decode_rows_done + d.counters + seq * d.heads + vh, rows);
      s_last = ((done + rows) & (kDecDv - 1)) == 0;
    }
    __syncthreads();
    if (!s_last) return;
  }
  if (!alone && warp < 8) __threadfence();
#pragma unroll 1
  for (int tok = bos + warp; tok < eos; tok += kDecThreads / 32) {
    const float2 x =
        alone ? *reinterpret_cast<const float2*>(&out[tok - bos][lane * 2])
              : reinterpret_cast<const float2*>(
                    d.gated +
                    (static_cast<int64_t>(tok) * d.heads + vh) * kDecDv)[lane];
    const uint32_t wh =
        __ldg(reinterpret_cast<const uint32_t*>(d.norm_w + vh * kDecDv) + lane);
    const float2 w = __half22float2(*reinterpret_cast<const half2*>(&wh));
    const float sq = warp_reduce_sum(fmaf(x.x, x.x, x.y * x.y));
    const float inv = rsqrtf(fmaf(sq, 1.0f / 64.0f, d.rms_eps));
    const half2 y = __floats2half2_rn((x.x * inv) * w.x, (x.y * inv) * w.y);
    reinterpret_cast<uint32_t*>(
        d.output + static_cast<int64_t>(tok) * d.out_stride +
        vh * kDecDv)[lane] = *reinterpret_cast<const uint32_t*>(&y);
  }
}

}  // namespace
}  // namespace onecat::sm70::gdp_detail

extern "C" OnecatStatus onecat_gdp_verify(const OnecatGdpStepDesc* desc,
                                          const OnecatGdpReplayDesc* replay,
                                          OnecatStream stream) {
  using namespace onecat::sm70::gdp_detail;
  constexpr const char* kName = "onecat_gdp_verify";
  auto refuse = [&](OnecatStatus st, const char* why) {
    onecat::detail::set_last_error("%s: %s", kName, why);
    return st;
  };
  auto aligned = [](const void* p, uintptr_t to) {
    return (reinterpret_cast<uintptr_t>(p) & (to - 1u)) == 0u;
  };
  if (desc == nullptr || replay == nullptr) {
    return refuse(ONECAT_ERR_INVALID_ARG, "null argument");
  }
  if (desc->num_seqs == 0 && desc->num_tokens == 0) return ONECAT_OK;
  const bool flush = desc->query_start_loc == nullptr;
  if (desc->num_seqs < 0 || desc->num_tokens < 0 || replay->seats <= 0 ||
      desc->conv_state == nullptr || desc->ssm_state == nullptr ||
      desc->state_slots == nullptr || replay->kept == nullptr ||
      replay->plan == nullptr || desc->conv_weight == nullptr ||
      desc->a_log == nullptr || (flush && desc->num_tokens != 0) ||
      (!flush && (desc->qkv_raw == nullptr || desc->gate_z == nullptr ||
                  desc->decay_raw == nullptr || desc->beta_raw == nullptr ||
                  desc->o_norm_weight == nullptr || desc->output == nullptr))) {
    return refuse(ONECAT_ERR_INVALID_ARG, "missing input or negative size");
  }
  const int32_t heads = desc->num_v_heads;
  const int32_t conv_dim = heads * kDecChannels, out_dim = heads * kDecDv;
  auto stride = [](int32_t given, int32_t dense) {
    return given > 0 ? given : dense;
  };
  const int32_t out_stride = stride(desc->out_row_stride, out_dim);
  if (desc->conv_kernel != 4 || desc->k_head_dim != kDecDk ||
      desc->v_head_dim != kDecDv || desc->householder_rank != kDecRank ||
      desc->num_k_heads != heads || heads <= 0 || desc->dt_bias == nullptr ||
      !desc->dt_bias_fp32 || desc->norm_before_gate ||
      !desc->per_channel_norm_weight || desc->decay_lower_bound < 0.0f ||
      desc->num_seqs > 65535 ||
      desc->num_tokens > static_cast<int64_t>(desc->num_seqs) * kMostNew ||
      !aligned(desc->conv_weight, 8u) || !aligned(desc->conv_state, 16u) ||
      !aligned(desc->ssm_state, 16u) || !aligned(replay->kept, 16u) ||
      !aligned(desc->o_norm_weight, 4u) || !aligned(desc->output, 4u) ||
      (out_stride & 1) != 0) {
    return refuse(ONECAT_ERR_UNSUPPORTED, "not a shape this kernel takes");
  }
  const int dev = onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice guard(dev);
  if (guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(guard.err, kName);
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  int32_t sms = 0;
  const OnecatStatus st = onecat::detail::device_sm_count(dev, &sms);
  if (st != ONECAT_OK) return st;
  // As many parts as keep every block on an SM of its own.
  const int64_t blocks = static_cast<int64_t>(desc->num_seqs) * heads;
  int parts = 8;
  while (parts > 1 && blocks * parts > sms) parts >>= 1;
  const bool counts = parts > 1 && !flush;
  const int counters = counts ? gdp_decode_counters_of(cu_stream) : 0;
  if (counters < 0 || blocks > kDecMaxHeads ||
      (counts && (desc->o_f32_scratch == nullptr ||
                  !aligned(desc->o_f32_scratch, 8u)))) {
    parts = 1;
  }

  GdpVerifyArgs v{};
  GdpDecodeArgs& d = v.d;
  d.qkv = static_cast<const __half*>(desc->qkv_raw);
  d.z = static_cast<const __half*>(desc->gate_z);
  d.decay = static_cast<const __half*>(desc->decay_raw);
  d.beta = static_cast<const __half*>(desc->beta_raw);
  d.conv_w = static_cast<const __half*>(desc->conv_weight);
  d.conv_b = static_cast<const __half*>(desc->conv_bias);
  d.norm_w = static_cast<const __half*>(desc->o_norm_weight);
  d.a_log = static_cast<const float*>(desc->a_log);
  d.dt_bias = static_cast<const float*>(desc->dt_bias);
  d.conv_state = static_cast<__half*>(desc->conv_state);
  d.state = static_cast<float*>(desc->ssm_state);
  d.gated = desc->o_f32_scratch;
  d.output = static_cast<__half*>(desc->output);
  d.slots = desc->state_slots;
  d.starts = desc->query_start_loc;
  d.heads = heads;
  d.num_seqs = desc->num_seqs;
  d.num_tokens = desc->num_tokens;
  d.qkv_stride = stride(desc->qkv_row_stride, conv_dim);
  d.z_stride = stride(desc->z_row_stride, out_dim);
  d.decay_stride = stride(desc->decay_row_stride, heads);
  d.beta_stride = stride(desc->beta_row_stride, heads * kDecRank);
  d.out_stride = out_stride;
  d.row_shift = parts == 8 ? 3 : (parts == 4 ? 4 : (parts == 2 ? 5 : 6));
  d.counters = counters < 0 ? 0 : counters;
  d.qk_eps = desc->qk_l2_eps > 0.0f ? desc->qk_l2_eps : 1e-6f;
  d.rms_eps = desc->rms_eps > 0.0f ? desc->rms_eps : 1e-5f;
  v.kept = static_cast<__half*>(replay->kept);
  v.plan = replay->plan;
  v.to_slots = replay->to_slots;
  v.seats = replay->seats;
  gdp_verify_kernel<<<dim3(static_cast<unsigned>(heads),
                           static_cast<unsigned>(parts),
                           static_cast<unsigned>(desc->num_seqs)),
                      kDecThreads, 0, cu_stream>>>(v);
  return onecat::detail::check_cuda(cudaGetLastError(), kName);
}
