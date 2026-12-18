// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 SSM / GDN (Gated DeltaNet + Causal Conv1D)
// SM70 Kernel C ABI.
// STRICT HYGIENE: 100% pure C. Zero CUDA / cuBLAS / NCCL / Torch / Python headers.
#pragma once

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Family 5: SSM / GDN (Gated DeltaNet Linear Attention + Causal Conv1D)
// ============================================================================

typedef struct OnecatGdnStepDesc {
  const void* qkv;          // [num_tokens, qkv_dim] FP16 (post-projection)
  const void* z;            // [num_tokens, v_dim] FP16 (output gate)
  const void* b;            // [num_tokens, num_v_heads] FP16 (beta input)
  const void* a;            // [num_tokens, num_v_heads] FP16 (alpha input)
  const void* conv_weight;  // [qkv_dim, conv_kernel] FP16
  const void* conv_bias;    // Optional [qkv_dim] FP16
  const void* a_log;        // [num_v_heads] FP32
  const void* dt_bias;      // [num_v_heads] FP16 or FP32
  const void* norm_weight;  // [v_head_dim] FP16
  void* conv_state;  // [max_slots, qkv_dim, conv_kernel-1] FP16 (in-place
                     // updated)
  void* ssm_state;   // [max_slots, num_v_heads, k_head_dim, v_head_dim] FP32
                     // (in-place updated)
  const int32_t* state_slots;  // [num_seqs] input slot index per sequence
  const int32_t*
      out_state_slots;  // Optional [num_tokens] per-token output slot for spec
                        // verify (NULL = in-place state_slots)
  const int32_t*
      query_start_loc;  // [num_seqs + 1] token boundaries per sequence
  void* output;         // [num_tokens, v_dim] FP16
  void* workspace;  // Optional scratch for Chunked WY TensorCore prefill (NULL
                    // = sequential)
  size_t workspace_bytes;
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t num_k_heads;
  int32_t num_v_heads;
  int32_t k_head_dim;
  int32_t v_head_dim;
  int32_t conv_kernel;  // Typically 4
  float rms_eps;
  bool dt_bias_fp32;
  bool gemma_norm;
} OnecatGdnStepDesc;

// Complete fused GDN step: CausalConv1D + SiLU + L2-Norm(Q,K) + DeltaRule +
// Gated RMSNorm. 100% AOT CUDA — zero Triton JIT! Handles both prefill
// (multi-token) and decode (1-token).
OnecatStatus onecat_gdn_forward(OnecatSession sess,
                                const OnecatGdnStepDesc* desc,
                                OnecatStream stream);

// Splits combined GDN projection tails [mixed_qkvz, mixed_ba] -> [qkv, z, b, a].
typedef struct OnecatGdnSplitDesc {
  const void* mixed_qkvz;
  const void* mixed_ba;
  void* out_qkv;
  void* out_z;
  void* out_b;
  void* out_a;
  int32_t num_tokens;
  int32_t qkv_dim;
  int32_t z_dim;
  int32_t ba_dim;
} OnecatGdnSplitDesc;

OnecatStatus onecat_gdn_split_qkvz_ba(const OnecatGdnSplitDesc* desc,
                                      OnecatStream stream);

// Causal Short-Conv / Attention-Residual blend.
typedef struct OnecatSconvStepDesc {
  const void* input;           // [num_tokens, channels] FP16
  const void* weight;          // [channels, kernel_size] FP16
  const void* bias;            // Optional [channels] FP16
  void* conv_state;            // [max_slots, channels, kernel_size - 1] FP16
  const int32_t* state_slots;  // [num_seqs]
  const int32_t* query_start_loc;  // [num_seqs + 1]
  void* output;                    // [num_tokens, channels] FP16
  // Speculative verify (kernel_size 4 only; NULL = plain step that advances conv_state):
  // `[max_slots]` slots of `onecat_sconv_replay_slot_bytes` holding the inputs of the last verify.
  // The step first shifts `replay_lens[seq]` of them into conv_state, then convolves its own
  // tokens without touching conv_state and records them for the next step. A step without tokens
  // only replays. Contract: 0 <= replay_lens[seq] <= replay_capacity and at most replay_capacity
  // tokens per sequence; the kernel traps otherwise (a verify cannot report an error from the
  // device, and recording fewer tokens than the caller will replay would lose them silently).
  void* replay_inputs;
  const int32_t* replay_lens;  // [num_seqs], at most replay_capacity
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t channels;
  int32_t kernel_size;
  int32_t replay_capacity;  // tokens a sequence may verify in one step
  bool apply_silu;
} OnecatSconvStepDesc;

OnecatStatus onecat_sconv_forward(OnecatSession sess,
                                  const OnecatSconvStepDesc* desc,
                                  OnecatStream stream);

// Bytes of one slot of OnecatSconvStepDesc::replay_inputs (0 for non-positive arguments).
size_t onecat_sconv_replay_slot_bytes(int32_t channels, int32_t capacity);

OnecatStatus onecat_attn_res_blend_fp16(const void* prev, const void* cur,
                                        const void* alpha, void* out,
                                        int32_t num_tokens, int32_t hidden_size,
                                        OnecatStream stream);

// ---- Wave-2 SSM / GDN: VK-layout forward & 3-in-1 fused speculative verify
// ----
OnecatStatus onecat_gdn_forward_vk(OnecatSession sess,
                                   const OnecatGdnStepDesc* desc,
                                   OnecatStream stream);

typedef struct OnecatGdnVerify3In1Desc {
  const void* qkv_ptr;
  const void* z_ptr;
  const void* b_ptr;
  const void* a_ptr;
  const void* conv_weight;
  const void* conv_bias;
  const void* a_log;
  const void* dt_bias;
  const void* norm_weight;
  void* conv_state;
  void* ssm_state;
  void* rbuf;
  void* conv_hist;
  const int32_t* state_slots;
  const int32_t* query_start_loc;
  const int32_t* replay_lens;
  const int32_t* rmap;
  void* output;
  void* out_k16;
  float* o_f32_scratch;  // Optional [num_tokens, num_v_heads, 128] FP32
                         // workspace for pre-RMSNorm recurrence outputs (when
                         // non-null, avoids FP16 truncation before RMSNorm;
                         // when NULL, falls back to staging in `output`).
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t num_k_heads;
  int32_t num_v_heads;
  int32_t num_slots;
  int32_t rbuf_nmax;
  int32_t qkv_row_stride;
  int32_t z_row_stride;
  int32_t ba_row_stride;
  float rms_eps;
  bool dt_bias_fp32;
  bool gemma_norm;
} OnecatGdnVerify3In1Desc;

OnecatStatus onecat_gdn_verify_fused_3in1(OnecatSession sess,
                                          const OnecatGdnVerify3In1Desc* desc,
                                          OnecatStream stream);

// ---- Wave-3 SSM / Short-Conv Residual & Dynamic, AttnRes Stack & Loop ----
typedef struct OnecatSconvResidualDesc {
  const void* input;               // [num_tokens, channels] FP16
  const void* weight;              // [channels, kernel_size] FP16 (oldest tap first)
  const void* residual;            // Optional [num_tokens, channels] FP16
  const void* addend;              // Optional [num_tokens, channels] FP16
  void* conv_state;                // [max_slots, channels, kernel_size - 1] FP16
  const int32_t* state_slots;      // [num_seqs]
  const int32_t* query_start_loc;  // [num_seqs + 1]
  void* output;                    // [num_tokens, channels] FP16
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t channels;
  int32_t kernel_size;
  float output_scale;              // <= 0 defaults to rsqrt(kernel_size + 1)
} OnecatSconvResidualDesc;

OnecatStatus onecat_sconv_residual_forward(
    OnecatSession sess, const OnecatSconvResidualDesc* desc,
    OnecatStream stream);

OnecatStatus onecat_sconv_residual_verify(
    OnecatSession sess, const OnecatSconvResidualDesc* desc,
    const int32_t* out_state_slots, OnecatStream stream);

typedef struct OnecatSconvDynamicDesc {
  const void* input;               // [num_tokens, num_heads * head_dim] FP16
  const void* static_weight;       // [kernel_size, num_heads * head_dim] FP16 (newest tap first)
  const void* dyn_weight;          // [num_tokens, num_heads, kernel_size] FP16 (newest tap first)
  void* conv_state;                // [max_slots, num_heads * head_dim, kernel_size - 1] FP16
  const int32_t* state_slots;      // [num_seqs]
  const int32_t* query_start_loc;  // [num_seqs + 1]
  void* output;                    // [num_tokens, num_heads * head_dim] FP16
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t num_heads;
  int32_t head_dim;
  int32_t kernel_size;
  float output_scale;              // <= 0 defaults to rsqrt(2 * kernel_size + 1)
} OnecatSconvDynamicDesc;

OnecatStatus onecat_sconv_dynamic_forward(OnecatSession sess,
                                          const OnecatSconvDynamicDesc* desc,
                                          OnecatStream stream);

OnecatStatus onecat_sconv_dynamic_verify(OnecatSession sess,
                                         const OnecatSconvDynamicDesc* desc,
                                         const int32_t* out_state_slots,
                                         OnecatStream stream);

typedef struct OnecatAttnResStackDesc {
  const void* stack;           // Optional [num_stack, stack_stride_tokens, hidden_size] FP16
  const void* last;            // [num_tokens, hidden_size] FP16
  const void* addend;          // Optional [num_tokens, hidden_size] FP16
  const float* queries_fp32;   // [num_queries, hidden_size] FP32 (pre-scaled by H^-0.5)
  const void* norm_weight;     // Optional [num_queries, hidden_size] FP16 (NULL => FP32 output)
  void* output;                // [num_queries, num_tokens, hidden_size] FP16 or FP32
  int32_t num_tokens;
  int32_t num_stack;
  int32_t num_queries;
  int32_t hidden_size;
  int32_t stack_stride_tokens;
  float eps;
  float norm_eps;
  bool normalize_values;
} OnecatAttnResStackDesc;

OnecatStatus onecat_attn_res_stack_mix(const OnecatAttnResStackDesc* desc,
                                       OnecatStream stream);

typedef struct OnecatLoopControllerDesc {
  const float* dest_fp32;         // [num_dest_streams, num_tokens, hidden_size] FP32
  const float* msg_fp32;          // [num_streams, num_tokens, hidden_size] FP32
  const float* gain_forget_fp32;  // blend_norm only: [num_streams, num_tokens, 2*H] FP32
  const void* norm_weight;        // blend_norm only: [num_norm_streams, hidden_size] FP16
  void* output_fp16;              // pair_norm: [S, T, 2*H]; blend_norm: [S, T, H] FP16
  int32_t num_streams;
  int32_t num_dest_streams;
  int32_t num_norm_streams;
  int32_t num_tokens;
  int32_t hidden_size;
  float eps;
  float norm_eps;
} OnecatLoopControllerDesc;

OnecatStatus onecat_loop_controller_pair_norm(
    const OnecatLoopControllerDesc* desc, OnecatStream stream);

OnecatStatus onecat_loop_controller_blend_norm(
    const OnecatLoopControllerDesc* desc, OnecatStream stream);

// ---- KDA (Kimi Delta Attention): delta rule with a per-channel decay gate ----
// Per head and token: h *= exp(gate[k]); v' = beta * (v - h k); h += v' (x) k; o = h q.
// q and k are L2-normalised, gate[k] = lower_bound * sigmoid(exp(a_log) * (g_raw + dt_bias)).
typedef struct OnecatKdaRecurrentDesc {
  const void* qkv;       // [num_tokens, 3 * num_heads * head_dim] FP16 after the short conv: q | k | v
  const void* g_raw;     // [num_tokens, num_heads * head_dim] FP16 raw gate input
  const void* beta_raw;  // [num_tokens, num_heads] FP16 pre-sigmoid beta
  const void* a_log;     // [num_heads] FP32
  const void* dt_bias;   // [num_heads * head_dim] FP32
  void* ssm_state;       // [max_slots, num_heads, head_dim (V), head_dim (K)] FP32, updated in place
  const int32_t* state_slots;      // [num_seqs] (negative slot: sequence skipped)
  const int32_t* query_start_loc;  // [num_seqs + 1]
  void* output;          // [num_tokens, num_heads, head_dim] FP32
  // Speculative verify (NULL = plain step that writes the state back): `[max_slots]` slots of
  // `onecat_kda_replay_slot_bytes` holding the inputs of the last verify in two sides. The step
  // first replays `replay_lens[seq]` tokens from side `replay_sides[seq]` and writes that state
  // back, then runs its own tokens without writing the state and records their inputs into the
  // other side. A step without tokens only replays (qkv, g_raw, beta_raw and output may be NULL).
  // Contract: 0 <= replay_lens[seq] <= replay_capacity and at most replay_capacity tokens per
  // sequence; the kernel traps otherwise (see OnecatSconvStepDesc).
  void* replay_inputs;
  const int32_t* replay_lens;   // [num_seqs], at most replay_capacity
  const int32_t* replay_sides;  // [num_seqs], 0 or 1
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t num_heads;
  int32_t head_dim;         // must be 128
  int32_t qkv_row_stride;   // elements between two tokens of `qkv`
  int32_t beta_row_stride;  // elements between two tokens of `beta_raw`
  int32_t replay_capacity;  // tokens a sequence may verify in one step
  float lower_bound;        // gate floor, e.g. -5.0
  float scale;              // query scale, head_dim^-0.5
} OnecatKdaRecurrentDesc;

OnecatStatus onecat_kda_recurrent_forward(const OnecatKdaRecurrentDesc* desc,
                                          OnecatStream stream);

// Bytes of one slot of OnecatKdaRecurrentDesc::replay_inputs (0 for non-positive arguments).
size_t onecat_kda_replay_slot_bytes(int32_t num_heads, int32_t capacity);

// out = rms_norm(x) * weight * sigmoid(gate) per row of 128 values (the KDA head size):
// x FP32 [num_rows, 128], gate FP16 [num_rows, 128], weight FP16 [128], out FP16 [num_rows, 128].
OnecatStatus onecat_kda_gated_rmsnorm(const void* x_fp32, const void* gate,
                                      const void* weight, void* out,
                                      int32_t num_rows, float eps,
                                      OnecatStream stream);

// ---- KDA chunked prefill (WY form, chunk 64): same maths as the recurrent kernel ----
// Chunks start at the first token of every sequence in this call (a continuation resumes from the
// slot's state, the history lives there). The gate floor must lie in [-5.4, 0], the range the chunk
// kernel is specified and tested for; a lower floor is rejected, there is no silent fallback.
//
// Workspace (bytes, every section starts on a 256-byte boundary, T = num_tokens, H = num_heads):
//   g_cum   FP32 [C, H, 128]  chunk-local inclusive sum per channel of the gates, in log2 units, of the
//                             LAST token of every chunk (the one row the recurrence reads); C = ceil(T / 64)
//                             + num_seqs - 1 entries, the entry of a chunk is floor(first token / 64) + sequence
//                             index (injective, derivation at chunk_index() in kda_chunk_recurrent_common.cuh),
//                             unused entries are left as they were. The gate cumsum, beta and the
//                             L2-normalised q and k stay in shared memory of the prep kernel
//   a_bar   FP16 [H, T, 64]   A_bar = (I + A)^-1 diag(beta) per chunk (lower triangle incl. diagonal, else 0),
//                             clamped to the FP16 range; A_ij = beta_i * sum_c k_i[c] k_j[c] 2^(G_i[c]-G_j[c]),
//                             i > j (row = token of a chunk, column = token within the chunk; A is formed in
//                             FP32 in shared memory and not stored)
//   p_mat   FP16 [H, T, 64]   Aqk_ij = sum_c q_i[c] k_j[c] 2^(G_i[c]-G_j[c]), i >= j, else 0, as FP16, clamped
//   k_tilde FP16 [H, T, 128]  k * 2^G
//   q_tilde FP16 [H, T, 128]  q * 2^G
//   k_gate  FP16 [H, T, 128]  k * 2^(G_last - G), G_last = G of the last token of the chunk
//                             (rows of a_bar / p_mat / the tiles at or beyond the length of a partial
//                             chunk are not written)
// onecat_kda_chunk_workspace_bytes() is the single source of this formula. Rows of a sequence with a
// negative slot are not written (as in the recurrent kernel).
//
// The forward runs one prep kernel (gate, normalisation, intra-chunk matrices, inversion) and the HMMA recurrence over the chunks: `output` receives the
// same FP32 [num_tokens, num_heads, head_dim] values as onecat_kda_recurrent_forward (rows of a skipped
// sequence stay untouched), `ssm_state` of every used slot is updated in place. `qkv` and `workspace` must be
// 16-byte aligned and `qkv_row_stride` a multiple of 8 (V is read as 16-byte vectors), `dt_bias` 16-byte
// and `g_raw` 8-byte aligned (read as float4 and as four halves). The recurrence needs
// 61056 bytes (Volta kernel, mma.m8n8k4) or 65152 bytes (Turing kernel, mma.m16n8k8) of dynamic shared
// memory per block, both within the 64 KiB of Turing; the kernel follows the architecture of the device of
// the stream, and a device that offers less answers ONECAT_ERR_UNSUPPORTED.
typedef struct OnecatKdaChunkDesc {
  const void* qkv;       // [num_tokens, 3 * num_heads * head_dim] FP16 after the short conv: q | k | v
  const void* g_raw;     // [num_tokens, num_heads * head_dim] FP16 raw gate input
  const void* beta_raw;  // [num_tokens, num_heads] FP16 pre-sigmoid beta
  const void* a_log;     // [num_heads] FP32
  const void* dt_bias;   // [num_heads * head_dim] FP32
  void* ssm_state;       // [max_slots, num_heads, head_dim (V), head_dim (K)] FP32, updated in place
  const int32_t* state_slots;      // [num_seqs] (negative slot: sequence skipped)
  const int32_t* query_start_loc;  // [num_seqs + 1]
  void* output;          // [num_tokens, num_heads, head_dim] FP32
  void* workspace;       // device scratch, layout above
  size_t workspace_bytes;  // must be >= onecat_kda_chunk_workspace_bytes()
  int32_t num_seqs;
  int32_t num_tokens;
  int32_t num_heads;
  int32_t head_dim;         // must be 128
  int32_t qkv_row_stride;   // elements between two tokens of `qkv`
  int32_t beta_row_stride;  // elements between two tokens of `beta_raw`
  float lower_bound;        // gate floor, e.g. -5.0; must be >= -5.4
  float scale;              // query scale, head_dim^-0.5
} OnecatKdaChunkDesc;

OnecatStatus onecat_kda_chunk_prefill_forward(const OnecatKdaChunkDesc* desc,
                                              OnecatStream stream);

// Bytes of `workspace` for a call over `num_tokens` tokens in total (all `num_seqs` sequences); 0 for
// non-positive arguments.
size_t onecat_kda_chunk_workspace_bytes(int32_t num_tokens, int32_t num_seqs, int32_t num_heads);

#ifdef __cplusplus
}
#endif
