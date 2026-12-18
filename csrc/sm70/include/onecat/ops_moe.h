// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 MoE (Router, NVFP4/FP8/MXFP4 Grouped & Skinny MoE)
// SM70 Kernel C ABI.
// STRICT HYGIENE: 100% pure C. Zero CUDA / cuBLAS / NCCL / Torch / Python headers.
#pragma once

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Family 4: MoE (Router, Permute, NVFP4/FP8/MXFP4 Grouped & Skinny MoE)
// ============================================================================

typedef struct OnecatMoeRouterDesc {
  const void* logits;         // [num_tokens, num_experts] FP16 or FP32
  const void* e_score_bias;   // Optional [num_experts] FP32 (DeepSeek noaux_tc)
  int32_t* out_expert_ids;    // [num_tokens, top_k]
  float* out_expert_weights;  // [num_tokens, top_k]
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t scoring_func;  // 0 = softmax, 1 = sigmoid, 2 = sqrtsoftplus
  bool norm_topk_prob;
  float routed_scaling_factor;
  bool logits_fp32;
} OnecatMoeRouterDesc;

OnecatStatus onecat_moe_router_topk(const OnecatMoeRouterDesc* desc,
                                    OnecatStream stream);

typedef struct OnecatMoeFusedDesc {
  const void* hidden_states;  // [num_tokens, hidden_size] FP16
  const void* w13_codes;      // [num_experts, 2*inter, hidden] quantized
  const void* w13_scales;
  const void* w2_codes;  // [num_experts, hidden, inter] quantized
  const void* w2_scales;
  const int32_t* expert_ids;    // [num_tokens, top_k]
  const float* expert_weights;  // [num_tokens, top_k]
  void* output;                 // [num_tokens, hidden_size] FP16
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float swiglu_limit;  // <= 0 disables clamp (DSv4.1 uses 10.0)
  OnecatQuantLayout layout;
  int32_t block_n;
  int32_t block_k;
  const float* per_expert_scale;  // Optional [num_experts] FP32 (NULL => 1.0f)
  OnecatMoeActivation activation; // 0 = SwiGLU, 1 = GeGLU (gelu_tanh)
} OnecatMoeFusedDesc;

OnecatStatus onecat_moe_fused_forward(OnecatSession sess,
                                      const OnecatMoeFusedDesc* desc,
                                      OnecatStream stream);

OnecatStatus onecat_moe_fused_forward_fp32(OnecatSession sess,
                                           const OnecatMoeFusedDesc* desc,
                                           OnecatStream stream);

OnecatStatus onecat_moe_fp8_block128_prefill(
    OnecatSession sess, const OnecatMoeFusedDesc* desc, OnecatStream stream);

// ---- Wave-2 MoE: Skinny FP8 QPN8 + Fused Router-Shared-Plan ----
OnecatStatus onecat_moe_fp8_qpn8_prepack(const void* src_qweight,
                                         void* dst_qcodes, int32_t num_experts,
                                         int32_t n, int32_t k,
                                         OnecatStream stream);

OnecatStatus onecat_moe_fp8_prescale_f32_to_f16(const float* src_scale_inv,
                                                void* dst_scale_f16,
                                                int32_t count,
                                                OnecatStream stream);

typedef struct OnecatMoeSkinnyW13Desc {
  const void* x;
  const void* w13_qcodes;
  const void* w13_scales_f16;
  const int32_t* perm;
  const int32_t* gids;
  const int32_t* goff;
  void* inter_slots;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t hidden_size;  // <= 0 defaults to 2048
  int32_t inter_size;
  int32_t top_k;        // <= 0 defaults to 8
  float swiglu_limit;
} OnecatMoeSkinnyW13Desc;

OnecatStatus onecat_moe_skinny_fp8_w13_silu(
    const OnecatMoeSkinnyW13Desc* desc, OnecatStream stream);

typedef struct OnecatMoeSkinnyW2Desc {
  void* p2p_ll_handle;  // Optional P2P-LL handle for direct-push HCX (NULL disables)
  const void* inter_slots;
  const void* w2_qcodes;
  const void* w2_scales_f16;
  const float* topk_weights;
  const int32_t* perm;
  const int32_t* gids;
  const int32_t* goff;
  const void* hidden_x;
  const void* shared_act;
  const void* shared_down_w;
  const void* shared_gate_w;
  void* output;
  void* workspace;         // Optional zero-atomic W2 scratch workspace (NULL -> fallback)
  size_t workspace_bytes;  // Size in bytes of `workspace`
  int32_t num_tokens;
  int32_t hidden_size;  // <= 0 defaults to 2048
  int32_t inter_size;   // <= 0 defaults to 128
  int32_t top_k;        // <= 0 defaults to 8 (must be <= 32)
  int32_t num_experts;  // <= 0 defaults to S = num_tokens * top_k
} OnecatMoeSkinnyW2Desc;

OnecatStatus onecat_moe_skinny_fp8_w2_fused(
    const OnecatMoeSkinnyW2Desc* desc, OnecatStream stream);

typedef struct OnecatMoeSkinnyPrefillDesc {
  const void* x;
  const void* w13_qcodes;
  const void* w13_scales_f16;
  const void* w2_qcodes;
  const void* w2_scales_f16;
  const int32_t* topk_ids;
  const float* topk_weights;
  const void* shared_out;
  const void* shared_gate_logits;
  void* output;
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t inter_size;
  float swiglu_limit;
} OnecatMoeSkinnyPrefillDesc;

OnecatStatus onecat_moe_skinny_fp8_prefill(
    const OnecatMoeSkinnyPrefillDesc* desc, OnecatStream stream);

OnecatStatus onecat_router_pack_fp16_weights(const void* src_rw, void* dst_rw,
                                             const void* src_sw, void* dst_sw,
                                             OnecatStream stream);

typedef struct OnecatMoeRouterPlanDesc {
  const void* x;
  const void* rw_packed;
  const void* sw_packed;
  void* router_out;
  void* shared_out;
  float* weights;
  int32_t* perm;
  int32_t* gids;
  int32_t* goff;
  int32_t num_tokens;
  int32_t num_experts;   // <= 0 defaults to 256
  int32_t hidden_size;   // <= 0 defaults to 2048
  int32_t shared_inter;  // <= 0 defaults to 128
  int32_t top_k;         // <= 0 defaults to 8
} OnecatMoeRouterPlanDesc;

OnecatStatus onecat_moe_router_plan_shared_up(
    const OnecatMoeRouterPlanDesc* desc, OnecatStream stream);

// ---- Wave-3 MoE: HCX-Fused FP8 Skinny W2, Native MXFP4 QPN MoE & Router ----
OnecatStatus onecat_moe_skinny_fp8_w2_fused_hcx(
    const OnecatMoeSkinnyW2Desc* desc, OnecatStream stream);

typedef struct OnecatMoeMxfp4PrepackDesc {
  void* codes_inout;
  void* scales_inout;
  float* gscales_out;
  void* workspace;
  size_t workspace_bytes;
  int32_t num_experts;
  int32_t n_rows;
  int32_t k_cols;
} OnecatMoeMxfp4PrepackDesc;

OnecatStatus onecat_moe_mxfp4_qpn_prepack(OnecatSession sess,
                                          const OnecatMoeMxfp4PrepackDesc* desc,
                                          OnecatStream stream);

typedef struct OnecatMoeMxfp4ForwardDesc {
  const void* hidden_states;
  const void* w13_qcodes;
  const void* w13_qscales;
  const float* w13_gscales;
  const void* w2_qcodes;
  const void* w2_qscales;
  const float* w2_gscales;
  const int32_t* expert_ids;
  const float* expert_weights;
  const void* shared_out_fp16;
  OnecatEvent shared_done_event;  // Optional event for overlap variant (NULL otherwise)
  float* output_fp32;
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float swiglu_limit;
} OnecatMoeMxfp4ForwardDesc;

OnecatStatus onecat_moe_mxfp4_qpn_forward_fp32(
    OnecatSession sess, const OnecatMoeMxfp4ForwardDesc* desc,
    OnecatStream stream);

OnecatStatus onecat_moe_mxfp4_qpn_forward_overlap_fp32(
    OnecatSession sess, const OnecatMoeMxfp4ForwardDesc* desc,
    OnecatStream stream);

typedef struct OnecatMoeRouterSqrtSpDesc {
  const float* logits_fp32;   // Top-K variant (NULL for GEMV variant)
  const void* x_fp16;         // GEMV variant (NULL for Top-K variant)
  const void* w_fp16;         // GEMV variant (NULL for Top-K variant)
  const float* bias_fp32;
  float* ws_scores_fp32;      // GEMV variant scratch
  int32_t* out_ids;
  float* out_weights;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t hidden_size;        // GEMV variant only
  int32_t top_k;
  float routed_scaling_factor;
  bool norm_topk_prob;
} OnecatMoeRouterSqrtSpDesc;

OnecatStatus onecat_moe_router_topk_sqrtsoftplus_fp32(
    const OnecatMoeRouterSqrtSpDesc* desc, OnecatStream stream);

OnecatStatus onecat_moe_router_gemv_topk_sqrtsoftplus_fp32(
    const OnecatMoeRouterSqrtSpDesc* desc, OnecatStream stream);

// ---- Wave-F1 Unified MoE WNA16 (AWQ / GPTQ / W4A16 / W8A16) ----
typedef struct OnecatMoeWna16Desc {
  const void* hidden_states;    // [num_tokens, hidden_size] FP16
  const void* w13_qweight;      // [num_experts, 2*inter, hidden/(8/bits)]
  const void* w13_scales;       // [num_experts, 2*inter, hidden/group_size] FP16
  const void* w13_qzeros;       // Optional
  const void* w2_qweight;       // [num_experts, hidden, inter/(8/bits)]
  const void* w2_scales;        // [num_experts, hidden, inter/group_size] FP16
  const void* w2_qzeros;        // Optional
  const int32_t* expert_ids;    // [num_tokens, top_k]
  const float* expert_weights;  // [num_tokens, top_k]
  void* output;                 // [num_tokens, hidden_size] FP16
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  int32_t bits;                 // 4 or 8
  int32_t group_size;           // 32, 64, 128, or -1
  bool has_zero_point;
  bool zeros_are_fp16;
  float swiglu_limit;           // <= 0 disables clamp
  OnecatQuantLayout layout;     // ROW_MAJOR, AWQ_QPN, or MARLIN
  const float* per_expert_scale;  // Optional [num_experts] FP32 (NULL => 1.0f)
  OnecatMoeActivation activation; // 0 = SwiGLU, 1 = GeGLU (gelu_tanh)
} OnecatMoeWna16Desc;

OnecatStatus onecat_moe_wna16_forward(OnecatSession sess,
                                      const OnecatMoeWna16Desc* desc,
                                      OnecatStream stream);

// ---- Wave-F1 Full 15-Format Native GGUF MoE (__dp4a + Fused SwiGLU->Q8_1) ----
typedef struct OnecatMoeGgufDesc {
  const void* hidden_states;    // [num_tokens, hidden_size] FP16
  const void* w13_weight;       // [num_experts, 2*inter, hidden_blocks] raw GGML
  const void* w2_weight;        // [num_experts, hidden, inter_blocks] raw GGML
  const int32_t* expert_ids;    // [num_tokens, top_k]
  const float* expert_weights;  // [num_tokens, top_k]
  void* output;                 // [num_tokens, hidden_size] FP16
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float swiglu_limit;           // <= 0 disables clamp
  OnecatGgmlType w13_type;      // Supports mixed quant (e.g. w13=IQ3_S, w2=IQ4_XS/Q4_K)
  OnecatGgmlType w2_type;
} OnecatMoeGgufDesc;

OnecatStatus onecat_moe_gguf_forward(OnecatSession sess,
                                     const OnecatMoeGgufDesc* desc,
                                     OnecatStream stream);

// ---- Wave-2.2.1 Native NVFP4 Skinny & Grouped MoE (Decode + Prefill) ----
// Scale format of the NVFP4 expert block scales (`scale_format` field of the
// descriptors below). 0 = FP8 E4M3 raster, one byte per 16 weights (default).
// 1 = six-bit planes in the card order (base + 6-bit delta per row; as many
// bytes per expert as the raw planes, about a quarter fewer than the FP8 raster,
// see kernels/moe/skinny_moe_nvfp4_s6.cuh). A kernel that cannot read
// a format returns ONECAT_ERR_INVALID_ARG.
#define ONECAT_NVFP4_SCALES_FP8 0
#define ONECAT_NVFP4_SCALES_S6_PLANES 1

typedef struct OnecatMoeNvfp4PrepackDesc {
  const void* raw_codes;   // [num_experts, n_rows, k_cols/2] uint8 RAW E2M1
  const void* raw_scales;  // [num_experts, n_rows, k_cols/16] uint8 FP8 E4M3FN
  void* dst_qcodes;        // QPN2 [E, N/32, K/16, 32] uint2 (or VEC4 interleaved)
  void* dst_qscales;       // QPN2 [E, N/32, K/16, 32] uint8 (or VEC4 uint32)
  int32_t num_experts;
  int32_t n_rows;          // Full N (W13: 2 * inter_size; W2: hidden_size)
  int32_t k_cols;
  bool vec4_interleaved;   // true = gate+up VEC4 (W13) or K-pair VEC4 (W2)
  bool is_w13;             // Only used when vec4_interleaved=true
  OnecatQuantLayout layout;  // NVFP4_FRAG75 = Turing fragment order (the other
                             // fields of the Volta formats are then ignored);
                             // anything else = QPN2 / VEC4 (Volta)
  OnecatQuantLayout source_layout;  // FRAG75 only: format of raw_codes / raw_scales,
                                     // NVFP4_RAW or NVFP4_QPN2 (non-vec4, as stored
                                     // in .1cw files); anything else is rejected
  int32_t scale_format;  // ONECAT_NVFP4_SCALES_*: format of raw_scales AND of dst_qscales.
                         // 0 = FP8 raster; 1 = raw six-bit planes (crates/onecat-weights/
                         // src/scale_planes.rs) in, card-order planes out (same size per
                         // expert as the raw planes); needs source_layout NVFP4_RAW and the VEC4 or FRAG75
                         // layout
} OnecatMoeNvfp4PrepackDesc;

OnecatStatus onecat_moe_nvfp4_qpn_prepack(
    const OnecatMoeNvfp4PrepackDesc* desc, OnecatStream stream);

typedef struct OnecatMoeSkinnyNvfp4W13Desc {
  const void* x;               // [num_tokens, hidden_size] FP16
  const void* w13_qcodes;      // QPN2 (or VEC4) packed E2M1 codes
  const void* w13_qscales;     // QPN2 (or VEC4) FP8 E4M3FN scales
  const float* w13_gscales;    // Optional [num_experts] FP32 global scales
  float w13_global_scale_host; // Applied when w13_gscales == NULL
  const int32_t* perm;         // [S] sorted slot indices
  const int32_t* gids;         // [max_groups] active expert IDs
  const int32_t* goff;         // [max_groups + 1] CSR group offsets
  void* inter_slots;           // [S, inter_size] FP16 SwiGLU output
  int32_t num_tokens;
  int32_t num_experts;
  int32_t hidden_size;
  int32_t inter_size;
  int32_t top_k;
  float swiglu_limit;          // <= 0 disables clamp
  bool vec4_interleaved;       // true = VEC4 gate+up interleaved layout
  OnecatQuantLayout layout;     // NVFP4_FRAG75 = Turing fragment order, else QPN2/VEC4
  int32_t scale_format;        // ONECAT_NVFP4_SCALES_* of w13_qscales
} OnecatMoeSkinnyNvfp4W13Desc;

OnecatStatus onecat_moe_skinny_nvfp4_w13_swiglu(
    const OnecatMoeSkinnyNvfp4W13Desc* desc, OnecatStream stream);

typedef struct OnecatMoeSkinnyNvfp4W2Desc {
  void* p2p_ll_handle;         // Optional P2P-LL handle for direct-push HCX
  const void* inter_slots;     // [S, inter_size] FP16
  const void* w2_qcodes;       // QPN2 (or VEC4) packed E2M1 codes
  const void* w2_qscales;      // QPN2 (or VEC4) FP8 E4M3FN scales
  const float* w2_gscales;     // Optional [num_experts] FP32 global scales
  float w2_global_scale_host;  // Applied when w2_gscales == NULL
  const float* topk_weights;   // [num_tokens, top_k] FP32 routing weights
  const int32_t* perm;         // [S] sorted slot indices
  const int32_t* gids;         // [max_groups] active expert IDs
  const int32_t* goff;         // [max_groups + 1] CSR group offsets
  const void* hidden_x;        // Optional [num_tokens, hidden_size] FP16
  const void* shared_act;      // Optional [num_tokens, inter_size] FP16
  const void* shared_down_w;   // Optional [hidden_size, inter_size] FP16
  const void* shared_gate_w;   // Optional [hidden_size] FP16
  void* output;                // [num_tokens, hidden_size] FP16
  void* workspace;             // Optional zero-atomic W2 scratch workspace (NULL -> fallback)
  size_t workspace_bytes;      // Size in bytes of `workspace`
  int32_t num_tokens;
  int32_t hidden_size;
  int32_t inter_size;
  int32_t top_k;
  int32_t num_experts;
  bool vec4_packed;            // true = K-pair VEC4 QPN2 layout
  OnecatQuantLayout layout;     // NVFP4_FRAG75 = Turing fragment order, else QPN2/VEC4
  int32_t scale_format;        // ONECAT_NVFP4_SCALES_* of w2_qscales
} OnecatMoeSkinnyNvfp4W2Desc;

OnecatStatus onecat_moe_skinny_nvfp4_w2(
    const OnecatMoeSkinnyNvfp4W2Desc* desc, OnecatStream stream);

typedef struct OnecatMoeNvfp4GroupedDesc {
  const void* hidden_states;      // [num_tokens, hidden_size] FP16
  const void* w13_codes;          // [E, ...] RAW or QPN2 (or VEC4) NVFP4 codes
  const void* w13_scales;         // [E, ...] FP8 E4M3FN scales
  const float* w13_gscales;       // Optional [E] FP32 global scales
  float w13_global_scale_host;    // Applied when w13_gscales == NULL
  const void* w2_codes;           // [E, ...] RAW or QPN2 (or VEC4) NVFP4 codes
  const void* w2_scales;          // [E, ...] FP8 E4M3FN scales
  const float* w2_gscales;        // Optional [E] FP32 global scales
  float w2_global_scale_host;     // Applied when w2_gscales == NULL
  const int32_t* expert_ids;      // [num_tokens, top_k]
  const float* expert_weights;    // [num_tokens, top_k]
  const void* shared_out;         // Optional [num_tokens, hidden_size] FP16
  const void* shared_gate_logits; // Optional [num_tokens] FP16 (NULL -> ungated)
  void* output;                   // [num_tokens, hidden_size] FP16
  void* workspace;
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float swiglu_limit;             // <= 0 disables clamp
  OnecatQuantLayout layout;       // NVFP4_RAW or NVFP4_QPN2
  bool vec4_interleaved;          // true = VEC4 QPN2 layout for W13 & W2
  const float* per_expert_scale;  // Optional [num_experts] FP32 (NULL => 1.0f)
  OnecatMoeActivation activation; // 0 = SwiGLU, 1 = GeGLU (gelu_tanh)
  int32_t scale_format;           // ONECAT_NVFP4_SCALES_* of w13_scales and w2_scales
} OnecatMoeNvfp4GroupedDesc;

OnecatStatus onecat_moe_nvfp4_grouped_forward(
    OnecatSession sess, const OnecatMoeNvfp4GroupedDesc* desc,
    OnecatStream stream);

// ---- Wave-2.2.1 Dense FP16 / BF16 MoE Forward (Zero BF16 Overflow) ----
typedef struct OnecatMoeDenseDesc {
  const void* hidden_states;    // [num_tokens, hidden_size] FP16
  const void* w13_weight;       // [num_experts, 2*inter, hidden] FP16 or BF16
  const void* w2_weight;        // [num_experts, hidden, inter] FP16 or BF16
  const int32_t* expert_ids;    // [num_tokens, top_k]
  const float* expert_weights;  // [num_tokens, top_k]
  void* output;                 // [num_tokens, hidden_size] FP16 or FP32
  void* workspace;              // Scratch [num_tokens * top_k * inter * 2] bytes
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float swiglu_limit;           // <= 0 disables clamp
  OnecatDtype weight_dtype;     // ONECAT_DTYPE_FP16 or ONECAT_DTYPE_BF16
  bool out_fp32;
} OnecatMoeDenseDesc;

OnecatStatus onecat_moe_dense_forward(OnecatSession sess,
                                      const OnecatMoeDenseDesc* desc,
                                      OnecatStream stream);

// ---- Wave-2.2.4 GPU-Resident FP16 GeGLU MoE (CUDA-Graph Capturable) ----
// Optional `per_expert_scale` ([num_experts] FP32 device pointer, NULL = 1.0f).
OnecatStatus onecat_moe_fp16_geglu_forward(OnecatSession sess,
                                           const OnecatMoeDenseDesc* desc,
                                           const float* per_expert_scale,
                                           OnecatStream stream);

// ---- Softcapped SwiGLU MoE (NVFP4 RAW & Dense FP16/BF16) ----
// Exact formula: (gate_cap * tanh(g / gate_cap)) * sigmoid(g) * (up_cap * tanh(u / up_cap))
typedef struct OnecatMoeNvfp4SoftcapDesc {
  const void* hidden_states;      // [num_tokens, hidden_size] FP16
  const void* w13_codes;          // [E, 2*inter, hidden/2] uint8 NVFP4 RAW
  const void* w13_scales;         // [E, 2*inter, hidden/16] FP8 E4M3FN
  const float* w13_gscales;       // Optional [E] FP32 global scales
  float w13_global_scale_host;    // Applied when w13_gscales == NULL
  const void* w2_codes;           // [E, hidden, inter/2] uint8 NVFP4 RAW
  const void* w2_scales;          // [E, hidden, inter/16] FP8 E4M3FN
  const float* w2_gscales;        // Optional [E] FP32 global scales
  float w2_global_scale_host;     // Applied when w2_gscales == NULL
  const int32_t* expert_ids;      // [num_tokens, top_k]
  const float* expert_weights;    // [num_tokens, top_k]
  void* output;                   // [num_tokens, hidden_size] FP16
  void* workspace;                // Scratch >= num_tokens * top_k * inter * 2 bytes
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float gate_softcap;             // <= 0 disables gate tanh softcap
  float up_softcap;               // <= 0 disables up tanh softcap
  OnecatQuantLayout layout;       // ONECAT_LAYOUT_NVFP4_RAW
} OnecatMoeNvfp4SoftcapDesc;

OnecatStatus onecat_moe_nvfp4_softcap_forward(
    OnecatSession sess, const OnecatMoeNvfp4SoftcapDesc* desc,
    OnecatStream stream);

typedef struct OnecatMoeDenseSoftcapDesc {
  const void* hidden_states;    // [num_tokens, hidden_size] FP16
  const void* w13_weight;       // [num_experts, 2*inter, hidden] FP16 or BF16
  const void* w2_weight;        // [num_experts, hidden, inter] FP16 or BF16
  const int32_t* expert_ids;    // [num_tokens, top_k]
  const float* expert_weights;  // [num_tokens, top_k]
  void* output;                 // [num_tokens, hidden_size] FP16 or FP32
  void* workspace;              // Scratch >= num_tokens * top_k * inter * 2 bytes
  size_t workspace_bytes;
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  int32_t intermediate_size;
  float gate_softcap;           // <= 0 disables gate tanh softcap
  float up_softcap;             // <= 0 disables up tanh softcap
  OnecatDtype weight_dtype;     // ONECAT_DTYPE_FP16 or ONECAT_DTYPE_BF16
  bool out_fp32;
} OnecatMoeDenseSoftcapDesc;

OnecatStatus onecat_moe_dense_softcap_forward(
    OnecatSession sess, const OnecatMoeDenseSoftcapDesc* desc,
    OnecatStream stream);

#ifdef __cplusplus
}
#endif
