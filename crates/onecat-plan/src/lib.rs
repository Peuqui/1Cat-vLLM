// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Deterministic SM70 Execution Planner & Configuration crate.

pub mod accel;
pub mod backend;
pub mod capabilities;
mod capacity;
pub mod config;
mod draft_ring;
#[cfg(any(test, feature = "test-support"))]
pub mod fixtures;
mod generic_budget;
mod glm_budget;
#[cfg(test)]
mod glm_drafter_budget_tests;
#[cfg(test)]
mod glm_int8_budget_tests;
mod glm_scratch;
mod glm_scratch_steps;
#[cfg(test)]
mod glm_scratch_steps_tests;
#[cfg(test)]
mod glm_step_budget_tests;
mod glm_weights;
pub mod inkling2_layout;
pub mod lane;
mod layer_types;
pub mod model_config;
mod nvfp4_scales;
pub mod plan;
mod pp_stages;
mod quantized_layers;
mod qwen4_budget;
mod scratch_layout;
#[cfg(test)]
mod scratch_layout_tests;
mod short_prompt_chunking;
mod spec_drafter;
mod spec_policy;
#[cfg(test)]
mod spec_policy_tests;
#[cfg(any(test, feature = "test-support"))]
pub mod test_env;
mod vram_budget;

pub use accel::{
    AccelDecision, AccelerationProfile, AccelerationRegistry, CommAccelPolicy, GemmAccelPolicy,
    LmHeadAccelPolicy, LmHeadTop1Policy, MoeAccelPolicy, SpecAccelPolicy, locate_draft_dir,
    pack_has_dflash2,
};
pub use backend::{
    ArchBackend, BackendCapabilities, resolve_backend_library, resolve_backend_library_with_env,
};
pub use capabilities::ModelCapabilities;
pub use capacity::{MIN_KV_BLOCKS, blocks_for_context, native_context_tokens};
pub use config::{
    DEFAULT_PREFILL_OVERLAP_MIN_TOKENS, DEFAULT_PREFIX_SNAPSHOT_SLOTS, EngineConfig, HostMemory,
    KvCodecKind,
};
pub use draft_ring::DraftRingLayout;
pub use generic_budget::{MAX_PREFIX_POOL_SLOTS, verify_step_tokens};
pub use glm_budget::{
    GLM_KV_SCALE_GROUP, INDEXER_SCORES_BUDGET_BYTES, check_kv_scale_width, glm_indexer_owned,
    glm_kv_scale_bytes, glm_kv_value_bytes, glm_max_batch, glm_state_slots, glm_step_tokens,
    indexer_ring_tokens, indexer_score_rows, kda_replay_slot_bytes, kda_slot_bytes,
    mla_kv_bytes_per_block, mla_slot_bytes,
};
pub use glm_scratch::{
    GLM_ATTN_WORKSPACE_BYTES, GLM_HC_MIX_COLS, GLM_HC_SCALES, GLM_HC_STREAMS,
    GLM_INDEXER_SCORE_BYTES, GLM_KDA_GATE_RANK, GLM_PHASE_DENSE, GLM_PHASE_EMBED, GLM_PHASE_HEAD,
    GLM_PHASE_KDA, GLM_PHASE_MLA, GLM_PHASE_MOE, GLM_WORKSPACE_BYTES, GlmHeadScratchBytes,
    GlmScratchDims, GlmStageLayers, GlmStageScratchBytes, GlmStageScratchLayout,
    GlmStageScratchSlots, HcScratchBytes, HcScratchSlots, IndexerDims, IndexerOwned,
    IndexerScratchBytes, IndexerScratchSlots, KdaScratchBytes, KdaScratchSlots, MlaDims,
    MlaScratchBytes, MlaScratchSlots, MlpScratchBytes, MlpScratchSlots, MoeScratchBytes,
    MoeScratchSlots, PlaceFn, aux_taps_bytes, glm_head_scratch_bytes, glm_stage_scratch_bytes,
    hc_scratch_bytes, indexer_row_width, indexer_scores_bytes, indexer_scratch_bytes,
    indexer_topk_pools, kda_bfg_width, kda_scratch_bytes, mla_scratch_bytes, mlp_scratch_bytes,
    moe_scratch_bytes,
};
pub use glm_weights::{
    GLM5_DRAFTER_EMBEDDING, GLM5_DRAFTER_SIDECAR, GlmPackedTensor, ONECW_TENSOR_ALIGN,
    glm_arena_bytes, glm_embedding_tensor, glm_expert_scale_shape, glm_head_tensors,
    glm_layer_tensors,
};
pub use inkling2_layout::Inkling2CacheLayout;
pub use lane::{PrefillLanePlan, PrefillLaneTier};
pub use model_config::{LayerKind, ModelConfig, ModelFamily, QuantScheme};
pub use nvfp4_scales::{
    GEMMA4_EXPERT_SCALES, GLM_EXPERT_SCALES, INKLING2_EXPERT_SCALES, Nvfp4Scales,
    QPN2_EXPERT_SCALES, QWEN4_EXPERT_SCALES,
};
pub use plan::{
    ContextCapacityBounds, DEFAULT_GRAPH_BUCKETS, EMBED_TOKENS_TENSOR, KernelSelection,
    SM70ExecutionPlan, VramBudget,
};
pub use pp_stages::{PpStage, PpStagePlan};
pub use quantized_layers::{FP8_BLOCK, LinearFormat, MXFP8_BLOCK_K, QuantizedLayers};
pub use scratch_layout::{
    PersistentScratch, PhasedScratch, SCRATCH_ALIGN, ScratchLayout, ScratchLife, ScratchPhase,
    ScratchPlacement, ScratchSlot, ScratchSteps, scratch_aligned,
};
pub use short_prompt_chunking::ShortPromptChunking;
pub use spec_drafter::{DRAFT_RING_PAGE, DRAFT_WORKSPACE_BYTES, DrafterPlan, SELECTOR_TOP_K};
pub use spec_policy::{ThroughputRule, VerifyLengthConfig, VerifyLengthParams, VerifyLengthRule};
pub use vram_budget::{DEFAULT_AUTO_MAX_CONCURRENCY, format_tight_capacity_warning};
