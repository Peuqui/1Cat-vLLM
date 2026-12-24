// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Deterministic SM70 Execution Planner & Configuration crate.

pub mod accel;
pub mod backend;
pub mod capabilities;
mod capacity;
pub mod config;
mod config_detect;
pub mod deepseek_layout;
mod device_probe;
mod draft_ring;
#[cfg(test)]
mod draft_row_fp16_tests;
#[cfg(any(test, feature = "test-support"))]
pub mod fixtures;
mod generic_budget;
mod glimmer_budget;
mod glm_budget;
#[cfg(test)]
mod glm_c1_plan_tests;
#[cfg(test)]
mod glm_drafter_budget_tests;
#[cfg(test)]
mod glm_int8_budget_tests;
mod glm_scratch;
mod glm_scratch_layout;
#[cfg(test)]
mod glm_scratch_layout_tests;
mod glm_scratch_steps;
#[cfg(test)]
mod glm_scratch_steps_tests;
#[cfg(test)]
mod glm_split_plan_tests;
mod glm_split_scratch;
#[cfg(test)]
mod glm_split_scratch_tests;
#[cfg(test)]
mod glm_step_budget_tests;
mod glm_tp;
#[cfg(test)]
mod glm_tp_budget_tests;
#[cfg(test)]
mod glm_tp_plan_tests;
#[cfg(test)]
mod glm_tp_weights_tests;
mod glm_weights;
mod glm_workspace;
#[cfg(test)]
mod glm_workspace_tests;
pub mod host_kv_budget;
mod host_resident;
pub mod inkling2_layout;
pub mod lane;
mod lane_policy;
mod layer_types;
pub mod mistral5_config;
pub mod model_config;
mod nvfp4_scales;
pub mod plan;
mod pp_stages;
mod prefill_halves;
mod prefix_budget;
#[cfg(any(test, feature = "test-support"))]
pub mod test_env;
pub use prefix_budget::compute_dynamic_prefix_gdn_slots_plan;
pub mod qsa_index;
mod quantized_layers;
mod qwen4_budget;
mod qwen4_rope;
pub mod recipe;
pub mod scheduler_config;
mod scratch_layout;
#[cfg(test)]
mod scratch_layout_tests;
mod short_prompt_chunking;
mod spec_drafter;
mod spec_policy;
#[cfg(test)]
mod spec_policy_tests;
pub mod stage_layout;
pub mod state_pool_budget;
pub mod topology;
mod tp_split;
mod vision_buffers;
#[cfg(test)]
mod vision_buffers_tests;
mod vision_pack;
pub mod vision_switch;
mod vision_workspace;
#[cfg(test)]
mod vision_workspace_tests;
mod vram_budget;

pub use accel::{
    AccelDecision, AccelerationProfile, AccelerationRegistry, CommAccelPolicy, GemmAccelPolicy,
    LmHeadAccelPolicy, LmHeadTop1Policy, MoeAccelPolicy, ONECW_TP_SIZE_OFFSET, SpecAccelPolicy,
    locate_draft_dir, pack_has_dflash2,
};
pub use backend::{
    ArchBackend, BackendCapabilities, backend_mismatch, ensure_backend_serves_stage,
    resolve_backend_library, resolve_backend_library_with_env,
};
pub use capabilities::ModelCapabilities;
pub use capacity::{
    MIN_KV_BLOCKS, VISION_WORKSPACE_HEADROOM_BYTES, blocks_for_context, dflash2_rope_table_bytes,
    native_context_tokens, post_kv_aux_headroom_bytes,
};
pub use config::{DEFAULT_PREFIX_SNAPSHOT_SLOTS, EngineConfig, HostMemory, KvCodecKind};
pub use deepseek_layout::{
    dsv41_compress_ratio, dsv41_default_pp_split, dsv41_is_kv_source, dsv41_kv_source_of,
    dsv41_pp_layout_problem, dsv41_stage_comp_cache_ratios,
};
pub use draft_ring::DraftRingLayout;
pub use generic_budget::{MAX_PREFIX_POOL_SLOTS, verify_step_tokens};
pub use glm_budget::{
    GLM_KV_SCALE_GROUP, INDEXER_SCORES_BUDGET_BYTES, INDEXER_SPLIT_MIN_CONTEXT_TOKENS,
    INDEXER_SPLIT_MIN_ROWS, check_kv_scale_width, glm_indexer_owned, glm_kv_scale_bytes,
    glm_kv_value_bytes, glm_max_batch, glm_state_slots, glm_step_tokens, indexer_ring_tokens,
    indexer_rows_split, indexer_score_rows, kda_replay_slot_bytes, kda_slot_bytes,
    mla_kv_bytes_per_block, mla_slot_bytes,
};
pub use glm_scratch::{
    GLM_ATTN_WORKSPACE_BYTES, GLM_HC_MIX_COLS, GLM_HC_SCALES, GLM_HC_STREAMS,
    GLM_INDEXER_SCORE_BYTES, GLM_KDA_GATE_RANK, GLM_PHASE_DENSE, GLM_PHASE_EMBED, GLM_PHASE_HEAD,
    GLM_PHASE_KDA, GLM_PHASE_MLA, GLM_PHASE_MOE, GlmHeadScratchBytes, GlmScratchDims,
    GlmStageLayers, GlmStageScratchBytes, GlmStageScratchLayout, GlmStageScratchSlots,
    HcScratchBytes, HcScratchSlots, IndexerDims, IndexerOwned, IndexerScratchBytes,
    IndexerScratchSlots, KdaScratchBytes, KdaScratchSlots, MlaDims, MlaScratchBytes,
    MlaScratchSlots, MlpScratchBytes, MlpScratchSlots, MoeScratchBytes, MoeScratchSlots, PlaceFn,
    aux_taps_bytes, glm_head_scratch_bytes, glm_stage_scratch_bytes, hc_scratch_bytes,
    indexer_row_width, indexer_scores_bytes, indexer_scratch_bytes, indexer_topk_pools,
    kda_bfg_width, kda_scratch_bytes, mla_scratch_bytes, mlp_scratch_bytes, moe_scratch_bytes,
};
pub use glm_split_scratch::{GlmScratchBytes, GlmSplitScratchLayout, glm_split_rows};
pub use glm_tp::GlmTpDims;
pub use glm_weights::{
    GLM5_DRAFTER_EMBEDDING, GLM5_DRAFTER_SIDECAR, GlmPackedTensor, ONECW_TENSOR_ALIGN,
    glm_arena_bytes, glm_embedding_tensor, glm_expert_scale_shape, glm_head_tensors,
    glm_layer_tensors,
};
pub use glm_workspace::GLM_KDA_CHUNK_MIN_WINDOW;
pub use host_kv_budget::{
    HostKvPlan, HostKvTierMode, compact_kv_page_bytes, kv_replica_group_size,
    resolve_dflash2_draft_kv_codec, resolve_mtp_draft_kv_codec,
};
pub use inkling2_layout::{Inkling2CacheLayout, LoopBlendSelection};
pub use lane::{PrefillLanePlan, PrefillLaneTier};
pub use model_config::{LayerKind, ModelConfig, ModelFamily, QuantScheme};
pub use nvfp4_scales::{
    GEMMA4_EXPERT_SCALES, GLM_EXPERT_SCALES, INKLING2_EXPERT_SCALES, Nvfp4Scales,
    QPN2_EXPERT_SCALES, QWEN4_EXPERT_SCALES,
};
pub use plan::{
    ContextCapacityBounds, DEFAULT_GRAPH_BUCKETS, KernelSelection, SM70ExecutionPlan, VramBudget,
};
pub use pp_stages::{PpStage, PpStagePlan, StageLayers, pipeline_layer_split};
pub use prefill_halves::{
    PARTNER_BUILD_BYTES, PARTNER_SESSION_BYTES, SPLIT_ROW_ALIGN, partner_capacity, split_head_rows,
    split_reduces_on_copy_engines, split_stage_bytes,
};
pub use qsa_index::{QSA_INDEX_DIM, QsaIndexLayout, QsaIndexMode, QsaIndexer, QsaSelectPlan};
pub use quantized_layers::{FP8_BLOCK, LinearFormat, MXFP8_BLOCK_K, QuantizedLayers};
pub use qwen4_rope::{Qwen4Rope, Qwen4RopeSource};
pub use recipe::{AttentionKind, MacroBlockDesc, ModelRecipe, ResidualKind, SpecDraftKind};
pub use scheduler_config::{
    DEFAULT_PREFILL_OVERLAP_MIN_TOKENS, DEFAULT_PREFIX_STATE_VRAM_RATIO,
    DEFAULT_SCHEDULE_CONSERVATIVENESS, HybridCheckpointLevelKind, MAX_PREFIX_STATE_VRAM_RATIO,
    MAX_SCHEDULE_CONSERVATIVENESS, MIN_PREFILL_OVERLAP_TOKENS, MIN_PREFIX_STATE_VRAM_RATIO, PdRole,
    RadixEvictionPolicyKind, SchedulePolicyKind, SchedulerPolicyConfig,
};
pub use scratch_layout::{
    PersistentScratch, PhasedScratch, SCRATCH_ALIGN, ScratchLayout, ScratchLife, ScratchPhase,
    ScratchPlacement, ScratchSlot, ScratchSteps, scratch_aligned,
};
pub use short_prompt_chunking::ShortPromptChunking;
pub use spec_drafter::{
    DRAFT_RING_PAGE, DRAFT_WORKSPACE_BYTES, DraftRowProjection, DrafterEngineBytes, DrafterPlan,
    DrafterRankDims, Qpn8CopyBytes, SELECTOR_TOP_K, qpn8_copy_bytes, qpn8_serves,
};
pub use spec_policy::{ThroughputRule, VerifyLengthConfig, VerifyLengthParams};
pub use stage_layout::{DEFAULT_TP_WIDTH, StageLayout, VALID_TP_WIDTHS};
pub use state_pool_budget::{
    MAX_L1_LARGE_STATE_SLOTS, MAX_L1_SMALL_STATE_SLOTS, MAX_L2_HOST_STATE_SLOTS, PrefixStateBudget,
    PrefixStateKind, SWA_HOST_META_HEADER_BYTES, compute_safe_host_ram_bytes,
    compute_unified_prefix_state_slots, estimate_prefix_state_slot_bytes,
    probe_safe_host_ram_bytes, resolve_l2_state_pool_budget,
};
pub use topology::TopologyConfig;
pub use tp_split::{TpSplit, split_extent};
pub use vision_buffers::{
    VISION_BATCH_MERGED_TOKENS, VISION_ROWS_PER_CHUNK, VisionBufferBytes, VisionBuffers,
    VisionDequantBytes, VisionWorkspaceDims, dequant_workspace_bytes,
};
pub use vision_pack::{STAGE_INFO_VISION_TOWER, VisionTowerInPack, vision_tower_of_tensors};
pub use vision_workspace::{
    GLM_PHASE_VISION, VISION_TOWER_PREFIX, VisionBufferSlots, VisionWorkspaceCapacity,
};
pub use vram_budget::{DEFAULT_AUTO_MAX_CONCURRENCY, format_tight_capacity_warning};
