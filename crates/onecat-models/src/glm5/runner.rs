// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — GLM-5.3-Flash pipeline-stage runner: the model-neutral `ModelRunner` and
// `PipelineStage` face (`runner_model.rs`, `runner_stage.rs`) of `Glm5Stage`. It owns the pools
// the stage runs on and the staging of the step metadata:
//
// * the latent and pooled-key caches of the MLA layers, `kv_cache_bytes` worth of blocks;
// * the recurrent state of the KDA layers, in the shared `HybridGdnPool`;
// * the fixed device buffers of the step metadata (`StepDeviceStaging`);
// * on the last stage the LM head (`Glm5Head` over `UnifiedLmHead`).
//
// Sizes follow from the plan, the config and the weights; nothing is reserved "just in case".

use std::ops::Range;

use anyhow::{Result, bail};
use onecat_ops::{DeviceMutPtr, DevicePtr, Session};
use onecat_plan::{
    LayerKind, LmHeadAccelPolicy, LmHeadTop1Policy, ModelConfig, ModelFamily, SM70ExecutionPlan,
    VramBudget,
};
use onecat_weights::WeightArena;

use super::hc::STREAMS;
use super::{
    Glm5Batch, Glm5Head, Glm5HeadCapacity, Glm5LayerSpec, Glm5Stage, Glm5StageCapacity,
    Glm5StageScratch, Glm5StageState,
};
use crate::GraphCaptureDims;
use crate::blocks::{HybridGdnPool, StepDeviceStaging, StepStagingConfig, resolve_max_batch};

/// One usable block and the reserved padding block that graph replay points idle rows at.
const MIN_KV_BLOCKS: usize = 2;

/// Sizes and policies of a runner, from the execution plan.
#[derive(Debug, Clone, Copy)]
pub struct Glm5RunnerConfig {
    /// Most tokens of one step (the prefill chunk, at least one token per sequence).
    pub max_step_tokens: usize,
    /// Most sequences in flight; each gets one KDA and indexer-ring slot.
    pub max_batch: usize,
    pub max_context: usize,
    /// Tokens per latent-cache block.
    pub block_size: usize,
    /// Bytes the MLA caches of the stage may take.
    pub kv_cache_bytes: usize,
    /// Speculative tokens a step may add to the indexer ring.
    pub spec_tokens: usize,
    pub lm_head_policy: LmHeadAccelPolicy,
    pub top1_policy: LmHeadTop1Policy,
}

impl Glm5RunnerConfig {
    /// The runner handles one device per stage, without a prefix cache; a plan that asks for more
    /// is refused rather than served wrongly.
    pub fn from_plan(plan: &SM70ExecutionPlan) -> Result<Self> {
        if plan.tp_size != 1 {
            bail!(
                "the GLM runner serves one device per pipeline stage, plan has TP={}",
                plan.tp_size
            );
        }
        if plan.enable_prefix_cache {
            bail!(
                "the GLM runner has no prefix cache yet (state snapshots of KDA and indexer rings)"
            );
        }
        let max_batch = resolve_max_batch(plan);
        Ok(Self {
            max_step_tokens: plan.prefill_chunk.max(max_batch),
            max_batch,
            max_context: plan.max_context,
            block_size: plan.block_size,
            kv_cache_bytes: plan.vram.kv_cache_bytes as usize,
            spec_tokens: plan.mtp_steps,
            lm_head_policy: plan.accel.lm_head.policy,
            top1_policy: plan.accel.lm_head_top1.policy,
        })
    }
}

pub struct Glm5Runner {
    pub(super) stage: Glm5Stage,
    pub(super) scratch: Glm5StageScratch,
    // The state views `kda_pool`, so it is declared (and dropped) first.
    pub(super) state: Glm5StageState,
    pub(super) kda_pool: HybridGdnPool,
    pub(super) head: Option<Glm5Head>,
    pub(super) step_io: StepDeviceStaging,
    /// Owns the memory the stage's weight pointers point into.
    _arena: WeightArena,
    pub(super) layers: Range<usize>,
    pub(super) total_layers: usize,
    pub(super) block_size: i32,
    pub(super) usable_kv_blocks: usize,
    pub(super) dummy_kv_block: i32,
    pub(super) dummy_state_slot: i32,
    pub(super) graph_max_kv_len: i32,
    /// Bytes of the streams of one token, the message between two stages.
    pub(super) stream_bytes_per_token: usize,
}

impl Glm5Runner {
    pub fn from_plan(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
    ) -> Result<Self> {
        Self::new(sess, arena, model_cfg, &Glm5RunnerConfig::from_plan(plan)?)
    }

    pub fn new(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        config: &Glm5RunnerConfig,
    ) -> Result<Self> {
        if model_cfg.family != ModelFamily::Glm5Next {
            bail!("the GLM runner cannot run a {:?} model", model_cfg.family);
        }
        let stream = sess.compute_stream();
        let layers = stage_layers_of(&arena, model_cfg)?;
        let spec = Glm5LayerSpec::from_model_config(model_cfg);
        let stage = Glm5Stage::resolve(&arena, model_cfg, &spec, layers.clone())?;

        let kda_pool =
            HybridGdnPool::alloc(sess, &stage.kda_pool_config(config.max_batch), stream)?;
        let total_kv_blocks = kv_blocks(&spec, &layers, model_cfg, config)?;
        let block_size = config.block_size as i32;
        let capacity = Glm5StageCapacity {
            max_tokens: config.max_step_tokens as i32,
            max_context: config.max_context as i32,
            block_size,
            num_blocks: total_kv_blocks as i32,
            indexer_ring: (spec.mla.indexer.pool as usize + config.spec_tokens)
                .next_multiple_of(spec.mla.indexer.pool as usize) as i32,
        };
        let scratch = Glm5StageScratch::new(sess, &stage, &capacity, stream)?;
        let state = Glm5StageState::new(sess, &stage, &capacity, &kda_pool, stream)?;
        let total_layers = model_cfg.num_hidden_layers;
        let head = (layers.end == total_layers)
            .then(|| {
                Glm5Head::new(
                    sess,
                    &arena,
                    model_cfg,
                    &spec.hc,
                    &Glm5HeadCapacity {
                        max_tokens: config.max_step_tokens,
                        max_logit_rows: config.max_batch,
                        lm_head_policy: config.lm_head_policy,
                        top1_policy: config.top1_policy,
                    },
                    stream,
                )
            })
            .transpose()?;

        let usable_kv_blocks = total_kv_blocks - 1;
        let dummy_kv_block = usable_kv_blocks as i32;
        let dummy_state_slot = kda_pool.dummy_slot;
        let step_io = StepDeviceStaging::alloc(
            sess,
            &StepStagingConfig {
                max_step_tokens: config.max_step_tokens,
                max_batch: config.max_batch,
                max_pad_tokens: config.max_batch,
                max_blocks_per_seq_cap: config.max_context.div_ceil(config.block_size) + 1,
                dummy_kv_block,
                dummy_state_slot,
                has_slot_mapping: false,
                has_state_slots: true,
                has_token_to_seq: true,
                has_mrope_positions: false,
            },
            stream,
        )?;
        Ok(Self {
            stage,
            scratch,
            state,
            kda_pool,
            head,
            step_io,
            _arena: arena,
            layers,
            total_layers,
            block_size,
            usable_kv_blocks,
            dummy_kv_block,
            dummy_state_slot,
            graph_max_kv_len: config.max_context as i32,
            stream_bytes_per_token: STREAMS * spec.hc.hidden_size as usize * 4,
        })
    }

    /// The step's metadata on the device, as the layers read it.
    pub(super) fn batch(&self, dims: GraphCaptureDims) -> Glm5Batch {
        Glm5Batch {
            block_table: DevicePtr::from_buf(&self.step_io.d_block_table),
            state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots),
            query_start_loc: DevicePtr::from_buf(&self.step_io.d_query_start_loc),
            token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq),
            positions: DevicePtr::from_buf(&self.step_io.d_positions),
            num_seqs: dims.num_seqs,
            num_tokens: dims.num_tokens,
            max_blocks_per_seq: dims.max_blocks_per_seq,
        }
    }

    /// The streams `[T, 4, hidden]` FP32 the stage reads from the previous stage and hands to the
    /// next: one buffer, so the handover needs no copy in or out of the stage.
    pub(super) fn streams(&self) -> (DeviceMutPtr, usize) {
        let streams = self.scratch.streams();
        (DeviceMutPtr::from_buf(streams), streams.len())
    }

    pub(super) fn is_first(&self) -> bool {
        self.layers.start == 0
    }

    pub(super) fn is_last(&self) -> bool {
        self.layers.end == self.total_layers
    }
}

/// The contiguous layers of the stage, from the tensors its arena holds.
fn stage_layers_of(arena: &WeightArena, cfg: &ModelConfig) -> Result<Range<usize>> {
    let present: Vec<usize> = (0..cfg.num_hidden_layers)
        .filter(|i| arena.has(&format!("layers.{i}.input_layernorm.weight")))
        .collect();
    let (Some(&first), Some(&last)) = (present.first(), present.last()) else {
        bail!("the weight arena holds no `layers.*.input_layernorm.weight`");
    };
    if last + 1 - first != present.len() {
        bail!("the weight arena's layers are not contiguous: {present:?}");
    }
    Ok(first..last + 1)
}

/// Blocks (including the padding block) the MLA caches of `layers` get from `kv_cache_bytes`.
fn kv_blocks(
    spec: &Glm5LayerSpec,
    layers: &Range<usize>,
    cfg: &ModelConfig,
    config: &Glm5RunnerConfig,
) -> Result<usize> {
    let mla_layers = cfg.layer_types[layers.clone()]
        .iter()
        .filter(|kind| **kind == LayerKind::MlaAttention)
        .count();
    if mla_layers == 0 {
        bail!(
            "stage {layers:?} has no MLA layer, its KV pool would be unbounded; GLM has MLA in every fourth layer, so the planner must not produce such a layer split"
        );
    }
    let block_bytes = mla_layers * spec.mla.cache_bytes_per_block(config.block_size as i32);
    VramBudget::require_blocks(config.kv_cache_bytes / block_bytes, MIN_KV_BLOCKS)
}
