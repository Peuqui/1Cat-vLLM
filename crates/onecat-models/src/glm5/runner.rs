// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GLM-5.3-Flash pipeline-stage runner: the model-neutral `ModelRunner` and
// `PipelineStage` face (`runner_model.rs`, `runner_stage.rs`) of `Glm5Stage`. It owns the pools
// the stage runs on and the staging of the step metadata:
//
// * the latent and pooled-key caches of the MLA layers, `kv_blocks` blocks each (the planner's
//   block count, the same for every stage);
// * the recurrent state of the KDA layers, in the shared `HybridGdnPool`;
// * the fixed device buffers of the step metadata (`StepDeviceStaging`);
// * on the last stage the LM head (`Glm5Head` over `UnifiedLmHead`).
//
// Sizes follow from the plan, the config and the weights; nothing is reserved "just in case".

use std::ops::Range;

use anyhow::{Result, bail};
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{DeviceMutPtr, DevicePtr, Session, device_free_vram};
use onecat_plan::{
    DrafterScratchBytes, GlmTpDims, LayerKind, LmHeadAccelPolicy, LmHeadTop1Policy, MIN_KV_BLOCKS,
    ModelConfig, ModelFamily, SM70ExecutionPlan, VramBudget, blocks_for_context, glm_max_batch,
    glm_step_tokens, indexer_ring_tokens,
};
use onecat_vision::{GlmTowerParams, VisionModelMetadata, VisionTower, VisionWorkspace};
use onecat_weights::WeightArena;
use tracing::{info, warn};

use super::kv_copy::KvCopyBuffers;
use super::runner_draft::DraftSetup;
use super::runner_spec::{Glm5Spec, glm_spec_profile};
use super::two_part::{GLM_TWO_PART_MIN_TOKENS, Glm5TwoPart};
use super::{
    Glm5Batch, Glm5Head, Glm5HeadCapacity, Glm5LayerSpec, Glm5Stage, Glm5StageCapacity,
    Glm5StageScratch, Glm5StageState,
};
use crate::blocks::{
    AuxTapPlan, AuxTaps, HybridGdnPool, StepDeviceStaging, StepStagingConfig, VisionBridge,
};
use crate::{GraphCaptureDims, SpecProfile};

/// Sizes and policies of a runner, from the execution plan.
#[derive(Debug, Clone)]
pub struct Glm5RunnerConfig {
    /// What one rank of the stage holds: its width and the heads and widths it computes.
    pub tp: GlmTpDims,
    /// Most tokens of one step (the prefill chunk, at least one token per sequence).
    pub max_step_tokens: usize,
    /// Most sequences in flight; each gets one KDA and indexer-ring slot.
    pub max_batch: usize,
    pub max_context: usize,
    /// Snapshots of the KDA state the prefix cache restores a sequence from
    /// (`PrefixStateBudget::l1_gpu_slots`); zero without prefix cache.
    pub prefix_slots: usize,
    /// Tokens per latent-cache block.
    pub block_size: usize,
    /// Blocks of every MLA layer, the padding block included: the planner's `num_kv_blocks`, the
    /// bottleneck stage's count, so no stage allocates more than the plan budgeted for it.
    pub kv_blocks: usize,
    /// Draft tokens per speculative round (the plan's `mtp_steps`); zero without speculation. A
    /// verify step has `1 + spec_tokens` tokens per sequence, and the stage records them for the
    /// KDA replay, adds them to the indexer ring and keeps their logit rows.
    pub spec_tokens: usize,
    /// Layers after whose block a drafter tap is taken (its `target_layer_ids`); empty without a
    /// drafter. Each stage captures the taps of its own layers and hands every tap on.
    pub tap_layers: Vec<usize>,
    /// The tensors of the drafter's pack the loader keeps in host RAM
    /// (`DrafterPlan::host_resident_tensors`); empty without a drafter.
    pub drafter_host_tensors: Vec<String>,
    /// What the drafter works in on the last stage (`DrafterPlan::scratch_bytes`), which reserves it in
    /// its scratch; `None` without a drafter.
    pub drafter_scratch: Option<DrafterScratchBytes>,
    pub lm_head_policy: LmHeadAccelPolicy,
    pub top1_policy: LmHeadTop1Policy,
    /// Shortest prompt pass that runs in two parts on a stage of several PCIe cards; `None` keeps
    /// every pass whole.
    pub two_part_min_tokens: Option<usize>,
}

impl Glm5RunnerConfig {
    /// The stage runs on `plan.tp_size()` cards; a model dimension that width does not divide is an
    /// error naming it (`GlmTpDims`). The prefix cache needs the snapshot slots of the pipeline
    /// plan, and a plan without them is refused rather than served wrongly. A plan with
    /// `mtp_steps` draft tokens makes a speculative runner.
    pub fn from_plan(plan: &SM70ExecutionPlan, model_cfg: &ModelConfig) -> Result<Self> {
        let tp = GlmTpDims::new(model_cfg, plan.tp_size())?;
        // The tower and the rows it hands to the streams live on one card.
        if plan.stage_layout.own_stage() == 0
            && tp.width() > 1
            && model_cfg.vision_workspace.is_some()
        {
            bail!(
                "the vision tower runs on a first stage of one card, the plan gives it TP{}; \
                 ONECAT_VISION=0 serves text without the tower",
                tp.width()
            );
        }
        let max_batch = glm_max_batch(plan.max_concurrency);
        let max_step_tokens = glm_step_tokens(plan.prefill_chunk, max_batch, plan.mtp_steps);
        let prefix_slots = if plan.enable_prefix_cache {
            plan.prefix_state.l1_gpu_slots
        } else {
            0
        };
        if plan.enable_prefix_cache && prefix_slots == 0 {
            bail!(
                "the plan holds no snapshot slots for the prefix cache (only the pipeline plan sizes \
                 them); pass --no-prefix-cache"
            );
        }
        let drafter = plan.spec_drafter.as_ref();
        Ok(Self {
            tp,
            max_step_tokens,
            max_batch,
            max_context: plan.max_context,
            prefix_slots,
            block_size: plan.block_size,
            kv_blocks: plan.vram.num_kv_blocks,
            spec_tokens: plan.mtp_steps,
            tap_layers: drafter
                .map(|drafter| drafter.tap_layers.clone())
                .unwrap_or_default(),
            drafter_host_tensors: drafter
                .map(|drafter| drafter.host_resident_tensors(plan.embed_on_host, max_batch))
                .unwrap_or_default(),
            drafter_scratch: drafter
                .map(|drafter| drafter.scratch_bytes(max_batch, max_step_tokens)),
            lm_head_policy: plan.accel.lm_head.policy,
            top1_policy: plan.accel.lm_head_top1.policy,
            two_part_min_tokens: Some(GLM_TWO_PART_MIN_TOKENS),
        })
    }
}

pub struct Glm5Runner {
    pub(super) stage: Glm5Stage,
    pub(super) scratch: Glm5StageScratch,
    // The state views `kda_pool`, so it is declared (and dropped) first.
    pub(super) state: Glm5StageState,
    pub(super) kda_pool: HybridGdnPool,
    /// Declared after `state`, which views the replay recordings, so it is dropped after it.
    pub(super) spec: Option<Glm5Spec>,
    /// What the speculation machine reads of a runner with speculation (`speculator()`); unread
    /// without speculation.
    pub(super) spec_profile: SpecProfile,
    pub(super) head: Option<Glm5Head>,
    pub(super) step_io: StepDeviceStaging,
    /// What the KDA chunk kernel takes of the step `prepare_step` uploaded, counted from its token
    /// offsets, until its forward runs. The capture of a graph finds the default: every KDA token
    /// of a graph is the recurrent kernel's.
    pub(super) staged_kda_chunks: ops_ssm::KdaChunkCount,
    /// The two parts of a long prompt pass; `None` on one card and where every pass stays whole.
    pub(super) two_part: Option<Glm5TwoPart>,
    /// What one rank of the stage holds.
    pub(super) tp_width: usize,
    /// The device lists of the block copies of `PipelineStage::copy_kv_blocks`.
    pub(super) kv_copy: KvCopyBuffers,
    /// The vision tower, on the first stage of a pack that holds it: its embeddings replace the
    /// text embeddings of the image tokens (`forward_prepared`).
    pub(super) vision: Option<VisionBridge>,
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
        rank: usize,
    ) -> Result<Self> {
        Self::new(
            sess,
            arena,
            model_cfg,
            &Glm5RunnerConfig::from_plan(plan, model_cfg)?,
            rank,
        )
    }

    /// Rank `rank` of a stage of `config.tp.width()` cards. The stage's cards are joined by the
    /// communicator `ModelRunner::forward_prepared` is given; a stage of one card needs none.
    pub fn new(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        config: &Glm5RunnerConfig,
        rank: usize,
    ) -> Result<Self> {
        if model_cfg.family != ModelFamily::Glm5Next {
            bail!("the GLM runner cannot run a {:?} model", model_cfg.family);
        }
        check_rank_pack(
            (arena.header.rank as usize, arena.header.world_size as usize),
            rank,
            config.tp.width(),
        )?;
        let stream = sess.compute_stream();
        let layers = stage_layers_of(&arena, model_cfg)?;
        let spec = Glm5LayerSpec::from_model_config(model_cfg, &config.tp);
        let mut vram = VramLedger::start(sess.device_id())?;
        let stage = Glm5Stage::resolve(sess, &arena, model_cfg, &spec, layers.clone())?;
        let stage_bytes = vram.take()?;

        let kda_pool = HybridGdnPool::alloc(
            sess,
            &stage.kda_pool_config(config.max_batch, config.prefix_slots),
            stream,
        )?;
        let kda_pool_bytes = vram.take()?;
        let total_kv_blocks = kv_blocks(&layers, model_cfg, config)?;
        let block_size = config.block_size as i32;
        let capacity = Glm5StageCapacity {
            max_tokens: config.max_step_tokens as i32,
            max_context: config.max_context as i32,
            max_seqs: config.max_batch as i32,
            block_size,
            num_blocks: total_kv_blocks as i32,
            indexer_ring: indexer_ring_tokens(model_cfg, config.spec_tokens) as i32,
            drafter: config
                .drafter_scratch
                .filter(|_| layers.end == model_cfg.num_hidden_layers),
        };
        let mut scratch = Glm5StageScratch::new(sess, &stage, &capacity, stream)?;
        let scratch_bytes = vram.take()?;
        scratch.attach_aux_taps(AuxTaps::alloc(
            sess,
            AuxTapPlan::new(
                &config.tap_layers,
                layers.clone(),
                model_cfg.num_hidden_layers,
            )?,
            spec.hc.hidden_size,
            config.max_step_tokens,
            stream,
        )?);
        let aux_tap_bytes = vram.take()?;
        let mut state = Glm5StageState::new(sess, &stage, &capacity, &kda_pool, stream)?;
        let spec_runtime = (config.spec_tokens > 0)
            .then(|| {
                Glm5Spec::new(
                    sess,
                    &stage,
                    &spec,
                    config.max_batch,
                    DraftSetup {
                        max_context: config.max_context,
                        max_step_tokens: config.max_step_tokens,
                        hidden_size: spec.hc.hidden_size,
                        vocab_size: model_cfg.vocab_size as i32,
                        rms_eps: model_cfg.rms_norm_eps,
                        rank,
                        width: config.tp.width(),
                        // The sequence slots and the dummy slot; snapshots never verify.
                        ring_slots: kda_pool.phys_dummy_slot as usize + 1,
                        prefix_slots: kda_pool.prefix_slots,
                        draft_steps: config.spec_tokens,
                        host_tensors: config.drafter_host_tensors.clone(),
                    },
                    stream,
                )
            })
            .transpose()?;
        if let Some(spec_runtime) = &spec_runtime {
            state.attach_kda_replay(spec_runtime.replay())?;
        }
        let state_bytes = vram.take()?;
        let total_layers = model_cfg.num_hidden_layers;
        let head = (layers.end == total_layers)
            .then(|| {
                Glm5Head::new(
                    sess,
                    &arena,
                    model_cfg,
                    &spec.hc,
                    &Glm5HeadCapacity {
                        max_logit_rows: config.max_batch * (1 + config.spec_tokens),
                        lm_head_policy: config.lm_head_policy,
                        top1_policy: config.top1_policy,
                    },
                    &config.tp,
                    rank,
                    stream,
                )
            })
            .transpose()?;
        let head_bytes = vram.take()?;
        let vision = glm_vision_bridge(&arena, model_cfg, spec.hc.hidden_size, &scratch)?;

        // Without an MLA layer no block is ever read or written; the engine's minimum over the
        // stages must not be limited by this one.
        let usable_kv_blocks = total_kv_blocks.checked_sub(1).unwrap_or(usize::MAX);
        let dummy_kv_block = total_kv_blocks.saturating_sub(1) as i32;
        let dummy_state_slot = kda_pool.dummy_slot;
        let step_io = StepDeviceStaging::alloc(
            sess,
            &StepStagingConfig {
                max_step_tokens: config.max_step_tokens,
                max_batch: config.max_batch,
                max_pad_tokens: config.max_batch * (1 + config.spec_tokens),
                max_blocks_per_seq_cap: blocks_for_context(config.max_context, config.block_size),
                dummy_kv_block,
                dummy_state_slot,
                has_slot_mapping: false,
                has_state_slots: true,
                has_token_to_seq: true,
                has_mrope_positions: false,
            },
            stream,
        )?;
        // What each part of the stage really took, next to what the planner reserved for it.
        info!(
            device = sess.device_id(),
            rank,
            tp_width = config.tp.width(),
            layers = ?layers,
            kv_blocks = total_kv_blocks,
            max_context = config.max_context,
            stage_bytes,
            kda_pool_bytes,
            scratch_bytes,
            aux_tap_bytes,
            state_bytes,
            head_bytes,
            step_io_bytes = vram.take()?,
            "GLM stage runner VRAM"
        );
        // The library of this card's architecture may lack the chunked KDA prefill; its KDA layers
        // then prefill token by token (`KdaRecurrence::for_step`).
        if stage.kda_layer_count() > 0 && !ops_ssm::kda_chunk_prefill_available() {
            warn!(
                device = sess.device_id(),
                "the KDA layers of this stage prefill token by token: the loaded library has no chunked KDA prefill for the architecture of this card"
            );
        }
        Ok(Self {
            stage,
            scratch,
            state,
            kda_pool,
            spec: spec_runtime,
            // `StageSpeculator::spec_profile` returns a reference, so every runner holds a
            // profile. A runner without speculation hands out no speculator (`speculator()`), so
            // nothing reads its profile; it is built for the shortest block there is, one draft.
            spec_profile: glm_spec_profile(config.spec_tokens.max(1))?,
            head,
            step_io,
            staged_kda_chunks: ops_ssm::KdaChunkCount::default(),
            two_part: config
                .two_part_min_tokens
                .filter(|_| config.tp.width() > 1)
                .map(|min_tokens| {
                    Glm5TwoPart::alloc(
                        sess,
                        min_tokens,
                        config.max_step_tokens,
                        config.max_batch,
                        stream,
                    )
                })
                .transpose()?,
            tp_width: config.tp.width(),
            kv_copy: KvCopyBuffers::alloc(sess, stream)?,
            vision,
            _arena: arena,
            layers,
            total_layers,
            block_size,
            usable_kv_blocks,
            dummy_kv_block,
            dummy_state_slot,
            graph_max_kv_len: config.max_context as i32,
            stream_bytes_per_token: spec.hc.stream_row_bytes(),
        })
    }

    /// The step's metadata on the device, as the layers read it, with the chunk count
    /// `prepare_step` staged for this one forward.
    pub(super) fn batch(&mut self, dims: GraphCaptureDims) -> Glm5Batch {
        Glm5Batch {
            block_table: DevicePtr::from_buf(&self.step_io.d_block_table),
            state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots),
            query_start_loc: DevicePtr::from_buf(&self.step_io.d_query_start_loc),
            token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq),
            positions: DevicePtr::from_buf(&self.step_io.d_positions),
            num_seqs: dims.num_seqs,
            num_tokens: dims.num_tokens,
            max_blocks_per_seq: dims.max_blocks_per_seq,
            kda_chunks: std::mem::take(&mut self.staged_kda_chunks),
            kda_replay: None,
        }
    }

    /// The streams `[T, 4, hidden]` FP32 the stage reads from the previous stage and hands to the
    /// next: one buffer, so the handover needs no copy in or out of the stage.
    pub(super) fn streams(&self) -> (DeviceMutPtr, usize) {
        let streams = self.scratch.streams();
        (streams.mut_ptr(), streams.len())
    }

    /// The drafter taps the stage holds after its layers, tap `k` in slot `k` as FP16
    /// `[tokens, hidden]`; `None` when it holds none. On the last stage these are all taps.
    pub fn aux_taps(&self) -> Option<&AuxTaps> {
        self.scratch.aux_taps()
    }

    pub(super) fn is_first(&self) -> bool {
        self.layers.start == 0
    }

    pub(super) fn is_last(&self) -> bool {
        self.layers.end == self.total_layers
    }
}

/// Device memory taken between two points of the runner's construction, from the card's free
/// memory (allocations round up to the driver's granularity).
struct VramLedger {
    device: i32,
    free: u64,
}

impl VramLedger {
    fn start(device: i32) -> Result<Self> {
        Ok(Self {
            device,
            free: device_free_vram(device)?,
        })
    }

    fn take(&mut self) -> Result<u64> {
        let free = device_free_vram(self.device)?;
        let taken = self.free.saturating_sub(free);
        self.free = free;
        Ok(taken)
    }
}

/// The vision tower of a pack that holds one (the first stage's), read against the checkpoint's
/// configuration files.
fn glm_vision_bridge(
    arena: &WeightArena,
    cfg: &ModelConfig,
    hidden_size: i32,
    scratch: &Glm5StageScratch,
) -> Result<Option<VisionBridge>> {
    if !onecat_vision::has_glm_vision_weights(arena) {
        return Ok(None);
    }
    let Some(views) = scratch.vision_views() else {
        bail!(
            "the pack holds a vision tower but the stage scratch reserves no workspace for it \
             (the model config has no vision workspace shape)"
        );
    };
    let (model_dir, pack_dir) = (&cfg.sources.model_dir, &cfg.sources.pack_dir);
    glm_tower_bridge(
        arena,
        &VisionModelMetadata::from_model_dirs(model_dir, pack_dir, true)?,
        &GlmTowerParams::from_model_dirs(model_dir, pack_dir)?,
        hidden_size,
        VisionWorkspace::from_views(views),
    )
    .map(Some)
}

/// The bridge over the GLM tower of `arena` on `workspace`. The tower must project to the
/// `hidden_size` values of a text token.
pub(super) fn glm_tower_bridge(
    arena: &WeightArena,
    meta: &VisionModelMetadata,
    params: &GlmTowerParams,
    hidden_size: i32,
    workspace: VisionWorkspace,
) -> Result<VisionBridge> {
    let tower = VisionTower::from_glm_arena(arena, meta, params)?;
    if tower.config().text_hidden_size != hidden_size as usize {
        bail!(
            "the vision tower projects to {} values per token, the text model has {hidden_size}",
            tower.config().text_hidden_size
        );
    }
    Ok(VisionBridge::with_tower(tower, workspace, hidden_size))
}

/// The contiguous layers of the stage, from the tensors its arena holds.
fn stage_layers_of(arena: &WeightArena, cfg: &ModelConfig) -> Result<Range<usize>> {
    let layers = arena.layer_range()?;
    if layers.end > cfg.num_hidden_layers {
        bail!(
            "the weight arena holds layers {}..{} but the model has {}",
            layers.start,
            layers.end,
            cfg.num_hidden_layers
        );
    }
    Ok(layers)
}

/// The pack file of rank `rank` must be that rank's slice of a stage of `width` cards; `pack` is
/// the rank and the card count its header names.
pub(super) fn check_rank_pack(pack: (usize, usize), rank: usize, width: usize) -> Result<()> {
    let (pack_rank, pack_width) = pack;
    if rank >= width || pack_rank != rank || pack_width != width {
        bail!(
            "rank {rank} of a stage of {width} cards was given a weight pack of rank {pack_rank} of {pack_width} cards"
        );
    }
    Ok(())
}

/// Blocks (including the padding block) every MLA layer of `layers` gets; none for a stage
/// without MLA layer.
fn kv_blocks(layers: &Range<usize>, cfg: &ModelConfig, config: &Glm5RunnerConfig) -> Result<usize> {
    let has_mla = cfg.layer_types[layers.clone()].contains(&LayerKind::MlaAttention);
    if !has_mla {
        return Ok(0);
    }
    VramBudget::require_blocks(config.kv_blocks, MIN_KV_BLOCKS)
}
