// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — PP Stage Rank Initialization, Weight Loading & CUDA Graph Capture.

use std::borrow::Cow;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Instant;

use anyhow::{Result, bail};
use onecat_models::{
    GraphCaptureDims, PipelineStage, PipelineStageConfig, PrefillPartnerHome, StageBuilder,
};
use onecat_ops::{Comm, GraphCache, OnecatStream, Session, device_free_vram, stream_sync};
use onecat_plan::vision_switch::vision_switched_on;
use onecat_plan::{
    EngineConfig, ModelConfig, ModelFamily, PpStagePlan, SM70ExecutionPlan, StageLayers,
    locate_draft_dir,
};
use onecat_weights::{LoadOptions, LoadTimings, SharedHostTensors, WeightArena};
use tracing::{info, warn};

use super::RankCacheEvictor;
use super::adaptive_verify::{engram_pre_graph_key, verify_graph_key};
use super::stage_bufs::{PinnedI32Buf, StageSamplerBufs};
use super::stage_spec_access::{has_draft, max_verify_k, require_speculator};
use super::stage_transport::StageTransport;
use super::stage_worker::StageRankInit;

/// Resolves a DSpark5 sidecar pack directory, accepting flat (`dir/rank0.1cw`) as well as
/// nested `stage0/` (`dir/stage0/rank0.1cw`) and paired `dsv41_dspark/` layouts (#2016).
pub(super) fn resolve_dspark_candidate(dir: &Path) -> Option<PathBuf> {
    [
        dir.to_path_buf(),
        dir.join("stage0"),
        dir.join("dsv41_dspark"),
    ]
    .into_iter()
    .find(|cand| cand.join("rank0.1cw").is_file())
}

/// The directory the last stage loads its drafter pack from: the sidecar the plan found
/// (`locate_draft_dir`), descended to where its `rank0.1cw` lies.
pub(super) fn locate_draft_pack(family: ModelFamily, pack_dir: &Path) -> Option<PathBuf> {
    let found = locate_draft_dir(family, pack_dir)?;
    let resolved = resolve_dspark_candidate(&found)?;
    if resolved != found {
        info!(
            found = %found.display(),
            resolved = %resolved.display(),
            "auto-resolved nested DSpark5 sidecar layout"
        );
    }
    Some(resolved)
}

/// The plan with the KV blocks this stage can carry on its own card after loading. The plan's
/// `vram` is the budget of the bottleneck stage and only an estimate; the real arena is larger
/// than estimated, so the stage recounts from its own budget and the memory free now, and never
/// takes more blocks than the plan. The master takes the minimum over all stages (`usable_kv_blocks`).
/// Only for families whose stages recount (`ModelCapabilities::pp_stage_recounts_kv`).
fn plan_for_loaded_stage(
    plan: &SM70ExecutionPlan,
    pp_stage: usize,
    arena_bytes: u64,
    free_after_load: u64,
) -> Result<SM70ExecutionPlan> {
    let mut stage_plan = plan.clone();
    let Some(stage) = plan.pp_stages.as_ref().and_then(|s| s.stages.get(pp_stage)) else {
        bail!("the plan has no pipeline stage {pp_stage} whose KV blocks could be recounted");
    };
    // A stage without KV layer allocates no blocks, whatever the plan says.
    if stage.num_kv_blocks.is_none() {
        return Ok(stage_plan);
    }
    let carriable = stage.for_loaded_stage(arena_bytes, free_after_load)?;
    let blocks = plan.vram.num_kv_blocks.min(carriable);
    // Logged for every stage, not only when it lowers: the numbers locate an allocation the
    // stage budget misses (the plan held, yet the runner ran out of memory).
    info!(
        pp_stage,
        plan_blocks = plan.vram.num_kv_blocks,
        carriable_blocks = carriable,
        blocks,
        arena_bytes,
        estimated_weights_bytes = stage.estimated_weights_bytes,
        reserved_bytes = stage.reserved_bytes,
        kv_block_bytes = stage.kv_block_bytes,
        free_after_load,
        "stage KV blocks after its weights load"
    );
    stage_plan.vram = stage.vram_with_blocks(&plan.vram, blocks, plan.block_size);
    Ok(stage_plan)
}

/// The plan a stage builds its runner from once its weights are loaded: recounted
/// (`plan_for_loaded_stage`) for a family whose stages recount, the plan itself for every other
/// family, whose card is then not measured (`free_after_load` is not called).
fn plan_after_load<'a>(
    plan: &'a SM70ExecutionPlan,
    family: ModelFamily,
    pp_stage: usize,
    arena_bytes: u64,
    free_after_load: impl FnOnce() -> Result<u64>,
) -> Result<Cow<'a, SM70ExecutionPlan>> {
    if !family.capabilities().pp_stage_recounts_kv {
        return Ok(Cow::Borrowed(plan));
    }
    plan_for_loaded_stage(plan, pp_stage, arena_bytes, free_after_load()?).map(Cow::Owned)
}

/// The stage runs the layers its pack holds. A plan bound to the split the pack records gives the
/// stage the same layers. Without a record, a pack made with another `--layer-split` than the
/// plan's is the user's choice: say so, because the plan's numbers for this stage are then
/// estimates. A family whose stages recount their KV blocks from exactly these numbers is refused.
fn check_held_layers(
    stages: &PpStagePlan,
    family: ModelFamily,
    pp_stage: usize,
    held: &Range<usize>,
) -> Result<()> {
    let StageLayers::Differs { planned } = stages.check_stage_layers(pp_stage, held)? else {
        return Ok(());
    };
    if family.capabilities().pp_stage_recounts_kv {
        bail!(
            "stage {pp_stage}: the weight pack holds layers {held:?} but the plan's split {} \
             gives the stage {planned:?}; the pack's record of its split does not match its tensors",
            stages.layer_split()
        );
    }
    warn!(
        stage = pp_stage,
        held = ?held,
        planned = ?planned,
        "the weight pack holds other layers than the plan's split {} gives this stage; running the pack's layers",
        stages.layer_split()
    );
    Ok(())
}

/// How a rank of this stage loads its pack. The vision tensors go into the arena by the switch
/// (`vision_switched_on`), the rule the plan counted them by: what the loader holds is what the
/// plan counted.
fn stage_load_options(
    config: &EngineConfig,
    plan: &SM70ExecutionPlan,
    host_shared: &Arc<SharedHostTensors>,
) -> LoadOptions {
    LoadOptions {
        loader_threads: config.loader_threads,
        repack_qpn2: config.repack_qpn2_on_load,
        strict_plan: config.strict_plan,
        host_resident: plan.host_resident_tensors(config.pp_stage()),
        host_shared: Arc::clone(host_shared),
        load_vision: vision_switched_on(),
        ..LoadOptions::default()
    }
}

/// Loads one rank's weights and builds its stage runner with `build`; returns the runner and the
/// load timings.
#[allow(clippy::too_many_arguments)]
fn load_stage_runner<R: PipelineStage>(
    sess: &Session,
    tp_comm: Option<&Comm>,
    dcp_comm: Option<Comm>,
    prefill_partner: Option<&PrefillPartnerHome>,
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    rank: usize,
    world_size: usize,
    host_shared: &Arc<SharedHostTensors>,
    build: StageBuilder<R>,
) -> Result<(R, LoadTimings)> {
    let load_opts = stage_load_options(config, plan, host_shared);
    // The stages plan from total VRAM alone, so each one proves here, before its weights fill the
    // card, that its own card really has what the plan gave it.
    if let Some(stages) = &plan.pp_stages {
        let device = sess.device_id();
        stages.check_card_free(config.pp_stage(), device, device_free_vram(device)?)?;
    }
    let _evictor = RankCacheEvictor::maybe_start(&config.pack_dir, rank, world_size);
    let arena = WeightArena::load_rank(
        sess,
        tp_comm,
        &config.pack_dir,
        rank,
        world_size,
        &load_opts,
    )?;
    drop(_evictor);
    if let Some(stages) = &plan.pp_stages {
        check_held_layers(
            stages,
            model_cfg.family,
            config.pp_stage(),
            &arena.layer_range()?,
        )?;
    }
    let timings = arena.timings.clone();

    let stage_plan = plan_after_load(
        plan,
        model_cfg.family,
        config.pp_stage(),
        arena.manifest.arena_bytes,
        || Ok(device_free_vram(sess.device_id())?),
    )?;

    let stage = PipelineStageConfig {
        dcp_comm,
        prefill_partner: prefill_partner.map(|home| home.lease()).transpose()?,
        pp_stage: config.pp_stage(),
        pp_size: config.pp_size(),
    };
    let runner = build(sess, arena, model_cfg, &stage_plan, rank, stage)?;
    Ok((runner, timings))
}

/// Everything of a rank's init that runs before the first barrier of its group: weights, runner,
/// handover transport and the warmup of the communicator.
#[allow(clippy::too_many_arguments)]
fn prepare_stage_runner<R: PipelineStage>(
    rank: usize,
    world_size: usize,
    sess: &Session,
    tp_comm: Option<&Comm>,
    dcp_comm: Option<Comm>,
    prefill_partner: Option<&PrefillPartnerHome>,
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    host_shared: &Arc<SharedHostTensors>,
    build_runner: StageBuilder<R>,
) -> Result<(R, StageTransport, LoadTimings, OnecatStream)> {
    sess.bind_thread()?;
    let (mut runner, timings) = load_stage_runner(
        sess,
        tp_comm,
        dcp_comm,
        prefill_partner,
        config,
        model_cfg,
        plan,
        rank,
        world_size,
        host_shared,
        build_runner,
    )?;
    // Boot milestones of a stage: a stage that stalls during init is located by its last line.
    info!(
        pp_stage = config.pp_stage(),
        rank,
        free_vram_bytes = device_free_vram(sess.device_id())?,
        "stage runner built"
    );
    // The handover transfer stays outside the stage forward so the forward can run inside CUDA Graphs.
    let transport = StageTransport::new(
        sess,
        &runner,
        rank,
        world_size,
        config.pp_stage(),
        config.pp_size(),
    )?;

    let stream = sess.compute_stream();
    // Pre-warm NVLink P2P-LL handles, preload fused LL AR+mHC module, & pin Direct-P2P MLA
    // peer pointers in lockstep BEFORE any drafter or stage graph capture (prevents CUDA 12
    // lazy module loading deadlock under concurrent cross-GPU spin-wait).
    runner.warmup_comm(sess, tp_comm, stream)?;
    if runner.is_last_stage() {
        super::stage_step_spec::preinit_sparse_state_tls(sess, world_size, model_cfg.vocab_size)?;
    }
    Ok((runner, transport, timings, stream))
}

/// Records one step of the stage under `gkey`, in two graphs where the stage splits its layers. A
/// capture is ended even when the forward failed: a stream left in capture mode refuses all work.
fn capture_step<R: PipelineStage>(
    graph_cache: &GraphCache,
    runner: &mut R,
    sess: &Session,
    tp_comm: Option<&Comm>,
    dims: GraphCaptureDims,
    gkey: u64,
    stream: OnecatStream,
) -> Result<()> {
    let Some(split_layer) = runner.graph_split_layer() else {
        graph_cache.begin_capture(stream)?;
        let recorded = runner.forward_prepared(sess, tp_comm, dims, None, stream);
        let ended = graph_cache.end_capture(gkey, stream);
        recorded?;
        ended?;
        return Ok(());
    };
    let local_layers = runner.stage_layers().len();
    for (layers, first, last, key) in [
        (0..split_layer, true, false, engram_pre_graph_key(gkey)),
        (split_layer..local_layers, false, true, gkey),
    ] {
        graph_cache.begin_capture(stream)?;
        let recorded =
            runner.forward_graph_segment(sess, tp_comm, dims, layers, first, last, stream);
        let ended = graph_cache.end_capture(key, stream);
        recorded?;
        ended?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stage_rank_init<R: PipelineStage>(
    rank: usize,
    world_size: usize,
    sess: &Session,
    tp_comm: Option<&Comm>,
    dcp_comm: Option<Comm>,
    prefill_partner: Option<&PrefillPartnerHome>,
    config: &EngineConfig,
    draft_dir: Option<&std::path::Path>,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    tp_barrier: &Barrier,
    graph_abort: &AtomicBool,
    host_shared: &Arc<SharedHostTensors>,
    build_runner: StageBuilder<R>,
) -> Result<(
    R,
    GraphCache,
    StageSamplerBufs,
    StageTransport,
    StageRankInit,
)> {
    let prepared = prepare_stage_runner(
        rank,
        world_size,
        sess,
        tp_comm,
        dcp_comm,
        prefill_partner,
        config,
        model_cfg,
        plan,
        host_shared,
        build_runner,
    );
    if prepared.is_err() {
        graph_abort.store(true, Ordering::Release);
        if let Some(comm) = tp_comm {
            let _ = onecat_ops::comm::abort(comm);
        }
    }
    tp_barrier.wait();
    if graph_abort.load(Ordering::Acquire) {
        return Err(prepared
            .err()
            .unwrap_or_else(|| anyhow::anyhow!("peer TP rank failed during PP stage init")));
    }
    let (mut runner, transport, timings, stream) = prepared?;
    info!(
        pp_stage = config.pp_stage(),
        rank, "stage transport and comm warmup ready"
    );

    let enable_spec_cfg = config.mtp_steps > 0;
    if let Some(draft_dir) = draft_dir
        && let Some(spec) = runner.speculator()
        && spec.load_draft(sess, tp_comm, draft_dir, config.loader_threads)?
    {
        let verify_buckets = spec.spec_profile().verify_batch_buckets().to_vec();
        let draft_buckets =
            spec.capture_draft_graphs(sess, tp_comm, &verify_buckets, Some(tp_barrier), stream)?;
        if rank == 0 {
            info!(
                pp_stage = config.pp_stage(),
                dir = %draft_dir.display(),
                draft_buckets = ?draft_buckets,
                "speculative drafter ready on final PP stage"
            );
        }
    }

    let graph_cache = GraphCache::new(sess)?;
    let max_batch = plan
        .graph_buckets
        .iter()
        .copied()
        .max()
        .unwrap_or(plan.max_concurrency)
        .max(plan.max_concurrency)
        .max(1);
    let verify_k_cap = max_verify_k(&runner);
    let max_out_tokens = (max_batch * verify_k_cap).max(64);
    let sampler_bufs = StageSamplerBufs {
        d_out_tokens: sess.alloc_zeroed(max_out_tokens * 4, stream)?,
        h_out_tokens: PinnedI32Buf::new_zeroed(max_out_tokens)?,
    };

    // Capture local stage decode CUDA Graphs in lockstep across local TP4 GPUs.
    let t_graph = Instant::now();
    let mut captured_buckets = Vec::new();
    let is_pd_prefill = plan.scheduler.pd_role == onecat_plan::PdRole::Prefill;
    if plan.enable_cudagraph && !is_pd_prefill && !plan.graph_buckets.is_empty() {
        for &bucket in &plan.graph_buckets {
            let dims = runner.prepare_graph_capture(sess, bucket, stream)?;
            runner.forward_prepared(sess, tp_comm, dims, None, stream)?;
            stream_sync(stream)?;
            tp_barrier.wait();

            let gkey = bucket as u64;
            let cap_res =
                capture_step(&graph_cache, &mut runner, sess, tp_comm, dims, gkey, stream);
            if cap_res.is_err() {
                graph_abort.store(true, Ordering::Release);
            }
            tp_barrier.wait();

            if let Err(e) = cap_res {
                warn!(
                    pp_stage = config.pp_stage(),
                    rank,
                    bucket,
                    error = %e,
                    "CUDA Graph capture failed on PP stage; falling back to eager for remaining buckets"
                );
                break;
            }
            if graph_abort.load(Ordering::Acquire) {
                break;
            }
            captured_buckets.push(bucket);
        }
    }

    // Capture the verify CUDA Graphs of the speculator's profile in lockstep across all stages:
    // the full verify length (Track A) and, with dynamic widths, the shorter ones (Track B).
    let mut captured_verify_buckets = Vec::new();
    let mut captured_verify_shapes = Vec::new();
    if plan.enable_cudagraph && !is_pd_prefill && enable_spec_cfg {
        // Checked once before the lockstep barriers: every rank of the stage fails the same way
        // here, none is left waiting on a barrier that another rank never reaches.
        require_speculator(&mut runner)?;
        graph_abort.store(false, Ordering::Release);
        tp_barrier.wait();
        let verify_shapes = require_speculator(&mut runner)?
            .spec_profile()
            .capture_shapes(config.spec_dynamic);
        for &(vb, vk) in &verify_shapes {
            if vb > require_speculator(&mut runner)?.verify_max_batch() {
                continue;
            }
            let dims =
                require_speculator(&mut runner)?.prepare_verify_capture(sess, vb, vk, stream)?;
            runner.forward_prepared(sess, tp_comm, dims, None, stream)?;
            stream_sync(stream)?;
            tp_barrier.wait();

            let gkey = verify_graph_key(vb, vk);
            let cap_res =
                capture_step(&graph_cache, &mut runner, sess, tp_comm, dims, gkey, stream);
            require_speculator(&mut runner)?.end_verify_capture();
            if cap_res.is_err() {
                graph_abort.store(true, Ordering::Release);
            }
            tp_barrier.wait();

            if let Err(e) = cap_res {
                warn!(
                    pp_stage = config.pp_stage(),
                    rank,
                    verify_batch = vb,
                    verify_k = vk,
                    error = %e,
                    "speculative verify CUDA Graph capture failed; using eager verify"
                );
                break;
            }
            if graph_abort.load(Ordering::Acquire) {
                break;
            }
            captured_verify_shapes.push((vb, vk));
            if vk == verify_k_cap {
                captured_verify_buckets.push(vb);
            }
        }
    }
    let graph_s = t_graph.elapsed().as_secs_f64();
    info!(
        pp_stage = config.pp_stage(),
        rank,
        graph_s = format!("{graph_s:.3}"),
        buckets = ?captured_buckets,
        free_vram_bytes = device_free_vram(sess.device_id())?,
        "stage graphs captured"
    );

    let recv_ring_info = if rank == 0 && !runner.is_first_stage() {
        Some(transport.recv_ring_info())
    } else {
        None
    };

    let pd_kv_view = if plan.scheduler.pd_role.is_disaggregated() {
        Some(runner.pd_stage_kv_view()?)
    } else {
        None
    };

    let report = StageRankInit {
        rank,
        timings,
        graph_s,
        captured_buckets,
        captured_verify_buckets,
        captured_verify_shapes,
        has_draft: has_draft(&runner),
        spec_profile: runner.speculator_ref().map(|s| s.spec_profile().clone()),
        has_vision_tower: runner.has_vision_tower(),
        usable_kv_blocks: runner.usable_kv_blocks(),
        usable_gdn_slots: runner.usable_gdn_slots(),
        num_prefix_slots: runner.num_gdn_prefix_slots(),
        graph_max_kv_len: runner.graph_max_kv_len(),
        recv_ring_info,
        pd_kv_view,
    };
    Ok((runner, graph_cache, sampler_bufs, transport, report))
}

#[cfg(test)]
#[path = "stage_worker_init_tests.rs"]
mod tests;
