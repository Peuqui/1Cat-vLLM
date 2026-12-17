// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — PP Stage Rank Initialization, Weight Loading & CUDA Graph Capture.

use std::path::PathBuf;
use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::Result;
use onecat_models::{PipelineStage, PipelineStageConfig, StageBuilder};
use onecat_ops::{Comm, GraphCache, Session, device_free_vram, stream_sync};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::{LoadOptions, LoadTimings, WeightArena};
use tracing::{info, warn};

use super::RankCacheEvictor;
use super::adaptive_verify::{engram_pre_graph_key, verify_capture_shapes, verify_graph_key};
use super::stage_spec_access::{has_draft, max_verify_k, require_speculator};
use super::stage_transport::StageTransport;
use super::stage_worker::{PinnedI32Buf, StageRankInit, StageSamplerBufs};
use super::wire::VERIFY_BATCH_BUCKETS;

pub(super) fn locate_dspark_dir(pack_dir: &std::path::Path) -> Option<PathBuf> {
    let explicit = std::env::var_os("ONECAT_DSPARK_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    if let Some(dir) = explicit {
        if dir.join("rank0.1cw").is_file() {
            return Some(dir);
        }
        warn!(
            dir = %dir.display(),
            "ONECAT_DSPARK_DIR does not contain rank0.1cw; falling back to relative DSpark paths"
        );
    }
    let mut dirs = vec![pack_dir.join("dspark"), pack_dir.join("dsv41_dspark")];
    if let Some(parent) = pack_dir.parent() {
        dirs.push(parent.join("dspark"));
        dirs.push(parent.join("dsv41_dspark"));
    }
    dirs.into_iter().find(|d| d.join("rank0.1cw").is_file())
}

/// The plan with the KV blocks this stage can carry on its own card after loading. The plan's
/// `vram` is the budget of the bottleneck stage and only an estimate; the real arena is larger
/// than estimated, so the stage recounts from its own budget and the memory free now, and never
/// takes more blocks than the plan. The master takes the minimum over all stages (`usable_kv_blocks`).
fn plan_for_loaded_stage(
    plan: &SM70ExecutionPlan,
    pp_stage: usize,
    arena_bytes: u64,
    free_after_load: u64,
) -> Result<SM70ExecutionPlan> {
    let mut stage_plan = plan.clone();
    let Some(stage) = plan.pp_stages.as_ref().and_then(|s| s.stages.get(pp_stage)) else {
        return Ok(stage_plan);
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

/// Loads one rank's weights and builds its stage runner with `build`; returns the runner and the
/// load timings.
#[allow(clippy::too_many_arguments)]
fn load_stage_runner<R: PipelineStage>(
    sess: &Session,
    tp_comm: Option<&Comm>,
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    rank: usize,
    world_size: usize,
    build: StageBuilder<R>,
) -> Result<(R, LoadTimings)> {
    let load_opts = LoadOptions {
        loader_threads: config.loader_threads,
        ring_slots: 4,
        chunk_bytes: 16 * 1024 * 1024,
        repack_qpn2: config.repack_qpn2_on_load,
        strict_plan: config.strict_plan,
        host_resident: plan
            .host_resident_tensors(config.pp_stage)
            .into_iter()
            .map(String::from)
            .collect(),
    };
    // The stages plan from total VRAM alone, so each one proves here, before its weights fill the
    // card, that its own card really has what the plan gave it. Pipeline stages never run through
    // `rank_worker_init`, so this is the only place the check can sit.
    if let Some(stages) = &plan.pp_stages {
        let device = sess.device_id();
        stages.check_card_free(config.pp_stage, device, device_free_vram(device)?)?;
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
    // Plan, pack and runner must agree on which layers this stage runs.
    if let Some(stages) = &plan.pp_stages {
        stages.check_stage_layers(config.pp_stage, &arena.layer_range()?)?;
    }
    let timings = arena.timings.clone();

    let stage_plan = plan_for_loaded_stage(
        plan,
        config.pp_stage,
        arena.manifest.arena_bytes,
        device_free_vram(sess.device_id())?,
    )?;

    let stage = PipelineStageConfig {
        pp_stage: config.pp_stage,
        pp_size: config.pp_size,
    };
    let runner = build(sess, arena, model_cfg, &stage_plan, rank, stage)?;
    Ok((runner, timings))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stage_rank_init<R: PipelineStage>(
    rank: usize,
    world_size: usize,
    sess: &Session,
    tp_comm: Option<&Comm>,
    pp_send_comm: Option<Comm>,
    config: &EngineConfig,
    dspark_dir: Option<&std::path::Path>,
    model_cfg: &ModelConfig,
    plan: &SM70ExecutionPlan,
    tp_barrier: &Barrier,
    graph_abort: &AtomicBool,
    build_runner: StageBuilder<R>,
) -> Result<(
    R,
    GraphCache,
    StageSamplerBufs,
    StageTransport,
    StageRankInit,
)> {
    sess.bind_thread()?;
    let (mut runner, timings) = load_stage_runner(
        sess,
        tp_comm,
        config,
        model_cfg,
        plan,
        rank,
        world_size,
        build_runner,
    )?;
    // Boot milestones of a stage: a stage that stalls during init is located by its last line.
    info!(
        pp_stage = config.pp_stage,
        rank,
        free_vram_bytes = device_free_vram(sess.device_id())?,
        "stage runner built"
    );
    // The handover transfer stays outside the stage forward so the forward can run inside CUDA Graphs.
    let transport = StageTransport::new(
        sess,
        &runner,
        pp_send_comm,
        rank,
        world_size,
        config.pp_stage,
        config.pp_size,
    )?;

    let stream = sess.compute_stream();
    let enable_dspark_cfg = config.mtp_steps > 0;
    if let Some(dspark_dir) = dspark_dir
        && let Some(spec) = runner.speculator()
        && spec.load_draft(sess, tp_comm, dspark_dir, config.loader_threads)?
    {
        let draft_buckets = spec.capture_draft_graphs(
            sess,
            tp_comm,
            &VERIFY_BATCH_BUCKETS,
            Some(tp_barrier),
            stream,
        )?;
        if rank == 0 {
            info!(
                pp_stage = config.pp_stage,
                dir = %dspark_dir.display(),
                draft_buckets = ?draft_buckets,
                "DSpark5 speculative drafter ready on final PP stage"
            );
        }
    }

    // Pre-warm NVLink P2P-LL handles & pin Direct-P2P MLA peer pointers in lockstep before any
    // graph capture so both standard decode and verify graphs use zero-AG/zero-A2A P2P paths.
    runner.warmup_comm(sess, tp_comm, stream)?;
    if runner.is_last_stage() {
        super::stage_step_spec::preinit_sparse_state_tls(sess, world_size, model_cfg.vocab_size)?;
    }
    tp_barrier.wait();
    info!(
        pp_stage = config.pp_stage,
        rank, "stage transport and comm warmup ready"
    );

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
    let split_layer = runner.graph_split_layer();
    let local_layers = runner.stage_layers().len();
    let t_graph = Instant::now();
    let mut captured_buckets = Vec::new();
    if plan.enable_cudagraph && !plan.graph_buckets.is_empty() {
        for &bucket in &plan.graph_buckets {
            let dims = runner.prepare_graph_capture(sess, bucket, stream)?;
            runner.forward_prepared(sess, tp_comm, dims, None, stream)?;
            stream_sync(stream)?;
            tp_barrier.wait();

            let gkey = bucket as u64;
            let cap_res = (|| -> Result<()> {
                if let Some(split_li) = split_layer {
                    graph_cache.begin_capture(stream)?;
                    runner.forward_graph_segment(
                        sess,
                        tp_comm,
                        dims,
                        0..split_li,
                        true,
                        false,
                        stream,
                    )?;
                    graph_cache.end_capture(engram_pre_graph_key(gkey), stream)?;
                    graph_cache.begin_capture(stream)?;
                    runner.forward_graph_segment(
                        sess,
                        tp_comm,
                        dims,
                        split_li..local_layers,
                        false,
                        true,
                        stream,
                    )?;
                    graph_cache.end_capture(gkey, stream)?;
                } else {
                    graph_cache.begin_capture(stream)?;
                    runner.forward_prepared(sess, tp_comm, dims, None, stream)?;
                    graph_cache.end_capture(gkey, stream)?;
                }
                Ok(())
            })();
            if cap_res.is_err() {
                graph_abort.store(true, Ordering::Release);
            }
            tp_barrier.wait();

            if let Err(e) = cap_res {
                warn!(
                    pp_stage = config.pp_stage,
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

    // Capture DSpark5 verify CUDA Graphs across all Track A Fixed-K (vk=6) and Track B #1690
    // adaptive shapes (`C=1,2,4,8,16`, micro-batch sizes `1,2,4,8`) in lockstep across all stages.
    let mut captured_verify_buckets = Vec::new();
    let mut captured_verify_shapes = Vec::new();
    if plan.enable_cudagraph && enable_dspark_cfg {
        graph_abort.store(false, Ordering::Release);
        tp_barrier.wait();
        for &(vb, vk) in &verify_capture_shapes(config.spec_dynamic) {
            if vb > require_speculator(&mut runner)?.verify_max_batch() {
                continue;
            }
            let dims =
                require_speculator(&mut runner)?.prepare_verify_capture(sess, vb, vk, stream)?;
            runner.forward_prepared(sess, tp_comm, dims, None, stream)?;
            stream_sync(stream)?;
            tp_barrier.wait();

            let gkey = verify_graph_key(vb, vk);
            let cap_res = (|| -> Result<()> {
                if let Some(split_li) = split_layer {
                    graph_cache.begin_capture(stream)?;
                    runner.forward_graph_segment(
                        sess,
                        tp_comm,
                        dims,
                        0..split_li,
                        true,
                        false,
                        stream,
                    )?;
                    graph_cache.end_capture(engram_pre_graph_key(gkey), stream)?;
                    graph_cache.begin_capture(stream)?;
                    runner.forward_graph_segment(
                        sess,
                        tp_comm,
                        dims,
                        split_li..local_layers,
                        false,
                        true,
                        stream,
                    )?;
                    graph_cache.end_capture(gkey, stream)?;
                } else {
                    graph_cache.begin_capture(stream)?;
                    runner.forward_prepared(sess, tp_comm, dims, None, stream)?;
                    graph_cache.end_capture(gkey, stream)?;
                }
                Ok(())
            })();
            require_speculator(&mut runner)?.end_verify_capture();
            if cap_res.is_err() {
                graph_abort.store(true, Ordering::Release);
            }
            tp_barrier.wait();

            if let Err(e) = cap_res {
                warn!(
                    pp_stage = config.pp_stage,
                    rank,
                    verify_batch = vb,
                    verify_k = vk,
                    error = %e,
                    "DSpark5 verify CUDA Graph capture failed; using eager verify"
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
        pp_stage = config.pp_stage,
        rank,
        graph_s = format!("{graph_s:.3}"),
        buckets = ?captured_buckets,
        free_vram_bytes = device_free_vram(sess.device_id())?,
        "stage graphs captured"
    );

    let recv_ring_info = if rank == 0 && !runner.is_first_stage() {
        Some(transport.recv_ring_info(&runner))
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
        has_dspark: has_draft(&runner),
        has_vision_tower: runner.has_vision_tower(),
        usable_kv_blocks: runner.usable_kv_blocks(),
        usable_gdn_slots: runner.usable_gdn_slots(),
        num_prefix_slots: runner.num_gdn_prefix_slots(),
        graph_max_kv_len: runner.graph_max_kv_len(),
        recv_ring_info,
    };
    Ok((runner, graph_cache, sampler_bufs, transport, report))
}

#[cfg(test)]
#[path = "stage_worker_init_tests.rs"]
mod tests;
