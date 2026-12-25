// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — PP Stage Rank Initialization, Weight Loading & CUDA Graph Capture.

use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use anyhow::Result;
use onecat_models::{PipelineStage, PipelineStageConfig, StageBuilder};
use onecat_ops::linear::load_gemm_code;
use onecat_ops::{Comm, GraphCache, Session, stream_sync};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::{LoadOptions, LoadTimings, WeightArena};
use tracing::{info, warn};

use super::RankCacheEvictor;
use super::adaptive_verify::{engram_pre_graph_key, verify_graph_key};
use super::stage_spec_access::{has_draft, max_verify_k, require_speculator};
use super::stage_transport::StageTransport;
use super::stage_worker::{PinnedI32Buf, StageRankInit, StageSamplerBufs};

/// Loads one rank's weights and builds its stage runner with `build`; returns the runner and the
/// load timings.
#[allow(clippy::too_many_arguments)]
fn load_stage_runner<R: PipelineStage>(
    sess: &Session,
    tp_comm: Option<&Comm>,
    dcp_comm: Option<Comm>,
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
    };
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
    let timings = arena.timings.clone();

    let stage = PipelineStageConfig {
        dcp_comm,
        pp_stage: config.pp_stage,
        pp_size: config.pp_size,
    };
    let runner = build(sess, arena, model_cfg, plan, rank, stage)?;
    Ok((runner, timings))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn stage_rank_init<R: PipelineStage>(
    rank: usize,
    world_size: usize,
    sess: &Session,
    tp_comm: Option<&Comm>,
    dcp_comm: Option<Comm>,
    pp_send_comm: Option<Comm>,
    config: &EngineConfig,
    draft_dir: Option<&std::path::Path>,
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
    let prep_res = (|| -> Result<(R, LoadTimings, StageTransport, onecat_ops::OnecatStream)> {
        sess.bind_thread()?;
        load_gemm_code(sess, sess.compute_stream())?;
        let (mut runner, timings) = load_stage_runner(
            sess,
            tp_comm,
            dcp_comm,
            config,
            model_cfg,
            plan,
            rank,
            world_size,
            build_runner,
        )?;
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
        // Pre-warm NVLink P2P-LL handles, preload fused LL AR+mHC module, & pin Direct-P2P MLA
        // peer pointers in lockstep BEFORE any drafter or stage graph capture (prevents CUDA 12
        // lazy module loading deadlock under concurrent cross-GPU spin-wait).
        runner.warmup_comm(sess, tp_comm, stream)?;
        if runner.is_last_stage() {
            super::stage_step_spec::preinit_sparse_state_tls(
                sess,
                world_size,
                model_cfg.vocab_size,
            )?;
        }
        Ok((runner, timings, transport, stream))
    })();
    if prep_res.is_err() {
        graph_abort.store(true, Ordering::Release);
        if let Some(c) = tp_comm {
            let _ = onecat_ops::comm::abort(c);
        }
    }
    tp_barrier.wait();
    if graph_abort.load(Ordering::Acquire) {
        return Err(prep_res
            .err()
            .unwrap_or_else(|| anyhow::anyhow!("peer TP rank failed during PP stage init")));
    }
    let (mut runner, timings, transport, stream) = prep_res?;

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
                pp_stage = config.pp_stage,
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
    let split_layer = runner.graph_split_layer();
    let local_layers = runner.stage_layers().len();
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
            let cap_res = (|| -> Result<()> {
                if let Some(split_li) = split_layer {
                    graph_cache.begin_capture(stream)?;
                    let r1 = runner.forward_graph_segment(
                        sess,
                        tp_comm,
                        dims,
                        0..split_li,
                        true,
                        false,
                        stream,
                    );
                    let e1 = graph_cache.end_capture(engram_pre_graph_key(gkey), stream);
                    r1?;
                    e1?;
                    graph_cache.begin_capture(stream)?;
                    let r2 = runner.forward_graph_segment(
                        sess,
                        tp_comm,
                        dims,
                        split_li..local_layers,
                        false,
                        true,
                        stream,
                    );
                    let e2 = graph_cache.end_capture(gkey, stream);
                    r2?;
                    e2?;
                } else {
                    graph_cache.begin_capture(stream)?;
                    let r = runner.forward_prepared(sess, tp_comm, dims, None, stream);
                    let e = graph_cache.end_capture(gkey, stream);
                    r?;
                    e?;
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
            let cap_res = (|| -> Result<()> {
                if let Some(split_li) = split_layer {
                    graph_cache.begin_capture(stream)?;
                    let r1 = runner.forward_graph_segment(
                        sess,
                        tp_comm,
                        dims,
                        0..split_li,
                        true,
                        false,
                        stream,
                    );
                    let e1 = graph_cache.end_capture(engram_pre_graph_key(gkey), stream);
                    r1?;
                    e1?;
                    graph_cache.begin_capture(stream)?;
                    let r2 = runner.forward_graph_segment(
                        sess,
                        tp_comm,
                        dims,
                        split_li..local_layers,
                        false,
                        true,
                        stream,
                    );
                    let e2 = graph_cache.end_capture(gkey, stream);
                    r2?;
                    e2?;
                } else {
                    graph_cache.begin_capture(stream)?;
                    let r = runner.forward_prepared(sess, tp_comm, dims, None, stream);
                    let e = graph_cache.end_capture(gkey, stream);
                    r?;
                    e?;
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

    let recv_ring_info = if rank == 0 && !runner.is_first_stage() {
        Some(transport.recv_ring_info(&runner))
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
