// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! Builds one of the two-card stages of the C1 pipeline (GLM-5.3-Flash, PP3, stage widths 1, 2, 2,
//! layer split 10,14,21) the way the stage worker does, without and with split prefill steps: what
//! the build takes from each card against what the plan reserves, the partner on every rank, and
//! the abort of its group. Needs the checkpoint (`GLM_CHECKPOINT_DIR`), the stage's weight pack
//! (`GLM5_TEST_STAGE_PACK`), its number (`GLM5_TEST_STAGE`, 1 or 2) and its two cards in
//! `CUDA_VISIBLE_DEVICES`. The plan is that of the five cards of C1; only the stage's own two have
//! to be there.

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Barrier, mpsc};
use std::thread;
use std::time::Duration;

use anyhow::{Result, anyhow};
use onecat_models::{
    PipelineStage, PipelineStageVisitor, StageBuilder, uses_prefill_partner, visit_pipeline_stage,
};
use onecat_ops::{Comm, DeviceInfo, OnecatDtype, Session, device_free_vram, stream_sync};
use onecat_plan::fixtures::{rtx8000, v100};
use onecat_plan::{
    EngineConfig, ModelConfig, PARTNER_BUILD_BYTES, SM70ExecutionPlan, SchedulerPolicyConfig,
    StageLayout, glm_max_batch, glm_step_tokens, split_stage_bytes,
};
use onecat_weights::SharedHostTensors;

use super::super::stage_worker_init::stage_rank_init;
use super::abort_tp_group;
use crate::engine::prefill_partner::create_stage_prefill_partners;

const WIDTH: usize = 2;
const MIN_TOKENS: usize = 256;
/// The same small KV cache in both builds, so that it cannot hide what the switch takes.
const KV_BLOCKS: usize = 64;
/// What the plan may reserve beyond what a build takes: a stage of C1 takes all of
/// `PARTNER_BUILD_BYTES` or none of it.
const SLACK: u64 = PARTNER_BUILD_BYTES as u64;

fn env_dir(name: &str) -> Result<PathBuf> {
    Ok(PathBuf::from(
        std::env::var_os(name).ok_or_else(|| anyhow!("set {name}"))?,
    ))
}

fn stage() -> Result<usize> {
    match std::env::var("GLM5_TEST_STAGE")?.as_str() {
        "1" => Ok(1),
        "2" => Ok(2),
        other => Err(anyhow!("GLM5_TEST_STAGE is 1 or 2, got {other}")),
    }
}

/// Card kind and device id of the five cards of C1 in pipeline order: the built stage's two are the
/// visible cards 0 and 1, the other ids only take part in the plan.
fn cards(stage: usize) -> [DeviceInfo; 5] {
    if stage == 1 {
        [v100(2), v100(0), v100(1), rtx8000(3), rtx8000(4)]
    } else {
        [v100(2), v100(3), v100(4), rtx8000(0), rtx8000(1)]
    }
}

fn config(stage: usize) -> Result<EngineConfig> {
    Ok(EngineConfig {
        model_path: env_dir("GLM_CHECKPOINT_DIR")?,
        pack_dir: env_dir("GLM5_TEST_STAGE_PACK")?,
        stage_layout: StageLayout::parse("1,2,2")?
            .with_layer_split(vec![10, 14, 21])?
            .at_stage(stage)?,
        devices: cards(stage).iter().map(|card| card.device_id).collect(),
        max_concurrency: 1,
        max_context: 100_000,
        prefill_chunk: 1024,
        gpu_memory_util: 0.97,
        mtp_steps: 0,
        enable_prefix_cache: false,
        enable_cudagraph: false,
        strict_plan: false,
        ..EngineConfig::default()
    })
}

fn plan(
    config: &EngineConfig,
    model: &ModelConfig,
    min_tokens: usize,
) -> Result<SM70ExecutionPlan> {
    let mut plan = SM70ExecutionPlan::resolve_with_scheduler_config(
        config,
        &cards(config.pp_stage()),
        model,
        false,
        SchedulerPolicyConfig {
            prefill_overlap_min_tokens: min_tokens,
            ..SchedulerPolicyConfig::default()
        },
    )?;
    plan.vram.num_kv_blocks = KV_BLOCKS;
    Ok(plan)
}

/// One build of the stage and what it took from each card, in bytes.
struct Build<'a> {
    config: &'a EngineConfig,
    model: &'a ModelConfig,
    plan: &'a SM70ExecutionPlan,
    /// Ends the run with the abort of both groups while rank 1 waits in the partner group.
    then_abort: bool,
}

impl PipelineStageVisitor for Build<'_> {
    type Output = Result<Vec<u64>>;

    fn visit<R: PipelineStage + 'static>(self, build: StageBuilder<R>) -> Self::Output {
        let devices = self.config.stage_devices();
        let sessions = devices
            .iter()
            .map(|&device| Ok(Session::new(device)?))
            .collect::<Result<Vec<_>>>()?;
        let comms = Comm::create_local_p2p(&sessions)?;
        let free = |device| -> Result<u64> { Ok(device_free_vram(device)?) };
        let before = devices
            .iter()
            .map(|&d| free(d))
            .collect::<Result<Vec<_>>>()?;
        let mut partners = create_stage_prefill_partners(
            &devices,
            &format!("{:?}", self.model.family),
            uses_prefill_partner(self.model),
            self.plan.prefill_overlap_min_tokens,
        )?;
        let barrier = Barrier::new(WIDTH);
        let graph_abort = AtomicBool::new(false);
        let host_shared = Arc::new(SharedHostTensors::default());
        let (waiting_tx, waiting_rx) = mpsc::channel::<()>();
        let (trapped_tx, trapped_rx) = mpsc::channel::<bool>();
        let mut waiting_rx = Some(waiting_rx);
        let mut trapped_rx = Some(trapped_rx);
        let taken = thread::scope(|scope| {
            let handles = sessions
                .into_iter()
                .zip(comms)
                .enumerate()
                .map(|(rank, (sess, comm))| {
                    let partner = partners.remove(0);
                    let (barrier, graph_abort, host_shared) =
                        (&barrier, &graph_abort, &host_shared);
                    let (config, model, plan) = (self.config, self.model, self.plan);
                    let waiting_tx = waiting_tx.clone();
                    let trapped_tx = trapped_tx.clone();
                    let waiting_rx = if rank == 0 { waiting_rx.take() } else { None };
                    let trapped_rx = if rank == 0 { trapped_rx.take() } else { None };
                    let then_abort = self.then_abort;
                    scope.spawn(move || -> Result<u64> {
                        let (runner, ..) = stage_rank_init(
                            rank,
                            WIDTH,
                            &sess,
                            Some(&comm),
                            None,
                            partner.as_ref(),
                            config,
                            None,
                            model,
                            plan,
                            barrier,
                            graph_abort,
                            host_shared,
                            build,
                        )?;
                        barrier.wait();
                        let free_after = device_free_vram(sess.device_id())?;
                        assert_eq!(
                            runner.prefill_partner_comm().is_some(),
                            plan.prefill_overlap_min_tokens > 0,
                            "rank {rank}"
                        );
                        barrier.wait();
                        if !then_abort {
                            return Ok(free_after);
                        }
                        let stream = sess.compute_stream();
                        if rank == 1 {
                            // A small all-reduce that rank 0 never joins: its kernel spins.
                            let partner_comm = runner
                                .prefill_partner_comm()
                                .ok_or_else(|| anyhow!("no partner"))?;
                            let input = sess.alloc_zeroed(4096, stream)?;
                            let output = sess.alloc_zeroed(4096, stream)?;
                            stream_sync(stream)?;
                            onecat_ops::comm::all_reduce(
                                partner_comm,
                                onecat_ops::DevicePtr::from_buf(&input),
                                onecat_ops::DeviceMutPtr::from_buf(&output),
                                2048,
                                OnecatDtype::ONECAT_DTYPE_FP16,
                                stream,
                            )?;
                            waiting_tx.send(())?;
                            let trapped = stream_sync(stream).is_err();
                            trapped_tx.send(trapped)?;
                            // The device context of a rank that trapped is gone with its buffers.
                            std::mem::forget((input, output, runner));
                        } else {
                            let waiting = waiting_rx.ok_or_else(|| anyhow!("taken"))?;
                            waiting.recv()?;
                            thread::sleep(Duration::from_secs(1));
                            let trapped = trapped_rx.ok_or_else(|| anyhow!("taken"))?;
                            assert!(trapped.try_recv().is_err(), "rank 1 did not wait");
                            abort_tp_group(rank, [Some(&comm), runner.prefill_partner_comm()]);
                            match trapped.recv_timeout(Duration::from_secs(30)) {
                                Ok(true) => eprintln!("rank 1 left its wait with an error"),
                                other => {
                                    // Its thread cannot be joined: end the process.
                                    eprintln!("rank 1 still waits or got no error: {other:?}");
                                    std::process::exit(101);
                                }
                            }
                            std::mem::forget(runner);
                        }
                        Ok(free_after)
                    })
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|h| h.join().map_err(|_| anyhow!("a rank panicked"))?)
                .collect::<Result<Vec<_>>>()
        })?;
        Ok(before
            .iter()
            .zip(taken)
            .map(|(&before, after)| before.saturating_sub(after))
            .collect())
    }
}

#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR, GLM5_TEST_STAGE_PACK (C1 stage 1) and two cards"]
fn a_stage_built_with_split_prefill_takes_what_the_plan_reserves() -> Result<()> {
    let stage = stage()?;
    let config = config(stage)?;
    let model = ModelConfig::from_engine_config(&config)?;
    let off = plan(&config, &model, 0)?;
    let on = plan(&config, &model, MIN_TOKENS)?;
    let run = |plan: &SM70ExecutionPlan, then_abort| {
        visit_pipeline_stage(
            &model,
            Build {
                config: &config,
                model: &model,
                plan,
                then_abort,
            },
        )?
    };
    let taken_off = run(&off, false)?;
    let taken_on = run(&on, true)?;

    let reserved = |plan: &SM70ExecutionPlan| -> Result<u64> {
        let stages = plan
            .pp_stages
            .as_ref()
            .ok_or_else(|| anyhow!("no stages"))?;
        Ok(stages.stages[stage].reserved_bytes)
    };
    let planned = reserved(&on)? - reserved(&off)?;
    let step = glm_step_tokens(on.prefill_chunk, glm_max_batch(1), 0);
    let copy_stages = split_stage_bytes(WIDTH, step, model.hidden_size) as u64;
    for (rank, (off, on)) in taken_off.iter().zip(&taken_on).enumerate() {
        let taken = on - off;
        eprintln!(
            "rank {rank}: build without the switch {off} B, with it {on} B, difference {taken} B; \
             the plan reserves {planned} B more, {copy_stages} B of them for the copy path"
        );
        // The copy path takes its stages with the first split step, not at the build. Everything
        // else the plan reserves is taken here, the session of half B included, and no build may
        // take more than the plan reserves.
        let needed = taken + copy_stages;
        assert!(
            needed <= planned && planned - needed <= SLACK,
            "rank {rank}"
        );
    }
    Ok(())
}
