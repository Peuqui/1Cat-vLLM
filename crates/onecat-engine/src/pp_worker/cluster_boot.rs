// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — How the coordinator waits for the other stages of a PP cluster to load.

use std::net::{Shutdown, TcpStream};
use std::ops::Range;
use std::sync::mpsc;
use std::thread;

use anyhow::{Context, Result, bail, ensure};
use onecat_plan::{PpStagePlan, SM70ExecutionPlan, StageLayout};
use tracing::info;

use super::wire::{StageReadyReport, TAG_STAGE_READY, read_frame};

/// The ready reports of all stages in stage order: `own` of stage 0 and those of the stages from 1
/// on. Fails unless the packs of the stages hold the model's `num_layers` layers exactly once
/// (`check_layer_cover`).
pub(super) fn collect_cluster_reports(
    own: StageReadyReport,
    peers: &mut [TcpStream],
    planned: Option<&PpStagePlan>,
    num_layers: usize,
) -> Result<Vec<StageReadyReport>> {
    let mut reports = vec![own];
    reports.extend(collect_ready_reports(peers)?);
    let held: Vec<Range<usize>> = reports.iter().map(|r| r.layers.clone()).collect();
    if let Err(error) = check_layer_cover(&held, planned, num_layers) {
        // The stages wait for the cluster handshake, and the teardown of stage 0 waits for their
        // ends of the link communicators: a closed connection ends them.
        close_connections(peers);
        return Err(error);
    }
    Ok(reports)
}

fn close_connections(connections: &[TcpStream]) {
    for connection in connections {
        // A connection its stage has already closed is as closed as one closed here.
        let _ = connection.shutdown(Shutdown::Both);
    }
}

/// Every stage process plans from its own command line and loads its own pack, so packs cut at
/// different splits would run together and leave layers out or run them twice. `held` lists the
/// layers of each stage's pack in stage order; `planned` is stage 0's plan, which a family with a
/// looped pipeline does not have.
fn check_layer_cover(
    held: &[Range<usize>],
    planned: Option<&PpStagePlan>,
    num_layers: usize,
) -> Result<()> {
    let plan_of = |stage: usize| {
        planned
            .and_then(|plan| plan.stages.get(stage))
            .map_or_else(String::new, |s| {
                format!(
                    " (the plan of stage 0 gives it {}..{})",
                    s.first_layer,
                    s.first_layer + s.num_layers
                )
            })
    };
    let mut next = 0;
    for (stage, layers) in held.iter().enumerate() {
        if layers.start != next {
            let fault = if layers.start > next {
                "leave a gap after"
            } else {
                "overlap"
            };
            bail!(
                "PP stage {stage} holds layers {}..{}, which {fault} the stages before it: it has \
                 to start at layer {next}{}; pack every stage with the same --layer-split",
                layers.start,
                layers.end,
                plan_of(stage)
            );
        }
        next = layers.end;
    }
    let last = held.len().saturating_sub(1);
    ensure!(
        next == num_layers,
        "the stage packs hold layers 0..{next}, the model has {num_layers}: PP stage {last} holds \
         {:?} and has to end at layer {num_layers}{}; pack every stage with the same --layer-split",
        held.get(last).cloned().unwrap_or_default(),
        plan_of(last)
    );
    Ok(())
}

/// Checks a downstream stage's HELLO against the layout this process plans with: the stage must
/// be one of the layout's downstream stages and report that stage's width and the same stage count.
pub(super) fn check_peer_hello(
    layout: &StageLayout,
    peer_stage: usize,
    peer_tp: usize,
    peer_pp: usize,
) -> Result<()> {
    let pp_size = layout.num_stages();
    if peer_stage == 0 || peer_stage >= pp_size || peer_pp != pp_size {
        bail!(
            "stage={peer_stage} pp={peer_pp} (expected 1..{} / {pp_size})",
            pp_size - 1
        );
    }
    let expected = layout.width(peer_stage)?;
    if peer_tp != expected {
        bail!("TP mismatch from stage {peer_stage}: got tp={peer_tp}, expected {expected}");
    }
    Ok(())
}

/// The ready reports of the stages from 1 on, in stage order. Loading takes as long as the disk of
/// a stage needs, so there is no time limit; a stage that ends closes its connection. The first
/// stage that does ends the wait for all others.
fn collect_ready_reports(peers: &mut [TcpStream]) -> Result<Vec<StageReadyReport>> {
    let mut connections = Vec::with_capacity(peers.len());
    for peer in peers.iter() {
        peer.set_read_timeout(None)?;
        connections.push(
            peer.try_clone()
                .context("failed cloning a PP stage socket")?,
        );
    }
    let (tx, rx) = mpsc::channel();
    let mut reports: Vec<Option<StageReadyReport>> = vec![None; peers.len()];
    let mut first_error = None;
    thread::scope(|scope| {
        for (index, peer) in peers.iter_mut().enumerate() {
            let tx = tx.clone();
            scope.spawn(move || {
                let _ = tx.send((index, read_ready_report(peer, index + 1)));
            });
        }
        drop(tx);
        for (index, report) in rx {
            match report {
                Ok(report) => reports[index] = Some(report),
                Err(error) if first_error.is_none() => {
                    first_error = Some(error);
                    close_connections(&connections);
                }
                // A connection closed just above.
                Err(_) => {}
            }
        }
    });
    if let Some(error) = first_error {
        return Err(error);
    }
    reports
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .context("a PP stage gave no ready report")
}

fn read_ready_report(peer: &mut TcpStream, stage: usize) -> Result<StageReadyReport> {
    let (tag, payload) = read_frame(peer)
        .with_context(|| format!("failed reading TAG_STAGE_READY from PP stage {stage}"))?;
    if tag != TAG_STAGE_READY {
        bail!("expected TAG_STAGE_READY from stage {stage}, got tag {tag}");
    }
    let report = StageReadyReport::decode(&payload).with_context(|| {
        format!(
            "cannot read the ready report of PP stage {stage}; run every stage with the same build"
        )
    })?;
    info!(
        stage,
        usable_kv_blocks = report.usable_kv_blocks,
        layers = ?report.layers,
        pread_h2d_s = format!("{:.3}", report.pread_h2d_s),
        graph_s = format!("{:.3}", report.graph_s),
        buckets = ?report.captured_buckets,
        "PP stage ready"
    );
    Ok(report)
}

/// What the pipeline schedules with: the smallest prefill chunk and concurrency any stage has
/// sized its step buffers for, and the shortest context any stage has built its tables for.
#[derive(Debug, PartialEq)]
pub(crate) struct SchedulerLimits {
    pub(crate) prefill_chunk: usize,
    pub(crate) max_concurrency: usize,
    pub(crate) max_context: usize,
}

impl SchedulerLimits {
    /// Sets the limits in the coordinator's plan, from which the scheduler and the API take them.
    /// A stage has no tables for a position beyond its own context, and its kernels clamp there.
    /// The short-prompt chunk was checked against the coordinator's own prefill chunk, so it is
    /// checked again against the agreed one.
    pub(crate) fn apply(&self, plan: &mut SM70ExecutionPlan) -> Result<()> {
        plan.prefill_chunk = self.prefill_chunk;
        plan.max_concurrency = self.max_concurrency;
        plan.max_context = self.max_context;
        if let Some(short) = plan.scheduler.short_prompt_chunking {
            short.validate(plan.prefill_chunk)?;
        }
        Ok(())
    }
}

pub(super) fn scheduler_limits(reports: &[StageReadyReport]) -> Option<SchedulerLimits> {
    Some(SchedulerLimits {
        prefill_chunk: reports.iter().map(|r| r.prefill_chunk).min()?,
        max_concurrency: reports.iter().map(|r| r.max_concurrency).min()?,
        max_context: reports.iter().map(|r| r.max_context).min()?,
    })
}

#[cfg(test)]
mod tests {
    use std::io::Read;
    use std::net::TcpListener;
    use std::time::Duration;

    use onecat_plan::{PdRole, PpStage};

    use crate::engine::prefix_state_reuse_tests::pp_plan;

    use super::super::stage_worker::StageRankInit;
    use super::super::stage_worker_init::build_stage_ready_report;
    use super::super::wire::write_frame;
    use super::*;

    fn socket_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let coordinator = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        (coordinator, listener.accept().unwrap().0)
    }

    fn report(usable_kv_blocks: usize) -> Vec<u8> {
        stage_report(usable_kv_blocks, 0..1).encode()
    }

    fn stage_report(usable_kv_blocks: usize, layers: Range<usize>) -> StageReadyReport {
        StageReadyReport {
            layers,
            usable_kv_blocks,
            usable_gdn_slots: 0,
            num_prefix_slots: 0,
            l2_state_slots: 0,
            graph_max_kv_len: 0,
            captured_buckets: Vec::new(),
            captured_verify_buckets: Vec::new(),
            captured_verify_shapes: Vec::new(),
            has_draft: false,
            boot_s: 0.0,
            pread_h2d_s: 0.0,
            broadcast_s: 0.0,
            repack_s: 0.0,
            graph_s: 0.0,
            total_file_bytes: 0,
            prefill_chunk: 0,
            max_concurrency: 0,
            max_context: 0,
        }
    }

    /// The plan of stage 0: the cut of 45 layers over three stages it made for its own cards.
    fn planned() -> PpStagePlan {
        let stage = |stage, first_layer, num_layers| PpStage {
            weights_from_pack: false,
            stage,
            device_id: stage as i32,
            first_layer,
            num_layers,
            kv_layers: 0,
            estimated_weights_bytes: 0,
            usable_vram_bytes: 0,
            required_vram_bytes: 0,
            num_kv_blocks: None,
            kv_block_bytes: 0,
            reserved_bytes: 0,
        };
        PpStagePlan {
            stages: vec![stage(0, 0, 10), stage(1, 10, 14), stage(2, 24, 21)],
            sizing_stage: 0,
            drafter: None,
        }
    }

    /// The boot of a three-stage cluster whose packs hold `held`.
    fn boot(held: [Range<usize>; 3]) -> Result<Vec<Range<usize>>> {
        let [own, second, third] = held;
        let (first, mut stage1) = socket_pair();
        let (other, mut stage2) = socket_pair();
        for (socket, layers) in [(&mut stage1, second), (&mut stage2, third)] {
            write_frame(socket, TAG_STAGE_READY, &stage_report(1, layers).encode()).unwrap();
        }
        let reports = collect_cluster_reports(
            stage_report(1, own),
            &mut [first, other],
            Some(&planned()),
            45,
        )?;
        Ok(reports.into_iter().map(|r| r.layers).collect())
    }

    fn refusal(held: [Range<usize>; 3]) -> String {
        format!("{:#}", boot(held).unwrap_err())
    }

    #[test]
    fn packs_that_cover_every_layer_once_are_accepted_whatever_the_cut() {
        assert_eq!(
            boot([0..10, 10..24, 24..45]).unwrap(),
            [0..10, 10..24, 24..45]
        );
        // Every pack made with the same `--layer-split` of the user's choice, not the plan's.
        assert_eq!(
            boot([0..15, 15..30, 30..45]).unwrap(),
            [0..15, 15..30, 30..45]
        );
    }

    #[test]
    fn packs_of_two_different_cuts_are_refused_with_the_stage_and_its_layers() {
        // Stage 1 packed for 10,14,21 beside stages packed for 15,15,15.
        let error = refusal([0..15, 10..24, 30..45]);
        assert!(error.contains("PP stage 1 holds layers 10..24"), "{error}");
        assert!(error.contains("overlap"), "{error}");
        assert!(error.contains("has to start at layer 15"), "{error}");
        assert!(error.contains("gives it 10..24"), "{error}");
    }

    #[test]
    fn a_gap_between_two_stages_is_refused() {
        let error = refusal([0..10, 10..24, 30..45]);
        assert!(error.contains("PP stage 2 holds layers 30..45"), "{error}");
        assert!(error.contains("leave a gap"), "{error}");
        assert!(error.contains("has to start at layer 24"), "{error}");
    }

    #[test]
    fn an_overlap_of_one_layer_is_refused() {
        let error = refusal([0..10, 9..24, 24..45]);
        assert!(error.contains("PP stage 1 holds layers 9..24"), "{error}");
        assert!(error.contains("overlap"), "{error}");
    }

    #[test]
    fn packs_that_end_before_the_last_layer_are_refused() {
        let error = refusal([0..10, 10..24, 24..44]);
        assert!(
            error.contains("hold layers 0..44, the model has 45"),
            "{error}"
        );
        assert!(error.contains("PP stage 2 holds 24..44"), "{error}");
        assert!(error.contains("gives it 24..45"), "{error}");
    }

    /// The stages wait for the handshake and hold their ends of the link communicators until
    /// their connection ends: a refusal that keeps it open never gets past the teardown.
    #[test]
    fn a_refused_cover_closes_the_connections_to_the_stages() {
        let (first, mut stage1) = socket_pair();
        let (other, mut stage2) = socket_pair();
        for (socket, layers) in [(&mut stage1, 10..24), (&mut stage2, 30..45)] {
            write_frame(socket, TAG_STAGE_READY, &stage_report(1, layers).encode()).unwrap();
        }
        let mut peers = [first, other];
        collect_cluster_reports(stage_report(1, 0..10), &mut peers, None, 45).unwrap_err();
        for stage in [&mut stage1, &mut stage2] {
            stage
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let read = stage.read(&mut [0; 1]);
            assert!(matches!(read, Ok(0)), "the stage still waits: {read:?}");
        }
    }

    #[test]
    fn a_pipeline_without_a_stage_plan_is_checked_too() {
        let error = check_layer_cover(&[0..10, 12..45], None, 45)
            .unwrap_err()
            .to_string();
        assert!(error.contains("has to start at layer 10; pack"), "{error}");
    }

    #[test]
    fn a_stage_may_load_longer_than_the_handshake_may_take() {
        let (first, mut stage1) = socket_pair();
        let (second, mut stage2) = socket_pair();
        for sock in [&first, &second] {
            sock.set_read_timeout(Some(Duration::from_millis(20)))
                .unwrap();
        }
        let loads = thread::spawn(move || {
            write_frame(&mut stage2, TAG_STAGE_READY, &report(2)).unwrap();
            thread::sleep(Duration::from_millis(200));
            write_frame(&mut stage1, TAG_STAGE_READY, &report(1)).unwrap();
            (stage1, stage2)
        });
        let reports = collect_ready_reports(&mut [first, second]).unwrap();
        let blocks: Vec<usize> = reports.iter().map(|r| r.usable_kv_blocks).collect();
        assert_eq!(blocks, [1, 2]);
        loads.join().unwrap();
    }

    #[test]
    fn a_stage_that_ends_while_loading_ends_the_boot_although_another_still_loads() {
        let (first, loading) = socket_pair();
        let (second, ended) = socket_pair();
        drop(ended);
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(collect_ready_reports(&mut [first, second]));
        });
        let result = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("the boot must not wait for the stage that still loads");
        let error = format!("{:#}", result.unwrap_err());
        assert!(error.contains("PP stage 2"), "{error}");
        drop(loading);
    }

    #[test]
    fn the_pipeline_schedules_with_the_smallest_step_any_stage_holds() {
        // Each stage process plans for itself, so chunk, concurrency and context may differ.
        let stage = |prefill_chunk, max_concurrency, max_context| StageReadyReport {
            prefill_chunk,
            max_concurrency,
            max_context,
            ..StageReadyReport::decode(&report(1)).unwrap()
        };
        let reports = [
            stage(4096, 8, 1_048_576),
            stage(2048, 16, 1_048_576),
            stage(4096, 16, 632_800),
        ];
        let smallest = SchedulerLimits {
            prefill_chunk: 2048,
            max_concurrency: 8,
            max_context: 632_800,
        };
        assert_eq!(scheduler_limits(&reports), Some(smallest));
        assert_eq!(scheduler_limits(&[]), None);
    }

    /// Every rank of a stage loads the same pack, so the report of the stage carries the layers its
    /// ranks hold.
    #[test]
    fn the_ready_report_of_a_stage_carries_the_layers_of_its_ranks() {
        let rank = |rank| StageRankInit {
            rank,
            timings: Default::default(),
            graph_s: 0.0,
            captured_buckets: Vec::new(),
            captured_verify_buckets: Vec::new(),
            captured_verify_shapes: Vec::new(),
            has_draft: false,
            spec_profile: None,
            has_vision_tower: false,
            usable_kv_blocks: 16,
            usable_gdn_slots: 1,
            num_prefix_slots: 0,
            l2_state_slots: 0,
            layers: 10..24,
            graph_max_kv_len: 16,
            recv_ring_info: None,
            pd_kv_view: None,
        };
        let report =
            build_stage_ready_report(&[rank(0), rank(1)], &pp_plan(PdRole::Colocated), 0.0);
        assert_eq!(report.layers, 10..24);
    }

    #[test]
    fn a_peer_must_report_the_width_of_its_own_stage() {
        let layout = StageLayout::parse("1,2,2").unwrap();
        check_peer_hello(&layout, 1, 2, 3).unwrap();
        check_peer_hello(&layout, 2, 2, 3).unwrap();
        let err = check_peer_hello(&layout, 2, 1, 3).unwrap_err().to_string();
        assert!(
            err.contains("stage 2") && err.contains("got tp=1, expected 2"),
            "{err}"
        );
        // Equal stages keep the check they always had: every peer reports the one width.
        let uniform = StageLayout::uniform(1, 3).unwrap();
        check_peer_hello(&uniform, 2, 1, 3).unwrap();
        assert!(check_peer_hello(&uniform, 1, 2, 3).is_err());
    }

    #[test]
    fn a_peer_outside_the_layout_or_with_another_stage_count_is_rejected() {
        let layout = StageLayout::parse("1,2,2").unwrap();
        assert!(check_peer_hello(&layout, 0, 1, 3).is_err());
        assert!(check_peer_hello(&layout, 3, 2, 3).is_err());
        assert!(check_peer_hello(&layout, 1, 2, 4).is_err());
    }
}
