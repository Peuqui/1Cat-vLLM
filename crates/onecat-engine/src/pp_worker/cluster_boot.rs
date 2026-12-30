// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — How the coordinator waits for the other stages of a PP cluster to load.

use std::net::{Shutdown, TcpStream};
use std::sync::mpsc;
use std::thread;

use anyhow::{Context, Result, bail};
use tracing::info;

use super::wire::{StageReadyReport, TAG_STAGE_READY, read_frame};
use onecat_plan::SM70ExecutionPlan;

/// The ready reports of the stages from 1 on, in stage order. Loading takes as long as the disk of
/// a stage needs, so there is no time limit; a stage that ends closes its connection. The first
/// stage that does ends the wait for all others.
pub(super) fn collect_ready_reports(peers: &mut [TcpStream]) -> Result<Vec<StageReadyReport>> {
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
                    for connection in &connections {
                        let _ = connection.shutdown(Shutdown::Both);
                    }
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
    let report = StageReadyReport::decode(&payload)?;
    info!(
        stage,
        usable_kv_blocks = report.usable_kv_blocks,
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
    use std::net::TcpListener;
    use std::time::Duration;

    use super::super::wire::write_frame;
    use super::*;

    fn socket_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let coordinator = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        (coordinator, listener.accept().unwrap().0)
    }

    fn report(usable_kv_blocks: usize) -> Vec<u8> {
        StageReadyReport {
            usable_kv_blocks,
            usable_gdn_slots: 0,
            num_prefix_slots: 0,
            l2_state_slots: 0,
            graph_max_kv_len: 0,
            captured_buckets: Vec::new(),
            captured_verify_buckets: Vec::new(),
            captured_verify_shapes: Vec::new(),
            has_dspark: false,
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
        .encode()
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
}
