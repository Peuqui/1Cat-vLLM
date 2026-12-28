// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Collects the replies of the ranks of a PP stage into one reply per step.

use std::collections::VecDeque;
use std::sync::mpsc as std_mpsc;
use std::time::Duration;

use anyhow::{Result, bail};
use onecat_models::DraftTicket;

use crate::request::TokenLogprobInfo;

use super::cluster_failure::ClusterFailure;
use super::wire::StageStepReply;

/// Per-rank execution result sent to `StageReplyCollector`; rank 0 of the last stage returns
/// `PendingVerifySpec` immediately after enqueueing `copy_stream` D2H so Rank 0 can submit the
/// next micro-batch onto `compute_stream` with zero CPU wait while the reply thread syncs D2H.
pub(super) enum StageRankReply {
    Ready(StageStepReply),
    PendingVerifySpec {
        accepted_counts: Vec<i32>,
        accepted_tokens: Vec<i32>,
        logprobs: Vec<Option<TokenLogprobInfo>>,
        ticket: DraftTicket,
    },
    PendingVerifySpecGreedy {
        verify_k: usize,
        input_token_ids: Vec<i32>,
        ticket: DraftTicket,
    },
}

pub(super) type RankDone = (usize, Result<StageRankReply>);

/// Collects per-step replies across all local TP ranks in strict submission order.
/// On Stages `1..PP-1`, moved to a dedicated reply thread so the TCP reader NEVER stalls on GPUs!
///
/// All ranks reply into one channel, so the first error of any rank ends the collection at once:
/// the peers of a failed rank may never reply to that step (they wait for it inside a collective
/// until the aborted group traps their kernels, or at a host barrier). A failed step ends the
/// stage, and the replies of the ranks no longer line up after it, so every later collection fails.
///
/// The ranks of stage 0 may never reply either when another stage ended: they wait for it in a
/// send. The collector of stage 0 therefore also ends with the cluster.
pub(super) struct StageReplyCollector {
    done_rx: std_mpsc::Receiver<RankDone>,
    queued: Vec<VecDeque<StageRankReply>>,
    failed: Option<String>,
    pub(super) cluster: Option<ClusterFailure>,
}

/// How often a collection of stage 0 that waits for its ranks looks for a failed cluster. A reply
/// wakes it at once.
const CLUSTER_CHECK: Duration = Duration::from_millis(200);

impl StageReplyCollector {
    pub(super) fn new(done_rx: std_mpsc::Receiver<RankDone>, world_size: usize) -> Self {
        Self {
            done_rx,
            queued: (0..world_size).map(|_| VecDeque::new()).collect(),
            failed: None,
            cluster: None,
        }
    }

    fn recv(&self) -> Result<RankDone> {
        let ended = || anyhow::anyhow!("every PP stage rank worker ended");
        let Some(cluster) = &self.cluster else {
            return self.done_rx.recv().map_err(|_| ended());
        };
        loop {
            match self.done_rx.recv_timeout(CLUSTER_CHECK) {
                Ok(done) => return Ok(done),
                Err(std_mpsc::RecvTimeoutError::Disconnected) => return Err(ended()),
                Err(std_mpsc::RecvTimeoutError::Timeout) => cluster.check()?,
            }
        }
    }

    pub(super) fn collect_next(&mut self) -> Result<StageStepReply> {
        if let Some(first) = &self.failed {
            bail!("the PP stage failed in an earlier step: {first}");
        }
        while self.queued.iter().any(VecDeque::is_empty) {
            let error = match self.recv() {
                Ok((rank, Ok(reply))) => {
                    self.queued[rank].push_back(reply);
                    continue;
                }
                Ok((rank, Err(error))) => anyhow::anyhow!("PP stage rank {rank}: {error:#}"),
                Err(error) => error,
            };
            self.failed = Some(format!("{error:#}"));
            return Err(error);
        }
        let rank0_reply = self.queued[0].pop_front();
        for queue in &mut self.queued[1..] {
            queue.pop_front();
        }
        match rank0_reply {
            Some(StageRankReply::Ready(reply)) => Ok(reply),
            Some(StageRankReply::PendingVerifySpec {
                accepted_counts,
                accepted_tokens,
                logprobs,
                ticket,
            }) => Ok(StageStepReply::VerifySpec {
                accepted_counts,
                accepted_tokens,
                new_drafts: ticket.finish()?,
                logprobs,
            }),
            Some(StageRankReply::PendingVerifySpecGreedy {
                verify_k,
                input_token_ids,
                ticket,
            }) => {
                let (vtoks, new_drafts) = ticket.finish_with_vtoks()?;
                let vk = verify_k.max(1);
                let b = vtoks.len() / vk;
                let mut accepted_counts = Vec::with_capacity(b);
                let mut accepted_tokens = Vec::with_capacity(vtoks.len());
                for s in 0..b {
                    let base = s * vk;
                    let mut acc = 1usize;
                    while acc < vk && vtoks[base + acc - 1] == input_token_ids[base + acc] {
                        acc += 1;
                    }
                    accepted_counts.push(acc as i32);
                    accepted_tokens.extend_from_slice(&vtoks[base..base + acc]);
                }
                Ok(StageStepReply::VerifySpec {
                    accepted_counts,
                    accepted_tokens,
                    new_drafts,
                    logprobs: Vec::new(),
                })
            }
            None => Ok(StageStepReply::Empty),
        }
    }
}

#[cfg(test)]
#[path = "reply_collector_tests.rs"]
mod reply_collector_tests;
