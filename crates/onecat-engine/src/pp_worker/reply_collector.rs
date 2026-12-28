// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Collects the replies of the ranks of a PP stage into one reply per step.

use std::collections::VecDeque;
use std::sync::mpsc as std_mpsc;

use anyhow::{Result, bail};
use onecat_models::DraftTicket;

use crate::request::TokenLogprobInfo;

use super::wire::StageStepReply;

/// Per-rank execution result sent to `StageReplyCollector`; Stage 3 Rank 0 returns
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
pub(super) struct StageReplyCollector {
    done_rx: std_mpsc::Receiver<RankDone>,
    queued: Vec<VecDeque<StageRankReply>>,
    failed: Option<String>,
}

impl StageReplyCollector {
    pub(super) fn new(done_rx: std_mpsc::Receiver<RankDone>, world_size: usize) -> Self {
        Self {
            done_rx,
            queued: (0..world_size).map(|_| VecDeque::new()).collect(),
            failed: None,
        }
    }

    pub(super) fn collect_next(&mut self) -> Result<StageStepReply> {
        if let Some(first) = &self.failed {
            bail!("the PP stage failed in an earlier step: {first}");
        }
        while self.queued.iter().any(VecDeque::is_empty) {
            let error = match self.done_rx.recv() {
                Ok((rank, Ok(reply))) => {
                    self.queued[rank].push_back(reply);
                    continue;
                }
                Ok((rank, Err(error))) => anyhow::anyhow!("PP stage rank {rank}: {error:#}"),
                Err(_) => anyhow::anyhow!("every PP stage rank worker ended"),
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
