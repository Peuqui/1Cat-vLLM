// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — The first failure of a PP cluster, and the replies of its last stage.
//
// The replies carry no more than their place in the byte stream and a micro-batch id. After a failed
// read or a reply out of order the coordinator can no longer tell which reply belongs to which
// frame, so the first failure is final: every later step fails with it and nothing is drained.

use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail, ensure};
use parking_lot::Mutex;

use super::coordinator::PpCoordinator;
use super::wire::{StageStepReply, TAG_TOKENS, read_frame};

#[derive(Clone, Default)]
pub(super) struct ClusterFailure {
    first: Arc<Mutex<Option<String>>>,
}

impl ClusterFailure {
    /// Keeps `error` unless an earlier one is known; returns the one that counts.
    pub(super) fn record(&self, error: &anyhow::Error) -> anyhow::Error {
        let mut first = self.first.lock();
        anyhow!("{}", first.get_or_insert_with(|| format!("{error:#}")))
    }

    pub(super) fn reason(&self) -> Option<String> {
        self.first.lock().clone()
    }

    fn check(&self) -> Result<()> {
        match self.reason() {
            Some(reason) => bail!("the PP cluster failed earlier: {reason}"),
            None => Ok(()),
        }
    }
}

impl PpCoordinator {
    /// Why the cluster can run no further step, if it failed.
    pub(crate) fn failure(&self) -> Option<String> {
        self.failure.reason()
    }

    /// Fails when the cluster failed before; a failure of `run` is final.
    pub(super) fn run_unless_failed<T>(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        self.failure.check()?;
        run(self).map_err(|error| self.failure.record(&error))
    }

    /// The reply of the last stage to the frame `micro_batch_id`, the oldest one without a reply.
    pub(super) fn read_reply(&mut self, micro_batch_id: u32) -> Result<StageStepReply> {
        let last = self
            .peer_streams
            .last_mut()
            .context("PP coordinator has no downstream stage")?;
        let (tag, payload) =
            read_frame(last).context("failed reading a reply of the final PP stage")?;
        ensure!(
            tag == TAG_TOKENS,
            "expected TAG_TOKENS from the final PP stage, got tag {tag}"
        );
        let (id, reply) = StageStepReply::decode_tagged(&payload)?;
        ensure!(
            id == micro_batch_id,
            "the final PP stage replied to micro-batch {id}, expected {micro_batch_id}"
        );
        Ok(reply)
    }
}
