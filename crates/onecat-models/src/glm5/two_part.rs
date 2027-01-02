// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! A long prompt pass of a GLM-5.3-Flash stage in two parts on one stream, the all-reduce of each
//! part under the compute of the other (`blocks::run_two_part_layers`). The parts are consecutive
//! rows of the step: part B reads the recurrent state, the latent cache and the pooled keys part A
//! wrote for the same layer, so a split pass leaves what the two parts leave as two consecutive
//! steps. It does not leave what one pass over the whole step leaves: the kernels round by the row
//! count of a call.
//!
//! No buffer is added. What a row keeps from one launch of a block to another (the streams, the
//! mHC mixes, the block input and output) each part has in its own rows (`Glm5Rows`); every other
//! scratch buffer is used and left by the launches of one block on one part. A dense MLP writes
//! into the block output here, since its own output buffer shares memory with later blocks.

use std::ops::Range;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatCommTransport, OnecatStream, PinnedBuf,
    Session,
};

use super::Glm5Batch;
use super::stage::{Glm5Stage, Glm5StageScratch, Glm5StageState};
use crate::StepInput;
use crate::blocks::{
    LayerCancelPacer, TwoPartId, TwoPartMetaBuf, TwoPartPlan, TwoPartPolicy, TwoPartSublayer,
    part_token_to_seq, run_two_part_layers,
};

/// Shortest prompt pass that runs in two parts. The experts' weights are read once per part, so a
/// short pass loses: with two stages of two PCIe cards each, prompts of 279 to 447 tokens took
/// longer in two parts, 510 tokens as long, and 637 tokens and more were faster.
pub(super) const GLM_TWO_PART_MIN_TOKENS: usize = 640;

/// One part of a step: its rows and what the layers read of it.
pub(super) struct Glm5Part {
    pub(super) rows: Range<usize>,
    pub(super) batch: Glm5Batch,
}

/// From which length a runner cuts its steps, and the metadata of the parts of the current one.
pub(super) struct Glm5TwoPart {
    /// Shortest step that is cut.
    min_tokens: i32,
    meta: TwoPartMetaBuf,
    /// The sequence of each token of part B, counted from the part's first sequence.
    host_token_to_seq: PinnedBuf<i32>,
    token_to_seq: DeviceBuffer,
    /// Where the last step was cut, `None` if it ran whole: the witness of the card tests.
    #[cfg(test)]
    pub(super) cut: Option<i32>,
}

impl Glm5TwoPart {
    pub(super) fn alloc(
        sess: &Session,
        min_tokens: usize,
        max_tokens: usize,
        max_batch: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        Ok(Self {
            min_tokens: i32::try_from(min_tokens)?,
            meta: TwoPartMetaBuf::alloc(sess, max_batch, stream)?,
            host_token_to_seq: PinnedBuf::filled(max_tokens, 0)?,
            token_to_seq: sess.alloc_zeroed(max_tokens * 4, stream)?,
            #[cfg(test)]
            cut: None,
        })
    }

    /// Records the step `prepare_step` uploaded for its forward.
    pub(super) fn stage_step(&mut self, input: &StepInput) {
        if input.num_tokens >= self.min_tokens {
            self.meta.stage_step(input);
        } else {
            self.meta.clear();
        }
    }

    pub(super) fn clear(&mut self) {
        self.meta.clear();
    }

    /// The two parts of the recorded step over `batch`, or `None` when it runs as one pass: the
    /// shared motor decides by the transport, the width and the rows of the step. Every rank of a
    /// stage decides alike. The record is used up.
    pub(super) fn prepare(
        &mut self,
        batch: &Glm5Batch,
        comm: Option<&Comm>,
        tp_size: usize,
        hidden_size: i32,
        stream: OnecatStream,
    ) -> Result<Option<[Glm5Part; 2]>> {
        let plan = self.meta.try_plan(
            comm,
            TwoPartPolicy::PcieOnly,
            tp_size,
            batch.num_tokens,
            hidden_size,
            &[],
        );
        self.meta.clear();
        #[cfg(test)]
        {
            self.cut = plan.as_ref().map(|plan| plan.part_a.num_tokens);
        }
        let Some(plan) = plan else {
            return Ok(None);
        };
        self.upload(&plan, batch, stream).map(Some)
    }

    fn upload(
        &mut self,
        plan: &TwoPartPlan,
        batch: &Glm5Batch,
        stream: OnecatStream,
    ) -> Result<[Glm5Part; 2]> {
        let meta = self.meta.upload_plan(plan, stream)?;
        let tokens_b = plan.part_b.num_tokens as usize;
        let host = &mut self.host_token_to_seq.as_mut_slice()[..tokens_b];
        part_token_to_seq(&plan.part_b.query_start_loc, host);
        ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&self.token_to_seq), host, stream)?;
        let cut = plan.part_a.num_tokens as usize;
        let part_a = Glm5Part {
            rows: 0..cut,
            batch: batch.part(&plan.part_a, meta.q_start_a, batch.token_to_seq)?,
        };
        let part_b = Glm5Part {
            rows: cut..cut + tokens_b,
            batch: batch.part(
                &plan.part_b,
                meta.q_start_b,
                DevicePtr::from_buf(&self.token_to_seq),
            )?,
        };
        Ok([part_a, part_b])
    }
}

/// Whether the indexer of a part may share its rows between the ranks: its all-gather then runs
/// while the all-reduce of the other part is open. Over direct P2P both go through the stage buffers
/// of the group; host-mapped, the exchange has pinned buffers of its own.
pub(super) fn indexer_shares_beside_exchange(transport: OnecatCommTransport) -> bool {
    transport == OnecatCommTransport::ONECAT_COMM_TRANSPORT_PCIE_HOST_MAPPED
}

impl Glm5Stage {
    /// `forward` over a step cut into `parts`; `token_ids` are those of the whole step, and its
    /// streams and taps are as `forward` leaves them when this returns. `comm` joins the cards of
    /// the stage, `on_embedded` is that of `forward_with`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_in_two_parts(
        &self,
        sess: &Session,
        scratch: &Glm5StageScratch,
        state: &Glm5StageState,
        parts: &[Glm5Part; 2],
        token_ids: DevicePtr,
        comm: &Comm,
        stream: OnecatStream,
        on_embedded: impl FnOnce(DeviceMutPtr) -> Result<()>,
    ) -> Result<()> {
        let [a, b] = parts;
        let num_tokens = a.batch.num_tokens + b.batch.num_tokens;
        let streams = self.begin_step(scratch, token_ids, num_tokens, stream, on_embedded)?;
        let spec = self.spec();
        let rows = [
            scratch.layers().rows(&spec.hc, streams, a.rows.clone())?,
            scratch.layers().rows(&spec.hc, streams, b.rows.clone())?,
        ];
        let layers = self.layers_with_state(state);
        let indexer_comm = indexer_shares_beside_exchange(comm.transport()).then_some(comm);
        // A pipeline stage is cancelled between steps, never inside one.
        let mut pacer = LayerCancelPacer::new(None, num_tokens);
        run_two_part_layers(
            comm,
            layers.len(),
            scratch.layers().block_out(),
            spec.hc.hidden_size,
            a.batch.num_tokens,
            num_tokens,
            &mut pacer,
            stream,
            None,
            |index, part| {
                let (layer, state) = layers[index];
                let part = part as usize;
                layer.compute_attention(
                    sess,
                    scratch.layers(),
                    state,
                    &parts[part].batch,
                    &rows[part],
                    indexer_comm,
                    stream,
                )
            },
            |index, part| {
                let rows = &rows[part as usize];
                layers[index].0.feed_forward().compute(
                    sess,
                    scratch.layers(),
                    rows,
                    rows.block_out(),
                    stream,
                )
            },
            |index, sublayer, part| {
                let (layer, rows) = (layers[index].0, &rows[part as usize]);
                match sublayer {
                    TwoPartSublayer::Attn => layer.expand_attention(rows, stream),
                    TwoPartSublayer::Mlp => {
                        layer
                            .feed_forward()
                            .expand(rows, rows.block_out().as_const(), stream)
                    }
                }
            },
            |index, part: TwoPartId| {
                let rows = parts[part as usize].rows.clone();
                self.capture_tap(scratch, index, rows, stream)
            },
        )?;
        Ok(())
    }
}
