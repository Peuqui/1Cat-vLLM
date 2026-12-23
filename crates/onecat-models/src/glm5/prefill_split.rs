// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — GLM-5.3-Flash micro-batch prefill overlap (model side).
//
// A long prefill step of a tensor-parallel stage runs as two halves, A (first rows) on the main
// session and B (last rows) on the partner's session and communicator. Cutting the step, the events
// and the block sequence are the model-independent `crate::prefill_split`. Here: the halves' rows of
// the uploaded step metadata, and the order against the parts of a step that stay whole. The tokens
// are embedded and the streams started for the whole step before the fork (both use the scratch of
// the step in one pass, which shares memory with the halves'), and the head, the drafter and the
// handover to the next stage follow the join. The streams and the taps are one buffer each, in
// which every half works on its own rows, so nothing is copied together afterwards.
//
// The halves share every scratch buffer that only the compute of a block touches
// (`onecat-plan/src/glm_split_scratch.rs`): their compute must alternate strictly, which only
// `SplitSync::run_blocks` guarantees.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_plan::split_reduces_on_copy_engines;

use super::stage::Glm5HalfStep;
use super::{Glm5Batch, Glm5Runner};
use crate::StepInput;
use crate::blocks::LayerCancelPacer;
use crate::prefill_split::{PrefillPartnerLease, SplitSync, plan_split, with_main_copy_path};

pub(super) struct Glm5PrefillSplit {
    /// Shortest step that is split.
    pub(super) min_tokens: usize,
    /// Rows of the halves of the step `prepare_step` uploaded, until its forward runs.
    armed: Option<HalfRows>,
    /// `[0, rows]` of half A, then of half B: the `query_start_loc` of the one sequence in each.
    /// Written on the main stream before the fork.
    row_bounds: DeviceBuffer,
    sync: SplitSync,
}

/// Rows of the halves of one step.
#[derive(Debug, Clone, Copy)]
pub(super) struct HalfRows {
    a: usize,
    b: usize,
}

impl Glm5PrefillSplit {
    /// The communicator of half B.
    pub(super) fn comm_b(&self) -> Option<&Comm> {
        self.sync.comm_b()
    }

    /// The cut of the prepared step, if it has one; the step is no longer armed after it.
    pub(super) fn take_armed(&mut self) -> Option<HalfRows> {
        self.armed.take()
    }
}

impl Glm5Runner {
    /// Hands the runner the session and communicator of half B: from now on it runs every plain
    /// prefill step of one sequence of `min_tokens` rows or more in two halves. Only a stage built
    /// with `Glm5RunnerConfig::prefill_overlap` on two or more cards holds the scratch for it.
    pub fn attach_prefill_partner(
        &mut self,
        sess: &Session,
        partner: PrefillPartnerLease,
        min_tokens: usize,
    ) -> Result<()> {
        if self.scratch.split_halves().is_none() {
            bail!(
                "the scratch of layers {:?} holds no halves of a prefill step to split",
                self.layers
            );
        }
        let hidden = self.stage.hidden_size();
        if !split_reduces_on_copy_engines(min_tokens, hidden) {
            bail!(
                "prefill steps of {min_tokens} rows are too short to split: a half of {hidden} \
                 values per row would not reduce on the copy engines, and a reduction on the \
                 kernels can block the collectives of the other half"
            );
        }
        // Block sequence only: no events of the layer sequence.
        let sync = SplitSync::new(partner, 0)?;
        if sync.comm_b().is_none() {
            bail!("half B of a split prefill step needs a communicator of its own");
        }
        self.split = Some(Glm5PrefillSplit {
            min_tokens,
            armed: None,
            row_bounds: sess.alloc_buffer(4 * std::mem::size_of::<i32>())?,
            sync,
        });
        Ok(())
    }

    /// Decides whether the step `prepare_step` uploaded is split. Every rank decides alike: the
    /// step input is all that counts.
    pub(super) fn arm_prefill_split(&mut self, input: &StepInput) -> Result<()> {
        let embeds_tokens = self.is_first();
        match (&mut self.split, self.scratch.split_halves()) {
            (Some(split), Some([_, half_b])) => {
                let max_rows = half_b.hc().max_tokens() as usize;
                split.armed =
                    plan_split(input, split.min_tokens, max_rows, embeds_tokens).map(|plan| {
                        HalfRows {
                            a: plan.tokens_a,
                            b: plan.tokens_b,
                        }
                    });
                Ok(())
            }
            (None, None) => Ok(()),
            (split, _) => bail!(
                "layers {:?} are set up for split prefill steps by half: partner attached {}, \
                 scratch of the halves {}",
                self.layers,
                split.is_some(),
                self.scratch.split_halves().is_some()
            ),
        }
    }

    /// Runs the layers of the stage over the step in `batch` in the halves `rows`. On return the
    /// main stream is behind both.
    pub(super) fn forward_split(
        &self,
        rows: HalfRows,
        sess: &Session,
        batch: &Glm5Batch,
        token_ids: DevicePtr,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        let (Some(split), Some([scratch_a, scratch_b])) =
            (&self.split, self.scratch.split_halves())
        else {
            bail!("a split prefill step without partner or scratch");
        };
        if !batch.is_one_plain_sequence() || batch.num_tokens as usize != rows.a + rows.b {
            bail!(
                "a step of {} tokens over {} sequences was armed as halves of {rows:?}",
                batch.num_tokens,
                batch.num_seqs
            );
        }
        let (rows_a, rows_b) = (rows.a as i32, rows.b as i32);
        // A step with images is never split on the stage that embeds them.
        self.stage
            .start_streams(&self.scratch, token_ids, batch.num_tokens, stream, |_| {
                Ok(())
            })?;
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&split.row_bounds),
            &[0, rows_a, 0, rows_b],
            stream,
        )?;
        let bounds = DevicePtr::from_buf(&split.row_bounds);
        let half_a = Glm5HalfStep {
            sess,
            comm,
            stream,
            scratch: scratch_a,
            batch: batch.rows(0, rows_a, bounds)?,
            first_row: 0,
        };
        let half_b = Glm5HalfStep {
            sess: split.sync.sess_b(),
            comm: split.sync.comm_b(),
            stream: split.sync.stream_b(),
            scratch: scratch_b,
            batch: batch.rows(rows_a, rows_b, bounds.elem_add::<i32>(2))?,
            first_row: rows.a,
        };
        let run = |half: &Glm5HalfStep, block, computed: &mut dyn FnMut() -> Result<()>| {
            self.stage
                .forward_block(block, half, &self.scratch, &self.state, computed)
        };
        with_main_copy_path(comm, || {
            split.sync.fork(stream)?;
            split.sync.issue_then_join(stream, || {
                // A pipeline stage is cancelled between steps, never inside one.
                split.sync.run_blocks(
                    self.stage.num_blocks(),
                    &mut LayerCancelPacer::new(None, batch.num_tokens),
                    stream,
                    |block, computed| run(&half_a, block, computed),
                    |block, computed| run(&half_b, block, computed),
                )
            })
        })?;
        Ok(())
    }
}
