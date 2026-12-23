// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
//! The scratch of a GLM-5.3 (Glm5Next) stage that also splits long prefill steps into two halves of
//! the block sequence (`onecat-models`, `prefill_split.rs`): two partitions of ONE allocation, one
//! for a step in one pass and one for the two halves, which never run at the same time.
//!
//! A block is half a layer (attention or feed-forward): its compute (collapse, the attention or the
//! feed-forward), then its tail (the all-reduce over the stage and the mHC expand). The halves
//! alternate strictly in the compute, `A(b) -> B(b) -> A(b + 1)`, and only a tail runs beside the
//! other half. So
//! - a buffer the compute alone uses (every phase buffer, the block workspaces among them,
//!   `block_in`, the mHC mixes and `pre`) exists once and serves both halves;
//! - a buffer a tail reads or writes exists once per half: the output of the block (`block_out`,
//!   or `dense.out` of a dense MLP) and the mHC `post` and `comb` mixes;
//! - the streams are one buffer for the whole step, of which each half takes its own rows. It sits
//!   where the one-pass partition has it, because the pipeline handover fills it before a step is
//!   cut and the next stage and the head read it afterwards.
//!
//! The embedding, the vision tower and the head run outside the halves, in the one-pass partition.

use crate::glm_scratch::{
    GlmStageLayers, GlmStageScratchBytes, GlmStageScratchSlots, HcScratchSlots, MlpScratch,
};
use crate::glm_scratch_layout::{phase_requests, place_packed, place_phases};
use crate::prefill_halves::partner_capacity;
use crate::scratch_layout::{PersistentScratch, ScratchLayout, ScratchSlot};

/// Names of the buffers each half has for itself, in the placement list: half A, then half B.
const TAIL_BUFFERS: [[&str; 4]; 2] = [
    ["hc.post.a", "hc.comb.a", "block_out.a", "dense.out.a"],
    ["hc.post.b", "hc.comb.b", "block_out.b", "dense.out.b"],
];

/// Row capacity of one half on a stage that splits its prefill steps of up to `max_step_tokens`
/// rows; `None` on a stage that never splits: the overlap is off, or the stage is one card, which
/// has no all-reduce to hide.
pub fn glm_split_rows(
    prefill_overlap: bool,
    tp_width: usize,
    max_step_tokens: usize,
) -> Option<usize> {
    (prefill_overlap && tp_width > 1).then(|| partner_capacity(max_step_tokens))
}

impl GlmStageLayers {
    /// The layers as a half of a split step runs them: without the embedding, the vision tower and
    /// the head.
    pub fn of_half(self) -> Self {
        Self {
            is_first: false,
            is_last: false,
            ..self
        }
    }
}

/// Where the buffers of the two halves of a split step sit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlmSplitScratchLayout {
    /// Half A and half B. Both name the streams of the whole step, and the same slot for every
    /// buffer they share.
    pub halves: [GlmStageScratchSlots; 2],
    pub layout: ScratchLayout,
}

/// Every scratch buffer of a stage: of a step in one pass and, on a stage that splits, of one half
/// (`glm_stage_scratch_bytes` with the rows of `glm_split_rows` and the layers `of_half`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GlmScratchBytes {
    pub one_pass: GlmStageScratchBytes,
    pub half: Option<GlmStageScratchBytes>,
}

impl GlmScratchBytes {
    /// The partitions of a stage with `layers` and steps of up to `step_tokens` rows; `split_rows`
    /// is what `glm_split_rows` says, `scratch_of` the buffers of given layers at given rows.
    pub fn of_stage(
        layers: &GlmStageLayers,
        step_tokens: usize,
        split_rows: Option<usize>,
        scratch_of: impl Fn(&GlmStageLayers, usize) -> GlmStageScratchBytes,
    ) -> Self {
        Self {
            one_pass: scratch_of(layers, step_tokens),
            half: split_rows.map(|rows| scratch_of(&layers.of_half(), rows)),
        }
    }

    /// Bytes of the stage's scratch allocation: the larger of its two partitions.
    pub fn total(&self) -> usize {
        let split = self.split_layout().map_or(0, |split| split.layout.total());
        self.one_pass.total().max(split)
    }

    /// The partition of a split step; `None` on a stage that never splits.
    pub fn split_layout(&self) -> Option<GlmSplitScratchLayout> {
        let half = self.half.as_ref()?;
        let mut persistent = PersistentScratch::new();
        let streams = persistent.place("streams", self.one_pass.streams);
        let mixes = persistent.place("hc.mixes", half.hc.mixes);
        let pre = persistent.place("hc.pre", half.hc.pre);
        let block_in = persistent.place("block_in", half.block_row);
        let tails = TAIL_BUFFERS.map(|[post, comb, block_out, dense_out]| Tail {
            post: persistent.place(post, half.hc.post),
            comb: persistent.place(comb, half.hc.comb),
            block_out: persistent.place(block_out, half.block_row),
            dense_out: persistent.place(dense_out, half.dense.out),
        });
        // The dense output is a tail buffer here, not one of its phase.
        let shared = GlmStageScratchBytes {
            dense: MlpScratch {
                out: 0,
                ..half.dense
            },
            ..*half
        };
        let no_vision = [ScratchSlot::default(); 2];
        let mut phased = persistent.into_phases();
        let by_name = place_packed(&mut phased, phase_requests(&shared, no_vision), true);
        let phase = place_phases(&shared, no_vision, &mut |_, name, _, _| by_name[name]);
        let halves = tails.map(|tail| GlmStageScratchSlots {
            hc: HcScratchSlots {
                mixes,
                pre,
                post: tail.post,
                comb: tail.comb,
            },
            block_in,
            block_out: tail.block_out,
            streams,
            embedded: phase.embedded,
            vision: phase.vision,
            kda: phase.kda,
            mla: phase.mla,
            dense: MlpScratch {
                out: tail.dense_out,
                ..phase.dense
            },
            dense_workspace: phase.dense_workspace,
            moe: phase.moe,
            head_workspace: phase.head_workspace,
        });
        Some(GlmSplitScratchLayout {
            halves,
            layout: phased.finish(),
        })
    }
}

/// The buffers one half has for itself.
struct Tail {
    post: ScratchSlot,
    comb: ScratchSlot,
    block_out: ScratchSlot,
    dense_out: ScratchSlot,
}
