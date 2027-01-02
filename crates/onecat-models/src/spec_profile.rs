// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Model-neutral description of a stage speculator for the PP speculation machine.

use std::ops::Range;

use anyhow::{Result, bail, ensure};

/// How the verify length of a speculative round is chosen: draft tokens to verify by decode
/// batch size.
#[derive(Debug, Clone, PartialEq)]
pub struct VerifyWidths {
    /// `(min_total_batch, draft_width)` breakpoints in ascending batch order; a batch takes the
    /// width of the last breakpoint it reaches.
    pub by_batch: Vec<(usize, usize)>,
    /// The `(verify_batch, verify_k)` graphs beyond the fixed-width ones that the dynamic widths
    /// replay.
    pub capture_shapes: Vec<(usize, usize)>,
}

/// What the PP engine needs to know about the speculator of a stage, so the coordinator and the
/// trait stages need no constants of a drafter.
#[derive(Debug, Clone, PartialEq)]
pub struct SpecProfile {
    verify_k: usize,
    max_concurrency: usize,
    verify_batch_buckets: Vec<usize>,
    stop_token_ids: Vec<i32>,
    widths: VerifyWidths,
}

impl SpecProfile {
    /// `verify_k` is the longest verify query per sequence (anchor token plus a full draft block);
    /// `max_concurrency` the largest decode batch that speculates; `verify_batch_buckets` the
    /// verify graph batch sizes in ascending order; `stop_token_ids` the tokens after which a
    /// sequence must not be verified ahead.
    pub fn new(
        verify_k: usize,
        max_concurrency: usize,
        verify_batch_buckets: Vec<usize>,
        stop_token_ids: Vec<i32>,
        widths: VerifyWidths,
    ) -> Result<Self> {
        ensure!(verify_k >= 2, "verify_k {verify_k} leaves no draft token");
        ensure!(max_concurrency >= 1, "max_concurrency must be at least 1");
        ensure!(
            !verify_batch_buckets.is_empty()
                && verify_batch_buckets[0] >= 1
                && verify_batch_buckets.windows(2).all(|w| w[0] < w[1]),
            "verify batch buckets must be non-empty, positive and strictly ascending, got {verify_batch_buckets:?}"
        );
        let draft_block = verify_k - 1;
        let VerifyWidths {
            by_batch: breakpoints,
            capture_shapes,
        } = &widths;
        ensure!(
            breakpoints
                .first()
                .is_some_and(|&(min_batch, _)| min_batch == 1)
                && breakpoints.windows(2).all(|w| w[0].0 < w[1].0),
            "width breakpoints must start at batch 1 and ascend, got {breakpoints:?}"
        );
        if let Some(&(batch, width)) = breakpoints
            .iter()
            .find(|&&(_, width)| !(1..=draft_block).contains(&width))
        {
            bail!("width {width} at batch {batch} is outside the draft block 1..={draft_block}");
        }
        if let Some(&(batch, rows)) = capture_shapes
            .iter()
            .find(|&&(_, rows)| !(2..=verify_k).contains(&rows))
        {
            bail!("capture shape ({batch}, {rows}) is outside the verify length 2..={verify_k}");
        }
        Ok(Self {
            verify_k,
            max_concurrency,
            verify_batch_buckets,
            stop_token_ids,
            widths,
        })
    }

    /// Longest verify query per sequence: the anchor token plus a full draft block.
    pub fn verify_k(&self) -> usize {
        self.verify_k
    }

    /// Draft tokens of a full block.
    pub fn draft_block(&self) -> usize {
        self.verify_k - 1
    }

    /// Largest decode batch that speculates.
    pub fn max_concurrency(&self) -> usize {
        self.max_concurrency
    }

    /// Batch sizes the verify graphs are captured for, ascending.
    pub fn verify_batch_buckets(&self) -> &[usize] {
        &self.verify_batch_buckets
    }

    /// Most sequences one verify graph and one draft round of the speculator hold.
    pub fn max_round_seqs(&self) -> usize {
        // `new()` guarantees non-empty ascending buckets.
        self.verify_batch_buckets[self.verify_batch_buckets.len() - 1]
    }

    /// The draft rounds that cover `num_seqs` sequences: consecutive ranges of at most
    /// `max_round_seqs` each.
    pub fn draft_rounds(&self, num_seqs: usize) -> Vec<Range<usize>> {
        let round = self.max_round_seqs();
        (0..num_seqs)
            .step_by(round)
            .map(|start| start..(start + round).min(num_seqs))
            .collect()
    }

    /// Whether `token` ends a sequence, so no further round is verified ahead of it.
    pub fn is_stop_token(&self, token: i32) -> bool {
        self.stop_token_ids.contains(&token)
    }

    /// The rule that picks the verified widths.
    pub fn widths(&self) -> &VerifyWidths {
        &self.widths
    }

    /// Draft tokens verified for a decode batch of `total_batch` sequences by the batch-size rule.
    /// Without dynamic widths (`spec_dynamic == false`) every round verifies the full draft block.
    pub fn draft_width(&self, total_batch: usize, spec_dynamic: bool) -> usize {
        if !spec_dynamic {
            return self.draft_block();
        }
        let widths = &self.widths.by_batch;
        // `new()` guarantees the first breakpoint is batch 1 and every width is within the
        // block, so at least one breakpoint is reached and its width needs no clamping.
        let reached = widths.partition_point(|&(min_batch, _)| min_batch <= total_batch);
        widths[reached.max(1) - 1].1
    }

    /// Draft tokens the drafter draws after a round that verified `verify_k` query tokens per
    /// sequence: as many as the round verified. A wider next round finds the rest filled with zeros.
    pub fn draft_steps_after(&self, verify_k: usize) -> usize {
        verify_k.saturating_sub(1).clamp(1, self.draft_block())
    }

    /// `(verify_batch, verify_k)` graph shapes to capture: the full verify length for every
    /// bucket, plus the shorter ones the dynamic widths replay.
    pub fn capture_shapes(&self, spec_dynamic: bool) -> Vec<(usize, usize)> {
        let mut shapes: Vec<(usize, usize)> = self
            .verify_batch_buckets
            .iter()
            .map(|&bucket| (bucket, self.verify_k))
            .collect();
        if spec_dynamic {
            shapes.extend_from_slice(&self.widths.capture_shapes);
        }
        shapes
    }
}
