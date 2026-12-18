// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Model-neutral description of a stage speculator for the PP speculation machine.

use anyhow::{Result, bail, ensure};
use onecat_plan::{VerifyLengthParams, VerifyLengthRule};

/// How the verify length of a speculative round is chosen from the sequences of the round.
#[derive(Debug, Clone, PartialEq)]
pub enum VerifyWidths {
    /// Draft tokens to verify by decode batch size. `widths` holds `(min_total_batch, draft_width)`
    /// breakpoints in ascending batch order; a batch takes the width of the last breakpoint it
    /// reaches. `capture_shapes` are the `(verify_batch, verify_k)` graphs beyond the fixed-width
    /// ones that the dynamic widths replay.
    BatchBreakpoints {
        widths: Vec<(usize, usize)>,
        capture_shapes: Vec<(usize, usize)>,
    },
    /// The verify length follows each sequence's own acceptance (throughput rule); a decode batch
    /// of several sequences verifies the full block, so only a batch of one runs shorter graphs.
    PerSequence(VerifyLengthParams),
}

/// What the PP engine needs to know about the speculator of a stage. The speculator owns these
/// numbers; the engine names no model and no draft width of its own.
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
        match &widths {
            VerifyWidths::BatchBreakpoints {
                widths,
                capture_shapes,
            } => {
                ensure!(
                    widths.first().is_some_and(|&(min_batch, _)| min_batch == 1)
                        && widths.windows(2).all(|w| w[0].0 < w[1].0),
                    "width breakpoints must start at batch 1 and ascend, got {widths:?}"
                );
                if let Some(&(batch, width)) = widths
                    .iter()
                    .find(|&&(_, width)| !(1..=draft_block).contains(&width))
                {
                    bail!(
                        "width {width} at batch {batch} is outside the draft block 1..={draft_block}"
                    );
                }
                if let Some(&(batch, rows)) = capture_shapes
                    .iter()
                    .find(|&&(_, rows)| !(2..=verify_k).contains(&rows))
                {
                    bail!(
                        "capture shape ({batch}, {rows}) is outside the verify length 2..={verify_k}"
                    );
                }
            }
            VerifyWidths::PerSequence(params) => ensure!(
                params.max_tokens() == draft_block,
                "verify length policy covers {} drafts but the draft block is {draft_block}",
                params.max_tokens()
            ),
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

    /// Draft tokens of a full block; the drafter always draws all of them.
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

    /// Whether `token` ends a sequence, so no further round is verified ahead of it.
    pub fn is_stop_token(&self, token: i32) -> bool {
        self.stop_token_ids.contains(&token)
    }

    pub fn widths(&self) -> &VerifyWidths {
        &self.widths
    }

    /// Draft tokens verified for a decode batch of `total_batch` sequences by the batch-size rule.
    /// Without dynamic widths (`spec_dynamic == false`) every round verifies the full draft block,
    /// and so does a per-sequence policy: its width comes from the policy, not from the batch size.
    pub fn draft_width(&self, total_batch: usize, spec_dynamic: bool) -> usize {
        if !spec_dynamic {
            return self.draft_block();
        }
        match &self.widths {
            VerifyWidths::BatchBreakpoints { widths, .. } => {
                // `new()` guarantees the first breakpoint is batch 1 and every width is within the
                // block, so at least one breakpoint is reached and its width needs no clamping.
                let reached = widths.partition_point(|&(min_batch, _)| min_batch <= total_batch);
                widths[reached.max(1) - 1].1
            }
            VerifyWidths::PerSequence(_) => self.draft_block(),
        }
    }

    /// Draft tokens the drafter draws after a round that verified `verify_k` query tokens per
    /// sequence. Batch-breakpoint widths draw only what the round verified (the next round is
    /// never wider); a per-sequence policy always needs the full block, because its next round
    /// may verify any length up to it, including a longer one than this round.
    pub fn draft_steps_after(&self, verify_k: usize) -> usize {
        match &self.widths {
            VerifyWidths::BatchBreakpoints { .. } => {
                verify_k.saturating_sub(1).clamp(1, self.draft_block())
            }
            VerifyWidths::PerSequence(_) => self.draft_block(),
        }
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
            match &self.widths {
                VerifyWidths::BatchBreakpoints { capture_shapes, .. } => {
                    shapes.extend_from_slice(capture_shapes);
                }
                VerifyWidths::PerSequence(params) => {
                    let lengths = match params.rule() {
                        VerifyLengthRule::Forced(n) => n..=n,
                        VerifyLengthRule::Throughput(_) => {
                            params.min_tokens()..=params.max_tokens()
                        }
                    };
                    // Only a batch of one runs below the full length.
                    shapes.extend(
                        lengths
                            .filter(|&n| n < self.draft_block())
                            .map(|n| (1, n + 1)),
                    );
                }
            }
        }
        shapes
    }
}
