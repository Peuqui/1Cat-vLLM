// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — The block drafter of a pipeline-parallel speculative run, as the planner sees
// it: where its pack lives, its geometry, and what it costs on the last stage (weights, sliding-
// window KV ring, runtime scratch). Resolved once from the pack's manifest; the runner is built
// from the same value, so planned and allocated bytes cannot drift apart.

use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::accel::{OnecwPackProbe, SpecAccelPolicy};
use crate::draft_ring::DraftRingLayout;
use crate::tp_split::split_extent;

/// Tokens per page of the drafter's KV ring.
pub const DRAFT_RING_PAGE: usize = 16;

/// Candidates per mask row of the DFlash2 candidate selector (`selector_top_k` of the checkpoint).
pub const SELECTOR_TOP_K: usize = 16;

/// Scratch the drafter's GEMMs and attention use during a round and a context commit.
pub const DRAFT_WORKSPACE_BYTES: usize = 128 << 20;

/// The drafter pack of a run and what its sizes follow from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrafterPlan {
    /// The directory holding the drafter's `rank0.1cw`.
    pub dir: PathBuf,
    /// Bytes the pack's tensors take on the card (weights, norms, convs, the target embedding).
    pub arena_bytes: u64,
    /// Bytes of `arena_bytes` that are the target's embedding table (`GLM5_DRAFTER_EMBEDDING`);
    /// 0 for a pack without one. With `--embed-on-host` the loader keeps these bytes in host RAM,
    /// so they leave the card's weights.
    pub embedding_bytes: u64,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// The block of the checkpoint: the anchor plus `block_size - 1` mask rows.
    pub block_size: usize,
    /// Positions of context the drafter attends to.
    pub sliding_window: i32,
    /// Target layers after which the drafter's taps are taken, ascending.
    pub tap_layers: Vec<usize>,
    /// Rank of the candidate selector the pack carries (rows of its hidden projection); 0 when the
    /// pack has none.
    pub selector_rank: usize,
    /// What one card of the last stage holds of the heads and the FFN width: the pack is cut for
    /// the cards of that stage, and each loads one rank of it.
    pub rank: DrafterRankDims,
}

impl DrafterPlan {
    /// The plan of the drafter described by `probe`, found in `dir`; `None` when the manifest
    /// carries no complete DFlash2 geometry, an error for a pack whose header names a number of
    /// cards its heads and FFN width cannot be cut for (`DrafterRankDims::new`).
    pub(crate) fn from_probe(dir: PathBuf, probe: &OnecwPackProbe) -> Option<Result<Self>> {
        let meta = probe.df_meta?;
        let dim = |index: usize| usize::try_from(meta[index]).ok().filter(|&v| v > 0);
        let taps = usize::try_from(meta[11])
            .ok()
            .filter(|&n| (1..=8).contains(&n))?;
        let tap_layers: Vec<usize> = meta[12..12 + taps]
            .iter()
            .map(|&layer| usize::try_from(layer).ok())
            .collect::<Option<_>>()?;
        let (num_layers, hidden_size, intermediate_size) = (dim(0)?, dim(1)?, dim(2)?);
        let (num_heads, num_kv_heads, head_dim, block_size) = (dim(3)?, dim(4)?, dim(5)?, dim(6)?);
        let rank = DrafterRankDims::new(
            num_heads,
            num_kv_heads,
            intermediate_size,
            head_dim,
            probe.tp_size,
        )
        .with_context(|| format!("the drafter pack in '{}'", dir.display()));
        Some(rank.map(|rank| Self {
            dir,
            arena_bytes: probe.arena_bytes,
            embedding_bytes: probe.df_embedding_bytes,
            num_layers,
            hidden_size,
            intermediate_size,
            num_heads,
            num_kv_heads,
            head_dim,
            block_size,
            sliding_window: meta[10].max(0),
            tap_layers,
            selector_rank: probe.df_selector_rank,
            rank,
        }))
    }

    /// Whether the loader keeps the pack's embedding table in host RAM: the plan asked for
    /// `--embed-on-host` and the pack carries the table. The one condition the planner's bytes and
    /// the runner's load option follow.
    pub fn embedding_on_host(&self, embed_on_host: bool) -> bool {
        embed_on_host && self.embedding_bytes > 0
    }

    /// Bytes the pack takes on the card: its arena without the embedding table when that stays in
    /// host RAM.
    pub fn vram_arena_bytes(&self, embed_on_host: bool) -> u64 {
        if self.embedding_on_host(embed_on_host) {
            self.arena_bytes - self.embedding_bytes
        } else {
            self.arena_bytes
        }
    }

    /// Drafts per round the checkpoint was trained for.
    pub fn max_steps(&self) -> usize {
        self.block_size.saturating_sub(1).max(1)
    }

    /// The ring of KV pages of `slots` sequence slots; `verify_tokens` positions beyond the
    /// committed ones are written by one round.
    pub fn ring(&self, slots: usize, verify_tokens: usize) -> Option<DraftRingLayout> {
        DraftRingLayout::new(self.sliding_window, DRAFT_RING_PAGE, slots, verify_tokens)
    }

    /// Refuses a drafter whose KV ring cannot hold rounds of `1 + mtp_steps` tokens. The planner
    /// asks before any budget, so the run fails with the drafter's name and not as a card that is
    /// too small.
    pub(crate) fn check_rounds(&self, mtp_steps: usize) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.ring(1, 1 + mtp_steps).is_some(),
            "the drafter in {} keeps no KV ring for a window of {} positions and rounds of {} tokens \
             (pages of {DRAFT_RING_PAGE})",
            self.dir.display(),
            self.sliding_window,
            1 + mtp_steps
        );
        Ok(())
    }

    /// Bytes of the drafter's KV on one card of the last stage for `slots` sequence slots (FP16 K
    /// and V of the card's KV heads, every layer).
    pub fn ring_kv_bytes(&self, slots: usize, verify_tokens: usize) -> Option<u64> {
        let blocks = self.ring(slots, verify_tokens)?.blocks();
        let per_block = self.num_layers * 2 * DRAFT_RING_PAGE * self.rank.kv_dim * 2;
        Some((blocks * per_block) as u64)
    }

    /// Bytes of the candidate selector's buffers on one card of the last stage for `max_batch`
    /// sequences: the card's Top-K lists, the projected hidden rows and the edge scores of every
    /// draft row, and on a stage of several cards the packed lists the cards exchange (the card's
    /// own, one of every card, and the merged values and ids). 0 without a selector.
    /// `SelectorBufferBytes` in `onecat-models` is the same formula; a test there compares the two.
    pub fn selector_bytes(&self, max_batch: usize) -> u64 {
        if self.selector_rank == 0 {
            return 0;
        }
        let width = self.rank.width;
        let rows = max_batch.max(1) * self.max_steps();
        let lists = 2 * rows * SELECTOR_TOP_K * 4;
        let exchanged = if width > 1 {
            (1 + width) * rows * SELECTOR_TOP_K * 8 + 2 * rows * SELECTOR_TOP_K * 4
        } else {
            0
        };
        let projected = rows * self.selector_rank * 2;
        let scores = rows * SELECTOR_TOP_K * SELECTOR_TOP_K * 4;
        (lists + exchanged + projected + scores) as u64
    }

    /// The engine's runtime allocations of a drafter on one card of the last stage: the
    /// concatenated taps and the projected context (the taps themselves are the stage's own,
    /// `DFlash2HostConfig::external_aux_taps`; both are hidden-wide and whole on every card), the
    /// context K/V of a step, the draft activations and the INT8 copies of the projections (these
    /// follow the card's heads and FFN width, `rank`), the candidate selector's buffers, the
    /// workspace (`DRAFT_WORKSPACE_BYTES`) and a 64 MiB margin. The model-side
    /// `DFlash2Meta::estimate_scratch_vram_bytes` is the same formula without the workspace and
    /// the selector.
    pub fn engine_scratch_bytes(&self, max_batch: usize, max_step_tokens: usize) -> u64 {
        let h = self.hidden_size;
        let k1 = self.max_steps() + 1;
        let draft_rows = max_batch.max(1) * k1;
        let taps = self.tap_layers.len().max(1);
        let DrafterRankDims {
            q_dim,
            kv_dim,
            intermediate,
            ..
        } = self.rank;
        let tap_bytes = (taps + 1) * max_step_tokens * h * 2;
        let kv_tmp = max_step_tokens * kv_dim * 4 + draft_rows * self.num_layers * 2 * kv_dim * 2;
        let activations = draft_rows * (h * 12 + q_dim * 4 + intermediate * 6);
        let per_layer =
            (q_dim + 2 * kv_dim) * h + 2 * kv_dim * h + h * q_dim + 3 * intermediate * h;
        let int8_copies =
            h * (taps * h) + self.num_layers * per_layer + self.num_layers * 2 * kv_dim * h;
        (tap_bytes + kv_tmp + activations + int8_copies + (64 << 20) + DRAFT_WORKSPACE_BYTES) as u64
            + self.selector_bytes(max_batch)
    }
}

/// What one card of a stage of `width` cards holds of the drafter's heads and widths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrafterRankDims {
    /// Cards of the stage.
    pub width: usize,
    /// Query heads of the card times the head width.
    pub q_dim: usize,
    /// KV heads of the card times the head width.
    pub kv_dim: usize,
    /// Width of the card's FFN.
    pub intermediate: usize,
}

impl DrafterRankDims {
    /// The cut of a drafter of `num_heads` query and `num_kv_heads` KV heads of `head_dim` and an
    /// FFN of `intermediate_size` for a stage of `width` cards, as the DFlash2 packer makes it
    /// (`pack_dflash2_sharded_phase` in `onecat-weights`): query heads and the FFN width divide by
    /// the cards; the KV heads divide by them too, or every card holds one head when the cards are
    /// a multiple of the heads. Fails for any other width, naming the dimension. The engine's own
    /// estimates (`DFlash2Meta::estimate_scratch_vram_bytes`, `df_kv_bytes_per_block` in
    /// `onecat-models`) count the same heads for every width this rule admits; a test there
    /// compares the two.
    pub fn new(
        num_heads: usize,
        num_kv_heads: usize,
        intermediate_size: usize,
        head_dim: usize,
        width: usize,
    ) -> Result<Self> {
        let q_heads = split_extent(num_heads, width, "drafter query heads")?;
        let intermediate = split_extent(intermediate_size, width, "drafter FFN width")?;
        let kv_heads = if num_kv_heads.is_multiple_of(width) {
            num_kv_heads / width
        } else if width.is_multiple_of(num_kv_heads) {
            1
        } else {
            bail!(
                "drafter KV heads {num_kv_heads} do not divide into {width} equal slices, and \
                 {width} cards are not a multiple of them"
            );
        };
        Ok(Self {
            width,
            q_dim: q_heads * head_dim,
            kv_dim: kv_heads * head_dim,
            intermediate,
        })
    }
}

/// What a budget needs of the speculative setup: the policy, the drafts per round and, for a
/// pipeline run with a block drafter, the drafter itself.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SpecBudget<'a> {
    pub(crate) policy: SpecAccelPolicy,
    pub(crate) mtp_steps: usize,
    pub(crate) drafter: Option<&'a DrafterPlan>,
}

impl<'a> SpecBudget<'a> {
    pub(crate) fn new(policy: SpecAccelPolicy, mtp_steps: usize) -> Self {
        Self {
            policy,
            mtp_steps,
            drafter: None,
        }
    }

    pub(crate) fn with_drafter(self, drafter: Option<&'a DrafterPlan>) -> Self {
        Self { drafter, ..self }
    }
}
