// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Speculative verify widths by decode batch regime, verify graph keys, multi-block staging ring.

use onecat_models::{PP_ASYNC_MAX_TOKENS, SpecProfile};

use crate::scheduler::VerifyWidthPolicy;

use super::suffix_draft::DraftOrigin;
use super::wire::{PpWireFrame, STEP_MODE_BASE_MASK, STEP_MODE_VERIFY_SPEC, VERIFY_GRAPH_KEY_BASE};

/// Number of reserved physical staging blocks per sequence slot (multiple of DCP=4 so each slot
/// owns 2 staging blocks per DCP shard for zero-broadcast local copy on 16-token boundary crossings).
pub(super) const STAGING_BLOCKS_PER_SLOT: usize = 8;

/// The draft block of sequence `seq` out of the `batch * block` drafts a reply carries, or `None`
/// when the reply carries no full block per sequence.
pub(super) fn draft_block_of(
    drafts: &[i32],
    batch: usize,
    block: usize,
    seq: usize,
) -> Option<&[i32]> {
    (drafts.len() == batch * block).then(|| &drafts[seq * block..(seq + 1) * block])
}

/// Per-regime EMA controller for Track B (`spec_dynamic == true`) acceptance-aware draft-width
/// promotion/demotion (`±1` around the profile's batch-breakpoint width with cooldown
/// hysteresis). It is the verify-width policy of every profile with `BatchBreakpoints` widths.
#[derive(Debug, Clone)]
pub(super) struct AdaptiveVerifyController {
    profile: SpecProfile,
    pp_size: usize,
    fill_ema: [f32; 4],
    delta: [i8; 4],
    cooldown: [u8; 4],
}

impl AdaptiveVerifyController {
    const EMA_ALPHA: f32 = 0.20;
    const COOLDOWN_ROUNDS: u8 = 6;

    pub(super) fn new(profile: SpecProfile, pp_size: usize) -> Self {
        Self {
            profile,
            pp_size,
            fill_ema: [0.55; 4],
            delta: [0; 4],
            cooldown: [0; 4],
        }
    }

    #[inline]
    fn regime(total_batch: usize) -> usize {
        match total_batch {
            0..=3 => 0,
            4..=6 => 1,
            7..=12 => 2,
            _ => 3,
        }
    }

    /// Returns `true` when promoting `base_draft -> base_draft + 1` stays within both the
    /// `M <= 24` W2-SG4 MoE fusion ceiling and does not cross the Volta `M = 8` single-HMMA-tile /
    /// `S = 48` W13 `NW=4` cliff (e.g. PP4 C=8 `mb_vb=2`: `M=8 -> M=10` adds +4.6 ms/round).
    #[inline]
    fn can_promote_width(&self, total_batch: usize, base_draft: usize) -> bool {
        if !(4..=8).contains(&total_batch) || base_draft >= self.profile.draft_block() {
            return false;
        }
        let mb_vb = total_batch.div_ceil(self.pp_size.max(1));
        let base_m = mb_vb * (base_draft + 1);
        let promo_m = mb_vb * (base_draft + 2);
        promo_m <= 24 && !(base_m <= 8 && promo_m > 8)
    }

    /// Resolves the active draft width `1..=draft_block` of a decode step over `total_batch`
    /// sequences.
    #[inline]
    fn draft_width(&self, total_batch: usize) -> usize {
        let block = self.profile.draft_block();
        let base_draft = self.profile.draft_width(total_batch, true) as i32;
        let r = Self::regime(total_batch);
        let d = i32::from(self.delta[r]);
        let allow_promote = self.can_promote_width(total_batch, base_draft as usize);
        let max_d = if allow_promote {
            (base_draft + 1).min(block as i32)
        } else {
            base_draft
        };
        let min_d = (base_draft - 1).max(1);
        (base_draft + d).clamp(min_d, max_d) as usize
    }

    /// Updates per-regime acceptance-fill EMA from one completed verify micro-batch and applies
    /// hysteresis-gated `±1` draft-width adaptation for high-acceptance code/JSON or low-acceptance
    /// high-temperature traffic. `accepted_drafts` holds the drafts each sequence of the
    /// micro-batch accepted out of the `draft_k` it verified.
    fn observe(&mut self, total_batch: usize, draft_k: usize, accepted_drafts: &[(u64, usize)]) {
        if draft_k == 0 || accepted_drafts.is_empty() {
            return;
        }
        let r = Self::regime(total_batch);
        let sum_draft_acc: f32 = accepted_drafts
            .iter()
            .map(|&(_, accepted)| accepted.min(draft_k) as f32)
            .sum();
        let batch_fill = sum_draft_acc / ((accepted_drafts.len() * draft_k) as f32);
        self.fill_ema[r] =
            self.fill_ema[r] * (1.0 - Self::EMA_ALPHA) + batch_fill * Self::EMA_ALPHA;
        if self.cooldown[r] > 0 {
            self.cooldown[r] -= 1;
            return;
        }
        let ema = self.fill_ema[r];
        let base_draft = self.profile.draft_width(total_batch, true);
        let can_promote = self.can_promote_width(total_batch, base_draft);
        let can_demote = total_batch >= 4 && base_draft >= 2;
        match self.delta[r] {
            0 => {
                if can_promote && ema >= 0.78 {
                    self.delta[r] = 1;
                    self.cooldown[r] = Self::COOLDOWN_ROUNDS;
                } else if can_demote && ema <= 0.36 {
                    self.delta[r] = -1;
                    self.cooldown[r] = Self::COOLDOWN_ROUNDS;
                }
            }
            1 => {
                if ema < 0.60 {
                    self.delta[r] = 0;
                    self.cooldown[r] = Self::COOLDOWN_ROUNDS;
                }
            }
            -1 => {
                if ema > 0.56 {
                    self.delta[r] = 0;
                    self.cooldown[r] = Self::COOLDOWN_ROUNDS;
                }
            }
            _ => {
                self.delta[r] = 0;
            }
        }
    }
}

impl VerifyWidthPolicy for AdaptiveVerifyController {
    fn width_for_batch(&self, seq_ids: &[u64]) -> usize {
        self.draft_width(seq_ids.len())
    }

    /// The regime estimate folds whole micro-batches (`observe_micro_batch`), not single rounds.
    fn observe_round(&mut self, _seq_id: u64, _accepted_drafts: usize, _verified_drafts: usize) {}

    fn observe_micro_batch(
        &mut self,
        total_batch: usize,
        verified_drafts: usize,
        accepted_drafts: &[(u64, usize)],
    ) {
        self.observe(total_batch, verified_drafts, accepted_drafts);
    }

    fn remove_seq(&mut self, _seq_id: u64) {}
}

/// The profile's batch-breakpoint widths as they are, without the `±1` adaptation: the looped
/// stages capture and tune their draft graphs for exactly these widths.
pub(super) struct BreakpointWidths(pub(super) SpecProfile);

impl VerifyWidthPolicy for BreakpointWidths {
    fn width_for_batch(&self, seq_ids: &[u64]) -> usize {
        self.0.draft_width(seq_ids.len(), true)
    }

    fn observe_round(&mut self, _seq_id: u64, _accepted_drafts: usize, _verified_drafts: usize) {}

    fn remove_seq(&mut self, _seq_id: u64) {}
}

/// Deterministic `GraphCache` key for `(verify_batch, verify_k)` verify CUDA Graphs.
#[inline]
pub(super) const fn verify_graph_key(vb: usize, verify_k: usize) -> u64 {
    VERIFY_GRAPH_KEY_BASE + ((verify_k as u64) * 1024) + (vb as u64)
}

/// Bit flag identifying Stage 0's pre-Engram CUDA Graph (`embed + Layer 0`), which runs while
/// CPU overlaps Layer-1 Engram peer fetch before launching the main `[Layer 1..end]` graph.
pub(super) const ENGRAM_PRE_GRAPH_FLAG: u64 = 1u64 << 62;

#[inline]
pub(super) const fn engram_pre_graph_key(main_key: u64) -> u64 {
    main_key | ENGRAM_PRE_GRAPH_FLAG
}

/// Shared deterministic resolver used by BOTH the non-blocking IB receiver queue and TP rank
/// workers so both sides agree 100% on `(graph_key, xfer_tokens, is_async_ring)`.
pub(super) fn resolve_step_graph_and_xfer<FD, FV>(
    frame: &PpWireFrame,
    verify_k_cap: usize,
    has_decode: FD,
    has_verify: FV,
) -> (Option<(u64, usize)>, i32, bool)
where
    FD: Fn(usize) -> bool,
    FV: Fn(usize, usize) -> bool,
{
    let step = &frame.step;
    if (frame.mode & STEP_MODE_BASE_MASK) == STEP_MODE_VERIFY_SPEC {
        let verify_k = (step.input.max_q_len as usize).clamp(1, verify_k_cap);
        if let Some(vb) = step.graph_bucket
            && has_verify(vb, verify_k)
        {
            let xfer = (vb * verify_k) as i32;
            let is_async = (xfer as usize) <= PP_ASYNC_MAX_TOKENS;
            return (Some((verify_graph_key(vb, verify_k), vb)), xfer, is_async);
        }
        let xfer = step.input.num_tokens;
        let is_async = xfer > 0 && (xfer as usize) <= PP_ASYNC_MAX_TOKENS;
        return (None, xfer, is_async);
    }

    if let Some(b) = step.graph_bucket
        && has_decode(b)
    {
        let xfer = b as i32;
        let is_async = (xfer as usize) <= PP_ASYNC_MAX_TOKENS;
        return (Some((b as u64, b)), xfer, is_async);
    }
    let xfer = step.input.num_tokens;
    let is_async = xfer > 0 && (xfer as usize) <= PP_ASYNC_MAX_TOKENS;
    (None, xfer, is_async)
}

#[derive(Debug, Clone)]
pub(super) struct PrefetchedVerifyResult {
    pub(super) expected_pos: i32,
    pub(super) expected_tok: i32,
    pub(super) expected_seed: u64,
    pub(super) accepted_tokens: Vec<i32>,
    pub(super) new_drafts: Option<Vec<i32>>,
    pub(super) new_draft_origin: DraftOrigin,
    /// Positions the verify round that produced this result checked.
    pub(super) verify_len: usize,
}

#[derive(Debug, Default, Clone)]
pub(super) struct SpecSlotState {
    /// Next drafted block `[d1..d_block]` anchored at `(expected_anchor_pos, expected_anchor_tok)`.
    pub(super) pending_drafts: Option<(i32, i32, Vec<i32>)>,
    pub(super) pending_draft_origin: DraftOrigin,
    pub(super) in_flight_draft_origin: DraftOrigin,
    /// Live `(logical_blk, phys_staging_blk)` mappings holding speculative KV for logical blocks
    /// crossed ahead of scheduler allocation (up to `staging_per_slot` concurrent blocks).
    pub(super) staged_blocks: Vec<(usize, i32)>,
    pub(super) staging_parity: usize,
    /// Cached verified output when a speculatively pre-launched PP micro-batch was drained
    /// ahead of a prefill / batch-shape transition.
    pub(super) prefetched_result: Option<PrefetchedVerifyResult>,
}

impl SpecSlotState {
    pub(super) fn clear(&mut self) {
        self.pending_drafts = None;
        self.pending_draft_origin = DraftOrigin::DsparkOnly;
        self.in_flight_draft_origin = DraftOrigin::DsparkOnly;
        self.staged_blocks.clear();
        self.prefetched_result = None;
    }

    /// The pending draft block as the fixed-width array the PD wire carries; `None` when the slot
    /// has no drafts or its block is not `N` tokens wide.
    pub(super) fn pending_wire_drafts<const N: usize>(&self) -> Option<[i32; N]> {
        let (_, _, block) = self.pending_drafts.as_ref()?;
        <[i32; N]>::try_from(block.as_slice()).ok()
    }

    /// Restarts the slot from drafts a remote prefill cluster generated: the sequence's next
    /// round verifies `drafts` anchored at `(pos, first_token)`.
    pub(super) fn start_from_remote_drafts(&mut self, pos: i32, first_token: i32, drafts: &[i32]) {
        self.clear();
        self.pending_drafts = Some((pos, first_token, drafts.to_vec()));
    }

    #[inline]
    pub(super) fn staged_block_for(&self, lblk: usize) -> Option<i32> {
        self.staged_blocks
            .iter()
            .find(|&&(l, _)| l == lblk)
            .map(|&(_, sblk)| sblk)
    }

    #[inline]
    pub(super) fn free_staging_blocks(&self, cap: usize) -> usize {
        cap.saturating_sub(self.staged_blocks.len())
    }

    /// Allocates an unused physical staging block from `[staging_base + slot * cap .. + cap]`
    /// without evicting still-live staged logical blocks. Under `dcp_size > 1`, prefers a candidate
    /// whose DCP shard matches `lblk % dcp_size` so later `sblk -> real_blk` copies stay local.
    pub(super) fn allocate_staging_block(
        &mut self,
        staging_base: i32,
        slot: i32,
        cap: usize,
        lblk: usize,
        dcp_size: usize,
    ) -> Option<i32> {
        if let Some(existing) = self.staged_block_for(lblk) {
            return Some(existing);
        }
        if cap == 0 || self.staged_blocks.len() >= cap {
            return None;
        }
        let base = staging_base + slot * (cap as i32);
        let dcp = dcp_size.max(1);
        if dcp > 1 {
            let want_shard = lblk % dcp;
            for off in 0..cap {
                let idx = (self.staging_parity + off) % cap;
                let cand = base + (idx as i32);
                if (cand as usize) % dcp == want_shard
                    && !self.staged_blocks.iter().any(|&(_, sb)| sb == cand)
                {
                    self.staging_parity = (idx + 1) % cap;
                    self.staged_blocks.push((lblk, cand));
                    return Some(cand);
                }
            }
        }
        for off in 0..cap {
            let idx = (self.staging_parity + off) % cap;
            let cand = base + (idx as i32);
            if !self.staged_blocks.iter().any(|&(_, sb)| sb == cand) {
                self.staging_parity = (idx + 1) % cap;
                self.staged_blocks.push((lblk, cand));
                return Some(cand);
            }
        }
        None
    }

    /// Drops staged entries for logical blocks beyond `last_accepted_pos` (never committed).
    pub(super) fn prune_unreached(&mut self, last_accepted_pos: usize, block_size: usize) {
        let bs = block_size.max(1);
        self.staged_blocks
            .retain(|&(lblk, _)| last_accepted_pos >= lblk * bs);
    }

    /// The KV block copies `(staging block, real block)` of every staged logical block that now has
    /// a real physical block in `known_blocks`; their staging blocks are free again.
    pub(super) fn drain_ready_copies(&mut self, known_blocks: &[i32]) -> Vec<(i32, i32)> {
        let mut copies = Vec::new();
        self.staged_blocks.retain(|&(lblk, sblk)| {
            if lblk < known_blocks.len() && known_blocks[lblk] >= 0 {
                let real_blk = known_blocks[lblk];
                if real_blk != sblk {
                    copies.push((sblk, real_blk));
                }
                false
            } else {
                true
            }
        });
        copies
    }

    /// Returns `true` when enough free staging blocks exist to prelaunch `[next_pos .. next_pos + draft_k]`
    /// across any 16-token KV block boundary without stalling the pipeline.
    pub(super) fn can_prelaunch_blocks(
        &self,
        next_pos: usize,
        draft_k: usize,
        block_size: usize,
        cap: usize,
        known_blocks: &[i32],
    ) -> bool {
        let bs = block_size.max(1);
        let start_lblk = next_pos / bs;
        let end_lblk = (next_pos + draft_k) / bs;
        let mut needed = 0usize;
        for lblk in start_lblk..=end_lblk {
            if self.staged_block_for(lblk).is_some() {
                continue;
            }
            if lblk < known_blocks.len() && known_blocks[lblk] >= 0 {
                continue;
            }
            needed += 1;
        }
        self.free_staging_blocks(cap) >= needed
    }
}
