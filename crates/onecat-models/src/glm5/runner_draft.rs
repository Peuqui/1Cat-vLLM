// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The DFlash2 drafter of the last GLM-5.3-Flash pipeline stage: loads the drafter
// pack, keeps its sliding-window KV in a ring of pages per sequence slot, commits the target taps
// of every step to that KV and runs one draft round per verify.
//
// Contract with the PP engine (`StageSpeculator`):
// * verify step: `draft_stage_verify_ctx_meta` (positions and ring rows of the step's tokens),
//   forward, `draft_launch_staged_ctx_commit` (taps -> drafter KV), `draft_enqueue_greedy`;
// * prefill chunk: `draft_prepare_prefill_aux`, forward, `draft_commit_context`; the first
//   drafts of the sequence come from `draft_block`.
//
// The round reads the verify tokens back to the host (the acceptance rule is the engine's, and the
// drafter's anchor depends on it), so each round carries one host synchronisation between verify
// and draft; the draft itself runs eagerly. Both cost decode time. A sampled round
// (`draft_enqueue`) gets its anchor from the engine's rejection sampler and needs no read-back
// of its own; the sampler's own read-back of the accepted tokens takes its place.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceBuffer, DevicePtr, DeviceView, Event, GraphCache, OnecatStream, PinnedBuf, Session,
};
use onecat_plan::{
    DRAFT_RING_PAGE, DraftRingLayout, DrafterScratch, GLM5_DRAFTER_EMBEDDING, KvCodecKind,
    ModelFamily, blocks_for_context,
};
use onecat_weights::{LoadOptions, SharedHostTensors, WeightArena};

use super::Glm5Runner;
use crate::blocks::dflash2::prefix_window::{PrefixWindows, RowSpan};
use crate::blocks::{
    DFlash2DraftHeadMode, DFlash2HostConfig, DraftD2hRing, SharedDFlash2Engine, detect_dflash2_meta,
};
use crate::{DraftTicket, MtpRoundInput, StepInput};

/// Rows of the drafter's KV a ring slot of `-1` marks as not written (outside the window).
const SKIP_ROW: i32 = -1;

/// What the drafter's buffers are sized from; the runner's configuration.
#[derive(Debug, Clone)]
pub(super) struct DraftSetup {
    pub(super) max_context: usize,
    pub(super) max_step_tokens: usize,
    pub(super) hidden_size: i32,
    pub(super) vocab_size: i32,
    pub(super) rms_eps: f32,
    /// Sequence slots of the ring: the state slots plus the dummy slot.
    pub(super) ring_slots: usize,
    /// Prefix snapshots on the card; each keeps the drafter's window of its sequence in host RAM.
    pub(super) prefix_slots: usize,
    /// Drafts per round (the plan's `mtp_steps`); a verify step has one token more.
    pub(super) draft_steps: usize,
    /// The tensors of the pack the loader keeps in mapped host RAM
    /// (`DrafterPlan::host_resident_tensors`).
    pub(super) host_tensors: Vec<String>,
    /// The rank of the card in its stage and the stage's width: the drafter pack is cut for that
    /// width and every rank loads its own file.
    pub(super) rank: usize,
    pub(super) width: usize,
}

/// The token a draft round starts from: the anchor of a sequence in ring slot `ring_slot`.
#[derive(Clone, Copy)]
struct Anchor {
    ring_slot: usize,
    token: i32,
    pos: i32,
}

/// The inputs of the draft round of `anchor` over `blocks`, the KV blocks of its sequence up to the
/// last row the round writes, one block table entry per ring page. The first `hidden` pages are not
/// the sequence's: the table, the lengths and the keys the attention may see count from behind
/// them, the RoPE positions do not.
fn round_input(anchor: Anchor, slots: Vec<i32>, blocks: &[i32], hidden: usize) -> MtpRoundInput {
    let drafts = slots.len() - 1;
    let hidden_rows = (hidden * DRAFT_RING_PAGE) as i32;
    MtpRoundInput {
        num_seqs: 1,
        mtp_steps: drafts as i32,
        last_accepted_tokens: vec![anchor.token],
        base_kv_lens: vec![anchor.pos - hidden_rows],
        verify_slot_mapping: slots,
        block_table: blocks[hidden..].to_vec(),
        max_blocks_per_seq: (blocks.len() - hidden) as i32,
        max_kv_len: anchor.pos - hidden_rows + drafts as i32 + 1,
        state_slots: vec![anchor.ring_slot as i32],
        out_state_slots: vec![0; drafts + 1],
        mtp_seq_slots: vec![0],
        materialize_logits: false,
        rope_pos_deltas: vec![hidden_rows],
        draft_sampling: Vec::new(),
        plain: false,
        lora_adapter_ids: Vec::new(),
        override_draft_tokens: Vec::new(),
    }
}

/// A verify step whose context the drafter commits after its forward.
struct StagedVerify {
    /// The input tokens of the step's rows (anchor and drafts).
    tokens: Vec<i32>,
    /// Position of row 0.
    first_position: i32,
    ring_slot: usize,
}

pub(super) struct Glm5Draft {
    pub(super) engine: SharedDFlash2Engine,
    /// Owns the memory the engine's weight pointers point into; dropped after the engine.
    _arena: WeightArena,
    setup: DraftSetup,
    layout: DraftRingLayout,
    /// Per ring slot the rows of the sequence that runs in it.
    pub(super) rows: Vec<RowSpan>,
    pub(super) windows: PrefixWindows,
    max_blocks: usize,
    /// The target's embedding table inside the drafter pack.
    embed: DevicePtr,
    /// Rounds run eagerly: the cache holds no graphs, `prepare_draft_round` needs one.
    graphs: GraphCache,
    /// `[max_blocks]` page table of the one sequence of a round.
    block_table: DeviceBuffer,
    /// `[ring_slots][max_blocks]` host copy of the page tables; a round writes its window.
    tables: Vec<i32>,
    /// Scratch of the drafter's kernels, in the stage's scratch like the engine's step buffers.
    workspace: DeviceView,
    d_ctx_positions: DeviceBuffer,
    d_ctx_rows: DeviceBuffer,
    h_ctx_positions: PinnedBuf<i32>,
    h_ctx_rows: PinnedBuf<i32>,
    h_verify_tokens: PinnedBuf<i32>,
    ring: Arc<DraftD2hRing>,
    ev_draft_done: Event,
    /// Recorded after the copy of a round's drafts. The next round waits for it before its
    /// forward, which overwrites the drafts the copy reads.
    ev_prev_draft_d2h: Event,
    staged: Option<StagedVerify>,
}

/// How the drafter pack is loaded: `host_tensors` in mapped host RAM, the tensors the plan keeps
/// off the card (`DrafterPlan::host_resident_tensors`). `host_shared` is the registry of the
/// stage's ranks: the replicated host tensors, the embedding among them, are held once per process.
pub(super) fn drafter_load_options(
    host_tensors: &[String],
    host_shared: &Arc<SharedHostTensors>,
) -> LoadOptions {
    LoadOptions {
        strict_plan: false,
        host_resident: host_tensors.to_vec(),
        host_shared: Arc::clone(host_shared),
        ..LoadOptions::default()
    }
}

impl Glm5Draft {
    /// `scratch` is the drafter's phase of the stage's scratch: the drafter works on the stream of the
    /// layers, behind the forward and the head of a step.
    pub(super) fn load(
        sess: &Session,
        setup: DraftSetup,
        scratch: DrafterScratch<DeviceView>,
        dir: &Path,
        host_shared: &Arc<SharedHostTensors>,
    ) -> Result<Self> {
        let stream = sess.compute_stream();
        let mut arena = WeightArena::load_rank(
            sess,
            None,
            dir,
            setup.rank,
            setup.width,
            &drafter_load_options(&setup.host_tensors, host_shared),
        )?;
        let meta = detect_dflash2_meta(&arena, stream)?
            .with_context(|| format!("{} holds no DFlash2 metadata", dir.display()))?;
        ensure!(
            setup.draft_steps >= 1 && setup.draft_steps <= meta.max_steps(),
            "{} drafts per round, the drafter's block has {}",
            setup.draft_steps,
            meta.max_steps()
        );
        let layout = DraftRingLayout::new(
            meta.sliding_window,
            DRAFT_RING_PAGE,
            setup.ring_slots,
            setup.draft_steps + 1,
        )
        .context("the drafter's KV ring does not fit its window")?;
        let max_blocks = blocks_for_context(setup.max_context, DRAFT_RING_PAGE);
        let rope_theta = meta
            .rope_theta
            .context("the drafter pack carries no rope_theta")?;
        let host = DFlash2HostConfig {
            hidden_size: setup.hidden_size,
            vocab_size: setup.vocab_size,
            rms_eps: setup.rms_eps,
            gemma_rms_norm: false,
            rope_theta,
            tp_size: setup.width,
            rank: setup.rank,
            kv_codec: KvCodecKind::Fp16,
            block_size: DRAFT_RING_PAGE as i32,
            total_kv_blocks: layout.blocks(),
            max_pos: setup.max_context,
            max_step_tokens: setup.max_step_tokens,
            max_batch: 1,
            max_blocks_per_seq_cap: max_blocks,
            dummy_kv_block: layout.dummy(),
            dummy_gdn_slot: 0,
            phys_dummy_gdn_slot: 0,
            df_max_batch: 1,
            df_steps: setup.draft_steps,
            target_layer_ids: None,
            mask_token_id: None,
            draft_head_mode: DFlash2DraftHeadMode::HotNvfp4OrFp16,
            external_aux_taps: true,
            // The runner keeps its own ticket ring (`Glm5Draft::ring`).
            draft_d2h_slots: 0,
            mlp_down_row_scale_floor: ModelFamily::Glm5Next.dflash2_mlp_down_row_scale_floor(),
        };
        let engine = SharedDFlash2Engine::init_with_step_scratch(
            sess,
            &arena,
            &meta,
            host,
            scratch.step,
            stream,
        )?;
        // The FP16 the engine packed its INT8 copies from and reads no more leaves host RAM.
        engine.release_int8_only_sources(&mut arena, stream)?;
        let (_, embed) = arena.get(GLM5_DRAFTER_EMBEDDING).with_context(
            || "the drafter pack has no target embedding (make it with `onecat pack --dflash2-dir`)",
        )?;
        let rows = setup.max_step_tokens;
        // One slot per sequence state slot: unread rounds carry different sequences.
        let ring = DraftD2hRing::alloc(
            sess,
            setup.ring_slots,
            setup.draft_steps,
            setup.draft_steps + 1,
        )?;
        Ok(Self {
            graphs: GraphCache::new(sess)?,
            block_table: sess.alloc_zeroed(max_blocks * 4, stream)?,
            tables: vec![layout.dummy(); setup.ring_slots * max_blocks],
            workspace: scratch.workspace,
            d_ctx_positions: sess.alloc_buffer(rows * 4)?,
            d_ctx_rows: sess.alloc_buffer(rows * 4)?,
            h_ctx_positions: PinnedBuf::filled(rows, 0)?,
            h_ctx_rows: PinnedBuf::filled(rows, SKIP_ROW)?,
            h_verify_tokens: PinnedBuf::filled(setup.draft_steps + 1, 0)?,
            ring,
            ev_draft_done: Event::new(sess, false)?,
            ev_prev_draft_d2h: Event::new(sess, false)?,
            staged: None,
            embed: DevicePtr::from_raw(embed),
            rows: vec![RowSpan::default(); setup.ring_slots],
            windows: PrefixWindows::new(sess, &engine.shared(), layout, setup.prefix_slots)?,
            engine,
            _arena: arena,
            setup,
            layout,
            max_blocks,
        })
    }

    /// The drafter's physical KV row of position `pos` of ring slot `slot`.
    fn row(&self, slot: usize, pos: i32) -> Result<i32> {
        let pos = usize::try_from(pos)
            .with_context(|| format!("position {pos} of ring slot {slot} is negative"))?;
        Ok(self.layout.token(slot, pos))
    }

    /// New sequences start in the ring slots `slots`: they own none of the rows there.
    pub(super) fn forget_rows(&mut self, slots: &[i32]) -> Result<()> {
        for &slot in slots {
            let rows = usize::try_from(slot)
                .ok()
                .and_then(|slot| self.rows.get_mut(slot))
                .with_context(|| format!("the drafter has no ring slot {slot}"))?;
            *rows = RowSpan::default();
        }
        Ok(())
    }

    /// Uploads `positions` and the ring rows (`SKIP_ROW` for rows the kernel leaves out) of the
    /// tokens whose taps the next commit reads.
    fn upload_ctx(&mut self, positions: &[i32], rows: &[i32], stream: OnecatStream) -> Result<()> {
        ensure!(
            positions.len() == rows.len() && positions.len() <= self.setup.max_step_tokens,
            "{} context rows do not fit a step of {} tokens",
            positions.len(),
            self.setup.max_step_tokens
        );
        let n = positions.len();
        self.h_ctx_positions[..n].copy_from_slice(positions);
        self.h_ctx_rows[..n].copy_from_slice(rows);
        self.d_ctx_positions
            .copy_from_host_slice(&self.h_ctx_positions[..n], stream)?;
        self.d_ctx_rows
            .copy_from_host_slice(&self.h_ctx_rows[..n], stream)?;
        Ok(())
    }

    /// One draft round for the sequence of `anchor`: the ids land in the engine's
    /// `d_draft_out_ids`. The draft head reads the LM head of the stage, which a stage of several
    /// cards holds in slices: `comm` is the stage's communicator the slices meet over.
    /// `ev_meta_done` is recorded once the round's uploads from the host are queued.
    fn run_round(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        lm_head: &crate::blocks::UnifiedLmHead,
        anchor: Anchor,
        stream: OnecatStream,
        ev_meta_done: Option<&Event>,
    ) -> Result<()> {
        let Anchor {
            ring_slot,
            pos: anchor_pos,
            ..
        } = anchor;
        let k = self.setup.draft_steps;
        let k1 = k + 1;
        let base = usize::try_from(anchor_pos)
            .with_context(|| format!("a draft round from the anchor position {anchor_pos}"))?;
        let page = DRAFT_RING_PAGE;
        let first = base.saturating_sub(self.layout.window - 1) / page;
        let end = (base + k1).div_ceil(page);
        ensure!(
            end <= self.max_blocks && ring_slot < self.setup.ring_slots,
            "draft round beyond the context ({end} blocks of {})",
            self.max_blocks
        );
        let slots: Vec<i32> = (0..k1)
            .map(|j| self.row(ring_slot, anchor_pos + j as i32))
            .collect::<Result<_>>()?;
        let layout = self.layout;
        let table = &mut self.tables[ring_slot * self.max_blocks..][..self.max_blocks];
        for (b, entry) in table.iter_mut().enumerate().take(end).skip(first) {
            *entry = layout.block(ring_slot, b);
        }
        // The attention starts at the first page the sequence owns.
        self.rows[ring_slot].settle(base);
        let hidden = self.rows[ring_slot].hidden_pages(layout, base);
        let round = round_input(anchor, slots, &table[..end], hidden);
        let layout = self.engine.prepare_draft_round(
            sess,
            &self.graphs,
            &round,
            None,
            &self.block_table,
            stream,
        )?;
        if let Some(event) = ev_meta_done {
            event.record(stream)?;
        }
        // A wait for an event nothing has recorded yet passes at once.
        ops_mem::stream_wait_event(stream, &self.ev_prev_draft_d2h)?;
        self.engine.forward_draft(
            sess,
            comm,
            self.embed,
            lm_head,
            &self.block_table,
            &self.workspace,
            layout.eff_b,
            layout.active_k,
            round.max_kv_len,
            layout.dst_stride as i32,
            stream,
        )
    }

    /// Queues the device-to-host copy of the last round's drafts and returns its ticket; the
    /// verify tokens (already on the host) ride along.
    fn ticket(
        &mut self,
        sess: &Session,
        verify_tokens: &[i32],
        stream: OnecatStream,
    ) -> Result<DraftTicket> {
        let k = self.setup.draft_steps;
        let slot = self.ring.claim()?;
        let copy_stream = sess.copy_stream();
        self.ev_draft_done.record(stream)?;
        ops_mem::stream_wait_event(copy_stream, &self.ev_draft_done)?;
        let mut guard = slot.lock()?;
        guard.h_vtoks[..verify_tokens.len()].copy_from_slice(verify_tokens);
        self.engine
            .d_draft_out_ids
            .copy_to_host_slice(&mut guard.h_buf[..k], copy_stream)?;
        guard.ev_d2h_done.record(copy_stream)?;
        self.ev_prev_draft_d2h.record(copy_stream)?;
        drop(guard);
        Ok(DraftTicket {
            slot,
            actual_b: 1,
            eff_steps: k,
            block_size: k,
            vtoks_len: verify_tokens.len(),
        })
    }
}

/// Notes the rows a prefill chunk writes in the spans of its ring slots.
fn note_chunk(rows: &mut [RowSpan], ring_slots: &[usize], positions: &[i32]) {
    let mut start = 0;
    for run in ring_slots.chunk_by(|a, b| a == b) {
        let end = start + run.len();
        rows[run[0]].commit(positions[start] as usize, positions[end - 1] as usize + 1);
        start = end;
    }
}

/// Rows kept per sequence: `-1` for a token that is further than the drafter's window from the
/// last token of its sequence's run in the chunk, so no two rows of a long chunk race for a slot.
fn window_rows(
    draft: &Glm5Draft,
    ring_slots: &[usize],
    state_slots: &[i32],
    positions: &[i32],
) -> Result<Vec<i32>> {
    let window = draft.layout.window as i32;
    let mut rows = vec![SKIP_ROW; positions.len()];
    let mut start = 0;
    while start < positions.len() {
        let mut end = start + 1;
        while end < positions.len() && state_slots[end] == state_slots[start] {
            end += 1;
        }
        let last = positions[end - 1];
        for i in start..end {
            if positions[i] > last - window {
                rows[i] = draft.row(ring_slots[i], positions[i])?;
            }
        }
        start = end;
    }
    Ok(rows)
}

impl Glm5Runner {
    fn draft_ref(&self) -> Result<&Glm5Draft> {
        self.spec
            .as_ref()
            .and_then(|spec| spec.draft.as_ref())
            .context("this GLM stage holds no drafter")
    }

    /// The FP16 hidden states `[draft_steps, hidden]` of the mask rows the last draft round fed the
    /// head, as raw bits: what the head picks its drafts from.
    #[cfg(test)]
    pub(super) fn draft_mask_hidden(&self, stream: OnecatStream) -> Result<Vec<u16>> {
        let draft = self.draft_ref()?;
        let hidden = draft.setup.hidden_size as usize;
        let mut rows = vec![0u16; (draft.setup.draft_steps + 1) * hidden];
        draft
            .engine
            .d_draft_hidden
            .copy_to_host_slice(&mut rows, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(rows.split_off(hidden))
    }

    /// Every byte of the drafter's KV ring on this card, K and V of its layers in turn.
    #[cfg(test)]
    pub(super) fn draft_kv(&self, stream: OnecatStream) -> Result<Vec<u8>> {
        let shared = self.draft_ref()?.engine.shared();
        let mut all = Vec::new();
        for cache in shared.k_caches.iter().chain(&shared.v_caches) {
            let mut bytes = vec![0u8; shared.df_kv_bytes];
            cache.copy_to_host_slice(&mut bytes, stream)?;
            ops_mem::stream_sync(stream)?;
            all.append(&mut bytes);
        }
        Ok(all)
    }

    /// The drafts the draft head of this stage picks after `anchor` from mask rows that
    /// `draft_mask_hidden` read, of this runner or of another one.
    #[cfg(test)]
    pub(super) fn drafts_from_mask_hidden(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        anchor: i32,
        mask_hidden: &[u16],
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        let draft = self.draft_ref()?;
        let head = self.head.as_ref().context("this GLM stage holds no head")?;
        draft.engine.draft_head_over(
            sess,
            comm,
            &head.lm_head,
            &draft.block_table,
            &draft.workspace,
            anchor,
            mask_hidden,
            stream,
        )
    }

    pub(super) fn draft_mut(&mut self) -> Result<&mut Glm5Draft> {
        self.spec
            .as_mut()
            .and_then(|spec| spec.draft.as_mut())
            .context("this GLM stage holds no drafter")
    }

    pub(super) fn load_drafter(
        &mut self,
        sess: &Session,
        dir: &Path,
        host_shared: &Arc<SharedHostTensors>,
    ) -> Result<bool> {
        let Some(spec) = &mut self.spec else {
            return Ok(false);
        };
        if self.head.is_none() {
            bail!("the drafter belongs on the last stage, which owns the LM head");
        }
        let scratch = self
            .scratch
            .drafter_views()
            .context("the plan reserved no scratch for the drafter of this stage")?;
        spec.draft = Some(Glm5Draft::load(
            sess,
            spec.draft_setup.clone(),
            scratch,
            dir,
            host_shared,
        )?);
        Ok(true)
    }

    /// Address of the target's embedding the drafter reads.
    #[cfg(test)]
    pub(super) fn drafter_embedding(&self) -> Option<DevicePtr> {
        Some(self.spec.as_ref()?.draft.as_ref()?.embed)
    }

    pub(super) fn has_drafter(&self) -> bool {
        self.spec.as_ref().is_some_and(|spec| spec.draft.is_some())
    }

    /// Ring slot of a logical state slot: the physical slot the recurrent state lives in.
    pub(super) fn ring_slot(&self, state_slot: i32) -> Result<usize> {
        let physical = self.kda_pool.translate_slot(state_slot);
        usize::try_from(physical).with_context(|| {
            format!(
                "state slot {state_slot} has no physical slot ({physical}) for the drafter's ring"
            )
        })
    }

    pub(super) fn stage_verify_context(
        &mut self,
        input: &StepInput,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<usize> {
        ensure!(
            input.num_seqs == 1 && input.num_tokens as usize == verify_k,
            "the GLM drafter verifies one sequence of {verify_k} tokens, got {} sequences of {} tokens",
            input.num_seqs,
            input.num_tokens
        );
        let ring_slot = self.ring_slot(input.state_slots[0])?;
        let draft = self.draft_mut()?;
        let rows: Vec<i32> = input
            .positions
            .iter()
            .map(|&pos| draft.row(ring_slot, pos))
            .collect::<Result<_>>()?;
        draft.upload_ctx(&input.positions, &rows, stream)?;
        let first = input.positions[0] as usize;
        draft.rows[ring_slot].commit(first, first + verify_k);
        draft.staged = Some(StagedVerify {
            tokens: input.token_ids.clone(),
            first_position: input.positions[0],
            ring_slot,
        });
        Ok(verify_k)
    }

    /// Projects the first `count` rows of every tap the stage holds into the drafter's KV, with the
    /// uploaded positions and ring rows.
    pub(super) fn commit_staged_context(
        &self,
        sess: &Session,
        count: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let draft = self.draft_ref()?;
        let taps = self
            .scratch
            .aux_taps()
            .context("the last stage holds no taps")?;
        // The drafter reads the stage's own tap buffers in place.
        let tap_buffers = (0..taps.plan().held())
            .map(|slot| taps.slot(slot))
            .collect::<Result<Vec<_>>>()?;
        draft.engine.populate_context_kv_from_external_taps(
            sess,
            &tap_buffers,
            count as i32,
            DevicePtr::from_buf(&draft.d_ctx_positions),
            DevicePtr::from_buf(&draft.d_ctx_rows),
            &draft.workspace,
            stream,
        )
    }

    /// Positions and state slots of the tokens of a prefill chunk, per token.
    pub(super) fn prefill_context(input: &StepInput) -> (Vec<i32>, Vec<i32>) {
        let mut slots = Vec::with_capacity(input.num_tokens.max(0) as usize);
        for seq in 0..input.num_seqs.max(0) as usize {
            let run = (input.query_start_loc[seq + 1] - input.query_start_loc[seq]).max(0);
            slots.extend(std::iter::repeat_n(input.state_slots[seq], run as usize));
        }
        (slots, input.positions.clone())
    }

    pub(super) fn commit_context(
        &mut self,
        sess: &Session,
        state_slots: &[i32],
        positions: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        ensure!(
            state_slots.len() == positions.len(),
            "{} slots for {} positions",
            state_slots.len(),
            positions.len()
        );
        let ring_slots: Vec<usize> = state_slots
            .iter()
            .map(|&s| self.ring_slot(s))
            .collect::<Result<_>>()?;
        let draft = self.draft_mut()?;
        let rows = window_rows(draft, &ring_slots, state_slots, positions)?;
        draft.upload_ctx(positions, &rows, stream)?;
        note_chunk(&mut draft.rows, &ring_slots, positions);
        self.commit_staged_context(sess, positions.len(), stream)
    }

    /// One draft round from a host anchor: the first drafts of a sequence after its prefill.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft_from_anchor(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        anchor_token: i32,
        anchor_pos: i32,
        state_slot: i32,
        stream: OnecatStream,
        ev_meta_done: Option<&Event>,
    ) -> Result<()> {
        let ring_slot = self.ring_slot(state_slot)?;
        let Some(head) = &self.head else {
            bail!("the drafter belongs on the last stage, which owns the LM head");
        };
        let draft = self
            .spec
            .as_mut()
            .and_then(|spec| spec.draft.as_mut())
            .context("this GLM stage holds no drafter")?;
        draft.run_round(
            sess,
            comm,
            &head.lm_head,
            Anchor {
                ring_slot,
                token: anchor_token,
                pos: anchor_pos,
            },
            stream,
            ev_meta_done,
        )
    }

    pub(super) fn draft_blocking(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        anchor_tokens: &[i32],
        anchor_positions: &[i32],
        state_slots: &[i32],
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        ensure!(
            anchor_tokens.len() == 1,
            "the GLM drafter drafts for one sequence, got {}",
            anchor_tokens.len()
        );
        self.draft_from_anchor(
            sess,
            comm,
            anchor_tokens[0],
            anchor_positions[0],
            state_slots[0],
            stream,
            None,
        )?;
        let draft = self.draft_mut()?;
        let mut out = vec![0i32; draft.setup.draft_steps];
        draft
            .engine
            .d_draft_out_ids
            .copy_to_host_slice(&mut out, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(out)
    }

    /// The ticket of a draft round that `draft_from_anchor` ran from host anchors, the way the
    /// rejection-sampling path drafts: the engine already holds the accepted tokens, so the
    /// ticket carries no verify tokens. Ends the staged verify step the context commit used.
    pub(super) fn draft_ticket_without_verify_tokens(
        &mut self,
        sess: &Session,
        stream: OnecatStream,
    ) -> Result<DraftTicket> {
        let draft = self.draft_mut()?;
        draft.staged = None;
        draft.ticket(sess, &[], stream)
    }

    /// The drafts after a verify: reads the verify tokens back, applies the engine's acceptance
    /// rule to find the anchor, drafts from it and queues the drafts' copy.
    pub(super) fn draft_after_verify(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        verify_tokens: &DeviceBuffer,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<DraftTicket> {
        let draft = self.draft_mut()?;
        let staged = draft
            .staged
            .take()
            .context("a draft after verify without the staged step")?;
        ensure!(
            staged.tokens.len() == verify_k && verify_k <= draft.h_verify_tokens.len(),
            "verify of {verify_k} tokens, staged {}",
            staged.tokens.len()
        );
        verify_tokens.copy_to_host_slice(&mut draft.h_verify_tokens[..verify_k], stream)?;
        // The host needs the accepted prefix to place the anchor: one sync per round.
        ops_mem::stream_sync(stream)?;
        let output = draft.h_verify_tokens[..verify_k].to_vec();
        let accepted = accepted_count(&staged.tokens, &output);
        let anchor = output[accepted - 1];
        let anchor_pos = staged.first_position + accepted as i32;
        let ring_slot = staged.ring_slot;
        let Some(head) = &self.head else {
            bail!("the drafter belongs on the last stage, which owns the LM head");
        };
        let draft = self
            .spec
            .as_mut()
            .and_then(|spec| spec.draft.as_mut())
            .context("this GLM stage holds no drafter")?;
        draft.run_round(
            sess,
            comm,
            &head.lm_head,
            Anchor {
                ring_slot,
                token: anchor,
                pos: anchor_pos,
            },
            stream,
            None,
        )?;
        draft.ticket(sess, &output, stream)
    }
}

/// Tokens of a verify the target keeps: the outputs `[0, n)` where output `i - 1` matched the draft
/// input `i` for every `i < n`; the last of them is the new anchor. The engine counts the same way.
pub(super) fn accepted_count(input_tokens: &[i32], output_tokens: &[i32]) -> usize {
    let mut accepted = 1;
    while accepted < input_tokens.len() && output_tokens[accepted - 1] == input_tokens[accepted] {
        accepted += 1;
    }
    accepted
}

#[cfg(test)]
#[path = "runner_draft_round_tests.rs"]
mod round_tests;
