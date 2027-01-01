// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// `ModelRunner` of `Glm5Runner`: step metadata, eager forward and the LM head.
// What the runner does not support yet (KV host offload, embeddings, LoRA) keeps the
// trait's defaults; the GLM-specific refusals are below.

use std::ffi::c_void;
use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, Event, HostMutPtr, HostPtr, OnecatStream, Session,
};

use super::Glm5Runner;
use crate::blocks::dflash2::prefix_window::PrefixWindows;
use crate::{GraphCaptureDims, ModelRunner, StepInput};

impl Glm5Runner {
    pub(super) fn head(&self, what: &str) -> Result<&super::Glm5Head> {
        match &self.head {
            Some(head) => Ok(head),
            None => bail!(
                "{what}: layers {:?} are not the last stage, there is no LM head",
                self.layers
            ),
        }
    }
}

impl Glm5Runner {
    /// Runs the tower over the images of the step, so that `forward_prepared` can scatter their
    /// rows. A step with an image on a runner without a tower is refused.
    fn prepare_vision(
        &mut self,
        sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(vision) = self.vision.as_mut() else {
            if input.vision_inputs.is_empty() {
                return Ok(());
            }
            bail!(
                "the step carries images but layers {:?} hold no vision tower",
                self.layers
            );
        };
        vision.prepare_prefill(sess, input.is_pure_decode, &input.vision_inputs, stream)?;
        Ok(())
    }
}

impl ModelRunner for Glm5Runner {
    fn prepare_step(
        &mut self,
        sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_io.validate_step(input)?;
        self.prepare_vision(sess, input, stream)?;
        self.kda_pool
            .zero_slots_shared(&input.reset_state_slots, stream)?;
        self.reset_replay(input)?;
        let pool = &self.kda_pool;
        self.step_io
            .upload_step(input, |slot| pool.translate_slot(slot), stream)?;
        self.stage_replay_slots(input);
        // The token offsets are on the host here and nowhere later: what the KDA chunk kernel
        // takes of the step is counted now, so the forward launches it only where it has work.
        self.staged_kda_chunks = ops_ssm::kda_chunk_count(&input.query_start_loc, input.num_seqs)?;
        if let Some(two_part) = &mut self.two_part {
            two_part.stage_step(input);
        }
        Ok(())
    }

    fn prepare_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        self.clear_staged();
        // A capture must not record the scatter of the last step with an image.
        if let Some(vision) = self.vision.as_mut() {
            vision.clear_pending();
        }
        self.step_io.prepare_decode_graph_capture(
            bucket_size,
            self.dummy_kv_block,
            self.block_size,
            self.dummy_state_slot,
            self.graph_max_kv_len,
            stream,
        )
    }

    fn prepare_graph_replay(
        &mut self,
        sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.kda_pool
            .zero_slots_shared(&input.reset_state_slots, stream)?;
        self.reset_replay(input)?;
        let pool = &self.kda_pool;
        self.step_io.prepare_decode_graph_replay(
            input,
            bucket_size,
            self.dummy_kv_block,
            self.block_size,
            self.dummy_state_slot,
            |slot| pool.translate_slot(slot),
            stream,
        )?;
        // The graph has no replay of its own: what the last verify accepted is applied first.
        self.flush_for_graph_replay(sess, input, stream)
    }

    fn forward_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        let replay = self.begin_forward_replay(sess, dims, stream)?;
        let mut batch = self.batch(dims);
        batch.kda_replay = replay;
        let token_ids = DevicePtr::from_buf(&self.step_io.d_token_ids);
        // A verify records its rows for the KDA replay and is read row by row: it stays whole.
        let whole = self.is_verify_forward() || batch.kda_replay.is_some();
        let parts = match &mut self.two_part {
            Some(two_part) if !whole => two_part.prepare(
                &batch,
                comm,
                self.tp_width,
                self.stage.spec().hc.hidden_size,
                stream,
            )?,
            _ => None,
        };
        let vision = self.vision.as_ref();
        let on_embedded = |embedded| match vision {
            Some(vision) => vision.scatter_if_pending(embedded, dims.num_tokens, stream),
            None => Ok(()),
        };
        match (parts, comm) {
            (Some(parts), Some(comm)) => self.stage.forward_in_two_parts(
                sess,
                &self.scratch,
                &self.state,
                &parts,
                token_ids,
                comm,
                stream,
                on_embedded,
            )?,
            _ => self.stage.forward_with(
                sess,
                &self.scratch,
                &self.state,
                &batch,
                token_ids,
                comm,
                stream,
                on_embedded,
                |_| Ok(()),
            )?,
        }
        // A verify wants a logit row for every token, a plain step one per sequence.
        let logit_rows = if self.is_verify_forward() {
            dims.num_tokens
        } else {
            dims.num_seqs
        };
        match &self.head {
            Some(head) => head.run(
                sess,
                self.scratch.workspace(),
                self.scratch.streams().ptr(),
                logit_rows,
                dims.num_tokens,
                logit_token_indices,
                stream,
            ),
            None => Ok(ptr::null()),
        }
    }

    fn lm_head_is_sharded(&self) -> bool {
        self.head
            .as_ref()
            .is_some_and(|head| head.lm_head.is_sharded())
    }

    fn has_vision_tower(&self) -> bool {
        self.vision.is_some()
    }

    fn logits_ptr(&self) -> *const c_void {
        self.head
            .as_ref()
            .map_or(ptr::null(), |head| head.lm_head.logits_ptr())
    }

    fn greedy_argmax_prepared(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        out_token_ids: *mut i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.head("greedy_argmax_prepared")?
            .lm_head
            .finish_greedy_argmax(
                comm,
                num_rows,
                DeviceMutPtr::from_typed(out_token_ids),
                false,
                false,
                false,
                stream,
            )
    }

    fn gather_full_logits(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        self.head("gather_full_logits")?
            .lm_head
            .gather_full_logits(comm, num_rows, stream)
    }

    fn lm_head_max_full_logit_rows(&self) -> usize {
        // A stage without the head gathers no logits: no rows, and no error to report here.
        self.head
            .as_ref()
            .map_or(0, |head| head.lm_head.max_full_logit_rows())
    }

    fn gather_full_logits_range(
        &self,
        comm: Option<&Comm>,
        row_start: usize,
        num_rows: usize,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        self.head("gather_full_logits_range")?
            .lm_head
            .gather_full_logits_range(comm, row_start, num_rows, stream)
    }

    fn graph_max_kv_len(&self) -> i32 {
        self.graph_max_kv_len
    }

    fn usable_kv_blocks(&self) -> usize {
        self.usable_kv_blocks
    }

    fn usable_gdn_slots(&self) -> usize {
        self.kda_pool.usable_slots
    }

    fn num_gdn_prefix_slots(&self) -> usize {
        self.kda_pool.prefix_slots
    }

    #[inline]
    fn gdn_host_bytes_per_slot(&self) -> usize {
        let draft = self.draft_windows().map_or(0, PrefixWindows::host_bytes);
        self.kda_pool.host_bytes_per_slot() + draft
    }

    fn evict_gdn_slot_to_host_async(
        &self,
        slot: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let state =
            self.kda_pool
                .evict_slot_to_host_async(slot, dst_host_buf, dma_stream, done_event)?;
        let Some(windows) = self.draft_windows() else {
            return Ok(state);
        };
        windows.demote(
            self.snapshot_index(slot as i32)?,
            dst_host_buf.byte_add(state),
        )?;
        Ok(state + windows.host_bytes())
    }

    fn prefetch_gdn_slot_from_host_async(
        &self,
        src_host_buf: HostPtr,
        slot: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let state = self.kda_pool.prefetch_slot_from_host_async(
            src_host_buf,
            slot,
            dma_stream,
            done_event,
        )?;
        let Some(windows) = self.draft_windows() else {
            return Ok(state);
        };
        windows.promote(
            src_host_buf.byte_add(state),
            self.snapshot_index(slot as i32)?,
        )?;
        Ok(state + windows.host_bytes())
    }

    fn restore_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.kda_pool.restore_prefix_states_main(copies, stream)?;
        // A prefix hit sends no reset for the slot. The restored state is the new sequence's;
        // the tokens the slot's last verify accepted belong to the sequence before it and must
        // not be replayed into it. Its rows in the drafter's ring come with `draft_prefix_sync`.
        let restored: Vec<i32> = copies.iter().map(|&(_, slot)| slot).collect();
        self.forget_sequences(&restored)
    }

    fn save_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.kda_pool.save_prefix_states(copies, stream)?;
        // The snapshot has no drafter window until `draft_prefix_sync` saves one.
        if let Some(windows) = self.draft_windows() {
            for &(_, prefix) in copies {
                windows.forget(self.snapshot_index(prefix)?)?;
            }
        }
        Ok(())
    }

    fn draft_prefix_sync(
        &mut self,
        _input: &StepInput,
        copies: &[(i32, i32)],
        restore: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        self.sync_draft_windows(copies, restore, stream)
    }
}
