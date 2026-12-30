// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// `ModelRunner` of `Glm5Runner`: step metadata, eager forward and the LM head.
// What the runner does not support yet (state snapshots, KV host offload, embeddings,
// LoRA) keeps the trait's defaults; the GLM-specific refusals are below.

use std::ffi::c_void;
use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::ssm as ops_ssm;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatStream, Session};

use super::Glm5Runner;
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
        let pool = &self.kda_pool;
        self.step_io
            .upload_step(input, |slot| pool.translate_slot(slot), stream)?;
        // The token offsets are on the host here and nowhere later: what the KDA chunk kernel
        // takes of the step is counted now, so the forward launches it only where it has work.
        self.staged_kda_chunks = ops_ssm::kda_chunk_count(&input.query_start_loc, input.num_seqs)?;
        Ok(())
    }

    fn prepare_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        self.staged_kda_chunks = ops_ssm::KdaChunkCount::default();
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
        _sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.kda_pool
            .zero_slots_shared(&input.reset_state_slots, stream)?;
        let pool = &self.kda_pool;
        self.step_io.prepare_decode_graph_replay(
            input,
            bucket_size,
            self.dummy_kv_block,
            self.block_size,
            self.dummy_state_slot,
            |slot| pool.translate_slot(slot),
            stream,
        )
    }

    fn forward_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        let batch = self.batch(dims);
        let token_ids = DevicePtr::from_buf(&self.step_io.d_token_ids);
        let vision = self.vision.as_ref();
        self.stage.forward_with(
            sess,
            &self.scratch,
            &self.state,
            &batch,
            token_ids,
            comm,
            stream,
            |embedded| match vision {
                Some(vision) => vision.scatter_if_pending(embedded, dims.num_tokens, stream),
                None => Ok(()),
            },
            |_| Ok(()),
        )?;
        match &self.head {
            Some(head) => head.run(
                sess,
                self.scratch.workspace(),
                self.scratch.streams().ptr(),
                dims.num_seqs,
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
}
