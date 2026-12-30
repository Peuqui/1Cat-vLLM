// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// LM head of the last GLM-5.3-Flash pipeline stage: the four mHC streams of the
// rows that need logits are averaged, normalised with the final norm and projected by the shared
// `UnifiedLmHead`. The rows are picked from the streams first, so a prefill chunk pays the norm
// for one row per sequence instead of one per token. On a stage of several cards the head is cut
// by vocabulary rows: each rank holds `vocab_local` of them at `vocab_offset`, and the sampler
// reads the other slices through the stage's collectives.

use std::ffi::c_void;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatHcCollapseExpandDesc, OnecatStream, Session,
};
use onecat_plan::{
    GlmTpDims, LmHeadAccelPolicy, LmHeadTop1Policy, ModelConfig, glm_head_scratch_bytes,
};
use onecat_weights::WeightArena;

use super::hc::STREAMS;
use super::{Glm5HcSpec, Glm5Workspace};
use crate::blocks::bind::{FP16, bind_tensor};
use crate::blocks::{LmHeadConfig, LmHeadWeight, UnifiedLmHead};
use onecat_weights::LinearWeight;

/// Sizes and policies of the head.
#[derive(Debug, Clone, Copy)]
pub struct Glm5HeadCapacity {
    /// Most rows of one step that need logits: one per sequence, or every token of a speculative
    /// verify (`max_batch * verify_k`).
    pub max_logit_rows: usize,
    pub lm_head_policy: LmHeadAccelPolicy,
    pub top1_policy: LmHeadTop1Policy,
}

/// The `UnifiedLmHead` of rank `rank` of the last stage, whose `tp.width()` cards hold the vocabulary
/// in slices of `tp.vocab_local` rows; `glm_head_scratch_bytes` sizes its buffers from the same
/// `tp`. A stage of one card holds the whole head and is not sharded.
pub(super) fn lm_head_config(
    vocab_size: i32,
    hidden_size: i32,
    capacity: &Glm5HeadCapacity,
    tp: &GlmTpDims,
    rank: usize,
    weight: LmHeadWeight,
) -> LmHeadConfig {
    let vocab_local = tp.vocab_local as i32;
    LmHeadConfig {
        rank,
        tp_size: tp.width(),
        vocab_size,
        hidden_size,
        vocab_local,
        vocab_offset: rank as i32 * vocab_local,
        sharded: tp.width() > 1,
        max_logit_rows: capacity.max_logit_rows,
        max_full_logit_rows: capacity.max_logit_rows,
        max_last_hidden_rows: capacity.max_logit_rows,
        alloc_packed_argmax: false,
        alloc_verify_tokens: 0,
        lm_head_policy: capacity.lm_head_policy,
        top1_policy: capacity.top1_policy,
        weight,
    }
}

pub struct Glm5Head {
    norm: DevicePtr,
    hc: Glm5HcSpec,
    /// `[max_logit_rows, 4]` FP32, all 1/4: the `pre` weights of the stream average.
    quarter: DeviceBuffer,
    /// `[max_logit_rows, 4, hidden]` FP32: the streams of the rows a prefill step picked.
    picked: DeviceBuffer,
    /// `[max_logit_rows, hidden]` FP16 normalised average of the streams.
    normed: DeviceBuffer,
    max_logit_rows: usize,
    pub lm_head: UnifiedLmHead,
}

impl Glm5Head {
    /// Binds `norm.weight` and `lm_head` from the last stage's `arena`: rank `rank` of the `tp.width()`
    /// cards of the stage, whose pack holds the head's slice of `tp.vocab_local` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        sess: &Session,
        arena: &WeightArena,
        cfg: &ModelConfig,
        hc: &Glm5HcSpec,
        capacity: &Glm5HeadCapacity,
        tp: &GlmTpDims,
        rank: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        if rank >= tp.width() {
            bail!("rank {rank} of a stage of {} cards", tp.width());
        }
        let hidden = i64::from(hc.hidden_size);
        let norm = bind_tensor(arena, "norm.weight", FP16, &[hidden])?;
        let lm_head = LinearWeight::resolve(arena, "lm_head")?;
        let vocab_size = cfg.vocab_size as i32;
        let vocab_local = tp.vocab_local as i32;
        if (lm_head.out_features(), lm_head.in_features()) != (vocab_local, hc.hidden_size) {
            bail!(
                "'lm_head' is [{}, {}], expected [{vocab_local}, {}] (slice {rank} of {} of the {vocab_size} rows)",
                lm_head.out_features(),
                lm_head.in_features(),
                hc.hidden_size,
                tp.width()
            );
        }
        let bytes = glm_head_scratch_bytes(
            capacity.max_logit_rows,
            hc.hidden_size as usize,
            cfg.vocab_size,
            tp,
        );
        let quarter = sess.alloc_buffer(bytes.quarter)?;
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&quarter),
            &vec![1.0 / STREAMS as f32; capacity.max_logit_rows * STREAMS],
            stream,
        )?;
        Ok(Self {
            norm,
            hc: *hc,
            quarter,
            picked: sess.alloc_buffer(bytes.picked)?,
            normed: sess.alloc_buffer(bytes.normed)?,
            max_logit_rows: capacity.max_logit_rows,
            lm_head: UnifiedLmHead::new(
                sess,
                lm_head_config(
                    vocab_size,
                    hc.hidden_size,
                    capacity,
                    tp,
                    rank,
                    LmHeadWeight::Linear(lm_head),
                ),
                stream,
            )?,
        })
    }

    /// Logits (FP16 `[rows, vocab_local]` of this rank, in `lm_head.d_logits`) and the greedy argmax of the rows
    /// `logit_token_indices` selects from the `num_tokens` streams `[T, 4, hidden]` FP32 at
    /// `streams`. Without indices every token is a row (`expected_rows == num_tokens`): the decode
    /// step, and a speculative verify, whose rows are all its tokens (`expected_rows` is then
    /// `num_tokens` over fewer sequences). These are the only shapes a CUDA graph captures. Returns
    /// null when no row is wanted.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        sess: &Session,
        workspace: &Glm5Workspace,
        streams: DevicePtr,
        expected_rows: i32,
        num_tokens: i32,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        if logit_token_indices.is_some_and(<[i32]>::is_empty) {
            return Ok(std::ptr::null());
        }
        let (rows, num_rows) = self.pick_rows(
            streams,
            expected_rows,
            num_tokens,
            logit_token_indices,
            stream,
        )?;
        // The collapse with every `pre` weight 1/4 is the stream average; its norm is the final one.
        ops_mhc::hc_collapse_norm_fp16(
            &OnecatHcCollapseExpandDesc {
                hidden_fp32: rows.as_ptr().cast(),
                pre_fp32: self.quarter.as_ptr().cast(),
                norm_w_fp16: self.norm.as_ptr(),
                out_fp16: self.normed.as_mut_ptr(),
                num_tokens: num_rows,
                hidden_size: self.hc.hidden_size,
                eps: self.hc.rms_eps,
                ..Default::default()
            },
            stream,
        )?;
        self.lm_head.project_and_local_argmax(
            sess,
            DevicePtr::from_buf(&self.normed),
            num_rows,
            workspace.ptr(),
            workspace.bytes(),
            0,
            0,
            stream,
        )?;
        Ok(self.lm_head.logits_ptr())
    }

    /// The streams of the rows that need logits and their number: all tokens when each is a row,
    /// otherwise the rows `indices` names, copied next to each other.
    fn pick_rows(
        &self,
        streams: DevicePtr,
        expected_rows: i32,
        num_tokens: i32,
        indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<(DevicePtr, i32)> {
        let num_rows = indices.map_or(num_tokens, |rows| rows.len() as i32);
        if num_rows != expected_rows {
            bail!("{num_rows} logit rows where {expected_rows} are expected ({num_tokens} tokens)");
        }
        if num_rows as usize > self.max_logit_rows {
            bail!(
                "{num_rows} logit rows exceed the head's {} rows",
                self.max_logit_rows
            );
        }
        let Some(indices) = indices else {
            return Ok((streams, num_rows));
        };
        let row_bytes = self.hc.stream_row_bytes();
        for (dst_row, &token) in indices.iter().enumerate() {
            if !(0..num_tokens).contains(&token) {
                bail!("logit_token_indices[{dst_row}]={token} out of 0..{num_tokens}");
            }
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf_offset(&self.picked, dst_row * row_bytes),
                streams.byte_add(token as usize * row_bytes),
                row_bytes,
                stream,
            )?;
        }
        Ok((DevicePtr::from_buf(&self.picked), num_rows))
    }
}
