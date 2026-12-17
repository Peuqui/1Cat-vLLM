// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — LM head of the last GLM-5.3-Flash pipeline stage: the four mHC streams are
// averaged and normalised with the final norm, the rows that need logits are picked and projected
// by the shared `UnifiedLmHead`.

use std::ffi::c_void;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatHcCollapseExpandDesc, OnecatStream, Session,
};
use onecat_plan::{LmHeadAccelPolicy, LmHeadTop1Policy, ModelConfig};
use onecat_weights::WeightArena;

use super::hc::STREAMS;
use super::{Glm5HcSpec, Glm5Workspace};
use crate::LinearWeight;
use crate::blocks::{LmHeadConfig, LmHeadWeight, UnifiedLmHead};

/// Sizes and policies of the head.
#[derive(Debug, Clone, Copy)]
pub struct Glm5HeadCapacity {
    /// Most tokens of one step.
    pub max_tokens: usize,
    /// Most rows of one step that need logits (one per sequence).
    pub max_logit_rows: usize,
    pub lm_head_policy: LmHeadAccelPolicy,
    pub top1_policy: LmHeadTop1Policy,
}

pub struct Glm5Head {
    norm: DevicePtr,
    hc: Glm5HcSpec,
    /// `[max_tokens, 4]` FP32, all 1/4: the `pre` weights of the stream average.
    quarter: DeviceBuffer,
    /// `[max_tokens, hidden]` FP16 normalised average of the streams.
    normed: DeviceBuffer,
    pub lm_head: UnifiedLmHead,
}

impl Glm5Head {
    /// Binds `norm.weight` and `lm_head` from the last stage's `arena`.
    pub fn new(
        sess: &Session,
        arena: &WeightArena,
        cfg: &ModelConfig,
        hc: &Glm5HcSpec,
        capacity: &Glm5HeadCapacity,
        stream: OnecatStream,
    ) -> Result<Self> {
        let hidden = i64::from(hc.hidden_size);
        let (meta, norm) = arena.get("norm.weight")?;
        if meta.shape != [hidden] {
            bail!("'norm.weight' has shape {:?}", meta.shape);
        }
        let lm_head = LinearWeight::resolve(arena, "lm_head")?;
        let vocab_size = cfg.vocab_size as i32;
        if (lm_head.out_features(), lm_head.in_features()) != (vocab_size, hc.hidden_size) {
            bail!(
                "'lm_head' is [{}, {}], expected [{vocab_size}, {}]",
                lm_head.out_features(),
                lm_head.in_features(),
                hc.hidden_size
            );
        }
        let quarter = sess.alloc_buffer(capacity.max_tokens * STREAMS * 4)?;
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&quarter),
            &vec![1.0 / STREAMS as f32; capacity.max_tokens * STREAMS],
            stream,
        )?;
        Ok(Self {
            norm: DevicePtr::from_raw(norm),
            hc: *hc,
            quarter,
            normed: sess.alloc_buffer(capacity.max_tokens * hc.hidden_size as usize * 2)?,
            lm_head: UnifiedLmHead::new(
                sess,
                LmHeadConfig {
                    rank: 0,
                    tp_size: 1,
                    vocab_size,
                    hidden_size: hc.hidden_size,
                    vocab_local: vocab_size,
                    vocab_offset: 0,
                    sharded: false,
                    max_logit_rows: capacity.max_logit_rows,
                    max_full_logit_rows: capacity.max_logit_rows,
                    max_last_hidden_rows: capacity.max_logit_rows,
                    alloc_packed_argmax: false,
                    alloc_verify_tokens: 0,
                    lm_head_policy: capacity.lm_head_policy,
                    top1_policy: capacity.top1_policy,
                    weight: LmHeadWeight::Linear(lm_head),
                },
                stream,
            )?,
        })
    }

    /// Logits (FP16 `[rows, vocab]`, in `lm_head.d_logits`) and the greedy argmax of the rows
    /// `logit_token_indices` selects from the `num_tokens` streams `[T, 4, hidden]` FP32 at
    /// `streams`. Without indices every token is a row (`num_seqs == num_tokens`). Returns null
    /// when no row is wanted.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        sess: &Session,
        workspace: &Glm5Workspace,
        streams: DevicePtr,
        num_seqs: i32,
        num_tokens: i32,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        if logit_token_indices.is_some_and(<[i32]>::is_empty) {
            return Ok(std::ptr::null());
        }
        // The collapse with every `pre` weight 1/4 is the stream average; its norm is the final one.
        ops_mhc::hc_collapse_norm_fp16(
            &OnecatHcCollapseExpandDesc {
                hidden_fp32: streams.as_ptr().cast(),
                pre_fp32: self.quarter.as_ptr().cast(),
                norm_w_fp16: self.norm.as_ptr(),
                out_fp16: self.normed.as_mut_ptr(),
                num_tokens,
                hidden_size: self.hc.hidden_size,
                eps: self.hc.rms_eps,
                ..Default::default()
            },
            stream,
        )?;
        let (rows, num_rows) = self.lm_head.select_lm_input(
            &self.normed,
            num_seqs,
            num_tokens,
            logit_token_indices,
            true,
            stream,
        )?;
        self.lm_head.project_and_local_argmax(
            sess,
            rows,
            num_rows,
            workspace.ptr(),
            Glm5Workspace::BYTES,
            0,
            0,
            stream,
        )?;
        Ok(self.lm_head.logits_ptr())
    }
}
