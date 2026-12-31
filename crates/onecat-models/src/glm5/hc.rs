// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GLM-5.3-Flash mHC (manifold hyper-connections): four FP32 residual streams per
// token. Around every block the streams are collapsed to one normalised FP16 input and the block
// output is expanded back into the streams:
//
//   mixes = (hidden · fnᵀ) * rsqrt(mean(hidden²) + eps)                 [T, 24]
//   pre, post, comb = sigmoid(·) + eps, 2 * sigmoid(·), Sinkhorn(softmax(·))
//   x      = rms_norm(Σ_s pre_s * hidden_s) * norm_weight               (collapse)
//   hidden = combᵀ · hidden + post ⊗ block_out                          (expand)

use std::ops::Range;

use anyhow::{Result, bail};
use onecat_ops::mhc as ops_mhc;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, DeviceView, OnecatDtype, OnecatHcCollapseExpandDesc,
    OnecatHcMixesDesc, OnecatStream,
};
use onecat_plan::{
    GLM_HC_MIX_COLS as MIX_COLS, GLM_HC_SCALES, GLM_HC_STREAMS, HcScratchSlots, ModelConfig,
    hc_scratch_bytes,
};
use onecat_weights::WeightArena;

use crate::blocks::bind::{FP16, FP32, bind_tensor};
use crate::blocks::scratch_arena::ScratchArena;

/// Residual streams per token.
pub(super) const STREAMS: usize = GLM_HC_STREAMS;

/// Model-level numbers of the mHC blocks, taken from `config.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Glm5HcSpec {
    pub hidden_size: i32,
    pub rms_eps: f32,
    pub hc_eps: f32,
    pub sinkhorn_iters: i32,
}

impl Glm5HcSpec {
    /// Bytes of the streams of one token, `[4, hidden]` FP32: a row of the handover and of the head.
    pub fn stream_row_bytes(&self) -> usize {
        STREAMS * self.hidden_size as usize * 4
    }

    pub fn from_model_config(cfg: &ModelConfig) -> Self {
        Self {
            hidden_size: cfg.hidden_size as i32,
            rms_eps: cfg.rms_norm_eps,
            hc_eps: cfg.hc_eps,
            sinkhorn_iters: cfg.hc_sinkhorn_iters as i32,
        }
    }
}

/// Per-step mixes of the mHC block that is currently open, sized for `max_tokens`.
pub struct Glm5HcScratch {
    max_tokens: i32,
    mixes: DeviceView,
    pre: DeviceView,
    post: DeviceView,
    comb: DeviceView,
}

impl Glm5HcScratch {
    pub fn from_slots(
        arena: &ScratchArena,
        max_tokens: i32,
        slots: &HcScratchSlots,
    ) -> Result<Self> {
        Ok(Self {
            max_tokens,
            mixes: arena.view(slots.mixes)?,
            pre: arena.view(slots.pre)?,
            post: arena.view(slots.post)?,
            comb: arena.view(slots.comb)?,
        })
    }

    /// The mixes of the rows `rows` of a step, as a scratch whose row 0 is `rows.start`.
    pub(super) fn rows(&self, rows: Range<usize>) -> Result<Self> {
        let at = hc_scratch_bytes(rows.start);
        let len = hc_scratch_bytes(rows.len());
        Ok(Self {
            max_tokens: rows.len() as i32,
            mixes: self.mixes.sub(at.mixes, len.mixes)?,
            pre: self.pre.sub(at.pre, len.pre)?,
            post: self.post.sub(at.post, len.post)?,
            comb: self.comb.sub(at.comb, len.comb)?,
        })
    }

    /// Refuses a step longer than the scratch: nothing of it may be written then.
    pub fn check_tokens(&self, num_tokens: i32) -> Result<()> {
        if num_tokens > self.max_tokens {
            bail!(
                "{num_tokens} tokens exceed the mHC scratch of {}",
                self.max_tokens
            );
        }
        Ok(())
    }

    /// Streams `[T, 4, hidden]` FP32 with every stream set to the FP16 `embedding` row.
    pub fn init_streams(
        &self,
        spec: &Glm5HcSpec,
        embedding: DevicePtr,
        hidden: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.check_tokens(num_tokens)?;
        ops_mhc::hc_init_fp32(
            embedding,
            hidden,
            self.pre.mut_ptr(),
            num_tokens,
            spec.hidden_size,
            stream,
        )
    }

    /// `hidden = combᵀ · hidden + post ⊗ block_out` with the mixes of the last `collapse`;
    /// `block_out` is `[T, hidden]` FP16.
    pub fn expand(
        &self,
        spec: &Glm5HcSpec,
        block_out: DevicePtr,
        hidden: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.check_tokens(num_tokens)?;
        ops_mhc::hc_expand_fp32(
            &OnecatHcCollapseExpandDesc {
                block_out: block_out.as_ptr(),
                hidden_inout_fp32: hidden.as_typed_mut_ptr::<f32>(),
                post_fp32: self.post.as_ptr().cast(),
                comb_fp32: self.comb.as_ptr().cast(),
                num_tokens,
                hidden_size: spec.hidden_size,
                block_out_fp32: false,
                ..Default::default()
            },
            stream,
        )
    }
}

/// `hc_{attn,ffn}_{fn,base,scale}` of one block, bound into the arena.
pub struct Glm5HyperConn {
    spec: Glm5HcSpec,
    fn_weight: DevicePtr,
    base: DevicePtr,
    scale: DevicePtr,
}

impl Glm5HyperConn {
    /// Binds `{prefix}_fn`, `{prefix}_base` and `{prefix}_scale`, e.g. prefix `layers.0.hc_attn`.
    pub fn resolve(arena: &WeightArena, spec: &Glm5HcSpec, prefix: &str) -> Result<Self> {
        let hidden = i64::from(spec.hidden_size);
        let tensor = |suffix: &str, dtype: OnecatDtype, shape: &[i64]| -> Result<DevicePtr> {
            bind_tensor(arena, &format!("{prefix}_{suffix}"), dtype, shape)
        };
        Ok(Self {
            spec: *spec,
            fn_weight: tensor("fn", FP16, &[MIX_COLS as i64, STREAMS as i64 * hidden])?,
            base: tensor("base", FP32, &[MIX_COLS as i64])?,
            scale: tensor("scale", FP32, &[GLM_HC_SCALES as i64])?,
        })
    }

    /// Mixes of the streams `hidden` (kept in `scratch` for the matching `expand`), then the
    /// collapsed, `norm_weight`-normalised FP16 block input `out` `[T, hidden]`.
    pub fn collapse(
        &self,
        scratch: &Glm5HcScratch,
        hidden: DevicePtr,
        norm_weight: DevicePtr,
        out: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        scratch.check_tokens(num_tokens)?;
        ops_mhc::hc_mixes_fp32(
            &OnecatHcMixesDesc {
                hidden_fp32: hidden.as_typed_ptr::<f32>(),
                fn_weight_fp16: self.fn_weight.as_ptr(),
                scale_fp32: self.scale.as_typed_ptr::<f32>(),
                base_fp32: self.base.as_typed_ptr::<f32>(),
                out_pre_fp32: scratch.pre.as_mut_ptr().cast(),
                out_post_fp32: scratch.post.as_mut_ptr().cast(),
                out_comb_fp32: scratch.comb.as_mut_ptr().cast(),
                ws_mixes_fp32: scratch.mixes.as_mut_ptr().cast(),
                num_tokens,
                hidden_size: self.spec.hidden_size,
                norm_eps: self.spec.rms_eps,
                hc_eps: self.spec.hc_eps,
                sinkhorn_iters: self.spec.sinkhorn_iters,
            },
            stream,
        )?;
        ops_mhc::hc_collapse_norm_fp16(
            &OnecatHcCollapseExpandDesc {
                hidden_fp32: hidden.as_typed_ptr::<f32>(),
                pre_fp32: scratch.pre.as_ptr().cast(),
                norm_w_fp16: norm_weight.as_ptr(),
                out_fp16: out.as_mut_ptr(),
                num_tokens,
                hidden_size: self.spec.hidden_size,
                eps: self.spec.rms_eps,
                ..Default::default()
            },
            stream,
        )
    }
}
