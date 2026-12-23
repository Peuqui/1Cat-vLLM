// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — GLM-5.3-Flash mHC (manifold hyper-connections): four FP32 residual streams per
// token. Around every block the streams are collapsed to one normalised FP16 input and the block
// output is expanded back into the streams:
//
//   mixes = (hidden · fnᵀ) * rsqrt(mean(hidden²) + eps)                 [T, 24]
//   pre, post, comb = sigmoid(·) + eps, 2 * sigmoid(·), Sinkhorn(softmax(·))
//   x      = rms_norm(Σ_s pre_s * hidden_s) * norm_weight               (collapse)
//   hidden = combᵀ · hidden + post ⊗ block_out                          (expand)

use anyhow::{Result, bail};
use onecat_ops::mhc as ops_mhc;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, DeviceView, OnecatDtype, OnecatHcCollapseExpandDesc,
    OnecatHcMixesDesc, OnecatStream,
};
use onecat_plan::{
    GLM_HC_MIX_COLS as MIX_COLS, GLM_HC_SCALES, GLM_HC_STREAMS, HcScratchSlots, ModelConfig,
};
use onecat_weights::{LoadedTensor, WeightArena};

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

    /// Most rows of a pass through this scratch.
    pub fn max_tokens(&self) -> i32 {
        self.max_tokens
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

pub(super) const FP16: OnecatDtype = OnecatDtype::ONECAT_DTYPE_FP16;
pub(super) const FP32: OnecatDtype = OnecatDtype::ONECAT_DTYPE_FP32;

/// Binds tensor `name` of `arena` when it has `dtype` and `shape`. The kernels read it through a
/// raw pointer and trust both, so a pack that stores it otherwise is refused here.
pub(super) fn bind_tensor(
    arena: &WeightArena,
    name: &str,
    dtype: OnecatDtype,
    shape: &[i64],
) -> Result<DevicePtr> {
    let (meta, ptr) = arena.get(name)?;
    check_tensor(meta, dtype, shape)?;
    Ok(DevicePtr::from_raw(ptr))
}

/// Fails unless the pack stores `meta` as `dtype` of `shape`.
fn check_tensor(meta: &LoadedTensor, dtype: OnecatDtype, shape: &[i64]) -> Result<()> {
    if meta.dtype != dtype || meta.shape != shape {
        bail!(
            "'{}' is {:?} of shape {:?}, expected {dtype:?} of shape {shape:?}",
            meta.name,
            meta.dtype,
            meta.shape
        );
    }
    Ok(())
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
        if num_tokens > scratch.max_tokens {
            bail!(
                "{num_tokens} tokens exceed the mHC scratch of {}",
                scratch.max_tokens
            );
        }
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

#[cfg(test)]
mod tests {
    use onecat_ops::OnecatQuantLayout;

    use super::*;

    fn stored(dtype: OnecatDtype, shape: &[i64]) -> LoadedTensor {
        LoadedTensor {
            name: "layers.0.hc_attn_base".to_string(),
            offset: 0,
            nbytes: 0,
            dtype,
            ggml_type: None,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR,
            shape: shape.to_vec(),
            replicated: true,
            global_scale: 1.0,
            quant_group_size: 0,
        }
    }

    /// The kernels read a bound tensor through a raw pointer: a pack that stores it in another
    /// dtype (FP16 where FP32 is read: half the bytes) or shape is refused, each on its own.
    #[test]
    fn a_tensor_of_another_dtype_or_shape_is_not_bound() {
        check_tensor(&stored(FP32, &[24]), FP32, &[24]).unwrap();
        let wrong_dtype = check_tensor(&stored(FP16, &[24]), FP32, &[24]).unwrap_err();
        assert!(
            wrong_dtype.to_string().contains("hc_attn_base"),
            "{wrong_dtype}"
        );
        assert!(check_tensor(&stored(FP32, &[12, 2]), FP32, &[24]).is_err());
        assert!(check_tensor(&stored(FP32, &[]), FP32, &[24]).is_err());
    }
}
