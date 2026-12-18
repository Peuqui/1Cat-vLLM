// SPDX-License-Identifier: Apache-2.0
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
    DeviceMutPtr, DevicePtr, DeviceView, OnecatHcCollapseExpandDesc, OnecatHcMixesDesc,
    OnecatStream, Session,
};
use onecat_plan::{
    GLM_HC_MIX_COLS as MIX_COLS, GLM_HC_SCALES, GLM_HC_STREAMS, HcScratchSlots, ModelConfig,
    hc_scratch_bytes,
};
use onecat_weights::WeightArena;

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
    /// A scratch with an allocation of its own.
    pub fn new(sess: &Session, max_tokens: i32) -> Result<Self> {
        let bytes = hc_scratch_bytes(max_tokens as usize);
        let (arena, slots) = ScratchArena::standalone(sess, |place| bytes.place(place))?;
        Self::from_slots(&arena, max_tokens, &slots)
    }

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

impl Glm5HyperConn {
    /// Binds `{prefix}_fn`, `{prefix}_base` and `{prefix}_scale`, e.g. prefix `layers.0.hc_attn`.
    pub fn resolve(arena: &WeightArena, spec: &Glm5HcSpec, prefix: &str) -> Result<Self> {
        let hidden = i64::from(spec.hidden_size);
        let tensor = |suffix: &str, shape: &[i64]| -> Result<DevicePtr> {
            let name = format!("{prefix}_{suffix}");
            let (meta, ptr) = arena.get(&name)?;
            if meta.shape != shape {
                bail!("'{name}' has shape {:?}, expected {shape:?}", meta.shape);
            }
            Ok(DevicePtr::from_raw(ptr))
        };
        Ok(Self {
            spec: *spec,
            fn_weight: tensor("fn", &[MIX_COLS as i64, STREAMS as i64 * hidden])?,
            base: tensor("base", &[MIX_COLS as i64])?,
            scale: tensor("scale", &[GLM_HC_SCALES as i64])?,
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
