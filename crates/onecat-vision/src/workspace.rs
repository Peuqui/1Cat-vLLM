// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — The device buffers of a `VisionTower` encode.
//
// Sizes and roles are `onecat_plan::VisionBuffers`, the one formula the planner budgets with.
// The scatter of a step reads `step_embeds`. The caller of an encode names where its output goes
// (`EncodeTarget`): into `step_embeds` when they hold the batch, so a step whose images are all
// fresh scatters the rows where the encode wrote them, without a copy; into the encode's own
// buffer (`vision_embeds`) when they do not, and the rows of the step are copied out of it.
// A workspace either owns its buffers and grows them to the batch (`empty`, the families that
// keep a tower of their own: their `step_embeds` always hold the batch), or is cut from views into
// a stage's scratch arena (`from_views`): the GLM first stage's tower intermediates share the
// arena with the layers' phases, `step_embeds` hold the rows of one step, and the workspace there
// never allocates, it refuses a batch larger than the planner reserved.

use std::sync::Arc;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, DeviceView, OnecatStream, Session};
use onecat_plan::{VisionBufferBytes, VisionBuffers, VisionWorkspaceDims};

use crate::tower_types::{VisionMlpWeights, VisionTowerConfig, VisionTowerWeights};

/// The workspace's buffers, as device views.
pub type VisionBufferViews = VisionBuffers<DeviceView>;

/// Where an encode writes the projected rows of its batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodeTarget {
    /// `step_embeds`, the rows the scatter reads: the batch is scattered where it was written.
    StepRows,
    /// `vision_embeds`, the encode's own buffer: what a step scatters is copied out of it.
    EncodeBuffer,
}

impl EncodeTarget {
    /// The target of an encode whose output is `output_bytes`: the step's rows when they hold it.
    /// `fixed_step_bytes` is the size of `step_embeds` in a workspace on views, which cannot grow;
    /// a workspace that owns its buffers (`None`) grows them to the batch.
    pub fn for_output(output_bytes: usize, fixed_step_bytes: Option<usize>) -> Self {
        match fixed_step_bytes {
            Some(have) if have < output_bytes => Self::EncodeBuffer,
            _ => Self::StepRows,
        }
    }
}

/// Reusable GPU scratch workspace for `VisionTower` execution.
pub struct VisionWorkspace {
    pub(crate) bufs: VisionBufferViews,
    /// Views into a stage's arena: the buffers never grow.
    fixed: bool,
}

/// Grows every buffer of `bufs` that is smaller than `needed` to a fresh allocation.
fn grow_to(bufs: &mut VisionBufferViews, sess: &Session, needed: &VisionBufferBytes) -> Result<()> {
    for (view, need) in bufs.fields_mut().into_iter().zip(needed.fields()) {
        if view.len() < *need {
            *view = DeviceView::of(Arc::new(sess.alloc_buffer(*need)?));
        }
    }
    Ok(())
}

impl VisionTowerConfig {
    /// The shape every buffer of this tower is sized from.
    pub fn workspace_dims(&self, weights: &VisionTowerWeights) -> VisionWorkspaceDims {
        VisionWorkspaceDims {
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            head_dim: self.head_dim,
            patch_dim: self.patch_dim(),
            merge_size: self.merge_size,
            projector_hidden_size: self.projector_hidden_size,
            text_hidden_size: self.text_hidden_size,
            rows_per_chunk: self.rows_per_chunk,
            gated_blocks: weights
                .blocks
                .iter()
                .any(|b| matches!(b.mlp, VisionMlpWeights::SwiGlu { .. })),
            gated_merger: weights.has_gated_merger(),
            has_pos_embed: weights.pos_embed.is_some(),
        }
    }
}

impl VisionWorkspace {
    /// A workspace that owns its buffers and grows them to every batch.
    pub fn empty(sess: &Session) -> Result<Self> {
        let empty =
            || -> Result<DeviceView> { Ok(DeviceView::of(Arc::new(sess.alloc_buffer(0)?))) };
        Ok(Self {
            bufs: VisionBuffers {
                rgb_u8: empty()?,
                cu_seqlens: empty()?,
                grid_hw: empty()?,
                rope_cos: empty()?,
                rope_sin: empty()?,
                patches_fp16: empty()?,
                pos_embed: empty()?,
                hidden: empty()?,
                normed: empty()?,
                qkv: empty()?,
                q: empty()?,
                k: empty()?,
                v: empty()?,
                attn_out: empty()?,
                mlp_mid: empty()?,
                mlp_aux: empty()?,
                mlp_gate_up: empty()?,
                merged: empty()?,
                proj_mid: empty()?,
                merger_scratch: empty()?,
                block_workspace: empty()?,
                projector_workspace: empty()?,
                vision_embeds: empty()?,
                step_embeds: empty()?,
                vision_positions: empty()?,
            },
            fixed: false,
        })
    }

    /// A workspace on buffers the caller placed (a stage's scratch arena): it never allocates, and
    /// `ensure_capacity` refuses a batch larger than the views.
    pub fn from_views(bufs: VisionBufferViews) -> Self {
        Self { bufs, fixed: true }
    }

    /// Bytes this workspace allocated itself and could give back; 0 on views, whose memory belongs to the stage's scratch arena.
    pub fn retained_bytes(&self) -> usize {
        if self.fixed {
            return 0;
        }
        self.bufs.map(DeviceView::len).total()
    }

    /// Makes the encode's buffers hold a batch of `num_patches` patches in `num_images` images
    /// whose output goes to `target`. The rows a step copies are sized by `ensure_step_rows`.
    pub fn ensure_capacity(
        &mut self,
        sess: &Session,
        cfg: &VisionTowerConfig,
        weights: &VisionTowerWeights,
        num_patches: usize,
        num_images: usize,
        target: EncodeTarget,
    ) -> Result<()> {
        let mut needed = cfg.workspace_dims(weights).buffer_bytes(
            num_patches,
            num_images,
            0,
            weights.dequant_bytes(),
        );
        if target == EncodeTarget::StepRows {
            // The output is written into the step's rows: the encode's own buffer is not used.
            needed.step_embeds = std::mem::take(&mut needed.vision_embeds);
        }
        self.ensure_bytes(sess, &needed)
    }

    /// Bytes of `step_embeds` in a workspace on views, which cannot grow them; `None` in a
    /// workspace that owns its buffers.
    pub(crate) fn fixed_step_bytes(&self) -> Option<usize> {
        self.fixed.then(|| self.bufs.step_embeds.len())
    }

    /// The buffer an encode with `target` writes its projected rows into.
    pub(crate) fn encode_output(&self, target: EncodeTarget) -> DeviceMutPtr {
        match target {
            EncodeTarget::StepRows => self.bufs.step_embeds.mut_ptr(),
            EncodeTarget::EncodeBuffer => self.bufs.vision_embeds.mut_ptr(),
        }
    }

    /// Makes `step_embeds` hold the `rows` rows of `text_hidden` a step scatters.
    pub fn ensure_step_rows(
        &mut self,
        sess: &Session,
        rows: usize,
        text_hidden: usize,
    ) -> Result<()> {
        let needed = rows
            .checked_mul(text_hidden)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("vision embed byte size overflow"))?;
        let have = self.bufs.map(DeviceView::len);
        self.ensure_bytes(
            sess,
            &VisionBufferBytes {
                step_embeds: needed,
                ..have
            },
        )
    }

    /// The buffers hold `needed`: a workspace of its own grows, one on views refuses.
    fn ensure_bytes(&mut self, sess: &Session, needed: &VisionBufferBytes) -> Result<()> {
        if !self.fixed {
            return grow_to(&mut self.bufs, sess, needed);
        }
        let have = self.bufs.map(DeviceView::len);
        let names = VisionBufferBytes::NAMES.iter();
        for ((name, have), need) in names.zip(have.fields()).zip(needed.fields()) {
            if have < need {
                bail!(
                    "the vision workspace is fixed (the planner reserved it in the stage scratch): \
                     {name} holds {have} B but this step needs {need} B; a batch is larger than \
                     max_image_tokens allows, or the step scatters more rows than it has tokens"
                );
            }
        }
        Ok(())
    }

    /// The rows the step scatters.
    #[inline]
    pub fn step_embeds_ptr(&self) -> DevicePtr {
        self.bufs.step_embeds.ptr()
    }

    #[inline]
    pub fn step_embeds_mut_ptr(&self) -> DeviceMutPtr {
        self.bufs.step_embeds.mut_ptr()
    }

    #[inline]
    pub fn vision_positions_ptr(&self) -> DevicePtr {
        self.bufs.vision_positions.ptr()
    }

    pub fn upload_vision_positions(
        &mut self,
        sess: &Session,
        positions: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        let have = self.bufs.map(DeviceView::len);
        self.ensure_bytes(
            sess,
            &VisionBufferBytes {
                vision_positions: positions.len() * 4,
                ..have
            },
        )?;
        ops_mem::memcpy_h2d_slice_async(self.bufs.vision_positions.mut_ptr(), positions, stream)
    }
}
