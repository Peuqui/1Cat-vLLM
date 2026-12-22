// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — The device buffers of a `VisionTower` encode.
//
// Sizes and roles are `onecat_plan::VisionBuffers`, one formula for every tower.
// The workspace owns its buffers and grows them to the batch.

use std::sync::Arc;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, DeviceView, OnecatStream, Session};
use onecat_plan::{VisionBufferBytes, VisionBuffers, VisionWorkspaceDims};

use crate::tower_types::{VisionTowerConfig, VisionTowerWeights};

/// The workspace's buffers, as device views.
type VisionBufferViews = VisionBuffers<DeviceView>;

/// Reusable GPU scratch workspace for `VisionTower` execution.
pub struct VisionWorkspace {
    pub(crate) bufs: VisionBufferViews,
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
                vision_positions: empty()?,
            },
        })
    }

    /// Bytes this workspace allocated and could give back.
    pub fn retained_bytes(&self) -> usize {
        self.bufs.map(DeviceView::len).total()
    }

    /// Makes the buffers hold a batch of `num_patches` patches in `num_images` images.
    pub fn ensure_capacity(
        &mut self,
        sess: &Session,
        cfg: &VisionTowerConfig,
        weights: &VisionTowerWeights,
        num_patches: usize,
        num_images: usize,
    ) -> Result<()> {
        let needed = cfg.workspace_dims(weights).buffer_bytes(
            num_patches,
            num_images,
            weights.dequant_bytes(),
        );
        grow_to(&mut self.bufs, sess, &needed)
    }

    /// Makes `vision_embeds` hold `num_merged` rows of `text_hidden`.
    pub fn ensure_vision_embeds_capacity(
        &mut self,
        sess: &Session,
        num_merged: usize,
        text_hidden: usize,
    ) -> Result<()> {
        let needed = num_merged
            .checked_mul(text_hidden)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("vision embed byte size overflow"))?;
        let have = self.bufs.map(DeviceView::len);
        grow_to(
            &mut self.bufs,
            sess,
            &VisionBufferBytes {
                vision_embeds: needed,
                ..have
            },
        )
    }

    /// The projected rows the scatter reads.
    #[inline]
    pub fn vision_embeds_ptr(&self) -> DevicePtr {
        self.bufs.vision_embeds.ptr()
    }

    #[inline]
    pub fn vision_embeds_mut_ptr(&self) -> DeviceMutPtr {
        self.bufs.vision_embeds.mut_ptr()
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
        grow_to(
            &mut self.bufs,
            sess,
            &VisionBufferBytes {
                vision_positions: positions.len() * 4,
                ..have
            },
        )?;
        ops_mem::memcpy_h2d_slice_async(self.bufs.vision_positions.mut_ptr(), positions, stream)
    }
}
