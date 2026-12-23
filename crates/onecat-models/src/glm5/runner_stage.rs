// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — `PipelineStage` of `Glm5Runner`: stage role and the handover of the mHC
// streams. The handover buffers are the stage's own streams buffer (FP32, verbatim), so a received
// message is the stage's input as it lies and the stage's output is the message to send. With a
// drafter the message carries the taps so far as aux lanes after the streams (`AuxTaps`).

use std::ffi::c_void;
use std::ops::Range;

use anyhow::Result;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatStream};

use super::kv_copy::BlockPairs;
use super::prefill_split::Glm5PrefillSplit;
use super::{Glm5LayerState, Glm5MlaCache, Glm5Runner};
use crate::blocks::AuxTaps;
use crate::{HandoverLane, PipelineStage, StageSpeculator};

impl PipelineStage for Glm5Runner {
    fn prefill_partner_comm(&self) -> Option<&Comm> {
        self.split.as_ref().and_then(Glm5PrefillSplit::comm_b)
    }

    fn is_first_stage(&self) -> bool {
        self.is_first()
    }

    fn is_last_stage(&self) -> bool {
        self.is_last()
    }

    fn stage_layers(&self) -> Range<usize> {
        self.layers.clone()
    }

    fn handover_recv_bytes_per_token(&self) -> usize {
        if self.is_first() {
            0
        } else {
            self.stream_bytes_per_token
        }
    }

    fn handover_recv_nbytes(&self, num_tokens: i32) -> usize {
        num_tokens as usize * self.handover_recv_bytes_per_token()
    }

    fn handover_send_nbytes(&self, num_tokens: i32) -> usize {
        if self.is_last() {
            0
        } else {
            num_tokens as usize * self.stream_bytes_per_token
        }
    }

    fn handover_ingress(&self) -> (DeviceMutPtr, usize) {
        if self.is_first() {
            (DeviceMutPtr::null(), 0)
        } else {
            self.streams()
        }
    }

    fn handover_egress(&self) -> (DevicePtr, usize) {
        if self.is_last() {
            (DevicePtr::null(), 0)
        } else {
            let (ptr, len) = self.streams();
            (ptr.as_const(), len)
        }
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

    fn handover_aux_ingress(&self) -> Vec<HandoverLane<DeviceMutPtr>> {
        self.scratch
            .aux_taps()
            .map_or_else(Vec::new, AuxTaps::ingress_lanes)
    }

    fn handover_aux_egress(&self) -> Vec<HandoverLane<DevicePtr>> {
        if self.is_last() {
            return Vec::new();
        }
        self.scratch
            .aux_taps()
            .map_or_else(Vec::new, AuxTaps::egress_lanes)
    }

    /// Copies the staged KV blocks of a verify that crossed a block boundary before the scheduler
    /// had allocated the next one: every MLA layer of the stage copies its latent rows, their
    /// scales and its pooled indexer keys with their scales. The KDA state and the indexer ring
    /// are per sequence slot and stay where they are.
    fn copy_kv_blocks(
        &mut self,
        _comm: Option<&Comm>,
        src_blocks: &[i32],
        dst_blocks: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        let caches: Vec<&Glm5MlaCache> = self
            .state
            .layers
            .iter()
            .filter_map(|layer| match layer {
                Glm5LayerState::Mla(cache) => Some(cache),
                Glm5LayerState::Kda(_) => None,
            })
            .collect();
        let Some(first) = caches.first() else {
            return Ok(());
        };
        let pairs = BlockPairs::checked(src_blocks, dst_blocks, first.num_blocks)?;
        if pairs.is_empty() {
            return Ok(());
        }
        self.kv_copy.for_each_chunk(&pairs, stream, |chunk| {
            caches
                .iter()
                .try_for_each(|cache| cache.copy_blocks(chunk, stream))
        })
    }

    fn speculator(&mut self) -> Option<&mut dyn StageSpeculator> {
        self.spec
            .is_some()
            .then_some(self as &mut dyn StageSpeculator)
    }

    fn speculator_ref(&self) -> Option<&dyn StageSpeculator> {
        self.spec.is_some().then_some(self as &dyn StageSpeculator)
    }
}
