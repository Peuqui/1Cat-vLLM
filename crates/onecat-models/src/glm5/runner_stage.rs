// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// `PipelineStage` of `Glm5Runner`: stage role and the handover of the mHC
// streams. The handover buffers are the stage's own streams buffer (FP32, verbatim), so a received
// message is the stage's input as it lies and the stage's output is the message to send.

use std::ops::Range;

use onecat_ops::{DeviceMutPtr, DevicePtr};

use super::Glm5Runner;
use crate::PipelineStage;

impl PipelineStage for Glm5Runner {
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
}
