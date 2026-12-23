// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Aux taps of a pipeline stage: the target hidden states a drafter reads, captured
// after chosen layers and handed down the pipeline until the last stage holds all of them.
//
// A tap is the mean of the four mHC residual streams after a layer, as FP16 `[tokens, hidden]`.
// Which stage captures which tap follows from the layer ranges of the stages (`AuxTapPlan`), never
// from a stage number, so any partition works. The taps of a stage live in one buffer, tap `k` in
// slot `k`; slots `[0, received)` arrive through the handover, the stage captures its own into the
// slots after them, and slots `[0, held)` go on to the next stage. The slots are
// `HandoverLane`s of the stage's handover message, one run of bytes per tap.

use std::ops::Range;

use anyhow::{Result, bail};
use onecat_ops::spec as ops_spec;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatAuxCaptureDesc, OnecatStream, Session,
};
use onecat_plan::aux_taps_bytes;

use crate::HandoverLane;

/// Residual streams of a token, whose mean a tap is.
const STREAMS_PER_TOKEN: usize = 4;

/// Which taps a stage receives, captures and hands on, from the layers it runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuxTapPlan {
    /// Global layer index after whose block each tap is captured, strictly ascending.
    tap_layers: Vec<usize>,
    layers: Range<usize>,
}

impl AuxTapPlan {
    /// `tap_layers` are the drafter's `target_layer_ids`: the layer after whose block the tap is
    /// taken (checkpoint index; the layer boundary is that plus one).
    pub fn new(tap_layers: &[usize], layers: Range<usize>, total_layers: usize) -> Result<Self> {
        if layers.is_empty() || layers.end > total_layers {
            bail!("stage layers {layers:?} outside the model's {total_layers} layers");
        }
        if let Some(window) = tap_layers.windows(2).find(|pair| pair[0] >= pair[1]) {
            bail!(
                "tap layers must be strictly ascending, got {} then {}",
                window[0],
                window[1]
            );
        }
        if let Some(layer) = tap_layers.iter().find(|layer| **layer >= total_layers) {
            bail!("tap layer {layer} is not a layer of the model's {total_layers}");
        }
        Ok(Self {
            tap_layers: tap_layers.to_vec(),
            layers,
        })
    }

    /// Taps of the model.
    pub fn total_taps(&self) -> usize {
        self.tap_layers.len()
    }

    /// Taps taken by earlier stages; they arrive through the handover.
    pub fn received(&self) -> usize {
        self.tap_layers
            .partition_point(|layer| *layer < self.layers.start)
    }

    /// Taps this stage holds after its layers: the received ones and its own. The next stage gets
    /// them all; the last stage holds every tap of the model.
    pub fn held(&self) -> usize {
        self.tap_layers
            .partition_point(|layer| *layer < self.layers.end)
    }

    /// Slot of the tap taken after global layer `layer`, if that layer is a tap of this stage.
    pub fn own_slot_after(&self, layer: usize) -> Option<usize> {
        if !self.layers.contains(&layer) {
            return None;
        }
        self.tap_layers.binary_search(&layer).ok()
    }
}

/// The tap buffer of a stage, `[held][max_tokens, hidden]` FP16.
pub struct AuxTaps {
    plan: AuxTapPlan,
    hidden: i32,
    max_tokens: usize,
    buffer: DeviceBuffer,
}

impl AuxTaps {
    /// The buffer of a stage, `None` when it holds no tap (before the first tap layer).
    pub fn alloc(
        sess: &Session,
        plan: AuxTapPlan,
        hidden: i32,
        max_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        let held = plan.held();
        if held == 0 {
            return Ok(None);
        }
        let bytes = aux_taps_bytes(held, max_tokens, hidden as usize);
        Ok(Some(Self {
            plan,
            hidden,
            max_tokens,
            buffer: sess.alloc_zeroed(bytes, stream)?,
        }))
    }

    pub fn plan(&self) -> &AuxTapPlan {
        &self.plan
    }

    /// Bytes of one slot: `[max_tokens, hidden]` FP16.
    fn slot_bytes(&self) -> usize {
        aux_taps_bytes(1, self.max_tokens, self.hidden as usize)
    }

    /// Row bytes of one token of a slot.
    fn row_bytes(&self) -> usize {
        aux_taps_bytes(1, 1, self.hidden as usize)
    }

    /// Slot `slot` of this stage, `[max_tokens, hidden]` FP16: tap `slot` of the model once the
    /// stage holds it (`slot < held`).
    pub fn slot(&self, slot: usize) -> Result<DevicePtr> {
        if slot >= self.plan.held() {
            bail!(
                "tap slot {slot} is not held here ({} taps)",
                self.plan.held()
            );
        }
        Ok(DevicePtr::from_buf_offset(
            &self.buffer,
            slot * self.slot_bytes(),
        ))
    }

    /// The slots the previous stage's handover fills, one lane per tap.
    pub fn ingress_lanes(&self) -> Vec<HandoverLane<DeviceMutPtr>> {
        (0..self.plan.received())
            .map(|slot| {
                self.lane(slot, |offset| {
                    DeviceMutPtr::from_buf_offset(&self.buffer, offset)
                })
            })
            .collect()
    }

    /// The slots handed to the next stage, one lane per tap held.
    pub fn egress_lanes(&self) -> Vec<HandoverLane<DevicePtr>> {
        (0..self.plan.held())
            .map(|slot| {
                self.lane(slot, |offset| {
                    DevicePtr::from_buf_offset(&self.buffer, offset)
                })
            })
            .collect()
    }

    fn lane<P>(&self, slot: usize, pointer: impl Fn(usize) -> P) -> HandoverLane<P> {
        HandoverLane {
            bytes_per_token: self.row_bytes(),
            buffer: pointer(slot * self.slot_bytes()),
            capacity: self.slot_bytes(),
        }
    }

    /// Takes the tap after global layer `layer` from the rows `rows` of `streams`
    /// (`[tokens, 4, hidden]` FP32, from row 0 of the step), when that layer is one, into the same
    /// rows of its slot: a half of a split step takes the tap of its own rows. A launch on `stream`
    /// that a CUDA graph can capture.
    pub fn capture_after_layer(
        &self,
        layer: usize,
        streams: DevicePtr,
        rows: Range<usize>,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(slot) = self.plan.own_slot_after(layer) else {
            return Ok(());
        };
        if rows.end > self.max_tokens {
            bail!(
                "rows {rows:?} exceed the tap buffer of {} tokens",
                self.max_tokens
            );
        }
        let first_value = rows.start * STREAMS_PER_TOKEN * self.hidden as usize;
        let slot_offset = slot * self.slot_bytes() + rows.start * self.row_bytes();
        ops_spec::tensor_aux_capture_fp16(
            &OnecatAuxCaptureDesc {
                hidden_fp32: streams.elem_add::<f32>(first_value).as_typed_ptr::<f32>(),
                out_fp16: DeviceMutPtr::from_buf_offset(&self.buffer, slot_offset).as_mut_ptr(),
                count: rows.len() as i32,
                hidden_size: self.hidden,
                out_row_stride: self.hidden,
                ..Default::default()
            },
            stream,
        )
    }
}
