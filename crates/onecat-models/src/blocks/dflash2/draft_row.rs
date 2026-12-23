// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The projections of a drafter layer that only the draft rows of a round go through
// (`onecat_plan::DraftRowProjection`), as the card holds them. A pack stores them as dense FP16 and
// the engine makes an INT8 copy of each. Where that copy serves every row count of a round
// (`onecat_plan::qpn8_serves`), no GEMM reads the FP16: the planner then has the loader keep it in
// host RAM (`DrafterPlan::host_resident_tensors`), the engine packs the INT8 copy from there, and
// the host copy is given up. A GEMM that would need the FP16 after that is an error, not a slower
// path.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_plan::{DraftRowProjection, qpn8_serves};
use onecat_weights::WeightArena;

use super::weights::{gemm_m8, linear_forward_m8_or_fast};
use super::{DFlash2LayerWeights, PackedM8Weight, SharedDFlash2Engine};
use onecat_weights::LinearWeight;

/// What the card holds of a draft-row projection besides its INT8 copy.
#[derive(Debug, Clone, Copy)]
pub enum DraftRowWeight {
    /// The weight as the pack stores it.
    Stored(LinearWeight),
    /// Nothing: the pack stores dense FP16, which the loader kept in host RAM for the INT8 copy.
    Int8Only,
}

impl DraftRowWeight {
    /// What the card holds of `projection` of layer `layer`, resolved to `stored` and packed to
    /// `copy`. The FP16 of a projection the loader kept in host RAM is the source of its INT8
    /// copy and nothing else, so that copy has to serve every round of up to `max_rows` rows.
    pub(super) fn bind(
        arena: &WeightArena,
        projection: DraftRowProjection,
        layer: usize,
        stored: LinearWeight,
        copy: Option<&PackedM8Weight>,
        max_rows: usize,
    ) -> Result<Self> {
        let tensor = projection.fp16_tensor(layer);
        if !arena.is_host_resident(&tensor) {
            return Ok(Self::Stored(stored));
        }
        match copy {
            Some(copy) if qpn8_serves(max_rows, copy.n as usize) => Ok(Self::Int8Only),
            _ => bail!(
                "'{tensor}' was kept in host RAM, but no INT8 copy of it serves the rounds of up to \
                 {max_rows} draft rows; the loader has to put it on the card"
            ),
        }
    }

    /// Whether the pack stores the projection as dense FP16.
    pub(super) fn is_dense_fp16(&self) -> bool {
        matches!(
            self,
            Self::Stored(LinearWeight::Fp16 { .. }) | Self::Int8Only
        )
    }

    /// The stored weight, for a GEMM of `rows` rows that the INT8 copy does not serve.
    pub(super) fn stored(
        &self,
        projection: DraftRowProjection,
        rows: i32,
    ) -> Result<&LinearWeight> {
        match self {
            Self::Stored(stored) => Ok(stored),
            Self::Int8Only => bail!(
                "a GEMM of {rows} draft rows needs the FP16 of {projection:?}, of which the card \
                 holds only the INT8 copy"
            ),
        }
    }

    /// `c = alpha * a * W^T` for `m` draft rows: through the INT8 copy where it serves `m`,
    /// through the stored weight otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        projection: DraftRowProjection,
        copy: Option<&PackedM8Weight>,
        sess: &Session,
        a: DevicePtr,
        c: DeviceMutPtr,
        m: i32,
        alpha: f32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        match (self, copy) {
            (Self::Int8Only, Some(copy)) if m > 0 && qpn8_serves(m as usize, copy.n as usize) => {
                gemm_m8(copy, a, c, m, alpha, stream)
            }
            _ => linear_forward_m8_or_fast(
                self.stored(projection, m)?,
                copy,
                sess,
                a,
                c,
                m,
                alpha,
                ws_ptr,
                ws_bytes,
                stream,
            ),
        }
    }
}

impl DFlash2LayerWeights {
    fn draft_row(&self, projection: DraftRowProjection) -> &DraftRowWeight {
        match projection {
            DraftRowProjection::AttnConv => &self.attn_conv_proj,
            DraftRowProjection::Q => &self.q_proj,
            DraftRowProjection::O => &self.o_proj,
            DraftRowProjection::MlpConv => &self.mlp_conv_proj,
            DraftRowProjection::GateUp => &self.gate_up_proj,
            DraftRowProjection::Down => &self.down_proj,
        }
    }
}

impl SharedDFlash2Engine {
    /// Gives up the host copies of the projections the card holds only the INT8 copy of
    /// (`WeightArena::release_host_resident`), once the kernels that packed those copies are
    /// done. Returns the number of tensors given up.
    pub fn release_int8_only_sources(
        &self,
        arena: &mut WeightArena,
        stream: OnecatStream,
    ) -> Result<usize> {
        ops_mem::stream_sync(stream)?;
        let mut released = 0;
        for (layer, weights) in self.shared.layers.iter().enumerate() {
            for projection in DraftRowProjection::ALL {
                if matches!(weights.draft_row(projection), DraftRowWeight::Int8Only) {
                    arena.release_host_resident(&projection.fp16_tensor(layer))?;
                    released += 1;
                }
            }
        }
        Ok(released)
    }
}
