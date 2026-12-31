// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GLM-5.3-Flash gated MLP: FP8 `gate_up_proj` → clamped SwiGLU → FP8 `down_proj`.
// It is both the dense MLP of layers 0–2 and the shared expert of the MoE layers.

use anyhow::{Result, bail};
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{DeviceMutPtr, DevicePtr, DeviceView};
use onecat_plan::MlpScratchSlots;
use onecat_weights::{LinearWeight, WeightArena};

use super::{Glm5Exec, row_invariant};
use crate::blocks::bind::bind_linear;
use crate::blocks::scratch_arena::ScratchArena;

/// Per-step activations of a gated MLP, sized for `max_tokens`.
pub struct Glm5MlpScratch {
    max_tokens: i32,
    gate_up: DeviceView,
    mid: DeviceView,
    pub(super) out: DeviceView,
}

impl Glm5MlpScratch {
    /// Cuts the buffers at `slots` (all zero-sized for a stage without such MLP).
    pub fn from_slots(
        arena: &ScratchArena,
        max_tokens: i32,
        slots: &MlpScratchSlots,
    ) -> Result<Self> {
        Ok(Self {
            max_tokens,
            gate_up: arena.view(slots.gate_up)?,
            mid: arena.view(slots.mid)?,
            out: arena.view(slots.out)?,
        })
    }
}

/// Weights of one gated MLP bound into the arena.
pub struct Glm5GatedMlp {
    gate_up: LinearWeight,
    down: LinearWeight,
    inter: i32,
    swiglu_limit: f32,
}

impl Glm5GatedMlp {
    /// Binds `{prefix}.gate_up_proj` and `{prefix}.down_proj`.
    pub fn resolve(
        arena: &WeightArena,
        prefix: &str,
        hidden: i32,
        inter: i32,
        swiglu_limit: f32,
    ) -> Result<Self> {
        let gate_up = bind_linear(arena, &format!("{prefix}.gate_up_proj"), 2 * inter, hidden)?;
        let down = bind_linear(arena, &format!("{prefix}.down_proj"), hidden, inter)?;
        Ok(Self {
            gate_up,
            down,
            inter,
            swiglu_limit,
        })
    }

    /// `out = down(swiglu(gate_up(x)))` for `x` of `[num_tokens, hidden]` FP16. A rank of
    /// a wider stage computes its partial sum; the reduction is the caller's.
    pub fn forward(
        &self,
        exec: &Glm5Exec,
        scratch: &Glm5MlpScratch,
        x: DevicePtr,
        num_tokens: i32,
        out: DeviceMutPtr,
    ) -> Result<()> {
        let Glm5Exec {
            sess,
            workspace,
            stream,
        } = *exec;
        if num_tokens > scratch.max_tokens {
            bail!(
                "{num_tokens} tokens exceed the MLP scratch of {}",
                scratch.max_tokens
            );
        }
        self.gate_up.forward_rows(
            sess,
            x.as_ptr(),
            scratch.gate_up.as_mut_ptr(),
            num_tokens,
            workspace.ptr().as_mut_ptr(),
            workspace.bytes(),
            row_invariant(num_tokens),
            stream,
        )?;
        ops_norm::silu_and_mul_fp16(
            scratch.gate_up.ptr(),
            scratch.mid.mut_ptr(),
            num_tokens,
            self.inter,
            self.swiglu_limit,
            stream,
        )?;
        self.down.forward_rows(
            sess,
            scratch.mid.as_ptr(),
            out.as_mut_ptr(),
            num_tokens,
            workspace.ptr().as_mut_ptr(),
            workspace.bytes(),
            row_invariant(num_tokens),
            stream,
        )
    }
}
