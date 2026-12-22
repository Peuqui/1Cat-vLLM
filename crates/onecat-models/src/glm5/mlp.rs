// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — GLM-5.3-Flash gated MLP: FP8 `gate_up_proj` → clamped SwiGLU → FP8 `down_proj`.
// It is both the dense MLP of layers 0–2 and the shared expert of the MoE layers.

use anyhow::{Result, bail};
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{DevicePtr, DeviceView};
use onecat_plan::MlpScratchSlots;
use onecat_weights::WeightArena;

use super::{Glm5Exec, Glm5Workspace};
use crate::blocks::scratch_arena::ScratchArena;
use onecat_weights::LinearWeight;

/// Per-step activations of a gated MLP, sized for `max_tokens`.
pub struct Glm5MlpScratch {
    gate_up: DeviceView,
    mid: DeviceView,
    pub(super) out: DeviceView,
}

impl Glm5MlpScratch {
    /// Cuts the buffers at `slots` (all zero-sized for a stage without such MLP).
    pub fn from_slots(arena: &ScratchArena, slots: &MlpScratchSlots) -> Result<Self> {
        Ok(Self {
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
        let gate_up = LinearWeight::resolve(arena, &format!("{prefix}.gate_up_proj"))?;
        let down = LinearWeight::resolve(arena, &format!("{prefix}.down_proj"))?;
        if (gate_up.out_features(), gate_up.in_features()) != (2 * inter, hidden)
            || (down.out_features(), down.in_features()) != (hidden, inter)
        {
            bail!("'{prefix}': projections do not match hidden {hidden} / intermediate {inter}");
        }
        Ok(Self {
            gate_up,
            down,
            inter,
            swiglu_limit,
        })
    }

    /// `scratch.out = down(swiglu(gate_up(x)))` for `x` of `[num_tokens, hidden]` FP16.
    pub fn forward(
        &self,
        exec: &Glm5Exec,
        scratch: &Glm5MlpScratch,
        x: DevicePtr,
        num_tokens: i32,
    ) -> Result<()> {
        let Glm5Exec {
            sess,
            workspace,
            stream,
        } = *exec;
        self.gate_up.forward(
            sess,
            x.as_ptr(),
            scratch.gate_up.as_mut_ptr(),
            num_tokens,
            workspace.ptr().as_mut_ptr(),
            Glm5Workspace::BYTES,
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
        self.down.forward(
            sess,
            scratch.mid.as_ptr(),
            scratch.out.as_mut_ptr(),
            num_tokens,
            workspace.ptr().as_mut_ptr(),
            Glm5Workspace::BYTES,
            stream,
        )
    }
}
