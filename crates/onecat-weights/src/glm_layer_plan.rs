// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// What the tensor list says one GLM-5.3 layer looks like on one rank of a stage.
//
// The packer takes every cut from this list (`onecat_plan::glm_layer_tensors`) and checks what it
// prepared against it: a tensor the list does not name, a missing one or a different byte count is
// an error, so the packer and the planner cannot drift apart.

use std::collections::HashMap;

use anyhow::{Result, bail, ensure};
use onecat_plan::{
    GlmPackedTensor, GlmTpDims, ModelConfig, TpSplit, glm_head_tensors, glm_layer_tensors,
};

use crate::glm_tp_cut::CutEntry;
use crate::pack_qwen4::pack_qwen4_moe::PreparedMoePayload;

/// Which tensors of a stage a pass over its layers writes. The writer takes the tensors every
/// rank holds whole first, then the sliced ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Phase {
    Whole,
    Sliced,
}

/// The plan of one decoder layer, or of the final norm and the LM head of the last stage
/// (`LayerPlan::head`): the same checks apply to both.
pub(crate) struct LayerPlan {
    width: usize,
    /// `layers.<i>`, or `head`.
    canon: String,
    tensors: HashMap<String, GlmPackedTensor>,
}

impl LayerPlan {
    pub(crate) fn new(cfg: &ModelConfig, dims: &GlmTpDims, layer: usize) -> Result<Self> {
        Ok(Self::listing(
            dims,
            format!("layers.{layer}"),
            glm_layer_tensors(cfg, dims, layer)?,
        ))
    }

    /// The final norm and the LM head, which the last stage writes.
    pub(crate) fn head(cfg: &ModelConfig, dims: &GlmTpDims) -> Result<Self> {
        Ok(Self::listing(
            dims,
            "head".to_string(),
            glm_head_tensors(cfg, dims)?,
        ))
    }

    fn listing(dims: &GlmTpDims, canon: String, tensors: Vec<GlmPackedTensor>) -> Self {
        Self {
            width: dims.width(),
            canon,
            tensors: tensors.into_iter().map(|t| (t.name.clone(), t)).collect(),
        }
    }

    pub(crate) fn width(&self) -> usize {
        self.width
    }

    /// The split of tensor `name`; a name the list does not know is an error.
    pub(crate) fn split_of(&self, name: &str) -> Result<TpSplit> {
        match self.tensors.get(name) {
            Some(tensor) => Ok(tensor.split),
            None => {
                bail!("the packer writes '{name}', which the tensor list of the plan does not name")
            }
        }
    }

    /// Whether `phase` writes a tensor cut by `split`.
    pub(crate) fn in_phase(&self, split: TpSplit, phase: Phase) -> bool {
        split.holds_whole(self.width) == (phase == Phase::Whole)
    }

    fn experts_prefix(&self) -> String {
        format!("{}.mlp.experts.", self.canon)
    }

    /// The prepared non-expert tensors of `phase` are exactly the listed ones, with their bytes.
    pub(crate) fn check_prepared(&self, entries: &[CutEntry], phase: Phase) -> Result<()> {
        let experts = self.experts_prefix();
        let mut expected: Vec<(&str, usize)> = self
            .tensors
            .values()
            .filter(|t| !t.name.starts_with(&experts) && self.in_phase(t.split, phase))
            .map(|t| (t.name.as_str(), t.nbytes as usize))
            .collect();
        let mut written: Vec<(&str, usize)> = entries
            .iter()
            .map(|e| (e.name.as_str(), e.bytes.nbytes()))
            .collect();
        expected.sort_unstable();
        written.sort_unstable();
        if written != expected {
            let differing = written
                .iter()
                .find(|w| !expected.contains(w))
                .or_else(|| expected.iter().find(|e| !written.contains(e)));
            bail!(
                "{}: the prepared tensors differ from the plan's list ({} written, {} listed), first difference {differing:?}",
                self.canon,
                written.len(),
                expected.len()
            );
        }
        Ok(())
    }

    /// The routed experts of a layer hold the bytes the list gives them.
    pub(crate) fn check_experts(&self, payload: &PreparedMoePayload) -> Result<()> {
        let PreparedMoePayload::Nvfp4 { dims, .. } = payload else {
            bail!("{}: GLM routed experts are NVFP4", self.canon);
        };
        let experts = self.experts_prefix();
        let scale_2 = (dims.num_experts * 4) as u64;
        for (name, nbytes) in [
            ("w13.weight_packed", dims.w13_c_nbytes),
            ("w13.weight_scale", dims.w13_s_nbytes),
            ("w13.weight_scale_2", scale_2),
            ("w2.weight_packed", dims.w2_c_nbytes),
            ("w2.weight_scale", dims.w2_s_nbytes),
            ("w2.weight_scale_2", scale_2),
        ] {
            let planned = self.tensors.get(&format!("{experts}{name}"));
            ensure!(
                planned.map(|t| t.nbytes) == Some(nbytes),
                "{experts}{name}: the packer writes {nbytes} bytes per rank, the plan lists {planned:?}"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "glm_layer_plan_tests.rs"]
mod tests;
