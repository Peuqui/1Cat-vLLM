// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Which tensors the plan keeps in mapped host RAM instead of the VRAM arena.

use crate::plan::SM70ExecutionPlan;

/// Name of the token embedding tensor in a `.1cw` pack (every packer writes this name). The plan
/// names it as the tensor to hold in host RAM, so the loader never hardcodes it.
pub const EMBED_TOKENS_TENSOR: &str = "embed_tokens.weight";

impl SM70ExecutionPlan {
    /// Tensors the weight loader keeps in host RAM for pipeline stage `pp_stage` (stage 0 without
    /// pipeline parallelism). Only the first stage holds the embedding.
    pub fn host_resident_tensors(&self, pp_stage: usize) -> Vec<String> {
        if self.embed_on_host && pp_stage == 0 {
            vec![EMBED_TOKENS_TENSOR.to_string()]
        } else {
            Vec::new()
        }
    }

    /// Tensors the weight loader keeps in host RAM for the draft model of the last stage: with the
    /// embedding on the host, the draft model's copy of it (a row gather too) is there as well.
    pub fn draft_host_resident_tensors(&self) -> Vec<String> {
        if self.embed_on_host {
            vec![EMBED_TOKENS_TENSOR.to_string()]
        } else {
            Vec::new()
        }
    }
}

#[cfg(test)]
#[path = "plan_embed_host_tests.rs"]
mod embed_host_tests;
