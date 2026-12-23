// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — GLM-5.3-Flash (`Glm5Next`): KDA + sparse-MLA hybrid with 288-expert NVFP4 MoE.
//
// Built layer by layer on the shared blocks; every part is checked against an independent
// reference before the next is added.

use onecat_ops::{DeviceMutPtr, DeviceView, OnecatStream, Session};
use onecat_plan::GLM_WORKSPACE_BYTES;

mod hc;
mod head;
mod indexer;
#[cfg(test)]
mod indexer_chunk_tests;
#[cfg(test)]
mod indexer_kernel_tests;
#[cfg(test)]
mod indexer_tests;
mod kda;
#[cfg(test)]
mod kda_spec_tests;
#[cfg(test)]
mod kda_tests;
mod kv_copy;
#[cfg(test)]
mod kv_copy_tests;
mod layer;
#[cfg(test)]
mod layer_mla_tests;
#[cfg(test)]
mod layer_tests;
mod mla;
#[cfg(test)]
mod mla_attn_int8_tests;
#[cfg(test)]
mod mla_attn_tests;
#[cfg(test)]
mod mla_tests;
mod mlp;
mod moe;
#[cfg(test)]
mod moe_tests;
#[cfg(test)]
mod prefix_tests;
mod runner;
mod runner_draft;
#[cfg(test)]
mod runner_draft_tests;
#[cfg(test)]
mod runner_graph_tests;
mod runner_model;
#[cfg(test)]
mod runner_plan_tests;
mod runner_spec;
#[cfg(test)]
mod runner_spec_tests;
mod runner_stage;
#[cfg(test)]
mod runner_tests;
#[cfg(test)]
mod scratch_budget_tests;
#[cfg(test)]
mod scratch_overlap_tests;
#[cfg(test)]
mod single_stream_tests;
#[cfg(test)]
mod spec_rollback_tests;
mod spec_state;
mod stage;
#[cfg(test)]
mod stage_tests;
#[cfg(test)]
mod tap_tests;
#[cfg(test)]
pub(crate) mod test_support;

pub use hc::{Glm5HcScratch, Glm5HcSpec, Glm5HyperConn};
pub use head::{Glm5Head, Glm5HeadCapacity};
pub use indexer::{
    Glm5IndexerBatch, Glm5IndexerCache, Glm5IndexerLayer, Glm5IndexerScratch, Glm5IndexerSpec,
};
pub use kda::{Glm5KdaBatch, Glm5KdaLayer, Glm5KdaScratch, Glm5KdaSpec, Glm5KdaState};
pub use layer::{
    Glm5Batch, Glm5Layer, Glm5LayerScratch, Glm5LayerSpec, Glm5LayerState, Glm5ScratchPlan,
};
pub use mla::{Glm5MlaBatch, Glm5MlaCache, Glm5MlaLayer, Glm5MlaScratch, Glm5MlaSpec};
pub use mlp::{Glm5GatedMlp, Glm5MlpScratch};
pub use moe::{Glm5MoeLayer, Glm5MoeScratch, Glm5MoeSpec};
pub use runner::{Glm5Runner, Glm5RunnerConfig};
pub use runner_spec::glm_spec_profile;
pub use spec_state::{
    Glm5KdaReplay, KdaReplayLayer, KdaReplayPlan, KdaReplayRows, KdaReplayTracker,
};
pub use stage::{Glm5Stage, Glm5StageCapacity, Glm5StageScratch, Glm5StageState};

/// What a block needs to run on a stream: the session, the stage's workspace and the stream.
#[derive(Clone, Copy)]
pub struct Glm5Exec<'a> {
    pub sess: &'a Session,
    pub workspace: &'a Glm5Workspace,
    pub stream: OnecatStream,
}

/// Scratch memory of the FP8 / NVFP4 GEMMs and the grouped expert kernel. A block holds it only
/// while it runs; the caller places it in the stage's scratch allocation, where buffers of phases
/// that never overlap share memory.
pub struct Glm5Workspace(DeviceView);

impl Glm5Workspace {
    pub const BYTES: usize = GLM_WORKSPACE_BYTES;

    /// The workspace at its place in the stage's scratch allocation: `Self::BYTES` long, the MoE
    /// block's longer for large prefill chunks (`moe_scratch_bytes`).
    pub fn from_view(view: DeviceView) -> Self {
        Self(view)
    }

    pub(crate) fn ptr(&self) -> DeviceMutPtr {
        self.0.mut_ptr()
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }
}
