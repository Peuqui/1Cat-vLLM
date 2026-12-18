// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — GLM-5.3-Flash (`Glm5Next`): KDA + sparse-MLA hybrid with 288-expert NVFP4 MoE.
//
// Built layer by layer on the shared blocks; every part is checked against an independent
// reference before the next is added.

use anyhow::Result;
use onecat_ops::{DeviceMutPtr, DeviceView, OnecatStream, Session};
use onecat_plan::GLM_WORKSPACE_BYTES;

#[cfg(test)]
mod budget_tests;
mod hc;
mod head;
#[cfg(test)]
mod head_topk_tests;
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
mod layer;
#[cfg(test)]
mod layer_mla_tests;
#[cfg(test)]
mod layer_tests;
mod mla;
#[cfg(test)]
mod mla_attn_int8_tests;
#[cfg(test)]
mod mla_attn_tc_tests;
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
#[cfg(test)]
mod runner_graph_tests;
mod runner_model;
#[cfg(test)]
mod runner_plan_tests;
mod runner_stage;
#[cfg(test)]
mod runner_tests;
#[cfg(test)]
mod s6_identity_tests;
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
use layer::Glm5ScratchPlan;
pub use layer::{Glm5Batch, Glm5Layer, Glm5LayerScratch, Glm5LayerSpec, Glm5LayerState};
pub use mla::{Glm5MlaBatch, Glm5MlaCache, Glm5MlaLayer, Glm5MlaScratch, Glm5MlaSpec};
pub use mlp::{Glm5GatedMlp, Glm5MlpScratch};
pub use moe::{Glm5MoeLayer, Glm5MoeScratch, Glm5MoeSpec};
pub use runner::{Glm5Runner, Glm5RunnerConfig};
pub use spec_state::{
    Glm5KdaReplay, KdaReplayLayer, KdaReplayPlan, KdaReplayRows, KdaReplayTracker,
};
pub use stage::{Glm5Stage, Glm5StageCapacity, Glm5StageScratch, Glm5StageState};

/// Smallest per-row transport scale of the SwiGLU output of the GLM-5.3 DFlash2 drafter (the
/// `mlp_down_row_scale_floor` of its `DFlash2HostConfig`). The `down_proj` output is carried in FP16
/// as `actual / scale`; layer 0 writes massive activations, so that output reaches 5e4 at a row scale
/// of 1 (and 2.3e5 with a window cut) while FP16 ends at 65504. 16 leaves that headroom; Qwen takes 1.
pub const DFLASH2_MLP_DOWN_ROW_SCALE_FLOOR: f32 = 16.0;

/// What a block needs to run on a stream: the session, the stage's workspace and the stream.
#[derive(Clone, Copy)]
pub struct Glm5Exec<'a> {
    pub sess: &'a Session,
    pub workspace: &'a Glm5Workspace,
    pub stream: OnecatStream,
}

/// Scratch memory of the FP8 / NVFP4 GEMMs and the grouped expert kernel. The blocks of a layer run
/// one after another, so a stage owns one workspace and hands it to each block.
pub struct Glm5Workspace(DeviceView);

impl Glm5Workspace {
    pub const BYTES: usize = GLM_WORKSPACE_BYTES;

    /// A workspace with an allocation of its own.
    pub fn new(sess: &Session) -> Result<Self> {
        Ok(Self(DeviceView::of(std::sync::Arc::new(
            sess.alloc_buffer(Self::BYTES)?,
        ))))
    }

    /// The workspace at its place in the stage's scratch allocation (`Self::BYTES` long).
    pub(super) fn from_view(view: DeviceView) -> Self {
        Self(view)
    }

    pub(crate) fn ptr(&self) -> DeviceMutPtr {
        self.0.mut_ptr()
    }
}
