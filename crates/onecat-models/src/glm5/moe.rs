// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GLM-5.3-Flash MoE block: sigmoid router with `noaux_tc` bias, one shared expert (FP8,
// a gated MLP) and 288 routed NVFP4 experts (top-8, renormalised, scaled by 2.5).

use anyhow::{Context, Result, bail};
#[cfg(test)]
use onecat_ops::OnecatQuantLayout;
use onecat_ops::linear as ops_linear;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, DeviceView, OnecatGemmFp16Desc, OnecatMoeRouterDesc, OnecatStream,
    Session,
};
use onecat_plan::{GlmTpDims, ModelConfig, MoeScratchSlots};
use onecat_weights::WeightArena;

use super::row_invariant;
use super::{Glm5Exec, Glm5GatedMlp, Glm5MlpScratch};
use crate::blocks::Nvfp4ExpertsPrepack;
use crate::blocks::bind::{FP16, FP32, bind_tensor};
use crate::blocks::moe_dispatch::{MoeExpertDims, MoeExperts, MoeForwardArgs};
use crate::blocks::scratch_arena::ScratchArena;

/// `scoring_func` value of `OnecatMoeRouterDesc` for sigmoid scores.
const SCORING_SIGMOID: i32 = 1;

/// Model-level numbers of one MoE layer, taken from `config.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Glm5MoeSpec {
    pub hidden_size: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub shared_inter: i32,
    /// Intermediate width of every routed expert the rank holds.
    pub moe_inter: i32,
    pub routed_scaling_factor: f32,
    pub swiglu_limit: f32,
    pub norm_topk_prob: bool,
}

impl Glm5MoeSpec {
    /// The numbers of one rank of a stage of `tp.width()` cards: `shared_inter` and `moe_inter` are
    /// the rank's share of the shared and of every routed expert; the router and the expert count
    /// are whole.
    pub fn from_model_config(cfg: &ModelConfig, tp: &GlmTpDims) -> Self {
        Self {
            hidden_size: cfg.hidden_size as i32,
            num_experts: cfg.num_experts as i32,
            top_k: cfg.num_experts_per_tok as i32,
            shared_inter: tp.shared_inter as i32,
            moe_inter: tp.moe_inter as i32,
            routed_scaling_factor: cfg.moe_routed_scale,
            swiglu_limit: cfg.swiglu_limit,
            norm_topk_prob: cfg.norm_topk_prob,
        }
    }
}

/// Weights of `layers.{l}.mlp` bound into the arena.
pub struct Glm5MoeLayer {
    spec: Glm5MoeSpec,
    router_weight: DevicePtr,
    router_bias: DevicePtr,
    shared: Glm5GatedMlp,
    experts: MoeExperts,
}

/// Per-step activations of the MoE block, sized for `max_tokens`.
pub struct Glm5MoeScratch {
    max_tokens: i32,
    pub(super) router_logits: DeviceView,
    pub(super) expert_ids: DeviceView,
    pub(super) expert_weights: DeviceView,
    shared: Glm5MlpScratch,
}

impl Glm5MoeScratch {
    /// Cuts the buffers at `slots` (all zero-sized for a stage without MoE layer).
    pub fn from_slots(
        arena: &ScratchArena,
        max_tokens: i32,
        slots: &MoeScratchSlots,
    ) -> Result<Self> {
        Ok(Self {
            max_tokens,
            router_logits: arena.view(slots.router_logits)?,
            expert_ids: arena.view(slots.expert_ids)?,
            expert_weights: arena.view(slots.expert_weights)?,
            shared: Glm5MlpScratch::from_slots(arena, max_tokens, &slots.shared)?,
        })
    }
}

impl Glm5MoeLayer {
    /// Binds layer `layer` from `arena`; the tensors are those `pack_glm5_stage` writes. The RAW
    /// experts of the pack are rewritten in place into the layout of the card by `prepack`
    /// (queued on `stream`); no RAW experts are left behind.
    pub fn resolve(
        arena: &WeightArena,
        spec: &Glm5MoeSpec,
        layer: usize,
        prepack: &mut Nvfp4ExpertsPrepack,
        stream: OnecatStream,
    ) -> Result<Self> {
        let mlp = format!("layers.{layer}.mlp");
        let experts = i64::from(spec.num_experts);
        let router_weight = bind_tensor(
            arena,
            &format!("{mlp}.gate.weight"),
            FP16,
            &[experts, i64::from(spec.hidden_size)],
        )?;
        let router_bias = bind_tensor(
            arena,
            &format!("{mlp}.gate.e_score_correction_bias"),
            FP32,
            &[experts],
        )?;
        let shared = Glm5GatedMlp::resolve(
            arena,
            &format!("{mlp}.shared_experts"),
            spec.hidden_size,
            spec.shared_inter,
            spec.swiglu_limit,
        )?;
        let mut experts = MoeExperts::resolve(arena, &format!("{mlp}.experts"))
            .with_context(|| format!("layer {layer} routed experts"))?;
        let dims = experts.dims();
        let wanted = MoeExpertDims {
            num_experts: spec.num_experts,
            hidden_size: spec.hidden_size,
            inter_size: spec.moe_inter,
        };
        if dims != wanted {
            bail!(
                "layer {layer} routed experts are {dims:?}, the rank's share is {wanted:?} \
                 (a pack of another stage width?)"
            );
        }
        experts
            .prepack_nvfp4(prepack, stream)
            .with_context(|| format!("layer {layer} routed experts"))?;
        Ok(Self {
            spec: *spec,
            router_weight,
            router_bias,
            shared,
            experts,
        })
    }

    /// Layout of the routed experts the forward reads.
    #[cfg(test)]
    pub(crate) fn expert_layout(&self) -> Option<OnecatQuantLayout> {
        match self.experts {
            MoeExperts::Nvfp4 { layout, .. } => Some(layout),
            _ => None,
        }
    }

    /// `out = shared(x) + scale * sum_k w_k * expert_k(x)` for `x`, `out` of `[num_tokens, hidden]`
    /// FP16. A rank of a wider stage computes its partial sum; the reduction is the caller's.
    pub fn forward(
        &self,
        exec: &Glm5Exec,
        scratch: &Glm5MoeScratch,
        x: DevicePtr,
        out: DeviceMutPtr,
        num_tokens: i32,
    ) -> Result<()> {
        let Glm5Exec {
            sess,
            workspace,
            stream,
        } = *exec;
        if num_tokens > scratch.max_tokens {
            bail!(
                "{num_tokens} tokens exceed the MoE scratch of {}",
                scratch.max_tokens
            );
        }
        let spec = &self.spec;
        self.route(sess, scratch, x, num_tokens, stream)?;
        #[cfg(test)]
        route_trace::record(scratch, num_tokens, spec.top_k, stream)?;
        let shared_out = scratch.shared.out.mut_ptr();
        self.shared
            .forward(exec, &scratch.shared, x, num_tokens, shared_out)?;
        self.experts.forward(
            sess,
            &MoeForwardArgs {
                hidden_states: x,
                expert_ids: scratch.expert_ids.ptr(),
                expert_weights: scratch.expert_weights.ptr(),
                output: out,
                workspace: workspace.ptr(),
                workspace_bytes: workspace.bytes(),
                num_tokens,
                top_k: spec.top_k,
                swiglu_limit: spec.swiglu_limit,
                shared_out: scratch.shared.out.ptr(),
                row_invariant: row_invariant(num_tokens),
                ..Default::default()
            },
            stream,
        )
    }

    /// FP32 router logits, then sigmoid scores + bias for the selection, renormalised and scaled
    /// weights of the chosen experts.
    fn route(
        &self,
        sess: &Session,
        scratch: &Glm5MoeScratch,
        x: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let spec = &self.spec;
        ops_linear::gemm_fp16(
            sess,
            &OnecatGemmFp16Desc {
                a: x.as_ptr(),
                b: self.router_weight.as_ptr(),
                bias: std::ptr::null(),
                c: scratch.router_logits.as_mut_ptr(),
                m: num_tokens,
                n: spec.num_experts,
                k: spec.hidden_size,
                alpha: 1.0,
                beta: 0.0,
                out_fp32: true,
                accumulate_fp32: true,
                row_invariant: row_invariant(num_tokens),
            },
            stream,
        )?;
        ops_moe::moe_router_topk(
            &OnecatMoeRouterDesc {
                logits: scratch.router_logits.as_ptr(),
                e_score_bias: self.router_bias.as_ptr(),
                out_expert_ids: scratch.expert_ids.as_mut_ptr().cast(),
                out_expert_weights: scratch.expert_weights.as_mut_ptr().cast(),
                num_tokens,
                num_experts: spec.num_experts,
                top_k: spec.top_k,
                scoring_func: SCORING_SIGMOID,
                norm_topk_prob: spec.norm_topk_prob,
                routed_scaling_factor: spec.routed_scaling_factor,
                logits_fp32: true,
            },
            stream,
        )
    }
}

/// What the router of every MoE layer picked, for tests that compare two runs of the same tokens:
/// a top-8 choice is a discrete decision, so a score gap below the noise of the two runs sends a
/// token to other experts and its row, with everything that reads it later, differs by far more
/// than the noise.
#[cfg(test)]
pub(super) mod route_trace {
    use std::cell::RefCell;

    use anyhow::Result;
    use onecat_ops::OnecatStream;
    use onecat_ops::mem as ops_mem;

    use super::Glm5MoeScratch;

    thread_local! {
        static TRACE: RefCell<Option<Vec<Vec<i32>>>> = const { RefCell::new(None) };
    }

    /// Starts recording; the lists of an earlier recording are dropped.
    pub(in crate::glm5) fn start() {
        TRACE.with(|trace| *trace.borrow_mut() = Some(Vec::new()));
    }

    /// The recorded `[tokens, top_k]` expert ids, one list per MoE layer call in call order;
    /// recording stops.
    pub(in crate::glm5) fn take() -> Vec<Vec<i32>> {
        TRACE.with(|trace| trace.borrow_mut().take().unwrap_or_default())
    }

    pub(super) fn record(
        scratch: &Glm5MoeScratch,
        tokens: i32,
        top_k: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if TRACE.with(|trace| trace.borrow().is_none()) {
            return Ok(());
        }
        let mut ids = vec![0i32; (tokens * top_k) as usize];
        ops_mem::memcpy_d2h_slice_async(&mut ids, scratch.expert_ids.ptr(), stream)?;
        ops_mem::stream_sync(stream)?;
        TRACE.with(|trace| {
            if let Some(lists) = trace.borrow_mut().as_mut() {
                lists.push(ids);
            }
        });
        Ok(())
    }
}
