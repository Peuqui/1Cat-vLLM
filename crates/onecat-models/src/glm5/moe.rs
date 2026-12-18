// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — GLM-5.3-Flash MoE block: sigmoid router with `noaux_tc` bias, one gated-free
// shared expert (FP8) and 288 routed NVFP4 experts (top-8, renormalised, scaled by 2.5).

use anyhow::{Context, Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, DeviceView, OnecatGemmFp16Desc, OnecatMoeRouterDesc,
    OnecatQuantLayout, OnecatStream, Session,
};
use onecat_plan::{ModelConfig, MoeScratchSlots, moe_scratch_bytes};
use onecat_weights::WeightArena;

use super::{Glm5Exec, Glm5GatedMlp, Glm5MlpScratch, Glm5Workspace};
use crate::blocks::moe_dispatch::{MoeExperts, MoeForwardArgs};
use crate::blocks::scratch_arena::ScratchArena;
use crate::blocks::{Nvfp4ExpertPtrs, Nvfp4ExpertsPrepack};

/// `scoring_func` value of `OnecatMoeRouterDesc` for sigmoid scores.
const SCORING_SIGMOID: i32 = 1;

/// Model-level numbers of one MoE layer, taken from `config.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Glm5MoeSpec {
    pub hidden_size: i32,
    pub num_experts: i32,
    pub top_k: i32,
    pub shared_inter: i32,
    pub routed_scaling_factor: f32,
    pub swiglu_limit: f32,
    pub norm_topk_prob: bool,
}

impl Glm5MoeSpec {
    pub fn from_model_config(cfg: &ModelConfig) -> Self {
        Self {
            hidden_size: cfg.hidden_size as i32,
            num_experts: cfg.num_experts as i32,
            top_k: cfg.num_experts_per_tok as i32,
            shared_inter: cfg.shared_expert_intermediate_size as i32,
            routed_scaling_factor: cfg.routed_scaling_factor,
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
    /// A scratch with an allocation of its own.
    pub fn new(sess: &Session, spec: &Glm5MoeSpec, max_tokens: i32) -> Result<Self> {
        let bytes = moe_scratch_bytes(
            max_tokens as usize,
            spec.hidden_size as usize,
            spec.num_experts as usize,
            spec.top_k as usize,
            spec.shared_inter as usize,
        );
        let (arena, slots) = ScratchArena::standalone(sess, |place| bytes.place(place))?;
        Self::from_slots(&arena, max_tokens, &slots)
    }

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
            shared: Glm5MlpScratch::from_slots(arena, &slots.shared)?,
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
        let (router_meta, router_weight) = arena.get(&format!("{mlp}.gate.weight"))?;
        if router_meta.shape != [spec.num_experts as i64, spec.hidden_size as i64] {
            bail!("'{mlp}.gate.weight' has shape {:?}", router_meta.shape);
        }
        let (_, router_bias) = arena.get(&format!("{mlp}.gate.e_score_correction_bias"))?;
        let shared = Glm5GatedMlp::resolve(
            arena,
            &format!("{mlp}.shared_experts"),
            spec.hidden_size,
            spec.shared_inter,
            spec.swiglu_limit,
        )?;
        let mut experts = MoeExperts::resolve(arena, &format!("{mlp}.experts"))
            .with_context(|| format!("layer {layer} routed experts"))?;
        prepack_experts(&mut experts, prepack, stream)
            .with_context(|| format!("layer {layer} routed experts"))?;
        Ok(Self {
            spec: *spec,
            router_weight: DevicePtr::from_raw(router_weight),
            router_bias: DevicePtr::from_raw(router_bias),
            shared,
            experts,
        })
    }

    /// Layout of the routed experts the forward reads.
    pub fn expert_layout(&self) -> Option<OnecatQuantLayout> {
        match self.experts {
            MoeExperts::Nvfp4 { layout, .. } => Some(layout),
            _ => None,
        }
    }

    /// `out = shared(x) + scale * sum_k w_k * expert_k(x)` for `x`, `out` of `[num_tokens, hidden]` FP16.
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
        self.shared.forward(exec, &scratch.shared, x, num_tokens)?;
        self.experts.forward(
            sess,
            &MoeForwardArgs {
                hidden_states: x,
                expert_ids: scratch.expert_ids.ptr(),
                expert_weights: scratch.expert_weights.ptr(),
                output: out,
                workspace: workspace.ptr(),
                workspace_bytes: Glm5Workspace::BYTES,
                num_tokens,
                top_k: spec.top_k,
                swiglu_limit: spec.swiglu_limit,
                shared_out: scratch.shared.out.ptr(),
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

/// Brings NVFP4 `experts` into the layout of the card: RAW experts are prepacked (their scales in
/// the format the pack tags them with), experts the loader already converted for the card stay.
/// Anything else is an error, never a silent fallback to the slow RAW kernel.
fn prepack_experts(
    experts: &mut MoeExperts,
    prepack: &mut Nvfp4ExpertsPrepack,
    stream: OnecatStream,
) -> Result<()> {
    let MoeExperts::Nvfp4 {
        w13_codes,
        w13_scales,
        w2_codes,
        w2_scales,
        ref mut layout,
        ref mut vec4_interleaved,
        scales,
        num_experts,
        hidden_size,
        inter_size,
        ..
    } = *experts
    else {
        bail!("routed experts are {}, not NVFP4", experts.format_name());
    };
    let target = prepack.target();
    if *layout == OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW {
        prepack.prepack_layer(
            &Nvfp4ExpertPtrs {
                w13_codes,
                w13_scales,
                w2_codes,
                w2_scales,
            },
            num_experts,
            hidden_size,
            inter_size,
            scales,
            stream,
        )?;
        *layout = target.layout;
        *vec4_interleaved = target.vec4_interleaved;
    } else if *layout != target.layout {
        bail!(
            "experts have layout {layout:?}, the card reads {:?}",
            target.layout
        );
    }
    Ok(())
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
