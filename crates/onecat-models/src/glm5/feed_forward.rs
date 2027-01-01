// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The second half of a GLM-5.3-Flash decoder layer on the four mHC residual
// streams: collapse(hc_ffn, post_attention_layernorm) → dense MLP or MoE → sum over the stage's
// cards → expand. Dense MLP (layers 0–2) and MoE (the rest) are cut across the cards of a stage
// the same way: every rank holds its slice of the intermediate width, the router is whole, and
// one all-reduce on the block output sums the ranks' partial results.

use anyhow::Result;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_plan::ModelConfig;
use onecat_weights::WeightArena;

use super::layer::{Glm5LayerScratch, Glm5LayerSpec, Glm5Rows, sum_over_stage};
use super::{Glm5Exec, Glm5GatedMlp, Glm5HyperConn, Glm5MoeLayer};
use crate::blocks::Nvfp4ExpertsPrepack;
use crate::blocks::bind::{FP16, bind_tensor};

enum Glm5Mlp {
    Dense(Glm5GatedMlp),
    Moe(Glm5MoeLayer),
}

/// Weights of the feed-forward half of `layers.{l}` bound into the arena.
pub(super) struct Glm5FeedForward {
    spec: Glm5LayerSpec,
    post_attention_norm: DevicePtr,
    hc_ffn: Glm5HyperConn,
    mlp: Glm5Mlp,
}

impl Glm5FeedForward {
    /// Binds layer `layer` from `arena`. The config says which MLP a layer has, as for the
    /// planner; a pack that holds the other kind fails when its tensors are bound.
    pub fn resolve(
        arena: &WeightArena,
        cfg: &ModelConfig,
        spec: &Glm5LayerSpec,
        layer: usize,
        prepack: &mut Nvfp4ExpertsPrepack,
        stream: OnecatStream,
    ) -> Result<Self> {
        let prefix = format!("layers.{layer}");
        let post_attention_norm = bind_tensor(
            arena,
            &format!("{prefix}.post_attention_layernorm.weight"),
            FP16,
            &[i64::from(spec.hc.hidden_size)],
        )?;
        let mlp = if cfg.glm_dense_mlp(layer)? {
            Glm5Mlp::Dense(Glm5GatedMlp::resolve(
                arena,
                &format!("{prefix}.mlp"),
                spec.hc.hidden_size,
                spec.dense_inter,
                spec.swiglu_limit,
            )?)
        } else {
            Glm5Mlp::Moe(Glm5MoeLayer::resolve(
                arena, &spec.moe, layer, prepack, stream,
            )?)
        };
        Ok(Self {
            spec: *spec,
            post_attention_norm,
            hc_ffn: Glm5HyperConn::resolve(arena, &spec.hc, &format!("{prefix}.hc_ffn"))?,
            mlp,
        })
    }

    /// Whether the block is the dense MLP (a MoE otherwise).
    pub(super) fn is_dense(&self) -> bool {
        matches!(self.mlp, Glm5Mlp::Dense(_))
    }

    /// Advances the streams `hidden` (`[T, 4, hidden]` FP32, in place) by this block. `comm` joins
    /// the cards of the stage; a stage of one card needs none.
    pub(super) fn forward(
        &self,
        sess: &Session,
        scratch: &Glm5LayerScratch,
        num_tokens: i32,
        hidden: DeviceMutPtr,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        let rows = &scratch.rows(&self.spec.hc, hidden, 0..num_tokens as usize)?;
        // A dense MLP has a buffer of its own for its output, in the memory of its phase.
        let out = match self.mlp {
            Glm5Mlp::Dense(_) => scratch.dense.out.mut_ptr(),
            Glm5Mlp::Moe(_) => rows.block_out(),
        };
        self.compute(sess, scratch, rows, out, stream)?;
        sum_over_stage(
            &self.spec,
            comm,
            self.sum_name(),
            out,
            rows.num_tokens,
            stream,
        )?;
        self.expand(rows, out.as_const(), stream)
    }

    /// The block of `rows` up to its all-reduce: the partial sums of this card are in `out`
    /// (`[rows, hidden]` FP16). Where the sum of one part of a step runs beside the block of the
    /// other, `out` must share no memory with the scratch of any block: `rows.block_out()`.
    pub(super) fn compute(
        &self,
        sess: &Session,
        scratch: &Glm5LayerScratch,
        rows: &Glm5Rows,
        out: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let exec = self.exec(sess, scratch, stream);
        self.hc_ffn.collapse(
            rows.hc(),
            rows.hidden().as_const(),
            self.post_attention_norm,
            rows.block_in(),
            rows.num_tokens,
            stream,
        )?;
        let input = rows.block_in().as_const();
        match &self.mlp {
            Glm5Mlp::Dense(mlp) => mlp.forward(&exec, &scratch.dense, input, rows.num_tokens, out),
            // The shared expert and the routed experts are summed into `out` before the one
            // collective: both are partial sums of the rank's slice.
            Glm5Mlp::Moe(moe) => moe.forward(&exec, &scratch.moe, input, out, rows.num_tokens),
        }
    }

    fn sum_name(&self) -> &'static str {
        match self.mlp {
            Glm5Mlp::Dense(_) => "GLM dense MLP output all_reduce",
            Glm5Mlp::Moe(_) => "GLM MoE output all_reduce",
        }
    }

    fn exec<'a>(
        &self,
        sess: &'a Session,
        scratch: &'a Glm5LayerScratch,
        stream: OnecatStream,
    ) -> Glm5Exec<'a> {
        Glm5Exec {
            sess,
            workspace: match self.mlp {
                Glm5Mlp::Dense(_) => &scratch.dense_workspace,
                Glm5Mlp::Moe(_) => &scratch.moe_workspace,
            },
            stream,
        }
    }

    /// Adds the summed output to the streams of `rows`.
    pub(super) fn expand(
        &self,
        rows: &Glm5Rows,
        out: DevicePtr,
        stream: OnecatStream,
    ) -> Result<()> {
        rows.hc()
            .expand(&self.spec.hc, out, rows.hidden(), rows.num_tokens, stream)
    }
}
