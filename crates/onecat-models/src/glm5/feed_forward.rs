// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — The second half of a GLM-5.3-Flash decoder layer on the four mHC residual
// streams: collapse(hc_ffn, post_attention_layernorm) → dense MLP or MoE → sum over the stage's
// cards → expand. Dense MLP (layers 0–2) and MoE (the rest) are cut across the cards of a stage
// the same way: every rank holds its slice of the intermediate width, the router is whole, and
// one all-reduce on the block output sums the ranks' partial results.

use anyhow::Result;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, DeviceView, OnecatStream, Session};
use onecat_plan::ModelConfig;
use onecat_weights::WeightArena;

use super::layer::{Glm5LayerScratch, Glm5LayerSpec, sum_over_stage};
use super::reduce_overlap;
use super::{Glm5Exec, Glm5GatedMlp, Glm5HyperConn, Glm5MoeLayer};
use crate::blocks::Nvfp4ExpertsPrepack;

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
        let post_attention_norm = super::hc::bind_tensor(
            arena,
            &format!("{prefix}.post_attention_layernorm.weight"),
            super::hc::FP16,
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
        let copy_path = comm.is_some_and(Comm::has_copy_path);
        let chunks = scratch.overlap.chunks(num_tokens, copy_path);
        self.forward_in_chunks(sess, scratch, num_tokens, hidden, comm, stream, chunks)
    }

    /// `forward` with the MoE block cut into `chunks` row chunks (1 = one block, one all-reduce).
    /// The result is the same for every `chunks`: each token is routed and computed on its own.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_in_chunks(
        &self,
        sess: &Session,
        scratch: &Glm5LayerScratch,
        num_tokens: i32,
        hidden: DeviceMutPtr,
        comm: Option<&Comm>,
        stream: OnecatStream,
        chunks: i32,
    ) -> Result<()> {
        match &self.mlp {
            Glm5Mlp::Moe(moe) if chunks > 1 => {
                let exec = self.exec(sess, scratch, stream);
                self.collapse(scratch, num_tokens, hidden, stream)?;
                reduce_overlap::forward_in_chunks(
                    &self.spec, &exec, moe, scratch, num_tokens, comm, chunks,
                )?;
                self.expand(scratch, num_tokens, hidden, stream)
            }
            _ => {
                let computed = &mut || Ok(());
                self.forward_in_one(sess, scratch, num_tokens, hidden, comm, stream, computed)
            }
        }
    }

    /// The block with one all-reduce. `computed` is called once, when the block's compute is issued
    /// and before its all-reduce (the seam of `Glm5Layer::forward_attention_in_one`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_in_one(
        &self,
        sess: &Session,
        scratch: &Glm5LayerScratch,
        num_tokens: i32,
        hidden: DeviceMutPtr,
        comm: Option<&Comm>,
        stream: OnecatStream,
        computed: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        let exec = self.exec(sess, scratch, stream);
        let input = scratch.block_in.ptr();
        let out = self.output(scratch).mut_ptr();
        self.collapse(scratch, num_tokens, hidden, stream)?;
        let what = match &self.mlp {
            Glm5Mlp::Dense(mlp) => {
                mlp.forward(&exec, &scratch.dense, input, num_tokens)?;
                "GLM dense MLP output all_reduce"
            }
            Glm5Mlp::Moe(moe) => {
                // The shared expert and the routed experts are summed into `block_out` before the
                // one collective: both are partial sums of the rank's slice.
                moe.forward(&exec, &scratch.moe, input, out, num_tokens)?;
                "GLM MoE output all_reduce"
            }
        };
        computed()?;
        sum_over_stage(&self.spec, comm, what, out, num_tokens, stream)?;
        self.expand(scratch, num_tokens, hidden, stream)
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

    /// Where the block's output lies: a dense MLP writes its own buffer.
    fn output<'a>(&self, scratch: &'a Glm5LayerScratch) -> &'a DeviceView {
        match self.mlp {
            Glm5Mlp::Dense(_) => &scratch.dense.out,
            Glm5Mlp::Moe(_) => &scratch.block_out,
        }
    }

    fn collapse(
        &self,
        scratch: &Glm5LayerScratch,
        num_tokens: i32,
        hidden: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        self.hc_ffn.collapse(
            scratch.hc(),
            hidden.as_const(),
            self.post_attention_norm,
            scratch.block_in.mut_ptr(),
            num_tokens,
            stream,
        )
    }

    fn expand(
        &self,
        scratch: &Glm5LayerScratch,
        num_tokens: i32,
        hidden: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let out = self.output(scratch).ptr();
        scratch
            .hc()
            .expand(&self.spec.hc, out, hidden, num_tokens, stream)
    }
}
