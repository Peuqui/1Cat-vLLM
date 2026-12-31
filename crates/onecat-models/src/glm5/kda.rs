// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GLM-5.3-Flash KDA (Kimi Delta Attention) block: fused q|k|v projection, short
// convolution, gated delta-rule recurrence with a per-channel decay, gated RMSNorm, o_proj.
//
//   qkv  = silu(causal_conv(in_proj_qkv(x)))                     [T, 3 * H * D]
//   g    = f_b(f_a(x)),  gate = g_b(g_a(x)),  beta_raw = b(x)
//   o    = delta_rule(q, k, v; decay(g), beta)                   [T, H, D] FP32
//   out  = o_proj(rms_norm(o) * w * sigmoid(gate))

use anyhow::{Result, bail};
use onecat_ops::ssm as ops_ssm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    DeviceMutPtr, DevicePtr, DeviceView, OnecatKdaChunkDesc, OnecatKdaRecurrentDesc,
    OnecatSconvStepDesc, OnecatSliceCopyDesc, OnecatStream, Session,
};
use onecat_plan::{
    GLM_KDA_GATE_RANK as GATE_RANK, GlmTpDims, KdaScratchSlots, ModelConfig, kda_bfg_width,
};
use onecat_weights::{LinearWeight, WeightArena};

use super::row_invariant;
use super::spec_state::{KdaReplayLayer, KdaReplayRows};
use super::{Glm5Exec, Glm5Workspace};
use crate::blocks::bind::{FP16, FP32, bind_fp16_linear, bind_linear, bind_tensor};
use crate::blocks::scratch_arena::ScratchArena;
use crate::blocks::{GdnLayerStorage, GdnPoolConfig};

/// Model-level numbers of one KDA layer, taken from `config.json`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Glm5KdaSpec {
    pub hidden_size: i32,
    pub num_heads: i32,
    pub head_dim: i32,
    pub conv_width: i32,
    pub gate_lower_bound: f32,
    pub rms_eps: f32,
}

impl Glm5KdaSpec {
    /// The numbers of one rank of a stage of `tp.width()` cards: `num_heads` is the rank's share.
    pub fn from_model_config(cfg: &ModelConfig, tp: &GlmTpDims) -> Self {
        Self {
            hidden_size: cfg.hidden_size as i32,
            num_heads: tp.kda_heads as i32,
            head_dim: cfg.linear_value_head_dim as i32,
            conv_width: cfg.linear_conv_kernel_dim as i32,
            gate_lower_bound: cfg.kda_gate_lower_bound,
            rms_eps: cfg.rms_norm_eps,
        }
    }

    /// Width of one of q, k, v (and of the gate).
    fn inner(&self) -> i32 {
        self.num_heads * self.head_dim
    }

    /// Fails for a block without heads, head width or convolution taps; `layer` names it in the
    /// error. The kernels have no such shape, and the history is sized as `conv_width - 1` columns.
    pub(super) fn check(&self, layer: usize) -> Result<()> {
        if self.num_heads < 1 || self.head_dim < 1 || self.conv_width < 1 {
            bail!(
                "layer {layer}: a KDA block of {} heads of width {} with a short convolution of {} taps",
                self.num_heads,
                self.head_dim,
                self.conv_width
            );
        }
        Ok(())
    }

    /// Bytes of the short-convolution history of one sequence slot (FP16, `width - 1` columns, as
    /// `HybridGdnPool` sizes it). A layer whose convolution has no tap is refused in
    /// `Glm5KdaLayer::resolve`.
    pub(super) fn conv_slot_bytes(&self) -> usize {
        3 * self.inner() as usize * (self.conv_width as usize).saturating_sub(1) * 2
    }

    /// Bytes of the delta-rule matrices of one sequence slot (FP32).
    fn ssm_slot_bytes(&self) -> usize {
        self.num_heads as usize * (self.head_dim as usize).pow(2) * 4
    }

    /// Geometry of a `HybridGdnPool` holding the state of `num_layers` KDA layers, with `usable_slots`
    /// sequence slots and `prefix_slots` snapshot slots for the prefix cache. q, k and v share one
    /// width, so the pool's `2 * K + V` convolution channels are the KDA's `3 * inner`.
    pub fn pool_config(
        &self,
        num_layers: usize,
        usable_slots: usize,
        prefix_slots: usize,
    ) -> GdnPoolConfig {
        let snapshot_bytes = num_layers * (self.conv_slot_bytes() + self.ssm_slot_bytes());
        GdnPoolConfig {
            num_layers,
            k_heads_local: self.num_heads,
            v_heads_local: self.num_heads,
            k_head_dim: self.head_dim,
            v_head_dim: self.head_dim,
            conv_kernel: self.conv_width,
            usable_slots,
            phys_usable_slots: 0,
            enable_prefix_cache: prefix_slots > 0,
            // The pool turns a byte budget into whole snapshots; this one holds exactly `prefix_slots`.
            prefix_budget_bytes: prefix_slots * snapshot_bytes,
        }
    }

    /// Columns of the `b | f_a | g_a` projection: one beta per head, then the two gate branches.
    fn bfg_width(&self) -> i32 {
        kda_bfg_width(self.num_heads as usize) as i32
    }
}

/// Recurrent state of the sequences of one KDA layer: short-convolution history and the delta-rule
/// matrices (`[slot, head, V, K]` FP32). It views one layer of a `HybridGdnPool`, which owns the
/// memory and must outlive the view: the pool's per-slot layout is the KDA layout, so a caller
/// keeps no second allocation. With speculative decoding it also views the layer's verify
/// recordings (`Glm5KdaReplay`), which must outlive it as well.
pub struct Glm5KdaState {
    pub(super) conv: DeviceMutPtr,
    pub(super) ssm: DeviceMutPtr,
    pub(super) replay: Option<KdaReplayLayer>,
}

impl Glm5KdaState {
    /// Views `layer` of a pool with `phys_slots` physical slots. The slot sizes are checked
    /// because a pool shaped for another recurrence would be read at the wrong offsets.
    pub fn from_pool_layer(
        spec: &Glm5KdaSpec,
        layer: &GdnLayerStorage,
        phys_slots: usize,
    ) -> Result<Self> {
        let (conv_bytes, ssm_bytes) = (spec.conv_slot_bytes(), spec.ssm_slot_bytes());
        if layer.conv_state.len() != phys_slots * conv_bytes
            || layer.ssm_state.len() != phys_slots * ssm_bytes
        {
            bail!(
                "GDN pool layer holds {} + {} bytes for {phys_slots} slots, the KDA state needs {conv_bytes} + {ssm_bytes} per slot",
                layer.conv_state.len(),
                layer.ssm_state.len()
            );
        }
        Ok(Self {
            conv: DeviceMutPtr::from_buf(&layer.conv_state),
            ssm: DeviceMutPtr::from_buf(&layer.ssm_state),
            replay: None,
        })
    }

    /// Lets verify steps record into `replay` (one layer of a `Glm5KdaReplay`).
    pub fn set_replay(&mut self, replay: KdaReplayLayer) {
        self.replay = Some(replay);
    }
}

/// The sequences of one step: the state slot of each and the token offsets (`[num_seqs + 1]`),
/// both `i32` on the device, and what the chunk kernel takes of them (`chunks`, counted from the
/// host copy of the offsets: `ops_ssm::kda_chunk_count`; it must not be below that count, and the
/// default leaves every token to the recurrent kernel). `replay` makes the step a speculative
/// verify (or, without tokens, the flush of the last one): see `spec_state.rs`.
#[derive(Debug, Clone, Copy)]
pub struct Glm5KdaBatch {
    pub state_slots: DevicePtr,
    pub query_start_loc: DevicePtr,
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub chunks: ops_ssm::KdaChunkCount,
    pub replay: Option<KdaReplayRows>,
}

/// How a step runs the delta rule. A plain step in which the chunk kernel has chunks to compute
/// (`Glm5KdaBatch::chunks`) runs it for the full chunks of every sequence that has enough of them,
/// and the recurrent kernel where a token is left, so neither kernel is launched for nothing. The
/// count is the library's and leaves a mixed step to the recurrent kernel where the two launches
/// would be slower (`ONECAT_KDA_CHUNK_MIXED_CHUNKS`). Steps of short sequences (decode, tails),
/// every verify step or replay flush (the recurrent kernel is the only one that records and
/// replays) and every step of a library without the chunk kernel take the recurrent kernel for
/// every token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum KdaRecurrence {
    Recurrent,
    /// Every token lies in a chunk: nothing is left for the recurrent kernel.
    Chunked,
    ChunkedThenRecurrent,
}

impl KdaRecurrence {
    /// `chunk_available`: `ops_ssm::kda_chunk_prefill_available` of the loaded library.
    pub(super) fn for_step(batch: &Glm5KdaBatch, chunk_available: bool) -> Self {
        if !chunk_available || batch.replay.is_some() || batch.chunks.chunks == 0 {
            Self::Recurrent
        } else if batch.chunks.rest_tokens(batch.num_tokens) > 0 {
            Self::ChunkedThenRecurrent
        } else {
            Self::Chunked
        }
    }
}

/// Per-step activations of the KDA block, sized for `max_tokens`.
pub struct Glm5KdaScratch {
    max_tokens: i32,
    qkv: DeviceView,
    qkv_conv: DeviceView,
    bfg: DeviceView,
    f_a: DeviceView,
    g_a: DeviceView,
    g_raw: DeviceView,
    gate: DeviceView,
    pub(super) recurrent: DeviceView,
    normed: DeviceView,
    /// Workspace of the chunked prefill kernel; idle in decode and verify steps.
    pub(super) chunk: DeviceView,
}

impl Glm5KdaScratch {
    /// Cuts the buffers at `slots` (all zero-sized for a stage without KDA layer).
    pub fn from_slots(
        arena: &ScratchArena,
        max_tokens: i32,
        slots: &KdaScratchSlots,
    ) -> Result<Self> {
        Ok(Self {
            max_tokens,
            qkv: arena.view(slots.qkv)?,
            qkv_conv: arena.view(slots.qkv_conv)?,
            bfg: arena.view(slots.bfg)?,
            f_a: arena.view(slots.f_a)?,
            g_a: arena.view(slots.g_a)?,
            g_raw: arena.view(slots.g_raw)?,
            gate: arena.view(slots.gate)?,
            recurrent: arena.view(slots.recurrent)?,
            normed: arena.view(slots.normed)?,
            chunk: arena.view(slots.chunk)?,
        })
    }
}

/// Weights of `layers.{l}.self_attn` (a KDA layer) bound into the arena.
pub struct Glm5KdaLayer {
    spec: Glm5KdaSpec,
    in_proj_qkv: LinearWeight,
    in_proj_bfg_a: LinearWeight,
    f_b: LinearWeight,
    g_b: LinearWeight,
    o_proj: LinearWeight,
    qkv_conv_weight: DevicePtr,
    o_norm_weight: DevicePtr,
    a_log: DevicePtr,
    dt_bias: DevicePtr,
}

impl Glm5KdaLayer {
    /// Binds layer `layer` from `arena`; the tensors are those `pack_glm5_stage` writes.
    pub fn resolve(arena: &WeightArena, spec: &Glm5KdaSpec, layer: usize) -> Result<Self> {
        spec.check(layer)?;
        let attn = format!("layers.{layer}.self_attn");
        let inner = spec.inner();
        let linear = |name: &str, n: i32, k: i32| -> Result<LinearWeight> {
            bind_linear(arena, &format!("{attn}.{name}"), n, k)
        };
        let fp16_linear = |name: &str, n: i32, k: i32| -> Result<LinearWeight> {
            bind_fp16_linear(arena, &format!("{attn}.{name}"), n, k)
        };
        let fp16 = |name: &str, shape: &[i64]| -> Result<DevicePtr> {
            bind_tensor(arena, &format!("{attn}.{name}"), FP16, shape)
        };
        let fp32 = |name: &str, shape: &[i64]| -> Result<DevicePtr> {
            bind_tensor(arena, &format!("{attn}.{name}"), FP32, shape)
        };
        Ok(Self {
            spec: *spec,
            in_proj_qkv: linear("in_proj_qkv", 3 * inner, spec.hidden_size)?,
            in_proj_bfg_a: fp16_linear("in_proj_bfg_a", spec.bfg_width(), spec.hidden_size)?,
            f_b: fp16_linear("f_b_proj", inner, GATE_RANK as i32)?,
            g_b: fp16_linear("g_b_proj", inner, GATE_RANK as i32)?,
            o_proj: linear("o_proj", spec.hidden_size, inner)?,
            qkv_conv_weight: fp16(
                "qkv_conv1d.weight",
                &[i64::from(3 * inner), i64::from(spec.conv_width)],
            )?,
            o_norm_weight: fp16("o_norm.weight", &[i64::from(spec.head_dim)])?,
            a_log: fp32("A_log", &[i64::from(spec.num_heads)])?,
            dt_bias: fp32("dt_bias", &[i64::from(inner)])?,
        })
    }

    /// `out = o_proj(gated_rms_norm(delta_rule(...)))` for `x`, `out` of `[num_tokens, hidden]`
    /// FP16. Advances the convolution history and the delta-rule matrices of the batch's slots. A
    /// rank of a wider stage computes its partial sum; the reduction is the caller's.
    pub fn forward(
        &self,
        exec: &Glm5Exec,
        scratch: &Glm5KdaScratch,
        state: &Glm5KdaState,
        batch: &Glm5KdaBatch,
        x: DevicePtr,
        out: DeviceMutPtr,
    ) -> Result<()> {
        let Glm5Exec {
            sess,
            workspace,
            stream,
        } = *exec;
        let num_tokens = batch.num_tokens;
        if num_tokens > scratch.max_tokens {
            bail!(
                "{num_tokens} tokens exceed the KDA scratch of {}",
                scratch.max_tokens
            );
        }
        self.project(sess, scratch, x, num_tokens, workspace, stream)?;
        self.convolve(sess, scratch, state, batch, stream)?;
        self.recur(scratch, state, batch, stream)?;
        self.project_gate(sess, scratch, num_tokens, workspace, stream)?;
        let spec = &self.spec;
        ops_ssm::kda_gated_rmsnorm(
            scratch.recurrent.ptr(),
            scratch.gate.ptr(),
            self.o_norm_weight,
            scratch.normed.mut_ptr(),
            num_tokens * spec.num_heads,
            spec.rms_eps,
            stream,
        )?;
        self.o_proj.forward_rows(
            sess,
            scratch.normed.as_ptr(),
            out.as_mut_ptr(),
            num_tokens,
            workspace.ptr().as_mut_ptr(),
            workspace.bytes(),
            row_invariant(num_tokens),
            stream,
        )
    }

    /// q|k|v, the beta logits and the low-rank branches of both gates from the layer input, and the
    /// decay gate's projection.
    fn project(
        &self,
        sess: &Session,
        scratch: &Glm5KdaScratch,
        x: DevicePtr,
        num_tokens: i32,
        workspace: &Glm5Workspace,
        stream: OnecatStream,
    ) -> Result<()> {
        let spec = &self.spec;
        self.in_proj_qkv.forward_rows(
            sess,
            x.as_ptr(),
            scratch.qkv.as_mut_ptr(),
            num_tokens,
            workspace.ptr().as_mut_ptr(),
            workspace.bytes(),
            row_invariant(num_tokens),
            stream,
        )?;
        self.in_proj_bfg_a.forward_rows(
            sess,
            x.as_ptr(),
            scratch.bfg.as_mut_ptr(),
            num_tokens,
            workspace.ptr().as_mut_ptr(),
            workspace.bytes(),
            row_invariant(num_tokens),
            stream,
        )?;
        // The two low-rank branches feed GEMMs, so they need contiguous rows.
        for (branch, column) in [
            (&scratch.f_a, spec.num_heads),
            (&scratch.g_a, spec.num_heads + GATE_RANK as i32),
        ] {
            ops_tensor::tensor_slice_copy_fp16(
                &OnecatSliceCopyDesc {
                    src: scratch.bfg.as_ptr(),
                    dst: branch.as_mut_ptr(),
                    num_rows: num_tokens,
                    copy_cols: GATE_RANK as i32,
                    src_stride: spec.bfg_width(),
                    src_col_off: column,
                    dst_stride: GATE_RANK as i32,
                    dst_col_off: 0,
                },
                stream,
            )?;
        }
        self.f_b.forward_rows(
            sess,
            scratch.f_a.as_ptr(),
            scratch.g_raw.as_mut_ptr(),
            num_tokens,
            workspace.ptr().as_mut_ptr(),
            workspace.bytes(),
            row_invariant(num_tokens),
            stream,
        )
    }

    /// The output gate, which only the gated norm after the delta rule reads: computed after it so
    /// its buffer shares memory with what the delta rule needed (`glm_scratch_steps.rs`).
    fn project_gate(
        &self,
        sess: &Session,
        scratch: &Glm5KdaScratch,
        num_tokens: i32,
        workspace: &Glm5Workspace,
        stream: OnecatStream,
    ) -> Result<()> {
        self.g_b.forward_rows(
            sess,
            scratch.g_a.as_ptr(),
            scratch.gate.as_mut_ptr(),
            num_tokens,
            workspace.ptr().as_mut_ptr(),
            workspace.bytes(),
            row_invariant(num_tokens),
            stream,
        )
    }

    /// Applies the tokens the last verify accepted to the state of the batch's slots: the step
    /// before one that is no verify (`batch` without tokens, with the replay rows).
    pub fn flush_replay(
        &self,
        sess: &Session,
        scratch: &Glm5KdaScratch,
        state: &Glm5KdaState,
        batch: &Glm5KdaBatch,
        stream: OnecatStream,
    ) -> Result<()> {
        if batch.num_tokens != 0 || batch.replay.is_none() {
            bail!("a KDA replay flush takes replay rows and no tokens");
        }
        self.convolve(sess, scratch, state, batch, stream)?;
        self.recur(scratch, state, batch, stream)
    }

    /// The recording buffers and rows of a verify step, `None` for a plain step.
    fn replay<'a>(
        state: &'a Glm5KdaState,
        batch: &Glm5KdaBatch,
    ) -> Result<Option<(&'a KdaReplayLayer, KdaReplayRows)>> {
        match (batch.replay, &state.replay) {
            (None, _) => Ok(None),
            (Some(rows), Some(layer)) => {
                if i64::from(batch.num_tokens) != i64::from(batch.num_seqs) * i64::from(rows.tokens)
                {
                    bail!(
                        "a KDA step of {} tokens over {} sequences does not match the {} tokens \
                         per sequence its replay rows were made for",
                        batch.num_tokens,
                        batch.num_seqs,
                        rows.tokens
                    );
                }
                Ok(Some((layer, rows)))
            }
            (Some(_), None) => bail!("a KDA verify step on a layer without replay buffers"),
        }
    }

    /// Causal convolution (`conv_width` wide) with SiLU over all of q|k|v, continuing from the slot's history.
    fn convolve(
        &self,
        sess: &Session,
        scratch: &Glm5KdaScratch,
        state: &Glm5KdaState,
        batch: &Glm5KdaBatch,
        stream: OnecatStream,
    ) -> Result<()> {
        let spec = &self.spec;
        let replay = Self::replay(state, batch)?;
        ops_ssm::sconv_forward(
            sess,
            &OnecatSconvStepDesc {
                input: scratch.qkv.as_ptr(),
                weight: self.qkv_conv_weight.as_ptr(),
                conv_state: state.conv.as_mut_ptr(),
                state_slots: batch.state_slots.as_ptr().cast(),
                query_start_loc: batch.query_start_loc.as_ptr().cast(),
                output: scratch.qkv_conv.as_mut_ptr(),
                replay_inputs: replay
                    .map_or(std::ptr::null_mut(), |(layer, _)| layer.conv.as_mut_ptr()),
                replay_lens: replay.map_or(std::ptr::null(), |(_, rows)| rows.lens.as_ptr().cast()),
                num_seqs: batch.num_seqs,
                num_tokens: batch.num_tokens,
                channels: 3 * spec.inner(),
                kernel_size: spec.conv_width,
                replay_capacity: replay.map_or(0, |(layer, _)| layer.capacity),
                apply_silu: true,
                ..Default::default()
            },
            stream,
        )
    }

    /// The delta rule over the step, with the kernel `KdaRecurrence::for_step` names. An error of
    /// the chunk kernel (workspace, gate floor) is the step's error: the recurrent kernel is not a
    /// stand-in for it.
    fn recur(
        &self,
        scratch: &Glm5KdaScratch,
        state: &Glm5KdaState,
        batch: &Glm5KdaBatch,
        stream: OnecatStream,
    ) -> Result<()> {
        match KdaRecurrence::for_step(batch, ops_ssm::kda_chunk_prefill_available()) {
            KdaRecurrence::Recurrent => self.recur_recurrent(scratch, state, batch, 0, stream),
            KdaRecurrence::Chunked => self.recur_chunked(scratch, state, batch, stream),
            KdaRecurrence::ChunkedThenRecurrent => {
                self.recur_chunked(scratch, state, batch, stream)?;
                self.recur_recurrent(scratch, state, batch, ops_ssm::KDA_CHUNK_TOKENS, stream)
            }
        }
    }

    /// The chunk kernel: the full chunks of 64 tokens of every long enough sequence on the tensor
    /// cores, continuing from the slot's state and leaving it as the recurrent kernel would.
    fn recur_chunked(
        &self,
        scratch: &Glm5KdaScratch,
        state: &Glm5KdaState,
        batch: &Glm5KdaBatch,
        stream: OnecatStream,
    ) -> Result<()> {
        let spec = &self.spec;
        ops_ssm::kda_chunk_prefill_forward(
            &OnecatKdaChunkDesc {
                qkv: scratch.qkv_conv.as_ptr(),
                g_raw: scratch.g_raw.as_ptr(),
                beta_raw: scratch.bfg.as_ptr(),
                a_log: self.a_log.as_ptr(),
                dt_bias: self.dt_bias.as_ptr(),
                ssm_state: state.ssm.as_mut_ptr(),
                state_slots: batch.state_slots.as_ptr().cast(),
                query_start_loc: batch.query_start_loc.as_ptr().cast(),
                output: scratch.recurrent.as_mut_ptr(),
                workspace: scratch.chunk.as_mut_ptr(),
                workspace_bytes: scratch.chunk.len(),
                num_seqs: batch.num_seqs,
                num_tokens: batch.num_tokens,
                num_heads: spec.num_heads,
                head_dim: spec.head_dim,
                qkv_row_stride: 3 * spec.inner(),
                beta_row_stride: spec.bfg_width(),
                // The plan gives the workspace the hole its scratch has during the delta rule;
                // the window is what that holds.
                window_chunks: ops_ssm::kda_chunk_window_chunks(
                    scratch.chunk.len(),
                    spec.num_heads,
                ),
                num_chunk_seqs: batch.chunks.seqs,
                num_chunks: batch.chunks.chunks,
                lower_bound: spec.gate_lower_bound,
                scale: (spec.head_dim as f32).powf(-0.5),
            },
            stream,
        )
    }

    /// The recurrent kernel: it takes any number of tokens per sequence. A verify step records its
    /// inputs and replays the previous verify's accepted tokens
    /// (`ops_ssm::kda_recurrent_forward`). `chunk_tokens` is 0 for every token of the step, or
    /// `ops_ssm::KDA_CHUNK_TOKENS` after the chunk kernel, for the tokens that kernel left.
    fn recur_recurrent(
        &self,
        scratch: &Glm5KdaScratch,
        state: &Glm5KdaState,
        batch: &Glm5KdaBatch,
        chunk_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let spec = &self.spec;
        let replay = Self::replay(state, batch)?;
        ops_ssm::kda_recurrent_forward(
            &OnecatKdaRecurrentDesc {
                qkv: scratch.qkv_conv.as_ptr(),
                g_raw: scratch.g_raw.as_ptr(),
                beta_raw: scratch.bfg.as_ptr(),
                a_log: self.a_log.as_ptr(),
                dt_bias: self.dt_bias.as_ptr(),
                ssm_state: state.ssm.as_mut_ptr(),
                state_slots: batch.state_slots.as_ptr().cast(),
                query_start_loc: batch.query_start_loc.as_ptr().cast(),
                output: scratch.recurrent.as_mut_ptr(),
                replay_inputs: replay.map_or(std::ptr::null_mut(), |(layer, _)| {
                    layer.recurrent.as_mut_ptr()
                }),
                replay_lens: replay.map_or(std::ptr::null(), |(_, rows)| rows.lens.as_ptr().cast()),
                replay_sides: replay
                    .map_or(std::ptr::null(), |(_, rows)| rows.sides.as_ptr().cast()),
                num_seqs: batch.num_seqs,
                num_tokens: batch.num_tokens,
                num_heads: spec.num_heads,
                head_dim: spec.head_dim,
                qkv_row_stride: 3 * spec.inner(),
                beta_row_stride: spec.bfg_width(),
                replay_capacity: replay.map_or(0, |(layer, _)| layer.capacity),
                chunk_tokens,
                lower_bound: spec.gate_lower_bound,
                scale: (spec.head_dim as f32).powf(-0.5),
            },
            stream,
        )
    }
}
