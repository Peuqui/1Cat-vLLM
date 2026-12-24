// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Qwen4-MoE target layer loop orchestrator (safe Rust).

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_hc;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatRmsNormDesc, OnecatStream, P2pLlHandle, Session,
};

use crate::blocks::{LayerCancelPacer, StepCancelContext};

use super::Qwen4MoeRank;
use super::layer_pass::LayerFlow;
use super::shared::Qwen4ExecView;
use super::types::TargetStepPtrs;

impl Qwen4ExecView<'_> {
    /// Runs Qwen4 layers `[layer_start..layer_end)` with explicit step pointers and caller-owned
    /// `p2p_ll` handle, leaving final single-stream hidden states in `self.scratch.d_hidden`.
    /// Returns `Ok(false)` when cooperatively aborted via `cancel`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_target_layers_range_with_ptrs(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        p2p_ll: Option<&P2pLlHandle>,
        ptrs: &TargetStepPtrs,
        layer_start: usize,
        layer_end: usize,
        do_embed: bool,
        do_final_hc: bool,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let mut pacer = LayerCancelPacer::new(cancel, num_tokens);
        let ctx = self.begin_layer_pass(
            sess,
            comm,
            p2p_ll,
            ptrs,
            layer_start,
            layer_end,
            do_embed,
            do_final_hc,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            stream,
        )?;
        let mut flow = LayerFlow::default();
        for i in layer_start..layer_end {
            if pacer.before_layer(i - layer_start)? {
                self.settle_pending_ple_wait(stream)?;
                return Ok(false);
            }
            self.run_layer(&ctx, &mut flow, i, &mut || Ok(()))?;
            pacer.after_layer(i - layer_start, stream)?;
        }
        if pacer.check_before_head(layer_end.saturating_sub(layer_start)) {
            self.settle_pending_ple_wait(stream)?;
            return Ok(false);
        }
        self.finish_layer_pass(&ctx, &flow)?;
        Ok(true)
    }

    /// An aborted pass may leave the PLE embedding copy it queued unconsumed (layer 1 waits for it);
    /// the stream waits for it here so the next pass does not overwrite a buffer still being filled.
    pub(super) fn settle_pending_ple_wait(&self, stream: OnecatStream) -> Result<()> {
        if let Some(ple_scratch) = self.ple_scratch
            && ple_scratch.pending_async_wait.replace(false)
        {
            ops_mem::stream_wait_event(stream, &ple_scratch.h2d_done)?;
        }
        Ok(())
    }

    pub(super) fn run_target_embedding(
        &self,
        comm: Option<&Comm>,
        token_ids_ptr: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let sh = self.shared;
        let sc = self.scratch;
        if sh.use_hc {
            sh.vocab_embed.lookup_with_scratch(
                comm,
                token_ids_ptr,
                DeviceMutPtr::from_buf(&sc.d_hidden),
                self.d_embed_local_ids,
                num_tokens,
                stream,
            )?;
            if let Some(vision) = self.vision {
                vision.scatter_if_pending(
                    DeviceMutPtr::from_buf(&sc.d_hidden),
                    num_tokens,
                    stream,
                )?;
            }
            // Expand [T, H] -> [T, hc_count * H] (general `embed.repeat(1, hc_count)`)
            self.expand_single_to_hyper(
                DevicePtr::from_buf(&sc.d_hidden),
                DeviceMutPtr::from_buf(&sc.d_hyper),
                DeviceMutPtr::from_buf(&sc.d_hc_normed),
                num_tokens,
                sh.hc_count,
                stream,
            )?;
        } else {
            sh.vocab_embed.lookup_with_scratch(
                comm,
                token_ids_ptr,
                DeviceMutPtr::from_buf(&sc.d_residual),
                self.d_embed_local_ids,
                num_tokens,
                stream,
            )?;
            if let Some(vision) = self.vision {
                vision.scatter_if_pending(
                    DeviceMutPtr::from_buf(&sc.d_residual),
                    num_tokens,
                    stream,
                )?;
            }
            ops_hc::rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: sc.d_residual.as_ptr(),
                    weight: sh.layers[0].input_layernorm.as_ptr(),
                    output: sc.d_hidden.as_mut_ptr(),
                    num_tokens,
                    hidden_size: sh.hidden_size,
                    eps: sh.rms_eps,
                    gemma_style: sh.gemma_rms_norm,
                    ..Default::default()
                },
                stream,
            )?;
        }
        Ok(())
    }
}

impl Qwen4MoeRank {
    /// Runs all 40 Qwen4 layers, leaving final single-stream hidden states in `self.scratch.d_hidden`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_target_layers(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        out_state_slots: DevicePtr,
        use_ver_slab: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_target_layers_range(
            sess,
            comm,
            0,
            self.shared.layers.len(),
            true,
            true,
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            out_state_slots,
            use_ver_slab,
            stream,
        )
    }

    /// Runs Qwen4 layers `[layer_start..layer_end)` with optional embedding lookup and final HC mixer.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_target_layers_range(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        layer_start: usize,
        layer_end: usize,
        do_embed: bool,
        do_final_hc: bool,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        out_state_slots: DevicePtr,
        use_ver_slab: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let mut ptrs = self.resolve_target_step_ptrs(use_ver_slab, out_state_slots)?;
        // The verify pass of an MTP round has rotary positions of its own.
        if let (false, false, Some(mtp)) = (use_ver_slab, out_state_slots.is_null(), &self.mtp) {
            ptrs.rope_positions = mtp.verify_rope_ptr(num_seqs as usize, max_q_len as usize - 1);
        }
        let p2p_ll = self.lm_head.ensure_p2p_ll_ready(comm, true)?;
        // When DFlash2/MTP graphs exist (or inside verify), keep `hc_peer` 100% GPU-self-clocked
        // (`skip_stage = false`, `write_to_d_hidden = true`) so host bank parity is never captured.
        let sp_hc_graph_safe = use_ver_slab || self.dflash2.is_some() || self.mtp.is_some();
        let _ = self
            .exec_view(sp_hc_graph_safe)
            .forward_target_layers_range_with_ptrs(
                sess,
                comm,
                p2p_ll,
                &ptrs,
                layer_start,
                layer_end,
                do_embed,
                do_final_hc,
                num_seqs,
                num_tokens,
                max_q_len,
                max_kv_len,
                max_blocks_per_seq,
                None,
                stream,
            )?;
        Ok(())
    }

    pub(super) fn resolve_target_step_ptrs(
        &self,
        use_ver_slab: bool,
        out_state_slots: DevicePtr,
    ) -> Result<TargetStepPtrs> {
        if use_ver_slab {
            let df = self.dflash2_ref()?;
            Ok(TargetStepPtrs {
                token_ids: df.ver_slot_ptr(0),
                positions: df.ver_slot_ptr(1),
                rope_positions: df.ver_slot_ptr(12),
                slot_mapping: df.ver_slot_ptr(2),
                seq_lens: df.ver_slot_ptr(3),
                seq_lens_cb: df.ver_slot_ptr(4),
                tok_to_seq: df.ver_slot_ptr(5),
                q_start: df.ver_slot_ptr(6),
                state_slots: df.ver_slot_ptr(7),
                gdn_state_slots: df.ver_slot_ptr(8),
                gdn_replay_lens: df.ver_slot_ptr(9),
                gdn_rmap: df.ver_slot_ptr(10),
                out_state_slots: if out_state_slots.is_null() {
                    DevicePtr::null()
                } else {
                    df.ver_slot_ptr(11)
                },
            })
        } else {
            let (rlen_p, rmap_p) = if let Some(ref df) = self.dflash2 {
                (df.ver_slot_ptr(9), df.ver_slot_ptr(10))
            } else if let Some(ref mtp) = self.mtp {
                (
                    DevicePtr::from_buf(&mtp.d_gdn_replay_lens),
                    DevicePtr::from_buf(&mtp.d_gdn_rmap),
                )
            } else {
                (DevicePtr::null(), DevicePtr::null())
            };
            Ok(TargetStepPtrs {
                token_ids: DevicePtr::from_buf(&self.step_io.d_token_ids),
                positions: DevicePtr::from_buf(&self.step_io.d_positions),
                rope_positions: if self.has_rope_pos_delta {
                    DevicePtr::from_buf(&self.d_rope_positions)
                } else {
                    DevicePtr::from_buf(&self.step_io.d_positions)
                },
                slot_mapping: DevicePtr::from_buf(&self.step_io.d_slot_mapping),
                seq_lens: DevicePtr::from_buf(&self.step_io.d_seq_lens),
                seq_lens_cb: DevicePtr::from_buf(&self.d_seq_lens_cblocks),
                tok_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq),
                q_start: DevicePtr::from_buf(&self.step_io.d_query_start_loc),
                state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots),
                gdn_state_slots: DevicePtr::from_buf(&self.d_gdn_state_slots),
                gdn_replay_lens: rlen_p,
                gdn_rmap: rmap_p,
                out_state_slots,
            })
        }
    }
}

/// Minimum row count owned by any rank in TP=4 SP-HC sharding (owned by rank 3).
/// Used for collective eligibility checks so all 4 ranks always enter or skip SP-HC together.
#[inline]
pub(super) fn tp4_sp_hc_min_rows(num_tokens: usize) -> usize {
    let sp_lt = num_tokens.div_ceil(4);
    num_tokens.saturating_sub(3 * sp_lt)
}

/// Rank-invariant TP=4 SP-HC geometry and scratch-buffer bounds check (shared by Qwen4-35B
/// `H=2048, LORA=256`, Flash-Next 48L `H=2560, LORA=320`, and standalone HC-MTP models).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn tp4_sp_hc_dims_eligible(
    hidden_size: i32,
    hc_count: i32,
    hc_lowrank: i32,
    hyper_dim: i32,
    mtp_needs_hyper: bool,
    num_tokens: i32,
    max_step_tokens: usize,
    (d_hidden_bytes, d_hyper_bytes, d_hc_gate_logits_bytes): (usize, usize, usize),
) -> bool {
    if hidden_size <= 0
        || (hidden_size % 8) != 0
        || hc_count != 4
        || hc_lowrank <= 0
        || hc_count.checked_mul(hidden_size) != Some(hyper_dim)
        || num_tokens < 128
    {
        return false;
    }
    let nt = num_tokens as usize;
    let sp_lt = nt.div_ceil(4);
    let h_bytes = (hidden_size as usize) * 2;
    let hyper_bytes = (hyper_dim as usize) * 2;
    4 * sp_lt <= max_step_tokens
        && sp_lt * h_bytes <= 16 * 1024 * 1024
        && 4 * sp_lt * h_bytes <= d_hidden_bytes
        && sp_lt * hyper_bytes <= d_hc_gate_logits_bytes
        && (!mtp_needs_hyper || 4 * sp_lt * hyper_bytes <= d_hyper_bytes)
        && tp4_sp_hc_min_rows(nt) >= 32
}

#[cfg(test)]
#[path = "layers_tests.rs"]
mod tests;
