// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen4-MoE rank entry points for the target layer loop (step pointer resolution).

use anyhow::Result;
use onecat_ops::{Comm, DevicePtr, OnecatStream, Session};

use super::Qwen4MoeRank;
use super::types::TargetStepPtrs;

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
        let ptrs = self.resolve_target_step_ptrs(use_ver_slab, out_state_slots)?;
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
                rope_positions: if self.has_rope_pos_delta {
                    df.ver_slot_ptr(12)
                } else {
                    df.ver_slot_ptr(1)
                },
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
