// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — Shared DFlash2 draft forward: round-wide values, embedding and head stages.

use anyhow::{Result, bail};
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatKvCodec, OnecatSpecRmsNormResDesc,
    OnecatStream, P2pLlHandle, Session,
};

use crate::blocks::UnifiedLmHead;

use super::forward::{DFLASH2_G4_LONG_CTX_THRESHOLD, spec_paged_gqa_takes};
use super::{DFlash2DraftHeadMode, SharedDFlash2Engine, StepRope};

/// Values one draft forward shares between the embedding, every layer and the head.
pub(super) struct DraftPass<'a> {
    pub(super) sess: &'a Session,
    pub(super) comm: Option<&'a Comm>,
    pub(super) d_block_table: &'a DeviceBuffer,
    pub(super) ws_ptr: DeviceMutPtr,
    pub(super) ws_bytes: usize,
    pub(super) num_seqs: i32,
    pub(super) num_tokens: i32,
    /// Query rows per sequence (`active_k + 1`).
    pub(super) k1: usize,
    pub(super) max_kv_len: i32,
    pub(super) max_blocks_per_seq: i32,
    pub(super) p2p_ll: Option<&'a P2pLlHandle>,
    pub(super) can_fused_df_ar: bool,
    pub(super) use_spec_paged_gqa: bool,
    /// The cos/sin rows of the round's positions, as the layers read them.
    pub(super) rope: StepRope,
    pub(super) stream: OnecatStream,
}

impl SharedDFlash2Engine {
    /// Rejects a round shape the engine was not sized for.
    fn check_round_shape(&self, eff_b: usize, active_k: usize) -> Result<()> {
        let sh = &self.shared;
        if eff_b == 0 || eff_b > sh.max_batch {
            bail!(
                "DFlash2 forward_draft: eff_b {eff_b} out of 1..={}",
                sh.max_batch
            );
        }
        if active_k == 0 || active_k > sh.steps {
            bail!(
                "DFlash2 forward_draft: active_k {active_k} out of 1..={}",
                sh.steps
            );
        }
        Ok(())
    }

    /// Validates the round shape and derives the values every stage of the forward shares.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft_pass<'a>(
        &self,
        sess: &'a Session,
        comm: Option<&'a Comm>,
        p2p_ll: Option<&'a P2pLlHandle>,
        d_block_table: &'a DeviceBuffer,
        d_workspace: &DeviceBuffer,
        eff_b: usize,
        active_k: usize,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<DraftPass<'a>> {
        self.check_round_shape(eff_b, active_k)?;
        let sh = &self.shared;
        let k1 = active_k + 1;
        let num_seqs = eff_b as i32;
        let num_tokens = (eff_b * k1) as i32;
        let h = sh.hidden_size;
        let can_fused_df_ar = sh.host.tp_size == 4
            && h == 2048
            && (8 % k1) == 0
            && sh.conv_taps == 2
            && sh.conv_group_size == 16
            && (num_tokens % 8) == 0
            && p2p_ll.is_some();
        let effective_ctx_len = if sh.sliding_window > 0 {
            max_kv_len.min(sh.sliding_window + k1 as i32)
        } else {
            max_kv_len
        };
        let prefer_g4_long_ctx = num_seqs <= 2 && effective_ctx_len > DFLASH2_G4_LONG_CTX_THRESHOLD;
        let use_spec_paged_gqa = sh.kv_codec == OnecatKvCodec::ONECAT_KV_FP16
            && spec_paged_gqa_takes(
                num_seqs,
                k1,
                sh.head_dim,
                sh.local_q_heads,
                sh.local_kv_heads,
            )
            && !prefer_g4_long_ctx;
        Ok(DraftPass {
            sess,
            comm,
            d_block_table,
            ws_ptr: DeviceMutPtr::from_buf(d_workspace),
            ws_bytes: d_workspace.len(),
            num_seqs,
            num_tokens,
            k1,
            max_kv_len,
            max_blocks_per_seq,
            p2p_ll,
            can_fused_df_ar,
            use_spec_paged_gqa,
            rope: sh
                .rope
                .step(self.df_slot_ptr(1), self.d_draft_rope_rows.as_ref())?,
            stream,
        })
    }

    /// Embeds the query block `[anchor, mask_1..mask_{active_k}]` -> FP32 residual + layer 0 norm,
    /// and computes the cos/sin rows of its positions where the engine keeps no table of them.
    pub(super) fn draft_embed(&self, p: &DraftPass<'_>, embed_tokens: DevicePtr) -> Result<()> {
        let sh = &self.shared;
        let h = sh.hidden_size;
        sh.rope.fill_step(
            self.df_slot_ptr(1),
            p.num_tokens,
            self.d_draft_rope_rows.as_ref(),
            p.stream,
        )?;
        ops_tensor::embedding_lookup_fp16(
            self.df_slot_ptr(0),
            embed_tokens,
            DeviceMutPtr::from_buf(&self.d_draft_embed_fp16),
            p.num_tokens,
            h,
            sh.host.vocab_size,
            p.stream,
        )?;
        ops_spec::spec_rmsnorm_f32_res(
            &OnecatSpecRmsNormResDesc {
                x: self.d_draft_embed_fp16.as_ptr(),
                residual_f32: self.d_draft_residual.as_mut_ptr(),
                weight: sh.layers[0].input_layernorm.as_ptr(),
                out: self.d_draft_hidden.as_mut_ptr(),
                num_tokens: p.num_tokens,
                hidden_size: h,
                eps: sh.host.rms_eps,
                residual_scale: 1.0,
                has_residual: false,
            },
            p.stream,
        )
    }

    /// The outputs of the mask rows `[1..=active_k]` of every sequence, `[eff_b * active_k, hidden]`.
    /// When `eff_b == 1`, rows `[1..=active_k]` are already contiguous at offset +1 row.
    pub(super) fn draft_mask_rows(&self, p: &DraftPass<'_>) -> Result<DevicePtr> {
        let h = self.shared.hidden_size;
        let eff_b = p.num_seqs as usize;
        let active_k = p.k1 - 1;
        if eff_b == 1 {
            return Ok(DevicePtr::from_buf_offset(
                &self.d_draft_hidden,
                (h as usize) * 2,
            ));
        }
        let row_ids_ptr = DevicePtr::from_buf_offset(
            &self.d_draft_mask_row_ids,
            active_k * self.draft_mask_stride * 4,
        );
        ops_tensor::qpn_gather_rows_fp16(
            DevicePtr::from_buf(&self.d_draft_hidden),
            row_ids_ptr,
            DeviceMutPtr::from_buf(&self.d_draft_mask_hidden),
            (eff_b * active_k) as i32,
            h,
            p.stream,
        )?;
        Ok(DevicePtr::from_buf(&self.d_draft_mask_hidden))
    }

    /// Draft LM head + greedy argmax over the rows of `draft_mask_rows`.
    pub(super) fn draft_head(
        &self,
        p: &DraftPass<'_>,
        lm_head: &UnifiedLmHead,
        mask_hidden_ptr: DevicePtr,
    ) -> Result<()> {
        let sh = &self.shared;
        let &DraftPass {
            sess,
            comm,
            ws_ptr,
            ws_bytes,
            num_seqs,
            k1,
            stream,
            ..
        } = p;
        let eff_b = num_seqs as usize;
        let active_k = k1 - 1;
        let num_draft_rows = (eff_b * active_k) as i32;

        let out_draft_ptr = DeviceMutPtr::from_buf(&self.d_draft_out_ids);
        if let Some(ref selector) = self.candidate_selector
            && lm_head.vocab_owned()
        {
            return selector.select_greedy(
                sess,
                comm,
                lm_head,
                mask_hidden_ptr,
                self.df_slot_ptr(0),
                k1 as i32,
                eff_b,
                active_k,
                out_draft_ptr,
                ws_ptr,
                ws_bytes,
                stream,
            );
        }
        match sh.host.draft_head_mode {
            DFlash2DraftHeadMode::QpnOrCertify => {
                lm_head.run_qpn_draft_argmax(
                    sess,
                    comm,
                    mask_hidden_ptr,
                    num_draft_rows,
                    out_draft_ptr,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
            }
            DFlash2DraftHeadMode::HotNvfp4OrFp16 => {
                lm_head.run_hot_nvfp4_draft_and_local_argmax(
                    sess,
                    mask_hidden_ptr,
                    num_draft_rows,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                lm_head.finish_hot_nvfp4_draft_argmax(
                    comm,
                    num_draft_rows,
                    out_draft_ptr,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// The drafts the head picks from given mask rows (`[steps, hidden]` FP16 bits) of one sequence
    /// after `anchor`, without the layers before it.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_head_over(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        lm_head: &UnifiedLmHead,
        d_block_table: &DeviceBuffer,
        d_workspace: &DeviceBuffer,
        anchor: i32,
        mask_hidden: &[u16],
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        let hidden = self.shared.hidden_size as usize;
        let steps = mask_hidden.len() / hidden;
        onecat_ops::mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf_offset(&self.d_draft_hidden, hidden * 2),
            mask_hidden,
            stream,
        )?;
        self.d_df_meta_slab
            .copy_from_host_slice(&[anchor], stream)?;
        let pass = self.draft_pass(
            sess,
            comm,
            None,
            d_block_table,
            d_workspace,
            1,
            steps,
            0,
            0,
            stream,
        )?;
        let mask_rows = self.draft_mask_rows(&pass)?;
        self.draft_head(&pass, lm_head, mask_rows)?;
        let mut drafts = vec![0i32; steps];
        self.d_draft_out_ids
            .copy_to_host_slice(&mut drafts, stream)?;
        onecat_ops::mem::stream_sync(stream)?;
        Ok(drafts)
    }
}
