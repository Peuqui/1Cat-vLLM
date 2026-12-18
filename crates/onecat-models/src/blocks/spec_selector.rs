// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Reusable Low-Rank Bilinear Speculative Candidate Path Selector
// (`blocks/spec_selector`, safe Rust, zero `unsafe`, CUDA-Graph-capturable).
//
// Shared across `qwen4_moe` (Flash-Next / Qwen4-35B DFlash2) and `blocks/dflash2`
// (`Qwen3.8-27B-DFlash2`). Loads optional `dflash2.candidate_selector.*` weights
// directly from existing `.1cw` packs with zero repacking, and degrades cleanly to
// `None` on legacy packs that omit the selector codebooks.

use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::spec as ops_spec;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatSpecSelectorDesc, OnecatStream,
    Session,
};
use onecat_weights::WeightArena;
use tracing::info;

use crate::LinearWeight;

use super::{UnifiedLmHead, require_comm};

/// Canonical DFlash2 candidate selector lattice width (`selector_top_k`).
pub const DEFAULT_SELECTOR_TOP_K: usize = 16;

/// Pre-allocated GPU state for DFlash2 low-rank bilinear candidate path selection:
///   `Score[b, l, p, c] = U[b, l, c] + <P(pred[b, l, p]) * (W_h h[b, l]), S(cand[b, l, c])>`.
pub struct SpecCandidateSelector {
    pub rank_dim: i32,
    pub top_k: i32,
    pub vocab_size: i32,
    pub vocab_start: i32,
    pub rows_per_rank: i32,
    pub sharded: bool,
    pub tp_size: usize,
    pub max_batch: usize,
    pub max_steps: usize,

    hidden_proj: LinearWeight,
    pred_table: DevicePtr,
    succ_table: DevicePtr,

    d_local_vals: DeviceBuffer,
    d_local_ids: DeviceBuffer,
    d_packed_local: DeviceBuffer,
    d_packed_gather: DeviceBuffer,
    d_global_vals: DeviceBuffer,
    d_global_ids: DeviceBuffer,
    d_hidden_proj: DeviceBuffer,
    d_lookup: DeviceBuffer,
    d_scores: DeviceBuffer,
}

impl SpecCandidateSelector {
    /// Optionally loads `dflash2.candidate_selector.{hidden_projection,predecessor_codebook,
    /// successor_codebook}` from `arena`. Returns `Ok(None)` when any tensor is absent so
    /// legacy DFlash2 packs continue working unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn try_load(
        sess: &Session,
        arena: &WeightArena,
        rank: usize,
        tp_size: usize,
        vocab_size: i32,
        hidden_size: i32,
        max_batch: usize,
        max_steps: usize,
        top_k: usize,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        let Some((hp_meta, _)) =
            arena.get_opt("dflash2.candidate_selector.hidden_projection.weight")
        else {
            return Ok(None);
        };
        let Some((pred_meta, pred_ptr)) =
            arena.get_opt("dflash2.candidate_selector.predecessor_codebook")
        else {
            return Ok(None);
        };
        let Some((succ_meta, succ_ptr)) =
            arena.get_opt("dflash2.candidate_selector.successor_codebook")
        else {
            return Ok(None);
        };
        if hp_meta.shape.len() != 2 || pred_meta.shape.len() != 2 || succ_meta.shape.len() != 2 {
            return Ok(None);
        }
        let rank_dim = hp_meta.shape[0] as i32;
        let hp_k = hp_meta.shape[1] as i32;
        let rows_per_rank = pred_meta.shape[0] as i32;
        if hp_k != hidden_size
            || rank_dim <= 0
            || (rank_dim % 8) != 0
            || pred_meta.shape[1] as i32 != rank_dim
            || succ_meta.shape != pred_meta.shape
            || rows_per_rank <= 0
        {
            return Ok(None);
        }
        let top_k_usize = top_k.clamp(1, 32);
        let top_k_i32 = top_k_usize as i32;
        if tp_size * top_k_usize > 256 || vocab_size < top_k_i32 {
            return Ok(None);
        }
        let hidden_proj =
            LinearWeight::resolve(arena, "dflash2.candidate_selector.hidden_projection")?;
        let sharded = tp_size > 1 && rows_per_rank < vocab_size;
        let vocab_start = if sharded {
            (rank as i32) * rows_per_rank
        } else {
            0
        };

        let max_b = max_batch.max(1);
        let max_k = max_steps.max(1);
        let max_rows = max_b * max_k;
        let d_local_vals = sess.alloc_zeroed(max_rows * top_k_usize * 4, stream)?;
        let d_local_ids = sess.alloc_zeroed(max_rows * top_k_usize * 4, stream)?;
        let (d_packed_local, d_packed_gather, d_global_vals, d_global_ids) = if tp_size > 1 {
            (
                sess.alloc_zeroed(max_rows * top_k_usize * 8, stream)?,
                sess.alloc_zeroed(tp_size * max_rows * top_k_usize * 8, stream)?,
                sess.alloc_zeroed(max_rows * top_k_usize * 4, stream)?,
                sess.alloc_zeroed(max_rows * top_k_usize * 4, stream)?,
            )
        } else {
            (
                sess.alloc_buffer(0)?,
                sess.alloc_buffer(0)?,
                sess.alloc_buffer(0)?,
                sess.alloc_buffer(0)?,
            )
        };
        let d_hidden_proj = sess.alloc_buffer(max_rows * (rank_dim as usize) * 2)?;
        let rows_per_b_max = max_k * top_k_usize + 1 + max_k.saturating_sub(1) * top_k_usize;
        let d_lookup = if sharded {
            sess.alloc_buffer(max_b * rows_per_b_max * (rank_dim as usize) * 2)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_scores = sess.alloc_buffer(max_rows * top_k_usize * top_k_usize * 4)?;

        if rank == 0 {
            info!(
                selector_rank = rank_dim,
                selector_top_k = top_k_i32,
                rows_per_rank,
                sharded,
                "enabled DFlash2 low-rank bilinear CandidateSelector (full-vocab top-K)"
            );
        }

        Ok(Some(Self {
            rank_dim,
            top_k: top_k_i32,
            vocab_size,
            vocab_start,
            rows_per_rank,
            sharded,
            tp_size,
            max_batch: max_b,
            max_steps: max_k,
            hidden_proj,
            pred_table: DevicePtr::from_raw(pred_ptr),
            succ_table: DevicePtr::from_raw(succ_ptr),
            d_local_vals,
            d_local_ids,
            d_packed_local,
            d_packed_gather,
            d_global_vals,
            d_global_ids,
            d_hidden_proj,
            d_lookup,
            d_scores,
        }))
    }

    /// Runs full-vocabulary Top-K unary projection + TP merge + low-rank bilinear
    /// `CandidateSelector` edge scoring + greedy sequential path walk into `out_draft_ids`.
    /// 100% CUDA-Graph-capturable (zero host sync, zero dynamic allocation).
    #[allow(clippy::too_many_arguments)]
    pub fn select_greedy(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        lm_head: &UnifiedLmHead,
        mask_hidden: DevicePtr,
        anchor_ids: DevicePtr,
        anchor_stride: i32,
        eff_b: usize,
        active_k: usize,
        out_draft_ids: DeviceMutPtr,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if eff_b == 0 || active_k == 0 {
            return Ok(());
        }
        if eff_b > self.max_batch || active_k > self.max_steps {
            bail!(
                "SpecCandidateSelector batch/steps ({eff_b}x{active_k}) exceed capacity ({}x{})",
                self.max_batch,
                self.max_steps
            );
        }
        let total_rows = eff_b * active_k;
        let top_k = self.top_k as usize;
        if !lm_head.vocab_owned() {
            bail!("SpecCandidateSelector requires vocab-owned (sharded or TP1) LM head");
        }

        // 1. Local full-vocabulary Top-K unary logits.
        lm_head.topk_rows(
            sess,
            mask_hidden,
            total_rows,
            self.top_k,
            DeviceMutPtr::from_buf(&self.d_local_vals),
            DeviceMutPtr::from_buf(&self.d_local_ids),
            ws_ptr,
            ws_bytes,
            stream,
        )?;

        // 2. TP Top-K AllGather (1 packed u64 collective) + deterministic Top-K merge.
        let (cand_vals_ptr, cand_ids_ptr) = if lm_head.is_sharded() && self.tp_size > 1 {
            let comm_ref = require_comm(comm, "SpecCandidateSelector top-K all_gather")?;
            let pair_count = total_rows * top_k;
            ops_spec::spec_topk_pack_pairs_u64(
                DevicePtr::from_buf(&self.d_local_vals),
                DevicePtr::from_buf(&self.d_local_ids),
                DeviceMutPtr::from_buf(&self.d_packed_local),
                pair_count as i32,
                stream,
            )?;
            ops_comm::all_gather(
                comm_ref,
                DevicePtr::from_buf(&self.d_packed_local),
                DeviceMutPtr::from_buf(&self.d_packed_gather),
                pair_count * 2,
                OnecatDtype::ONECAT_DTYPE_INT32,
                stream,
            )?;
            ops_spec::spec_topk_merge_packed_u64(
                DevicePtr::from_buf(&self.d_packed_gather),
                DeviceMutPtr::from_buf(&self.d_global_vals),
                DeviceMutPtr::from_buf(&self.d_global_ids),
                self.tp_size as i32,
                total_rows as i32,
                self.top_k,
                stream,
            )?;
            (
                DevicePtr::from_buf(&self.d_global_vals),
                DevicePtr::from_buf(&self.d_global_ids),
            )
        } else {
            (
                DevicePtr::from_buf(&self.d_local_vals),
                DevicePtr::from_buf(&self.d_local_ids),
            )
        };

        // 3. Project draft mask hidden states: `[eff_b * active_k, H] -> [eff_b * active_k, rank]`.
        self.hidden_proj.forward(
            sess,
            mask_hidden.as_ptr(),
            self.d_hidden_proj.as_mut_ptr(),
            total_rows as i32,
            ws_ptr.as_mut_ptr(),
            ws_bytes,
            stream,
        )?;

        // 4. Sharded codebook lookup + single TP AllReduce (when codebooks are vocab-sharded).
        let mut desc = OnecatSpecSelectorDesc {
            hidden_proj: self.d_hidden_proj.as_ptr(),
            unary_logits: cand_vals_ptr.as_typed_ptr::<f32>(),
            lookup_reduced: ptr::null(),
            pred_table: self.pred_table.as_ptr(),
            succ_table: self.succ_table.as_ptr(),
            candidate_ids: cand_ids_ptr.as_typed_ptr::<i32>(),
            anchor_ids: anchor_ids.as_typed_ptr::<i32>(),
            out_lookup: self.d_lookup.as_mut_ptr(),
            out_scores: DeviceMutPtr::from_buf(&self.d_scores).as_typed_mut_ptr::<f32>(),
            out_draft_ids: out_draft_ids.as_typed_mut_ptr::<i32>(),
            batch_size: eff_b as i32,
            steps: active_k as i32,
            top_k: self.top_k,
            rank_dim: self.rank_dim,
            vocab_size: self.vocab_size,
            vocab_start: self.vocab_start,
            rows_per_rank: self.rows_per_rank,
            anchor_stride,
        };
        if self.sharded {
            let comm_ref = require_comm(comm, "SpecCandidateSelector codebook all_reduce")?;
            ops_spec::spec_selector_lookup_sharded(&desc, stream)?;
            let rows_per_b = active_k * top_k + 1 + active_k.saturating_sub(1) * top_k;
            let elem_count = eff_b * rows_per_b * (self.rank_dim as usize);
            ops_comm::all_reduce(
                comm_ref,
                DevicePtr::from_buf(&self.d_lookup),
                DeviceMutPtr::from_buf(&self.d_lookup),
                elem_count,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
            desc.lookup_reduced = self.d_lookup.as_ptr();
        }

        // 5. Score bilinear transition lattice & run greedy path walk into `out_draft_ids`.
        ops_spec::spec_selector_score_and_walk_greedy(&desc, stream)
    }
}
