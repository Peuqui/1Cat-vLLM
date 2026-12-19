// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Reusable Low-Rank Bilinear Speculative Candidate Path Selector
// (`blocks/spec_selector`, safe Rust, zero `unsafe`, CUDA-Graph-capturable).
//
// Shared across `qwen4_moe` (Flash-Next / Qwen4-35B DFlash2) and `blocks/dflash2`
// (`Qwen3.8-27B-DFlash2`, GLM-5.3-Flash). Loads the `dflash2.candidate_selector.*` weights
// directly from existing `.1cw` packs with zero repacking. A pack that carries none of them has no
// selector (`None`, logged once); a pack that carries some of them or ill-fitting ones is an error.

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

/// Canonical DFlash2 candidate selector lattice width (`selector_top_k`); the planner counts the
/// selector's buffers with the same value.
pub const DEFAULT_SELECTOR_TOP_K: usize = onecat_plan::SELECTOR_TOP_K;

const HIDDEN_PROJECTION: &str = "dflash2.candidate_selector.hidden_projection.weight";
const PREDECESSOR_CODEBOOK: &str = "dflash2.candidate_selector.predecessor_codebook";
const SUCCESSOR_CODEBOOK: &str = "dflash2.candidate_selector.successor_codebook";

/// What the selector tensors of a pack and the run say about the selector: the shapes it works on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectorLayout {
    pub rank_dim: i32,
    pub top_k: i32,
    pub rows_per_rank: i32,
    pub sharded: bool,
    pub vocab_start: i32,
}

impl SelectorLayout {
    /// The layout of the selector whose tensor shapes `shape_of` returns by name; `Ok(None)` when
    /// the pack holds none of the three tensors. A pack with only some of them, or with shapes that
    /// do not fit the model (`vocab_size`, `hidden_size`) or the run (`tp_size`, `top_k`), is an
    /// error: the drafts would silently be the plain argmax of each mask row.
    pub fn resolve(
        shape_of: impl Fn(&str) -> Option<Vec<i64>>,
        rank: usize,
        tp_size: usize,
        vocab_size: i32,
        hidden_size: i32,
        top_k: usize,
    ) -> Result<Option<Self>> {
        let names = [HIDDEN_PROJECTION, PREDECESSOR_CODEBOOK, SUCCESSOR_CODEBOOK];
        let shapes: Vec<Option<Vec<i64>>> = names.iter().map(|name| shape_of(name)).collect();
        if shapes.iter().all(Option::is_none) {
            return Ok(None);
        }
        let [Some(hp), Some(pred), Some(succ)] = &shapes[..] else {
            bail!("DFlash2 candidate selector: the pack holds only some of {names:?}");
        };
        if hp.len() != 2 || pred.len() != 2 || succ != pred {
            bail!(
                "DFlash2 candidate selector: shapes hidden_projection {hp:?}, predecessor {pred:?}, successor {succ:?}"
            );
        }
        let rank_dim = hp[0] as i32;
        let rows_per_rank = pred[0] as i32;
        if hp[1] as i32 != hidden_size
            || rank_dim <= 0
            || rank_dim % 8 != 0
            || pred[1] as i32 != rank_dim
            || rows_per_rank <= 0
            || (rows_per_rank as i64) * (tp_size as i64) < i64::from(vocab_size)
        {
            bail!(
                "DFlash2 candidate selector: hidden_projection {hp:?} and codebooks {pred:?} do not fit hidden size {hidden_size}, vocabulary {vocab_size} over TP{tp_size}"
            );
        }
        let top_k_usize = top_k.clamp(1, 32);
        if tp_size * top_k_usize > 256 || vocab_size < top_k_usize as i32 {
            bail!(
                "DFlash2 candidate selector: top-{top_k_usize} over TP{tp_size} and {vocab_size} tokens is not supported"
            );
        }
        let sharded = tp_size > 1 && rows_per_rank < vocab_size;
        Ok(Some(Self {
            rank_dim,
            top_k: top_k_usize as i32,
            rows_per_rank,
            sharded,
            vocab_start: if sharded {
                (rank as i32) * rows_per_rank
            } else {
                0
            },
        }))
    }
}

/// Bytes of the selector's device buffers for a batch of `max_batch` sequences of `max_steps`
/// drafts. `onecat-plan` counts the TP1 part (`DrafterPlan::engine_scratch_bytes`); a test in
/// `glm5` holds the two formulas side by side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectorBufferBytes {
    pub local_vals: usize,
    pub local_ids: usize,
    pub packed_local: usize,
    pub packed_gather: usize,
    pub global_vals: usize,
    pub global_ids: usize,
    pub hidden_proj: usize,
    pub lookup: usize,
    pub scores: usize,
}

impl SelectorBufferBytes {
    pub fn new(
        max_batch: usize,
        max_steps: usize,
        top_k: usize,
        rank_dim: usize,
        tp_size: usize,
        sharded: bool,
    ) -> Self {
        let max_b = max_batch.max(1);
        let max_k = max_steps.max(1);
        let rows = max_b * max_k;
        let (packed_local, packed_gather, global_vals, global_ids) = if tp_size > 1 {
            (
                rows * top_k * 8,
                tp_size * rows * top_k * 8,
                rows * top_k * 4,
                rows * top_k * 4,
            )
        } else {
            (0, 0, 0, 0)
        };
        let rows_per_b_max = max_k * top_k + 1 + max_k.saturating_sub(1) * top_k;
        Self {
            local_vals: rows * top_k * 4,
            local_ids: rows * top_k * 4,
            packed_local,
            packed_gather,
            global_vals,
            global_ids,
            hidden_proj: rows * rank_dim * 2,
            lookup: if sharded {
                max_b * rows_per_b_max * rank_dim * 2
            } else {
                0
            },
            scores: rows * top_k * top_k * 4,
        }
    }

    pub fn total(&self) -> usize {
        self.local_vals
            + self.local_ids
            + self.packed_local
            + self.packed_gather
            + self.global_vals
            + self.global_ids
            + self.hidden_proj
            + self.lookup
            + self.scores
    }
}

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
    /// Loads `dflash2.candidate_selector.{hidden_projection,predecessor_codebook,
    /// successor_codebook}` from `arena`. Returns `Ok(None)` (and logs it once) when the pack holds
    /// none of them: its drafts are then the argmax of each mask row. Whether the model's
    /// draft head can serve the selector is not asked here: any pack that carries the tensors
    /// gets the selector, for every model.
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
        let Some(layout) = SelectorLayout::resolve(
            |name| arena.get_opt(name).map(|(meta, _)| meta.shape.clone()),
            rank,
            tp_size,
            vocab_size,
            hidden_size,
            top_k,
        )?
        else {
            if rank == 0 {
                info!(
                    "the pack carries no DFlash2 candidate selector: each draft is the argmax of its own mask row"
                );
            }
            return Ok(None);
        };
        let SelectorLayout {
            rank_dim,
            top_k: top_k_i32,
            rows_per_rank,
            sharded,
            vocab_start,
        } = layout;
        let (_, pred_ptr) = arena.get(PREDECESSOR_CODEBOOK)?;
        let (_, succ_ptr) = arena.get(SUCCESSOR_CODEBOOK)?;
        let hidden_proj =
            LinearWeight::resolve(arena, "dflash2.candidate_selector.hidden_projection")?;
        let top_k_usize = top_k_i32 as usize;

        let max_b = max_batch.max(1);
        let max_k = max_steps.max(1);
        let bytes = SelectorBufferBytes::new(
            max_b,
            max_k,
            top_k_usize,
            rank_dim as usize,
            tp_size,
            sharded,
        );
        let d_local_vals = sess.alloc_zeroed(bytes.local_vals, stream)?;
        let d_local_ids = sess.alloc_zeroed(bytes.local_ids, stream)?;
        let (d_packed_local, d_packed_gather, d_global_vals, d_global_ids) = if tp_size > 1 {
            (
                sess.alloc_zeroed(bytes.packed_local, stream)?,
                sess.alloc_zeroed(bytes.packed_gather, stream)?,
                sess.alloc_zeroed(bytes.global_vals, stream)?,
                sess.alloc_zeroed(bytes.global_ids, stream)?,
            )
        } else {
            (
                sess.alloc_buffer(0)?,
                sess.alloc_buffer(0)?,
                sess.alloc_buffer(0)?,
                sess.alloc_buffer(0)?,
            )
        };
        let d_hidden_proj = sess.alloc_buffer(bytes.hidden_proj)?;
        let d_lookup = sess.alloc_buffer(bytes.lookup)?;
        let d_scores = sess.alloc_buffer(bytes.scores)?;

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

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use onecat_plan::test_env;
    use onecat_weights::WeightArena;

    use super::*;

    const VOCAB: i32 = 154_880;
    const HIDDEN: i32 = 4096;

    /// The selector tensors of the GLM-5.3-Flash drafter pack.
    fn glm_shapes() -> HashMap<&'static str, Vec<i64>> {
        HashMap::from([
            (HIDDEN_PROJECTION, vec![256, 4096]),
            (PREDECESSOR_CODEBOOK, vec![154_880, 256]),
            (SUCCESSOR_CODEBOOK, vec![154_880, 256]),
        ])
    }

    fn resolve(
        shapes: &HashMap<&'static str, Vec<i64>>,
        rank: usize,
        tp_size: usize,
    ) -> Result<Option<SelectorLayout>> {
        SelectorLayout::resolve(
            |name| shapes.get(name).cloned(),
            rank,
            tp_size,
            VOCAB,
            HIDDEN,
            DEFAULT_SELECTOR_TOP_K,
        )
    }

    #[test]
    fn a_glm_drafter_pack_with_the_selector_tensors_has_a_selector() {
        let layout = resolve(&glm_shapes(), 0, 1).unwrap().unwrap();
        assert_eq!(
            layout,
            SelectorLayout {
                rank_dim: 256,
                top_k: 16,
                rows_per_rank: VOCAB,
                sharded: false,
                vocab_start: 0,
            }
        );
    }

    #[test]
    fn a_pack_without_the_selector_tensors_has_none() {
        assert_eq!(resolve(&HashMap::new(), 0, 1).unwrap(), None);
    }

    #[test]
    fn a_pack_with_some_of_the_selector_tensors_is_an_error() {
        for dropped in [HIDDEN_PROJECTION, PREDECESSOR_CODEBOOK, SUCCESSOR_CODEBOOK] {
            let mut shapes = glm_shapes();
            shapes.remove(dropped);
            let err = resolve(&shapes, 0, 1).unwrap_err().to_string();
            assert!(err.contains("only some"), "{dropped}: {err}");
        }
    }

    #[test]
    fn selector_tensors_that_do_not_fit_the_model_are_an_error() {
        let mut shapes = glm_shapes();
        shapes.insert(HIDDEN_PROJECTION, vec![256, 2048]);
        assert!(resolve(&shapes, 0, 1).is_err(), "other hidden size");
        let mut shapes = glm_shapes();
        shapes.insert(PREDECESSOR_CODEBOOK, vec![100_000, 256]);
        shapes.insert(SUCCESSOR_CODEBOOK, vec![100_000, 256]);
        assert!(resolve(&shapes, 0, 1).is_err(), "codebooks miss tokens");
        let mut shapes = glm_shapes();
        shapes.insert(SUCCESSOR_CODEBOOK, vec![154_880, 128]);
        assert!(resolve(&shapes, 0, 1).is_err(), "codebooks of two ranks");
    }

    #[test]
    fn codebooks_split_over_the_ranks_start_at_the_rank_slice() {
        let mut shapes = glm_shapes();
        shapes.insert(PREDECESSOR_CODEBOOK, vec![38_720, 256]);
        shapes.insert(SUCCESSOR_CODEBOOK, vec![38_720, 256]);
        let layout = resolve(&shapes, 2, 4).unwrap().unwrap();
        assert!(layout.sharded);
        assert_eq!((layout.rows_per_rank, layout.vocab_start), (38_720, 77_440));
    }

    #[test]
    fn the_buffers_of_a_tp1_selector_are_lists_projection_and_scores() {
        let bytes = SelectorBufferBytes::new(2, 6, 16, 256, 1, false);
        let rows = 12;
        assert_eq!(bytes.local_vals, rows * 16 * 4);
        assert_eq!(bytes.local_ids, rows * 16 * 4);
        assert_eq!(bytes.hidden_proj, rows * 256 * 2);
        assert_eq!(bytes.scores, rows * 16 * 16 * 4);
        assert_eq!(bytes.total(), rows * (2 * 64 + 512 + 1024));
        assert_eq!(bytes.packed_gather + bytes.lookup, 0);
    }

    /// The real GLM-5.3 drafter pack (`GLM_DFLASH2_PACK_DIR`): its manifest, read on the host,
    /// gives the selector the planner counts.
    #[test]
    #[ignore = "needs GLM_DFLASH2_PACK_DIR: the packed GLM-5.3-Flash DFlash2 drafter"]
    fn the_real_glm_drafter_pack_has_a_selector() -> Result<()> {
        let dir = test_env::require_path("GLM_DFLASH2_PACK_DIR")?;
        let (_, manifest) =
            WeightArena::read_header_and_manifest(&WeightArena::rank_file_path(&dir, 0))?;
        let shapes: HashMap<&str, Vec<i64>> = manifest
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t.shape.clone()))
            .collect();
        let layout = SelectorLayout::resolve(
            |name| shapes.get(name).cloned(),
            0,
            1,
            VOCAB,
            HIDDEN,
            DEFAULT_SELECTOR_TOP_K,
        )?;
        assert_eq!(layout.map(|l| (l.rank_dim, l.top_k)), Some((256, 16)));
        Ok(())
    }
}
