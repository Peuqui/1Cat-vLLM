// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The planner counts the last stage's drafter with formulas of its own (`onecat-plan`
// `spec_drafter.rs`); the runner allocates with the engine's. A drift between the two would
// over-commit the card or waste its memory, so the numbers are held side by side here.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DevicePtr, stream_sync};
use onecat_plan::{
    DRAFT_RING_PAGE, DraftRowProjection, DrafterPlan, DrafterRankDims, GLM5_DRAFTER_EMBEDDING,
    KvCodecKind, test_env,
};
use onecat_weights::WeightArena;

use super::runner_draft::drafter_load_options;
use super::test_support::session;

use crate::blocks::{DFlash2Meta, df_kv_bytes_per_block};

/// The DFlash2 drafter of GLM-5.3-Flash on one card.
fn glm_drafter() -> (DrafterPlan, DFlash2Meta) {
    glm_drafter_cut_for(1)
}

/// The DFlash2 drafter of GLM-5.3-Flash as a pack cut for the `width` cards of a last stage.
pub(super) fn glm_drafter_cut_for(width: usize) -> (DrafterPlan, DFlash2Meta) {
    let tap_layers = vec![5, 14, 24, 33, 42];
    let rank = DrafterRankDims::new(32, 8, 12288, 128, width)
        .expect("the packer cuts the GLM drafter for this width");
    // The packer writes every projection of the five layers as dense FP16.
    let fp16 = |outputs: usize, inputs: usize| (5 * outputs * inputs * 2) as u64;
    let plan = DrafterPlan {
        dir: PathBuf::new(),
        arena_bytes: 3_610_938_368,
        embedding_bytes: 1_268_776_960,
        num_layers: 5,
        hidden_size: 4096,
        intermediate_size: 12288,
        num_heads: 32,
        num_kv_heads: 8,
        head_dim: 128,
        block_size: 8,
        conv_taps: 2,
        conv_group_size: 16,
        sliding_window: 2048,
        tap_layers: tap_layers.clone(),
        selector_rank: 256,
        // In the order of `DraftRowProjection::ALL`: the attention's convolution projection, Q, O,
        // the FFN's convolution projection, gate/up and down.
        draft_row_fp16_bytes: [
            fp16(1024, 4096),
            fp16(rank.q_dim, 4096),
            fp16(4096, rank.q_dim),
            fp16(1024, 4096),
            fp16(2 * rank.intermediate, 4096),
            fp16(4096, rank.intermediate),
        ],
        rank,
    };
    let meta = DFlash2Meta {
        num_layers: 5,
        hidden_size: 4096,
        intermediate_size: 12288,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        head_dim: 128,
        block_size: 8,
        mask_token_id: 154856,
        conv_taps: 2,
        conv_group_size: 16,
        sliding_window: 2048,
        target_layer_ids: tap_layers,
        is_causal: false,
        rope_theta: Some(10000.0),
    };
    (plan, meta)
}

#[test]
fn the_planned_ring_is_the_engines_block_size_times_the_ring_blocks() {
    let (plan, meta) = glm_drafter();
    let slots = 3;
    let blocks = plan
        .ring(slots, 7)
        .expect("the GLM window fits a ring")
        .blocks();
    for width in [1, 2, 4, 16] {
        let per_block = df_kv_bytes_per_block(
            meta.num_layers,
            meta.num_key_value_heads,
            meta.head_dim as usize,
            width,
            DRAFT_RING_PAGE,
            KvCodecKind::Fp16,
        );
        assert_eq!(
            glm_drafter_cut_for(width).0.ring_kv_bytes(slots, 7),
            Some((blocks * per_block) as u64),
            "width {width}"
        );
    }
    // The ring holds the card's KV heads: 8 on one card, 4 on a card of two.
    assert_eq!(
        plan.ring_kv_bytes(slots, 7),
        glm_drafter_cut_for(2)
            .0
            .ring_kv_bytes(slots, 7)
            .map(|bytes| 2 * bytes)
    );
}

/// The loader is told the embedding only when the plan keeps it off the card, and the FP16 of a
/// projection only when no round of that many sequences reads it.
#[test]
fn the_host_resident_tensors_follow_the_embedding_switch_and_the_rows_of_a_round() {
    let (plan, _) = glm_drafter();
    let embedding = GLM5_DRAFTER_EMBEDDING.to_string();
    for max_batch in [1, 6, 17] {
        let kept = plan.host_resident_tensors(false, max_batch);
        assert!(!kept.contains(&embedding));
        assert_eq!(
            kept.len(),
            plan.num_layers * plan.int8_only(max_batch).len()
        );
        for projection in plan.int8_only(max_batch) {
            assert!(kept.contains(&projection.fp16_tensor(plan.num_layers - 1)));
        }
        let with_embedding = plan.host_resident_tensors(true, max_batch);
        assert_eq!(with_embedding[0], embedding);
        assert_eq!(with_embedding[1..], kept[..]);
    }
    // 136 rows are more than any INT8 copy serves: the FP16 of every projection stays on the card.
    assert_eq!(plan.int8_only(1), DraftRowProjection::ALL);
    assert!(plan.int8_only(17).is_empty());
}

/// The planner leaves off the card what `host_resident_tensors` names: the embedding with
/// `--embed-on-host` and the FP16 of the projections no round reads. The loader must take exactly
/// those bytes out of the drafter's VRAM arena, and the embedding rows must still read the same.
#[test]
#[ignore = "needs GLM_DFLASH2_PACK_DIR (the packed drafter) and a card (GLM5_TEST_GPU)"]
fn the_host_resident_tensors_leave_the_vram_arena_by_the_planned_bytes() -> Result<()> {
    let dir = test_env::require_path("GLM_DFLASH2_PACK_DIR")?;
    let sess = session()?;
    let (plan, _) = glm_drafter();
    let load = |host_tensors: &[String]| {
        WeightArena::load_rank(
            &sess,
            None,
            &dir,
            0,
            1,
            &drafter_load_options(host_tensors, &Arc::default()),
        )
    };
    let on_card = load(&[])?;
    assert_eq!(on_card.arena_bytes() as u64, plan.arena_bytes);
    // One sequence, six (48 rows) and seventeen (136 rows, which no INT8 copy serves).
    for (embed_on_host, max_batch) in [(false, 1), (true, 6), (false, 17)] {
        let lean = load(&plan.host_resident_tensors(embed_on_host, max_batch))?;
        assert_eq!(
            lean.arena_bytes() as u64,
            plan.vram_arena_bytes(embed_on_host, max_batch),
            "embedding on host {embed_on_host}, {max_batch} sequences"
        );
    }
    let on_host = load(&plan.host_resident_tensors(true, 1))?;
    // The embedding, and Q, O, the two convolution projections and the FFN's two of five layers.
    assert_eq!(
        on_card.arena_bytes() as u64 - on_host.arena_bytes() as u64,
        plan.embedding_bytes + 1840 * (1 << 20)
    );
    assert_eq!(on_host.arena_bytes() as u64, plan.vram_arena_bytes(true, 1));

    // The rows the drafter reads: the first, one in the middle and the last of the table.
    let row_bytes = 4096 * 2;
    let rows = plan.embedding_bytes as usize / row_bytes;
    let stream = sess.compute_stream();
    let read = |arena: &WeightArena, row: usize| -> Result<Vec<u8>> {
        let (_, base) = arena.get(GLM5_DRAFTER_EMBEDDING)?;
        let mut out = vec![0u8; row_bytes];
        ops_mem::memcpy_d2h_slice_async(
            &mut out,
            DevicePtr::from_raw(base.wrapping_byte_add(row * row_bytes)),
            stream,
        )?;
        stream_sync(stream)?;
        Ok(out)
    };
    for row in [0, rows / 2, rows - 1] {
        assert_eq!(read(&on_card, row)?, read(&on_host, row)?, "row {row}");
    }
    Ok(())
}

/// A host-resident tensor its consumer gives up is gone by its name, so a later read fails loudly;
/// a tensor on the card cannot be given up.
#[test]
#[ignore = "needs GLM_DFLASH2_PACK_DIR (the packed drafter) and a card (GLM5_TEST_GPU)"]
fn a_host_resident_tensor_given_up_is_gone_by_its_name() -> Result<()> {
    let dir = test_env::require_path("GLM_DFLASH2_PACK_DIR")?;
    let sess = session()?;
    let (plan, _) = glm_drafter();
    let host_tensors = plan.host_resident_tensors(false, 1);
    let mut arena = WeightArena::load_rank(
        &sess,
        None,
        &dir,
        0,
        1,
        &drafter_load_options(&host_tensors, &Arc::default()),
    )?;
    let q = DraftRowProjection::Q.fp16_tensor(0);
    assert!(arena.is_host_resident(&q) && arena.has(&q));
    arena.release_host_resident(&q)?;
    assert!(!arena.is_host_resident(&q) && !arena.has(&q));
    assert_eq!(
        arena.get(&q).err().map(|error| error.to_string()),
        Some(format!("missing tensor '{q}' in .1cw WeightArena"))
    );
    let not_resident =
        |name: &str| format!("tensor '{name}' is not host-resident and cannot be given up");
    assert_eq!(
        arena.release_host_resident(&q).unwrap_err().to_string(),
        not_resident(&q)
    );
    let k = "dflash2.layers.0.self_attn.k_proj.weight";
    assert_eq!(
        arena.release_host_resident(k).unwrap_err().to_string(),
        not_resident(k)
    );
    assert!(arena.has(k));
    Ok(())
}
