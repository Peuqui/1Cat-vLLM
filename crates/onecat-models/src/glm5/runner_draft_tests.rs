// SPDX-License-Identifier: Apache-2.0
// The planner counts the last stage's drafter with formulas of its own (`onecat-plan`
// `spec_drafter.rs`); the runner allocates with the engine's. A drift between the two would
// over-commit the card or waste its memory, so the numbers are held side by side here.

use std::path::PathBuf;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DevicePtr, stream_sync};
use onecat_plan::{
    DRAFT_RING_PAGE, DRAFT_WORKSPACE_BYTES, DraftRowProjection, DrafterPlan, DrafterRankDims,
    GLM5_DRAFTER_EMBEDDING, KvCodecKind, ModelFamily, blocks_for_context, test_env,
};
use onecat_weights::WeightArena;

use super::runner_draft::drafter_load_options;
use super::test_support::session;

use crate::blocks::{
    DEFAULT_SELECTOR_TOP_K, DFlash2Meta, SelectorBufferBytes, df_kv_bytes_per_block,
};

/// The DFlash2 drafter of GLM-5.3-Flash on one card.
fn glm_drafter() -> (DrafterPlan, DFlash2Meta) {
    glm_drafter_cut_for(1)
}

/// The DFlash2 drafter of GLM-5.3-Flash as a pack cut for the `width` cards of a last stage.
fn glm_drafter_cut_for(width: usize) -> (DrafterPlan, DFlash2Meta) {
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

/// The engine's own estimate (`DFlash2Meta::estimate_scratch_vram_bytes`) counts the taps, the K/V
/// of a step, the activations and the INT8 codes of the projections, and lets a 64 MiB margin
/// stand for the rest. The plan counts the same buffers with the same bytes and the rest by name
/// (`glm_memory_tests.rs` holds every item against a loaded engine). Two differences are the
/// estimate's: it counts a mask row for the anchor of every sequence, and no codes for the
/// convolution projections.
#[test]
fn the_planned_engine_bytes_hold_what_the_engines_estimate_counts() {
    const MAX_CONTEXT: usize = 8192;
    const ESTIMATE_MARGIN: u64 = 64 << 20;
    const ROPE_PER_STEP: bool = ModelFamily::Glm5Next.dflash2_rope_rows_per_step();
    // One card, stages of two and four cards, and more cards than the drafter has KV heads.
    for width in [1, 2, 4, 16] {
        let (plan, meta) = glm_drafter_cut_for(width);
        let hidden = meta.hidden_size as usize;
        let conv_cols = 2 * 2 * (hidden / 16);
        let conv_codes = (meta.num_layers * 2 * conv_cols * hidden) as u64;
        for (max_batch, max_step_tokens) in [(1, 64), (1, 1024), (2, 1024), (4, 2048)] {
            let bytes = plan.engine_bytes(max_batch, max_step_tokens, MAX_CONTEXT, ROPE_PER_STEP);
            let anchor_mask_rows = (max_batch * hidden * 2) as u64;
            assert_eq!(
                bytes.taps
                    + bytes.step_kv
                    + bytes.activations
                    + anchor_mask_rows
                    + bytes.int8_codes
                    - conv_codes
                    + ESTIMATE_MARGIN,
                meta.estimate_scratch_vram_bytes(width, max_batch, max_step_tokens, true) as u64,
                "width {width}, batch {max_batch}, step tokens {max_step_tokens}"
            );
            assert_eq!(
                bytes.selector,
                SelectorBufferBytes::new(
                    max_batch,
                    meta.max_steps(),
                    DEFAULT_SELECTOR_TOP_K,
                    plan.selector_rank,
                    width,
                    false
                )
                .total() as u64
            );
            // `Glm5Draft::load`: the workspace, the page table of the context and the positions
            // and ring rows of a commit.
            assert_eq!(
                bytes.runner,
                (DRAFT_WORKSPACE_BYTES
                    + blocks_for_context(MAX_CONTEXT, DRAFT_RING_PAGE) * 4
                    + 2 * max_step_tokens * 4) as u64
            );
        }
    }
    // A card of a stage of two holds less than one card alone, and more than half of it: the
    // taps, the tap projection's copy and the workspace do not divide.
    let total = |width| {
        glm_drafter_cut_for(width)
            .0
            .engine_bytes(1, 1024, MAX_CONTEXT, ROPE_PER_STEP)
            .total()
    };
    let (whole, half) = (total(1), total(2));
    assert!(half < whole && 2 * half > whole, "{half} of {whole}");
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
        WeightArena::load_rank(&sess, None, &dir, 0, 1, &drafter_load_options(host_tensors))
    };
    let on_card = load(&[])?;
    assert_eq!(on_card.arena_bytes() as u64, plan.arena_bytes);
    // Six sequences: 48 rows, which the INT8 copies of the convolution projections do not serve.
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
        &drafter_load_options(&host_tensors),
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
