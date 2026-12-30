// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// What the shared DFlash2 engine allocates for the GLM-5.3-Flash drafter, held
// against what the planner counts for it (`DrafterPlan::engine_bytes` in `onecat-plan`).
//
// Needs the packed drafter and a card, as `glm_tests.rs` says; the tests are `#[ignore]`d and fail
// when the environment is unset.

use std::path::PathBuf;

use anyhow::Result;
use onecat_ops::{DeviceBuffer, device_free_vram};
use onecat_plan::{
    DraftRowProjection, DrafterEngineBytes, DrafterPlan, DrafterRankDims, KvCodecKind, ModelFamily,
};

use super::glm_tests::{
    STEP_TOKENS, env_paths, host_config, init_glm_engine, load_pack, open_session,
};
use super::{DFlash2LayerWeights, DFlash2Meta, DFlash2Shared, PackedM8Weight, SharedDFlash2Engine};

/// The most the driver may take beyond the counted buffers, the ring and the selector: what its
/// allocator rounds up. Measured on a V100 it is below 10 MiB; a buffer of the engine that no field
/// holds and no list counts shows here.
const ALLOCATOR_ROUNDING: u64 = 32 << 20;

/// The plan of the drafter `meta` describes, as one card holds it. The bytes of its pack play no
/// part in what the engine allocates.
fn plan_of(meta: &DFlash2Meta) -> Result<DrafterPlan> {
    let head_dim = meta.head_dim as usize;
    Ok(DrafterPlan {
        dir: PathBuf::new(),
        arena_bytes: 0,
        embedding_bytes: 0,
        num_layers: meta.num_layers,
        hidden_size: meta.hidden_size as usize,
        intermediate_size: meta.intermediate_size,
        num_heads: meta.num_attention_heads,
        num_kv_heads: meta.num_key_value_heads,
        head_dim,
        block_size: meta.block_size,
        conv_taps: meta.conv_taps as usize,
        conv_group_size: meta.conv_group_size as usize,
        sliding_window: meta.sliding_window,
        tap_layers: meta.target_layer_ids.clone(),
        selector_rank: 0,
        draft_row_fp16_bytes: [0; DraftRowProjection::COUNT],
        rank: DrafterRankDims::new(
            meta.num_attention_heads,
            meta.num_key_value_heads,
            meta.intermediate_size,
            head_dim,
            1,
        )?,
    })
}

fn bytes_of(buffers: &[&DeviceBuffer]) -> u64 {
    buffers.iter().map(|buffer| buffer.len() as u64).sum()
}

/// The device buffers of `engine` by what they hold, in the planner's items. The selector's and
/// the runner's are not the engine's to report and stay zero.
///
/// The engine, its shared part and a layer are taken apart without `..`: a field added to one of
/// them does not compile here until it is counted or named as holding no device memory.
fn engine_buffers(engine: &SharedDFlash2Engine) -> DrafterEngineBytes {
    let SharedDFlash2Engine {
        shared,
        // Empty here: the taps are the stage's.
        d_aux_taps: _,
        // The buffers of a step, reported apart.
        step: _,
        d_ctx_kv_all,
        d_ctx_rope_rows,
        d_draft_rope_rows,
        ctx_chunk_cap: _,
        meta_slot_elems: _,
        d_df_meta_slab,
        h_df_meta_slab: _,
        d_ver_meta_slab,
        h_ver_meta_slab: _,
        ver_meta_safe_ev: _,
        ver_meta_h2d_done_ev: _,
        df_meta_h2d_done_ev: _,
        draft_ids_ready_ev: _,
        d_draft_residual,
        d_draft_embed_fp16,
        d_draft_row_scales,
        d_draft_silu_scratch,
        d_draft_attn_split_counters,
        attn_split_counter_slots: _,
        d_draft_hidden,
        d_draft_conv_delta,
        // Empty here: a card holds the whole convolution projections.
        d_draft_conv_local: _,
        d_draft_conv_gather: _,
        d_draft_conv_out,
        d_draft_q,
        d_draft_attn_out,
        d_draft_gate_up,
        d_draft_mlp_mid,
        d_draft_mask_hidden,
        d_draft_mask_row_ids,
        draft_mask_stride: _,
        d_draft_out_ids,
        d_verify_out_ids,
        h_ver_block_table: _,
        last_uploaded_bt: _,
        last_uploaded_bt_row_lens: _,
        last_uploaded_bt_stride: _,
        scratch_row_active_lens: _,
        h_draft_ids: _,
        h_verify_ids: _,
        verify_ids_done: _,
        sync_launched_in_round: _,
        prev_round_synced_async: _,
        draft_d2h_pending: _,
        last_verify_eff_b: _,
        last_verify_k: _,
        spec_timer: _,
        // The planner's selector item, reported apart.
        candidate_selector: _,
        // Pointers into the host model's ring.
        draft_ring: _,
        draft_ring_slots: _,
        draft_only_graph: _,
        // Only a target that checks trees of drafts sets these; GLM does not.
        tree: _,
        trees: _,
        // Host memory and events of the drafts' way to the host.
        draft_d2h_ring: _,
        ev_draft_compute: _,
        ev_prev_draft_d2h: _,
        has_prev_draft_d2h: _,
    } = engine;
    let DFlash2Shared {
        host: _,
        kv_codec: _,
        steps: _,
        max_batch: _,
        max_df_toks: _,
        num_layers: _,
        hidden_size: _,
        inter_local: _,
        local_q_heads: _,
        local_kv_heads: _,
        head_dim: _,
        mask_token_id: _,
        conv_taps: _,
        conv_group_size: _,
        conv_num_groups: _,
        sliding_window: _,
        is_causal: _,
        fc_is_k_sharded: _,
        conv_proj_is_n_sharded: _,
        target_layer_ids: _,
        tap_slot_for_layer: _,
        tap_slot_for_next_layer: _,
        // Weights in the pack's arena.
        fc: _,
        m8_fc,
        hidden_norm: _,
        final_norm: _,
        layers,
        rope,
        // The KV of the test's own ring (`shared_ring`).
        k_caches: _,
        v_caches: _,
        df_kv_bytes: _,
        df_scale_off: _,
        m8_all_ctx_kv,
    } = &**shared;
    let mut copies: Vec<&Option<PackedM8Weight>> = vec![m8_fc, m8_all_ctx_kv];
    for layer in layers {
        let DFlash2LayerWeights {
            input_layernorm: _,
            post_attention_layernorm: _,
            q_proj: _,
            k_proj: _,
            v_proj: _,
            o_proj: _,
            q_norm_w: _,
            k_norm_w: _,
            attn_conv_base: _,
            attn_conv_proj: _,
            mlp_conv_base: _,
            mlp_conv_proj: _,
            gate_up_proj: _,
            down_proj: _,
            m8_qkv,
            m8_qkv_ns: _,
            m8_kv_ctx,
            m8_kv_ctx_ns: _,
            m8_o,
            m8_attn_conv,
            m8_mlp_conv,
            m8_gate_up,
            m8_down,
        } = layer;
        copies.extend([
            m8_qkv,
            m8_kv_ctx,
            m8_o,
            m8_attn_conv,
            m8_mlp_conv,
            m8_gate_up,
            m8_down,
        ]);
    }
    let copies = || copies.iter().filter_map(|copy| copy.as_ref());
    DrafterEngineBytes {
        all_layer_kv: d_ctx_kv_all.len() as u64,
        activations: bytes_of(&[
            d_draft_residual,
            d_draft_embed_fp16,
            d_draft_hidden,
            d_draft_conv_out,
            d_draft_q,
            d_draft_attn_out,
            d_draft_gate_up,
            d_draft_mlp_mid,
            d_draft_mask_hidden,
        ]),
        round_scratch: bytes_of(&[
            d_draft_conv_delta,
            d_draft_silu_scratch,
            d_draft_row_scales,
            d_draft_attn_split_counters,
            d_df_meta_slab,
            d_ver_meta_slab,
            d_draft_mask_row_ids,
            d_draft_out_ids,
            d_verify_out_ids,
        ]),
        int8_codes: copies().map(|copy| copy.codes.len() as u64).sum(),
        int8_scales: copies().map(|copy| copy.scales_f16.len() as u64).sum(),
        rope_rows: rope.device_bytes() as u64 + bytes_of(&[d_ctx_rope_rows, d_draft_rope_rows]),
        selector: 0,
        runner: 0,
    }
}

/// Every buffer the engine allocates for the GLM drafter is one the planner counts, with the same
/// bytes: the taps of the stage, a round of the checkpoint's block and two context lengths, over
/// which the cos/sin rows of a step and of a round do not grow.
#[test]
#[ignore = "needs GLM_DFLASH2_PACK_DIR and GLM_CHECKPOINT_DIR (packed GLM drafter and target checkpoint); run with --ignored"]
fn the_planner_counts_every_buffer_of_the_engine() -> Result<()> {
    let (pack, _) = env_paths()?;
    let sess = open_session()?;
    let stream = sess.compute_stream();
    let (arena, meta) = load_pack(&sess, &pack)?;
    let plan = plan_of(&meta)?;
    let mut rope_bytes = Vec::new();
    for max_pos in [4096usize, 800_000] {
        let mut host = host_config(
            meta.block_size,
            KvCodecKind::Fp16,
            ModelFamily::Glm5Next.dflash2_mlp_down_row_scale_floor(),
        );
        host.external_aux_taps = true;
        host.max_pos = max_pos;
        let free_before = device_free_vram(sess.device_id())?;
        let engine = init_glm_engine(&sess, &arena, &meta, host, stream)?;
        let taken = free_before - device_free_vram(sess.device_id())?;
        assert!(engine.d_aux_taps.is_empty());

        let planned = plan.engine_bytes(1, STEP_TOKENS, max_pos);
        let counted = DrafterEngineBytes {
            selector: 0,
            runner: 0,
            ..planned
        };
        assert_eq!(engine_buffers(&engine), counted, "context {max_pos}");
        rope_bytes.push(counted.rope_rows);

        // What the driver reports for the engine: the counted buffers, the KV of the test's own
        // ring and the selector's buffers, each rounded up by the allocator.
        let ring: u64 = bytes_of(&shared_ring(&engine));
        let selector = plan_with_selector(&plan, &engine).selector_bytes(1);
        eprintln!(
            "context {max_pos}: engine buffers {} B, ring {ring} B, selector (planned) {} B, driver {taken} B",
            counted.total(),
            selector,
        );
        let step = engine.step.try_map(|view| anyhow::Ok(view.len()))?;
        assert_eq!(step, plan.scratch_bytes(1, STEP_TOKENS).step);
        let held = counted.total() + step.total() as u64 + ring;
        assert!(taken >= held);
        assert!(
            taken <= held + selector + ALLOCATOR_ROUNDING,
            "the driver took {taken} B for the engine, {} B more than its counted buffers",
            taken - held
        );
    }
    assert_eq!(rope_bytes[0], rope_bytes[1]);
    Ok(())
}

fn shared_ring(engine: &SharedDFlash2Engine) -> Vec<&DeviceBuffer> {
    let shared = &engine.shared;
    shared.k_caches.iter().chain(&shared.v_caches).collect()
}

/// `plan` with the rank of the selector `engine` loaded from the pack.
fn plan_with_selector(plan: &DrafterPlan, engine: &SharedDFlash2Engine) -> DrafterPlan {
    DrafterPlan {
        selector_rank: engine
            .candidate_selector
            .as_ref()
            .map_or(0, |selector| selector.rank_dim as usize),
        ..plan.clone()
    }
}
