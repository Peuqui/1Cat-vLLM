// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — What the shared DFlash2 engine allocates for the GLM-5.3-Flash drafter, held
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

use super::glm_tests::{STEP_TOKENS, env_paths, host_config, load_pack, open_session};
use super::{DFlash2Meta, PackedM8Weight, SharedDFlash2Engine};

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
fn engine_buffers(engine: &SharedDFlash2Engine) -> DrafterEngineBytes {
    let shared = &engine.shared;
    let mut copies: Vec<&Option<PackedM8Weight>> = vec![&shared.m8_fc, &shared.m8_all_ctx_kv];
    for layer in &shared.layers {
        copies.extend([
            &layer.m8_qkv,
            &layer.m8_kv_ctx,
            &layer.m8_o,
            &layer.m8_attn_conv,
            &layer.m8_mlp_conv,
            &layer.m8_gate_up,
            &layer.m8_down,
        ]);
    }
    let copies = || copies.iter().filter_map(|copy| copy.as_ref());
    let step_rope_rows: Vec<&DeviceBuffer> = [&engine.d_ctx_rope_rows, &engine.d_draft_rope_rows]
        .into_iter()
        .flatten()
        .collect();
    DrafterEngineBytes {
        taps: bytes_of(&[&engine.d_aux_cat, &engine.d_ctx_hidden]),
        step_kv: bytes_of(&[&engine.d_draft_k, &engine.d_draft_v, &engine.d_ctx_kv_all]),
        activations: bytes_of(&[
            &engine.d_draft_residual,
            &engine.d_draft_embed_fp16,
            &engine.d_draft_hidden,
            &engine.d_draft_conv_out,
            &engine.d_draft_q,
            &engine.d_draft_attn_out,
            &engine.d_draft_gate_up,
            &engine.d_draft_mlp_mid,
            &engine.d_draft_mask_hidden,
        ]),
        round_scratch: bytes_of(&[
            &engine.d_draft_conv_delta,
            &engine.d_draft_silu_scratch,
            &engine.d_draft_row_scales,
            &engine.d_df_meta_slab,
            &engine.d_ver_meta_slab,
            &engine.d_draft_mask_row_ids,
            &engine.d_draft_out_ids,
            &engine.d_verify_out_ids,
        ]),
        int8_codes: copies().map(|copy| copy.codes.len() as u64).sum(),
        int8_scales: copies().map(|copy| copy.scales_f16.len() as u64).sum(),
        rope_rows: shared.rope.device_bytes() as u64 + bytes_of(&step_rope_rows),
        selector: 0,
        runner: 0,
    }
}

/// Every buffer the engine allocates for the GLM drafter is one the planner counts, with the same
/// bytes: the taps of the stage, a round of the checkpoint's block, two context lengths, and the
/// cos/sin rows as a table of the context and as the rows of a step.
#[test]
#[ignore = "needs GLM_DFLASH2_PACK_DIR and GLM_CHECKPOINT_DIR (packed GLM drafter and target checkpoint); run with --ignored"]
fn the_planner_counts_every_buffer_of_the_engine() -> Result<()> {
    let (pack, _) = env_paths()?;
    let sess = open_session()?;
    let stream = sess.compute_stream();
    let (arena, meta) = load_pack(&sess, &pack)?;
    let plan = plan_of(&meta)?;
    let mut rope_bytes = Vec::new();
    for (max_pos, rope_rows_per_step) in [
        (4096usize, false),
        (800_000, false),
        (4096, true),
        (800_000, true),
    ] {
        let mut host = host_config(
            meta.block_size,
            KvCodecKind::Fp16,
            ModelFamily::Glm5Next.dflash2_mlp_down_row_scale_floor(),
        );
        host.external_aux_taps = true;
        host.max_pos = max_pos;
        host.rope_rows_per_step = rope_rows_per_step;
        let free_before = device_free_vram(sess.device_id())?;
        let engine = SharedDFlash2Engine::init(&sess, &arena, &meta, host, stream)?;
        let taken = free_before - device_free_vram(sess.device_id())?;
        assert!(engine.d_aux_taps.is_empty());

        let planned = plan.engine_bytes(1, STEP_TOKENS, max_pos, rope_rows_per_step);
        let counted = DrafterEngineBytes {
            selector: 0,
            runner: 0,
            ..planned
        };
        assert_eq!(
            engine_buffers(&engine),
            counted,
            "context {max_pos}, rows per step {rope_rows_per_step}"
        );
        rope_bytes.push(counted.rope_rows);

        // What the driver reports for the engine: the counted buffers, the KV of the test's own
        // ring and the selector's buffers, each rounded up by the allocator.
        let ring: u64 = bytes_of(&shared_ring(&engine));
        eprintln!(
            "context {max_pos}: engine buffers {} B, ring {ring} B, selector (planned) {} B, driver {taken} B",
            counted.total(),
            plan_with_selector(&plan, &engine).selector_bytes(1),
        );
        assert!(taken >= counted.total() + ring);
    }
    // The table grows with the context, the rows of a step do not.
    let head_dim = meta.head_dim as u64;
    assert_eq!(
        rope_bytes[1] - rope_bytes[0],
        (800_000 - 4096) * head_dim * 4
    );
    assert_eq!(rope_bytes[2], rope_bytes[3]);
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
