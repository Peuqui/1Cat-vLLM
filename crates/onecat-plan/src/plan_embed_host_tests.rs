// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Planner tests of `--embed-on-host`: the embedding leaves the VRAM budget of the
// stage that holds it, the layer split and block count see that, and a tied head keeps it in VRAM.

use onecat_ops::DeviceInfo;

use crate::accel::SpecAccelPolicy;
use crate::config::{EngineConfig, HostMemory};
use crate::fixtures::{deepseek_config, glm_config, pp_config, rtx8000, v100};
use crate::generic_budget::stage_embed_head_bytes;
use crate::glm_budget::glm_stage_budget;
use crate::glm_weights::GlmWeightLayout;
use crate::plan::{EMBED_TOKENS_TENSOR, SM70ExecutionPlan};
use crate::pp_stages::StageShare;

/// The Mini's five cards in `--devices 1,3,4,0,2` order.
fn mini_cards() -> [DeviceInfo; 5] {
    [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)]
}

/// `onecat plan ... --pp 5 --max-concurrency 4 --gpu-memory-util 0.97 --mtp-steps 0`.
fn glm_pp5_config(embed_on_host: bool) -> EngineConfig {
    EngineConfig {
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        mtp_steps: 0,
        // The chunk the real plan resolves: at the default 4096 the stage scratch (about 3 GiB) leaves
        // the first V100 almost no KV, and the two plans would be compared at different chunks.
        prefill_chunk: 2048,
        host_memory: HostMemory {
            embed_on_host,
            ..HostMemory::default()
        },
        ..pp_config(&mini_cards())
    }
}

fn first_stage_share() -> StageShare {
    StageShare {
        first_layer: 0,
        num_layers: 9,
        is_first: true,
        is_last: false,
    }
}

#[test]
fn embedding_on_host_is_exactly_the_embedding_bytes_less_vram_on_the_first_stage() {
    let model = glm_config().unwrap();
    let embedding = model.embedding_bytes();
    assert_eq!(embedding, 154_880 * 4096 * 2);
    let card = v100(1);
    let budget = |embed_on_host: bool| {
        glm_stage_budget(
            &glm_pp5_config(embed_on_host),
            &model,
            &GlmWeightLayout::new(&model).unwrap(),
            (SpecAccelPolicy::None, 0),
            1,
            1024,
            0,
            first_stage_share(),
            card.total_vram_bytes,
            card.total_vram_bytes,
        )
    };
    let (vram, host) = (budget(false), budget(true));
    assert_eq!(
        vram.estimated_weights_bytes - host.estimated_weights_bytes,
        embedding
    );
    // Every byte not spent on weights is KV.
    assert!(host.num_kv_blocks > vram.num_kv_blocks);
}

#[test]
fn glm_pp5_with_the_switch_plans_more_context_and_names_the_placement() {
    let (cards, model) = (mini_cards(), glm_config().unwrap());
    let plain = SM70ExecutionPlan::resolve(&glm_pp5_config(false), &cards, &model).unwrap();
    let host = SM70ExecutionPlan::resolve(&glm_pp5_config(true), &cards, &model).unwrap();

    assert!(host.embed_on_host);
    assert_eq!(host.embed_host_bytes, model.embedding_bytes());
    assert!(host.vram.num_kv_blocks > plain.vram.num_kv_blocks);
    assert!(host.vram.kv_capacity_tokens > plain.vram.kv_capacity_tokens);
    // The freed stage 0 takes at least as many layers as before.
    let layers = |plan: &SM70ExecutionPlan| plan.pp_stages.as_ref().unwrap().layer_counts();
    assert!(layers(&host)[0] >= layers(&plain)[0]);
    assert_eq!(layers(&host).iter().sum::<usize>(), 45);

    // Only stage 0 holds the embedding, so only it keeps the tensor in host RAM.
    assert_eq!(host.host_resident_tensors(0), vec![EMBED_TOKENS_TENSOR]);
    for stage in 1..5 {
        assert!(host.host_resident_tensors(stage).is_empty());
    }
    let text = host.to_string();
    assert!(text.contains("[8c] Embedding  : host RAM"), "{text}");
    assert!(text.contains("1.18 GiB less VRAM"), "{text}");
}

/// From the default chunk 4096 the first V100 holds no KV at 4096; the planner keeps halving and
/// resolves 2048, where it fits, instead of giving up after one step (the scratch arena frees the
/// memory that made 2048 fail before it). With the six-bit expert scales (105.75 MiB less weights
/// per MoE layer) the Mini's `--gpu-memory-util 0.97` fits 4096 at once (12 052 blocks, 3 020 at
/// 0.96). This test therefore runs at 0.95: 1 % of the first V100's 32 495 MiB are 325 MiB, 18 422
/// blocks of its 18 496 B, more than the 3 020 it had at 4096, so 4096 leaves it no KV and the
/// planner resolves 2048 (10 847 blocks).
#[test]
fn glm_pp5_halves_the_prefill_chunk_past_a_step_that_frees_no_block() {
    let (cards, model) = (mini_cards(), glm_config().unwrap());
    let config = EngineConfig {
        prefill_chunk: 4096,
        gpu_memory_util: 0.95,
        ..glm_pp5_config(true)
    };
    let at_2048 = EngineConfig {
        prefill_chunk: 2048,
        ..config.clone()
    };
    let plan = SM70ExecutionPlan::resolve(&config, &cards, &model).unwrap();
    assert_eq!(plan.prefill_chunk, 2048);
    assert!(plan.vram.num_kv_blocks >= 512);
    // Started at 2048 the search lands on the same plan.
    let from_2048 = SM70ExecutionPlan::resolve(&at_2048, &cards, &model).unwrap();
    assert_eq!(from_2048.prefill_chunk, 2048);
    assert_eq!(from_2048.vram.num_kv_blocks, plan.vram.num_kv_blocks);
}

#[test]
fn without_the_switch_the_plan_is_unchanged_and_names_no_placement() {
    let (cards, model) = (mini_cards(), glm_config().unwrap());
    let plain = SM70ExecutionPlan::resolve(&glm_pp5_config(false), &cards, &model).unwrap();

    assert!(!plain.embed_on_host);
    assert_eq!(plain.embed_host_bytes, 0);
    assert!(plain.embed_on_host_note.is_none());
    assert!(plain.host_resident_tensors(0).is_empty());
    assert!(!plain.to_string().contains("[8c]"));
    // The stage weights still carry the embedding on stage 0.
    let stage0 = &plain.pp_stages.as_ref().unwrap().stages[0];
    assert!(stage0.estimated_weights_bytes > model.embedding_bytes());
}

#[test]
fn a_tied_head_keeps_the_embedding_in_vram() {
    let mut model = glm_config().unwrap();
    model.tie_word_embeddings = true;
    let embedding = model.embedding_bytes() as f64;

    // One stage holds embedding and tied head: the head reads the table every step.
    let (on_host, note) = model.resolve_embed_on_host(true, 1).unwrap();
    assert!(!on_host);
    assert!(note.unwrap().contains("tied"));
    let whole = StageShare::whole(&model);
    assert_eq!(
        stage_embed_head_bytes(&model, 1, whole, true),
        stage_embed_head_bytes(&model, 1, whole, false)
    );
    assert_eq!(stage_embed_head_bytes(&model, 1, whole, true), embedding);

    // With a pipeline the first stage holds no head, so its embedding may move; the last stage
    // keeps its own copy as the head.
    assert!(model.resolve_embed_on_host(true, 5).unwrap().0);
    assert_eq!(
        stage_embed_head_bytes(&model, 1, first_stage_share(), true),
        0.0
    );
    let last = StageShare {
        first_layer: 34,
        num_layers: 11,
        is_first: false,
        is_last: true,
    };
    assert_eq!(stage_embed_head_bytes(&model, 1, last, true), embedding);
}

#[test]
fn a_family_that_reads_the_embedding_beyond_a_gather_refuses_the_flag() {
    let err = deepseek_config()
        .unwrap()
        .resolve_embed_on_host(true, 4)
        .unwrap_err()
        .to_string();
    assert!(err.contains("--embed-on-host is not supported"), "{err}");
    assert_eq!(
        deepseek_config()
            .unwrap()
            .resolve_embed_on_host(false, 4)
            .unwrap(),
        (false, None)
    );
}
