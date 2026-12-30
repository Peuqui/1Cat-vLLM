// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Planner tests of `--embed-on-host`: the embedding leaves the VRAM budget of the stage that holds
// it, the layer split and block count see that, and a tied head keeps it in VRAM.

use onecat_ops::DeviceInfo;

use crate::accel::SpecAccelPolicy;
use crate::backend::ArchBackend;
use crate::config::{EngineConfig, HostMemory};
use crate::fixtures::deepseek_config;
use crate::generic_budget::{compute_generic_vram_budget, stage_embed_head_bytes};
use crate::model_config::ModelFamily;
use crate::plan::{EMBED_TOKENS_TENSOR, SM70ExecutionPlan};
use crate::pp_stages::StageShare;
use crate::test_pack::write_fake_onecw;

const GIB: u64 = 1024 * 1024 * 1024;

fn v100_cards() -> Vec<DeviceInfo> {
    cards(4)
}

fn cards(count: i32) -> Vec<DeviceInfo> {
    (0..count)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 32 * GIB,
            free_vram_bytes: Some(31 * GIB),
            nvlink_peers_mask: 0,
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-32GB".to_string(),
        })
        .collect()
}

/// `onecat plan --tp 4 --pp 4 --max-concurrency 4 --mtp-steps 0`, with or without the switch.
fn pp4_config(embed_on_host: bool) -> EngineConfig {
    EngineConfig {
        stage_layout: crate::StageLayout::uniform(4, 4).unwrap(),
        mtp_steps: 0,
        max_concurrency: 4,
        host_memory: HostMemory {
            embed_on_host,
            ..HostMemory::default()
        },
        ..EngineConfig::default()
    }
}

fn first_stage_share() -> StageShare {
    StageShare {
        first_layer: 0,
        num_layers: 8,
        is_first: true,
        is_last: false,
    }
}

/// The generic budget scales its weights by 1.03; the saving is the embedding on that scale.
fn assert_saves_embedding(vram_weights: u64, host_weights: u64, embedding: u64) {
    let expected = (embedding as f64 * 1.03).round() as u64;
    let saved = vram_weights - host_weights;
    assert!(
        saved.abs_diff(expected) <= 2,
        "saved {saved}, expected {expected}"
    );
}

#[test]
fn embedding_on_host_saves_the_embedding_bytes_of_vram_on_the_first_stage() {
    let model = deepseek_config().unwrap();
    let embedding = model.embedding_bytes();
    assert_eq!(embedding, 129_280 * 5120 * 2);
    let budget = |embed_on_host: bool| {
        compute_generic_vram_budget(
            &pp4_config(embed_on_host),
            &model,
            (SpecAccelPolicy::None, 0),
            1,
            1024,
            first_stage_share(),
            32 * GIB,
            31 * GIB,
            None,
            crate::DEFAULT_PREFIX_STATE_VRAM_RATIO,
        )
        .0
    };
    let (vram, host) = (budget(false), budget(true));
    assert_saves_embedding(
        vram.estimated_weights_bytes,
        host.estimated_weights_bytes,
        embedding,
    );
    // Every byte not spent on weights is KV.
    assert!(host.num_kv_blocks > vram.num_kv_blocks);
}

#[test]
fn a_pipeline_with_the_switch_plans_more_blocks_and_names_the_placement() {
    let (cards, model) = (v100_cards(), deepseek_config().unwrap());
    let plain =
        SM70ExecutionPlan::resolve_for_arch(ArchBackend::Sm70, &pp4_config(false), &cards, &model)
            .unwrap();
    let host =
        SM70ExecutionPlan::resolve_for_arch(ArchBackend::Sm70, &pp4_config(true), &cards, &model)
            .unwrap();

    assert!(host.embed_on_host);
    assert_eq!(host.embed_host_bytes, model.embedding_bytes());
    let layers = |plan: &SM70ExecutionPlan| plan.pp_stages.as_ref().unwrap().layer_counts();
    assert_eq!(layers(&host).iter().sum::<usize>(), 40);
    // Stage 0 is not the bottleneck of the tuned split, so the plan keeps the split and the
    // saving shows in stage 0's own budget.
    let stage0 = |plan: &SM70ExecutionPlan| plan.pp_stages.as_ref().unwrap().stages[0].clone();
    assert_saves_embedding(
        stage0(&plain).estimated_weights_bytes,
        stage0(&host).estimated_weights_bytes,
        model.embedding_bytes(),
    );
    assert!(stage0(&host).num_kv_blocks > stage0(&plain).num_kv_blocks);

    // Only stage 0 holds the embedding, so only it keeps the tensor in host RAM.
    assert_eq!(
        host.host_resident_tensors(0),
        vec![EMBED_TOKENS_TENSOR.to_string()]
    );
    for stage in 1..4 {
        assert!(host.host_resident_tensors(stage).is_empty());
    }
    let text = host.manifest_string();
    let saved = format!(
        "{:.2} GiB less VRAM",
        model.embedding_bytes() as f64 / GIB as f64
    );
    assert!(text.contains("[8c] Embedding  : host RAM"), "{text}");
    assert!(text.contains(&saved), "{text}");
}

/// TP4 PP2 on eight V100 with the default config without speculation (64 sequences): the first
/// stage of the even split [20,20] holds the embedding and is the bottleneck, so the switch is the
/// only thing that enlarges the shared KV pool there. The split itself does not move.
#[test]
fn a_two_stage_pipeline_gains_its_bottleneck_stage_blocks_and_keeps_its_split() {
    let (cards, model) = (cards(8), deepseek_config().unwrap());
    let config = |embed_on_host: bool| EngineConfig {
        stage_layout: crate::StageLayout::uniform(4, 2).unwrap(),
        mtp_steps: 0,
        host_memory: HostMemory {
            embed_on_host,
            ..HostMemory::default()
        },
        ..EngineConfig::default()
    };
    let plain =
        SM70ExecutionPlan::resolve_for_arch(ArchBackend::Sm70, &config(false), &cards, &model)
            .unwrap();
    let host =
        SM70ExecutionPlan::resolve_for_arch(ArchBackend::Sm70, &config(true), &cards, &model)
            .unwrap();
    let stages = |plan: &SM70ExecutionPlan| plan.pp_stages.clone().unwrap();
    assert_eq!(stages(&plain).layer_counts(), vec![20, 20]);
    assert_eq!(stages(&host).layer_counts(), vec![20, 20]);
    assert_eq!(stages(&plain).sizing_stage, 0);
    assert_eq!((plain.prefill_chunk, host.prefill_chunk), (4096, 4096));
    assert_eq!(plain.vram.num_kv_blocks, 149_272);
    assert_eq!(host.vram.num_kv_blocks, 483_473);
}

/// PP3 and PP4 are bound by a stage that holds no embedding, so the switch does not enlarge their
/// pool; it only gives the first stage more room.
#[test]
fn a_pipeline_bound_by_a_later_stage_keeps_its_pool_with_the_switch() {
    let model = deepseek_config().unwrap();
    for pp_size in [3, 4] {
        let cards = cards(4 * pp_size as i32);
        let config = |embed_on_host: bool| EngineConfig {
            stage_layout: crate::StageLayout::uniform(4, pp_size).unwrap(),
            mtp_steps: 0,
            host_memory: HostMemory {
                embed_on_host,
                ..HostMemory::default()
            },
            ..EngineConfig::default()
        };
        let plain =
            SM70ExecutionPlan::resolve_for_arch(ArchBackend::Sm70, &config(false), &cards, &model)
                .unwrap();
        let host =
            SM70ExecutionPlan::resolve_for_arch(ArchBackend::Sm70, &config(true), &cards, &model)
                .unwrap();
        assert_ne!(plain.pp_stages.as_ref().unwrap().sizing_stage, 0);
        assert_eq!(plain.vram.num_kv_blocks, host.vram.num_kv_blocks);
    }
}

#[test]
fn without_the_switch_the_plan_is_unchanged_and_names_no_placement() {
    let (cards, model) = (v100_cards(), deepseek_config().unwrap());
    let plain =
        SM70ExecutionPlan::resolve_for_arch(ArchBackend::Sm70, &pp4_config(false), &cards, &model)
            .unwrap();

    assert!(!plain.embed_on_host);
    assert_eq!(plain.embed_host_bytes, 0);
    assert!(plain.embed_on_host_note.is_none());
    assert!(plain.host_resident_tensors(0).is_empty());
    assert!(!plain.manifest_string().contains("[8c]"));
    // The stage weights still carry the embedding on stage 0.
    let stage0 = &plain.pp_stages.as_ref().unwrap().stages[0];
    assert!(stage0.estimated_weights_bytes > model.embedding_bytes());
}

#[test]
fn a_tied_head_keeps_the_embedding_in_vram() {
    let mut model = deepseek_config().unwrap();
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
    assert!(model.resolve_embed_on_host(true, 4).unwrap().0);
    assert_eq!(
        stage_embed_head_bytes(&model, 1, first_stage_share(), true),
        0.0
    );
    let last = StageShare {
        first_layer: 32,
        num_layers: 8,
        is_first: false,
        is_last: true,
    };
    assert_eq!(stage_embed_head_bytes(&model, 1, last, true), embedding);
}

#[test]
fn a_family_that_reads_the_embedding_beyond_a_gather_refuses_the_flag() {
    let mut model = deepseek_config().unwrap();
    model.family = ModelFamily::Qwen4Moe;
    let err = model
        .resolve_embed_on_host(true, 4)
        .unwrap_err()
        .to_string();
    assert!(err.contains("--embed-on-host is not enabled"), "{err}");
    assert_eq!(
        model.resolve_embed_on_host(false, 4).unwrap(),
        (false, None)
    );
    // DeepSeek-V4.1 only gathers rows from the table, so it takes the flag.
    assert!(
        deepseek_config()
            .unwrap()
            .resolve_embed_on_host(true, 4)
            .unwrap()
            .0
    );
}

/// A stage priced with the arena size of its pack: the loader leaves the hosted table out of the
/// arena, so the plan has to as well.
#[test]
fn a_stage_with_its_own_pack_is_priced_without_the_hosted_table() {
    let dir = std::env::temp_dir().join(format!("onecat_embed_host_pack_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let arena = 20 * GIB;
    write_fake_onecw(
        &dir,
        (4, 4, 0),
        arena,
        &[(EMBED_TOKENS_TENSOR, "fp16", "row_major")],
    );
    let weights = |embed_on_host: bool| {
        let config = EngineConfig {
            pack_dir: dir.clone(),
            ..pp4_config(embed_on_host)
        };
        SM70ExecutionPlan::resolve_for_arch(
            ArchBackend::Sm70,
            &config,
            &v100_cards(),
            &deepseek_config().unwrap(),
        )
        .unwrap()
        .vram
        .estimated_weights_bytes
    };
    assert_eq!(weights(false), arena);
    assert_eq!(weights(true), arena - 256);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_last_stage_drafter_reads_its_embedding_from_the_host_too() {
    let model = deepseek_config().unwrap();
    let last = StageShare {
        first_layer: 32,
        num_layers: 8,
        is_first: false,
        is_last: true,
    };
    let budget = |embed_on_host: bool, share: StageShare| {
        compute_generic_vram_budget(
            &pp4_config(embed_on_host),
            &model,
            (SpecAccelPolicy::DSparkMarkov, 5),
            1,
            1024,
            share,
            32 * GIB,
            31 * GIB,
            None,
            crate::DEFAULT_PREFIX_STATE_VRAM_RATIO,
        )
        .0
        .estimated_weights_bytes
    };
    let (vram, host) = (budget(false, last), budget(true, last));
    eprintln!("last stage weights: {vram} B in VRAM, {host} B with the embedding on the host");
    assert_saves_embedding(vram, host, model.embedding_bytes());
    // The drafter loads on the last stage only; the first stage saves its own embedding alone.
    let (first_vram, first_host) = (
        budget(false, first_stage_share()),
        budget(true, first_stage_share()),
    );
    assert_saves_embedding(first_vram, first_host, model.embedding_bytes());

    let plan = SM70ExecutionPlan::resolve(&pp4_config(true), &v100_cards(), &model).unwrap();
    assert_eq!(
        plan.draft_host_resident_tensors(),
        vec![EMBED_TOKENS_TENSOR]
    );
    let plain = SM70ExecutionPlan::resolve(&pp4_config(false), &v100_cards(), &model).unwrap();
    assert!(plain.draft_host_resident_tensors().is_empty());
}
