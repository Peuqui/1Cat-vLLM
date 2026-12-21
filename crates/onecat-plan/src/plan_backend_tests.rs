// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — `SM70ExecutionPlan::resolve_for_backend`: every selected GPU must belong to the
// architecture of the loaded backend library (`onecat_query_backend_info`).

use onecat_ops::DeviceInfo;

use super::tests::{full_mesh_v100s, inkling2_cfg};
use super::*;
use crate::backend::ArchBackend;

fn resolve_on(
    cfg: &EngineConfig,
    hw: &[DeviceInfo],
    model: &ModelConfig,
    arch: ArchBackend,
) -> Result<SM70ExecutionPlan> {
    SM70ExecutionPlan::resolve_for_arch_with_dcp(arch, cfg, hw, model, true)
}

#[test]
fn strict_plan_requires_the_gpus_to_match_the_linked_backend_library() {
    let model = inkling2_cfg();
    let mut cfg = EngineConfig {
        tp_size: 2,
        strict_plan: true,
        min_sm_clock_mhz: 1400,
        ..EngineConfig::default()
    };
    let v100s = full_mesh_v100s(2);
    let mut turing = full_mesh_v100s(2);
    for card in &mut turing {
        card.sm_minor = 5;
        card.name = "Quadro RTX 8000".to_string();
    }

    // Each architecture plans with its own library.
    assert!(resolve_on(&cfg, &v100s, &model, ArchBackend::Sm70).is_ok());
    assert!(resolve_on(&cfg, &turing, &model, ArchBackend::Sm75).is_ok());

    // The other way round is refused, naming the library the cards need.
    let err = resolve_on(&cfg, &turing, &model, ArchBackend::Sm70)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("SM75") && err.contains("lib1cat_sm75.so"),
        "{err}"
    );
    assert!(err.contains("CUDA_VISIBLE_DEVICES"), "{err}");
    let err = resolve_on(&cfg, &v100s, &model, ArchBackend::Sm75)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("SM70") && err.contains("lib1cat_sm70.so"),
        "{err}"
    );

    // An architecture without a library is refused as well, and strict_plan=false only warns.
    let mut ampere = full_mesh_v100s(2);
    ampere[1].sm_major = 8;
    ampere[1].sm_minor = 0;
    let err = resolve_on(&cfg, &ampere, &model, ArchBackend::Sm70)
        .unwrap_err()
        .to_string();
    assert!(err.contains("lib1cat_sm80.so"), "{err}");
    cfg.strict_plan = false;
    assert!(resolve_on(&cfg, &turing, &model, ArchBackend::Sm70).is_ok());
}

/// TP4 PP2 on eight cards, the first stage on four V100 and the second on four Turing cards. Every
/// stage is its own process with the library of its own architecture, so each one is checked against
/// the cards of its own stage only, even though `--devices` lists all eight.
#[test]
fn a_pipeline_stage_is_checked_against_the_cards_of_its_own_stage() {
    let model = crate::fixtures::deepseek_config().unwrap();
    let mut cards = full_mesh_v100s(8);
    for card in &mut cards[4..] {
        card.sm_minor = 5;
        card.name = "Quadro RTX 8000".to_string();
    }
    let stage = |pp_stage: usize| EngineConfig {
        tp_size: 4,
        pp_size: 2,
        pp_stage,
        mtp_steps: 0,
        strict_plan: true,
        min_sm_clock_mhz: 1400,
        devices: (0..8).collect(),
        ..EngineConfig::default()
    };

    assert!(resolve_on(&stage(0), &cards, &model, ArchBackend::Sm70).is_ok());
    assert!(resolve_on(&stage(1), &cards, &model, ArchBackend::Sm75).is_ok());

    // A stage whose own cards the library does not serve is still refused, naming the card.
    let err = resolve_on(&stage(1), &cards, &model, ArchBackend::Sm70)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("Quadro RTX 8000") && err.contains("lib1cat_sm75.so"),
        "{err}"
    );
    let err = resolve_on(&stage(0), &cards, &model, ArchBackend::Sm75)
        .unwrap_err()
        .to_string();
    assert!(err.contains("lib1cat_sm70.so"), "{err}");

    // The cards of the other stages are still held to the clock and ECC checks of the plan.
    let mut ecc = cards.clone();
    ecc[6].ecc_uncorrected = 3;
    let err = resolve_on(&stage(0), &ecc, &model, ArchBackend::Sm70)
        .unwrap_err()
        .to_string();
    assert!(err.contains("uncorrected ECC"), "{err}");

    // A process that lists only its own stage's cards behaves as before.
    let own_list = EngineConfig {
        devices: (4..8).collect(),
        pp_stage: 1,
        ..stage(1)
    };
    let err = resolve_on(&own_list, &cards, &model, ArchBackend::Sm70)
        .unwrap_err()
        .to_string();
    assert!(err.contains("lib1cat_sm75.so"), "{err}");
}
