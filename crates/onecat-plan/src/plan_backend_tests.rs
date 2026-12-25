// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — `SM70ExecutionPlan::resolve_for_backend`: every selected GPU must belong to the
// architecture of the loaded backend library (`onecat_query_backend_info`).

use onecat_ops::DeviceInfo;

use super::tests::{full_mesh_v100s, inkling2_cfg};
use super::*;
use crate::backend::ArchBackend;

/// Plan for V100 fixtures on the sm_70 backend library, whatever library is linked.
pub(crate) fn resolve_on_volta(
    config: &EngineConfig,
    hw_infos: &[DeviceInfo],
    model_cfg: &ModelConfig,
) -> Result<SM70ExecutionPlan> {
    SM70ExecutionPlan::resolve_for_arch(ArchBackend::Sm70, config, hw_infos, model_cfg)
}

/// Like [`resolve_on_volta`], with an explicit DCP choice and scheduler policy.
pub(crate) fn resolve_on_volta_with(
    config: &EngineConfig,
    hw_infos: &[DeviceInfo],
    model_cfg: &ModelConfig,
    enable_dcp: bool,
    scheduler: SchedulerPolicyConfig,
) -> Result<SM70ExecutionPlan> {
    let volta = ArchBackend::Sm70.backend_info();
    SM70ExecutionPlan::resolve_for_backend(
        config, hw_infos, model_cfg, enable_dcp, scheduler, &volta,
    )
}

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

#[test]
fn a_non_cuda_backend_plans_its_own_devices() {
    let model = inkling2_cfg();
    let cfg = EngineConfig {
        tp_size: 2,
        strict_plan: true,
        min_sm_clock_mhz: 1400,
        ..EngineConfig::default()
    };
    let mut gaudi = full_mesh_v100s(2);
    for card in &mut gaudi {
        card.sm_major = 0;
        card.sm_minor = 0;
        card.name = "HL-225".to_string();
    }
    let plan = resolve_on(&cfg, &gaudi, &model, ArchBackend::Gaudi2).unwrap();
    assert_eq!(plan.sm_version, "compiled");
    // A CUDA library does not serve them.
    assert!(resolve_on(&cfg, &gaudi, &model, ArchBackend::Sm70).is_err());
}
