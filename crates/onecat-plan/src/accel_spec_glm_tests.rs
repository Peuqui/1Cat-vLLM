// SPDX-License-Identifier: Apache-2.0
// The DFlash2 drafter sidecar of a GLM pipeline run: what the planner does with one it cannot use.

use super::*;
use crate::fixtures::{rtx8000, v100};

/// Writes the drafter sidecar `dir` with `meta` as its `dflash2.meta` values.
fn write_drafter_sidecar(dir: &Path, meta: &[i32; 22]) {
    let mut tensors = dflash2_manifest(&[]);
    tensors[0] = json!({ "name": "dflash2.meta", "offset": 0, "nbytes": 88 });
    let path = dir.join("rank0.1cw");
    write_onecw_manifest(&path, tensors);
    let mut pack = fs::read(&path).unwrap();
    pack.resize(pack.len().div_ceil(4096) * 4096, 0);
    pack.extend(meta.iter().flat_map(|value| value.to_le_bytes()));
    fs::write(&path, pack).unwrap();
}

/// A drafter sidecar the planner cannot read stops the plan with the pack and the reason; it
/// must not become a run whose budget holds no drafter.
#[test]
fn a_glm_drafter_sidecar_with_unreadable_geometry_stops_the_plan() {
    let root = TempDir::new("glm_unreadable_sidecar");
    let stage = root.0.join("stage1");
    let sidecar = root.0.join("dflash2");
    fs::create_dir_all(&stage).unwrap();
    fs::create_dir_all(&sidecar).unwrap();
    let config = EngineConfig {
        pack_dir: stage,
        ..crate::fixtures::pp_config(&[v100_32gb(0), v100_32gb(1)])
    };
    let model_cfg = crate::fixtures::glm_config().unwrap();
    let resolve = || super::super::accel_spec::resolve_glm_drafter(&config, &model_cfg);
    assert_eq!(resolve().unwrap(), None, "no sidecar");

    let mut meta = [0i32; 22];
    meta[..7].copy_from_slice(&[5, 4096, 12288, 32, 8, 128, 8]);
    meta[10..17].copy_from_slice(&[2048, 5, 5, 14, 24, 33, 42]);
    write_drafter_sidecar(&sidecar, &meta);
    assert_eq!(resolve().unwrap().unwrap().tap_layers, [5, 14, 24, 33, 42]);

    meta[11] = 9;
    write_drafter_sidecar(&sidecar, &meta);
    let err = resolve().unwrap_err().to_string();
    assert!(
        err.contains(&sidecar.display().to_string()) && err.contains("states 9 taps"),
        "{err}"
    );
}

/// A sidecar with a `rank0.1cw` that is no drafter pack stops the whole plan, also though it
/// leaves the acceleration profile without drafts. Without speculation nobody reads it.
#[test]
fn a_glm_sidecar_without_a_usable_drafter_stops_the_plan() {
    let root = TempDir::new("glm_broken_sidecar");
    let stage = root.0.join("stage1");
    let sidecar = root.0.join("dflash2");
    fs::create_dir_all(&stage).unwrap();
    fs::create_dir_all(&sidecar).unwrap();
    let cards = [v100(1), v100(3), v100(4), rtx8000(0), rtx8000(2)];
    let config = EngineConfig {
        pack_dir: stage,
        max_concurrency: 4,
        gpu_memory_util: 0.97,
        // The five cards mix Volta and Turing; the test library serves one architecture.
        strict_plan: false,
        ..crate::fixtures::pp_config(&cards)
    };
    let model_cfg = crate::fixtures::glm_config().unwrap();
    let plan =
        |config: &EngineConfig| crate::plan::SM70ExecutionPlan::resolve(config, &cards, &model_cfg);
    let refusal = || {
        let err = format!("{:#}", plan(&config).unwrap_err());
        assert!(err.contains(&sidecar.display().to_string()), "{err}");
        err
    };

    fs::write(sidecar.join("rank0.1cw"), b"not a pack").unwrap();
    assert!(refusal().contains("cannot be read"));
    write_minimal_onecw(
        &sidecar.join("rank0.1cw"),
        &["model.layers.0.mlp.gate.weight"],
    );
    assert!(refusal().contains("holds no DFlash2 drafter"));

    let without_drafts = EngineConfig {
        mtp_steps: 0,
        ..config.clone()
    };
    assert!(plan(&without_drafts).unwrap().spec_drafter.is_none());
}
