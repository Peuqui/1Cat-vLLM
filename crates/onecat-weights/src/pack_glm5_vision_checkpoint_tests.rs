// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The GLM-5.3-Flash vision tower in the packs of the real checkpoint; `#[ignore]`d like the
// packer's other tests on it (`GLM_CHECKPOINT_DIR`).

use super::*;

/// The vision tower of the checkpoint, planned from safetensors headers only (no tensor data is
/// read): stage 0 gets all 547 `visual.*` tensors (372.5 MiB), stages 1 to 4 none.
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint (reads headers only)"]
fn pack_glm5_vision_stage0_only() {
    use crate::pack_glm5_vision::tests::{PlanTotals, totals};
    use crate::pack_glm5_vision::{GlmVisionSpec, plan_vision_for_stage};

    let model = checkpoint();
    let spec = GlmVisionSpec::of_model_dir(&model).unwrap();
    let store = RawSafetensorsStore::open(&model).unwrap();
    let source_bytes: usize = store
        .keys()
        .iter()
        .filter(|k| crate::pack_vision::is_vision_key(k))
        .map(|k| store.meta(k).unwrap().byte_len)
        .sum();

    let stage0 = totals(&plan_vision_for_stage(&store, spec.as_ref(), 0).unwrap());
    // 76 NVFP4 linears hold their `weight_scale_2` (4 bytes) in the tensor header, not as a tensor.
    assert_eq!(
        stage0,
        PlanTotals {
            source_tensors: 547,
            packed_tensors: 547 - 76,
            packed_bytes: source_bytes - 76 * 4,
            mxfp8_linears: 48,
            nvfp4_linears: 76,
        }
    );
    assert_eq!(
        (source_bytes as f64 / (1024.0 * 1024.0) * 10.0).round() / 10.0,
        372.5
    );
    // The planner tests use the real tower's bytes and tensor headers.
    let (bytes, _) = crate::pack_glm5_vision::planned_glm5_vision_tower(&model)
        .unwrap()
        .unwrap();
    assert_eq!(bytes, onecat_plan::fixtures::GLM_TOWER_BYTES);
    let mut fixture = onecat_plan::fixtures::glm_vision_tower_headers();
    fixture.sort();
    let mut checkpoint_headers: Vec<_> = store
        .keys()
        .iter()
        .filter(|k| crate::pack_vision::is_vision_key(k))
        .map(|k| {
            let meta = store.meta(k).unwrap();
            (k.to_string(), meta.shape.clone(), meta.byte_len)
        })
        .collect();
    checkpoint_headers.sort();
    let fixture: Vec<_> = fixture
        .into_iter()
        .map(|(name, dtype, shape)| {
            let width = match dtype {
                "BF16" => 2,
                "F32" => 4,
                _ => 1,
            };
            let bytes = width * shape.iter().product::<usize>();
            (name, shape, bytes)
        })
        .collect();
    assert_eq!(checkpoint_headers, fixture);
    for stage in 1..5 {
        assert!(
            plan_vision_for_stage(&store, spec.as_ref(), stage)
                .unwrap()
                .is_empty()
        );
    }
}

/// Stage 0 and stage 1 of `1,1,1,1,41` packed from the real checkpoint: only stage 0 holds
/// `visual.*`. Reads the embedding, layers 0 and 1 and the 372.5 MiB tower from the checkpoint
/// (heavy on a spinning disk).
#[test]
#[ignore = "needs GLM_CHECKPOINT_DIR: the GLM-5.3-Flash NVFP4 checkpoint (reads the tower, the embedding and two layers)"]
fn pack_glm5_vision_real_packs_hold_the_tower_on_stage_zero_only() {
    let model = checkpoint();
    let split = "1,1,1,1,41";
    let (stage0, dir0) = pack(&model, split, 0, "vision-s0");
    let names = stage0.tensor_names();
    assert_eq!(
        names.iter().filter(|n| n.starts_with("visual.")).count(),
        547 - 76
    );
    let codes = stage0
        .tensor("visual.blocks.0.mlp.gate_proj.weight_packed")
        .unwrap();
    assert_eq!(
        (codes.layout.as_str(), codes.shape.clone()),
        ("nvfp4_raw", vec![4096, 512])
    );
    assert!(codes.global_scale > 0.0 && codes.global_scale != 1.0);
    assert_eq!(
        shape_of(&stage0, "visual.patch_embed.proj.weight"),
        [1024, 1176]
    );
    assert_eq!(
        shape_of(&stage0, "visual.downsample.weight"),
        [4096, 4 * 1024]
    );
    let store = RawSafetensorsStore::open(&model).unwrap();
    assert_eq!(
        stage0
            .read_tensor_bytes("visual.blocks.0.attn.qkv.weight")
            .unwrap()
            .unwrap(),
        store
            .read_tensor("model.visual.blocks.0.attn.qkv.weight")
            .unwrap()
    );
    let tower = onecat_plan::vision_tower_of_tensors(
        stage0
            .manifest()
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t.nbytes)),
    );
    assert_eq!(tower.blocks, 24);
    drop(stage0);
    let (stage1, dir1) = pack(&model, split, 1, "vision-s1");
    assert!(
        !stage1
            .tensor_names()
            .iter()
            .any(|n| n.starts_with("visual."))
    );
    // Both stages record the tower stage 0 holds, so stage 1 plans the first stage from its own
    // pack.
    for dir in [&dir0, &dir1] {
        let info: Value =
            serde_json::from_slice(&std::fs::read(dir.0.join("stage_info.json")).unwrap()).unwrap();
        let recorded: onecat_plan::VisionTowerInPack =
            serde_json::from_value(info[onecat_plan::STAGE_INFO_VISION_TOWER].clone()).unwrap();
        assert_eq!(recorded, tower);
    }
}
