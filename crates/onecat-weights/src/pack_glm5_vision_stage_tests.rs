// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Whole GLM-5.3-Flash stages of a small synthetic checkpoint that has a vision tower: what the
// packer writes of the tower and what the auto-pack reserves for it.

use super::*;
use crate::auto_pack::{HfPackOptions, entry_weight_bytes};
use crate::pack_glm5::{Glm5PackOptions, pack_glm5_stage};
use crate::stage_split::STAGE_INFO_FILE;
use crate::tiny_glm_checkpoint_tests::TinyGlm;
use onecat_plan::{
    EngineConfig, ModelConfig, STAGE_INFO_VISION_TOWER, VisionTowerInPack,
    fixtures::glm_processor_config_json,
};

/// The text checkpoint with the tower fixture's tensors and config added to it.
fn checkpoint_with_tower(tag: &str) -> TinyGlm {
    let model = TinyGlm::write(tag);
    let fixture = tower_fixture();
    let tower = fixture.checkpoint(&format!("{tag}-tower"));
    std::fs::copy(
        tower.0.join("model.safetensors"),
        model.dir().join("vision.safetensors"),
    )
    .unwrap();
    let path = model.dir().join("config.json");
    let mut config: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    config["vision_config"] = fixture.config["vision_config"].clone();
    let declared = config["quantization_config"]["quantized_layers"]
        .as_object_mut()
        .unwrap();
    for (module, spec) in fixture.config["quantization_config"]["quantized_layers"]
        .as_object()
        .unwrap()
    {
        declared.insert(module.clone(), spec.clone());
    }
    std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
    model
}

/// Every stage records the tower in its `stage_info.json`; only stage 0 holds its tensors, in
/// every rank file, and the auto-pack reserves their bytes for that stage. What is planned from the
/// checkpoint before packing is what a load with vision plans from each stage's pack.
#[test]
fn packed_stages_hold_and_record_the_tower() {
    let model = checkpoint_with_tower("stages");
    std::fs::write(
        model.dir().join("processor_config.json"),
        serde_json::to_vec(&glm_processor_config_json()).unwrap(),
    )
    .unwrap();
    let text = TinyGlm::write("stages-text");
    assert_eq!(planned_glm5_vision_tower(text.dir()).unwrap(), None);
    let (planned_bytes, workspace) = planned_glm5_vision_tower(model.dir()).unwrap().unwrap();
    for tp in [1, 2] {
        let mut records = Vec::new();
        let mut held = Vec::new();
        for stage in 0..2 {
            let out = model.dir().join(format!("tp{tp}-stage{stage}"));
            let options = Glm5PackOptions {
                tp,
                pp_size: 2,
                pp_stage: stage,
                ..Glm5PackOptions::default()
            };
            pack_glm5_stage(model.dir(), &out, &options).unwrap();
            let towers: Vec<_> = (0..tp)
                .map(|rank| {
                    let file = OnecwFile::open(&out.join(format!("rank{rank}.1cw"))).unwrap();
                    onecat_plan::vision_tower_of_tensors(
                        file.manifest()
                            .tensors
                            .iter()
                            .map(|t| (t.name.as_str(), t.nbytes)),
                    )
                })
                .collect();
            assert_eq!(towers, vec![towers[0]; tp], "tp {tp}, stage {stage}");
            held.push(towers[0]);
            let info: Value =
                serde_json::from_slice(&std::fs::read(out.join(STAGE_INFO_FILE)).unwrap()).unwrap();
            let record: VisionTowerInPack =
                serde_json::from_value(info[STAGE_INFO_VISION_TOWER].clone()).unwrap();
            records.push(record);
            let entry = HfPackOptions {
                tp_size: tp,
                pp_size: 2,
                pp_stage: stage,
                ..HfPackOptions::default()
            };
            let reserved = entry_weight_bytes(model.dir(), &entry).unwrap()
                - entry_weight_bytes(text.dir(), &entry).unwrap();
            assert_eq!(
                reserved,
                tp as u64 * held[stage].arena_bytes,
                "tp {tp}, stage {stage}"
            );
            let packed = ModelConfig::from_engine_config(&EngineConfig {
                model_path: model.dir().to_path_buf(),
                pack_dir: out,
                ..EngineConfig::default()
            })
            .unwrap();
            assert_eq!(
                (packed.vision_tower_bytes, packed.vision_workspace),
                (planned_bytes, Some(workspace)),
                "tp {tp}, stage {stage}"
            );
        }
        assert_eq!(held[0].arena_bytes, planned_bytes);
        assert_eq!(held[0].blocks, DEPTH);
        assert_eq!(held[1], VisionTowerInPack::default());
        assert_eq!(records, [held[0], held[0]]);
    }
}
