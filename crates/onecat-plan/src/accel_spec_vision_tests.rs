// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// The vision tower of a GLM pipeline: the probe of a pack's vision tensors, the
// record every stage's pack carries of the tower, and what a load with vision plans from it (its
// size, its workspace shape, the refusals by name).

use std::fs;
use std::path::Path;

use serde_json::{Value, json};

use super::spec_tests::{TempDir, write_onecw_manifest};
use crate::accel::probe_onecw_pack;
use crate::vision_pack::{
    STAGE_INFO_VISION_TOWER, VisionTowerInPack, vision_tower_of_pipeline, vision_tower_of_tensors,
};
use crate::vision_switch::vision_switched_on;
use crate::{EngineConfig, ModelConfig, ModelFamily, VisionWorkspaceCapacity};

fn manifest(tensors: &[(&str, u64)]) -> Vec<Value> {
    tensors
        .iter()
        .map(|(name, nbytes)| json!({ "name": name, "nbytes": nbytes }))
        .collect()
}

/// A text tensor: what the pack of a later stage holds.
const TEXT_TENSOR: (&str, u64) = ("layers.10.input_layernorm.weight", 4096);

/// The tensors of a small tower with `blocks` blocks.
fn tower_tensors(blocks: usize) -> Vec<(String, u64)> {
    let mut tensors = vec![("visual.merger.proj.weight".to_string(), 300)];
    for block in 0..blocks {
        tensors.push((format!("visual.blocks.{block}.attn.qkv.weight"), 256));
    }
    tensors
}

fn tower_of(tensors: &[(String, u64)]) -> VisionTowerInPack {
    vision_tower_of_tensors(
        tensors
            .iter()
            .map(|(name, nbytes)| (name.as_str(), *nbytes)),
    )
}

/// Writes the pack of pipeline stage `stage` into `dir`: a `rank0.1cw` with `tensors` and a
/// `stage_info.json` with `info`.
fn write_pack(dir: &Path, tensors: &[(String, u64)], info: &Value) {
    fs::create_dir_all(dir).unwrap();
    let tensors: Vec<(&str, u64)> = tensors.iter().map(|(n, b)| (n.as_str(), *b)).collect();
    write_onecw_manifest(&dir.join("rank0.1cw"), &manifest(&tensors));
    fs::write(dir.join("stage_info.json"), info.to_string()).unwrap();
}

/// `write_pack` as the packer writes a stage of a pipeline whose tower is `tower`: stage 0 holds
/// the tower's tensors, a later stage a text tensor, and both record the tower.
fn write_stage_pack(dir: &Path, stage: usize, tower: &[(String, u64)]) {
    let held = if stage == 0 {
        tower.to_vec()
    } else {
        vec![(TEXT_TENSOR.0.to_string(), TEXT_TENSOR.1)]
    };
    let info = json!({"pp_stage": stage, STAGE_INFO_VISION_TOWER: tower_of(tower)});
    write_pack(dir, &held, &info);
}

/// The tower of a pack is its vision tensors (every tensor a load with vision takes,
/// `is_vision_tensor`), each padded to the arena alignment, with the number of its
/// `visual.blocks.<n>`; a tensor of the text model is never counted and a pack without a tower has
/// none. The pack probe counts what `vision_tower_of_tensors` counts.
#[test]
fn the_probe_sums_the_aligned_vision_tensors_of_a_pack() {
    let tower = [
        ("visual.patch_embed.proj.weight", 100u64),
        ("visual.blocks.0.attn.qkv.weight", 256),
        ("visual.blocks.0.mlp.fc1.weight", 256),
        ("visual.blocks.1.attn.qkv.weight", 256),
        TEXT_TENSOR,
        ("visual.merger.proj.weight", 300),
        ("vision_tower.head.weight", 256),
    ];
    // 100 -> 256, three of 256, 300 -> 512, and the tensor under another vision prefix; two blocks.
    let expected = VisionTowerInPack {
        arena_bytes: 256 + 3 * 256 + 512 + 256,
        blocks: 2,
    };
    assert_eq!(vision_tower_of_tensors(tower.iter().copied()), expected);

    let with = TempDir::new("tower_probe");
    write_onecw_manifest(&with.0.join("rank0.1cw"), &manifest(&tower));
    assert_eq!(probe_onecw_pack(&with.0).unwrap().vision_tower, expected);

    let without = TempDir::new("tower_probe_none");
    write_onecw_manifest(&without.0.join("rank0.1cw"), &manifest(&[TEXT_TENSOR]));
    assert_eq!(
        probe_onecw_pack(&without.0).unwrap().vision_tower,
        VisionTowerInPack::default()
    );
}

/// Every stage plans the first stage with the tower its own pack records: a process that holds
/// only the pack of stage 1, with no other stage's pack anywhere near it, reads the same tower as
/// the process of stage 0.
#[test]
fn every_stage_reads_the_tower_from_the_record_of_its_own_pack() {
    let tower = tower_tensors(3);
    let first = TempDir::new("tower_record_first");
    write_stage_pack(&first.0, 0, &tower);
    let later = TempDir::new("tower_record_later");
    write_stage_pack(&later.0.join("any-name"), 1, &tower);

    let recorded = tower_of(&tower);
    assert_eq!(
        recorded,
        VisionTowerInPack {
            arena_bytes: 512 + 3 * 256,
            blocks: 3
        }
    );
    assert_eq!(vision_tower_of_pipeline(&first.0).unwrap(), recorded);
    assert_eq!(
        vision_tower_of_pipeline(&later.0.join("any-name")).unwrap(),
        recorded
    );
}

/// Nothing about the record is guessed. A pack without `stage_info.json`, without its stage,
/// without the record (a pack of an older packer: the refusal says to pack it again or to load
/// without vision), with a record of another shape, or whose `rank0.1cw` cannot be read is refused
/// by name instead of planned without a tower.
#[test]
fn a_pack_without_a_readable_tower_record_is_refused_by_name() {
    let tower = tower_tensors(2);
    let record = serde_json::to_value(tower_of(&tower)).unwrap();
    let refusal = |dir: &Path| format!("{:#}", vision_tower_of_pipeline(dir).unwrap_err());

    let no_info = TempDir::new("tower_no_info");
    write_stage_pack(&no_info.0, 0, &tower);
    fs::remove_file(no_info.0.join("stage_info.json")).unwrap();
    let err = refusal(&no_info.0);
    assert!(
        err.contains("failed to read") && err.contains("stage_info.json"),
        "{err}"
    );

    let not_json = TempDir::new("tower_info_not_json");
    write_stage_pack(&not_json.0, 0, &tower);
    fs::write(not_json.0.join("stage_info.json"), "{").unwrap();
    assert!(refusal(&not_json.0).contains("is not valid JSON"));

    let no_stage = TempDir::new("tower_no_stage");
    write_pack(
        &no_stage.0,
        &tower,
        &json!({STAGE_INFO_VISION_TOWER: record}),
    );
    assert!(refusal(&no_stage.0).contains("has no pp_stage"));

    let no_record = TempDir::new("tower_no_record");
    write_pack(&no_record.0, &tower, &json!({"pp_stage": 0}));
    let err = refusal(&no_record.0);
    assert!(
        err.contains("does not record the pipeline's vision tower")
            && err.contains("Pack the stage again")
            && err.contains("ONECAT_VISION=0"),
        "{err}"
    );

    let bad_record = TempDir::new("tower_bad_record");
    write_pack(
        &bad_record.0,
        &tower,
        &json!({"pp_stage": 0, STAGE_INFO_VISION_TOWER: {"bytes": 1024}}),
    );
    assert!(refusal(&bad_record.0).contains("is not a vision tower record"));

    // A record with a field this build does not know is another packer's record, not this one's.
    let unknown_field = TempDir::new("tower_unknown_field");
    write_pack(
        &unknown_field.0,
        &tower,
        &json!({
            "pp_stage": 0,
            STAGE_INFO_VISION_TOWER: {"arena_bytes": 1024, "blocks": 1, "rows": 4},
        }),
    );
    assert!(refusal(&unknown_field.0).contains("is not a vision tower record"));

    let unreadable = TempDir::new("tower_unreadable_pack");
    write_stage_pack(&unreadable.0, 0, &tower);
    fs::write(unreadable.0.join("rank0.1cw"), b"not a pack").unwrap();
    assert!(refusal(&unreadable.0).contains("cannot read the manifest"));
}

/// The pack's own manifest must agree with its record: stage 0 holds exactly the recorded tower
/// and a later stage no vision tensor; anything else is refused with both counts.
#[test]
fn a_pack_whose_tensors_disagree_with_its_tower_record_is_refused() {
    let tower = tower_tensors(2);
    let refusal = |dir: &Path| format!("{:#}", vision_tower_of_pipeline(dir).unwrap_err());
    let record = |stage: usize, tower: &[(String, u64)]| json!({"pp_stage": stage, STAGE_INFO_VISION_TOWER: tower_of(tower)});

    let short = TempDir::new("tower_first_stage_short");
    write_pack(&short.0, &tower_tensors(1), &record(0, &tower));
    let err = refusal(&short.0);
    assert!(
        err.contains("holds 768 bytes of vision tensors in 1 tower blocks")
            && err.contains("1024 bytes in 2 blocks are expected")
            && err.contains("pack the stage again"),
        "{err}"
    );

    let empty_first = TempDir::new("tower_first_stage_empty");
    write_pack(
        &empty_first.0,
        &[(TEXT_TENSOR.0.to_string(), TEXT_TENSOR.1)],
        &record(0, &tower),
    );
    assert!(refusal(&empty_first.0).contains("holds 0 bytes of vision tensors"));

    let later_with_tower = TempDir::new("tower_later_stage_holds_it");
    write_pack(&later_with_tower.0, &tower, &record(1, &tower));
    let err = refusal(&later_with_tower.0);
    assert!(
        err.contains("pipeline stage 1") && err.contains("0 bytes in 0 blocks are expected"),
        "{err}"
    );
}

/// A GLM checkpoint's model directory (`config.json` with its `vision_config`) and the pack of
/// stage 0 of a pipeline whose tower has `blocks` blocks.
fn glm_checkpoint_with_tower_blocks(blocks: usize) -> (TempDir, TempDir) {
    let model = TempDir::new("tower_model");
    let mut config = crate::fixtures::glm_config_json();
    config["vision_config"] = crate::fixtures::glm_vision_config_json();
    fs::write(model.0.join("config.json"), config.to_string()).unwrap();
    let pack = TempDir::new("tower_pack");
    write_stage_pack(&pack.0, 0, &tower_tensors(blocks));
    (model, pack)
}

fn write_processor_config(model: &TempDir) {
    fs::write(
        model.0.join("processor_config.json"),
        json!({"image_processor": {"min_image_tokens": 16, "max_image_tokens": 8000}}).to_string(),
    )
    .unwrap();
}

/// What a load plans for the tower of the pack at `pack_dir`: `of_glm_pack` with the model's
/// `config.json`. `load_vision` is what `vision_switched_on` says for a real load.
fn planned_tower(
    model: &TempDir,
    pack_dir: &Path,
    load_vision: bool,
) -> anyhow::Result<(u64, Option<VisionWorkspaceCapacity>)> {
    let config = serde_json::from_slice(&fs::read(model.0.join("config.json")).unwrap()).unwrap();
    VisionWorkspaceCapacity::of_glm_pack(&config, &model.0, pack_dir, load_vision)
}

/// A load with vision of a GLM pack that holds its tower plans the tower's bytes from the pack's
/// record and its workspace shape from `config.json` and `processor_config.json`.
#[test]
fn a_load_with_vision_plans_the_size_and_the_workspace_shape_of_the_tower() {
    let (model, pack) = glm_checkpoint_with_tower_blocks(crate::fixtures::GLM_TOWER_BLOCKS);
    write_processor_config(&model);
    let (bytes, capacity) = planned_tower(&model, &pack.0, true).unwrap();
    assert_eq!(bytes, 512 + crate::fixtures::GLM_TOWER_BLOCKS as u64 * 256);
    let capacity = capacity.unwrap();
    assert_eq!(capacity.max_image_tokens, 8000);
    assert_eq!(
        capacity.dims,
        crate::fixtures::glm_vision_capacity().unwrap().dims
    );
}

/// A load without vision leaves the tower out of the arena, so nothing is planned for it: no
/// bytes, no workspace, and the pack is not asked (the pack here would be refused for its missing
/// `processor_config.json`; a pack of an older packer, without the record, loads this way).
#[test]
fn a_load_without_vision_plans_no_tower() {
    let (model, pack) = glm_checkpoint_with_tower_blocks(crate::fixtures::GLM_TOWER_BLOCKS);
    assert!(planned_tower(&model, &pack.0, true).is_err());
    assert_eq!(planned_tower(&model, &pack.0, false).unwrap(), (0, None));

    fs::write(
        pack.0.join("stage_info.json"),
        json!({"pp_stage": 0}).to_string(),
    )
    .unwrap();
    write_processor_config(&model);
    assert!(planned_tower(&model, &pack.0, true).is_err());
    assert_eq!(planned_tower(&model, &pack.0, false).unwrap(), (0, None));
}

/// A directory without a `rank0.1cw` is no pack (a checkpoint's configuration is read before the
/// checkpoint is packed): nothing is loaded from it, so no tower is planned and none is refused.
#[test]
fn a_directory_that_holds_no_pack_plans_no_tower() {
    let (model, _pack) = glm_checkpoint_with_tower_blocks(crate::fixtures::GLM_TOWER_BLOCKS);
    assert_eq!(planned_tower(&model, &model.0, true).unwrap(), (0, None));
    assert_eq!(
        planned_tower(&model, Path::new(""), true).unwrap(),
        (0, None)
    );
}

/// An empty pack path names no pack: `rank0.1cw` would then be a file of whatever directory the
/// process was started in. The working directory is the process's, so the check runs in a process
/// of its own that starts in a directory holding a stage pack.
#[test]
fn an_empty_pack_path_does_not_read_the_working_directory() {
    const CHILD: &str = "ONECAT_TEST_TOWER_CWD_CHILD";
    let (model, pack) = glm_checkpoint_with_tower_blocks(crate::fixtures::GLM_TOWER_BLOCKS);
    write_processor_config(&model);
    if std::env::var_os(CHILD).is_some() {
        assert!(Path::new("rank0.1cw").is_file());
        assert_eq!(
            planned_tower(&model, Path::new(""), true).unwrap(),
            (0, None)
        );
        return;
    }
    let module = module_path!().split_once("::").unwrap().1;
    let name = format!("{module}::an_empty_pack_path_does_not_read_the_working_directory");
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([name.as_str(), "--exact"])
        .env(CHILD, "1")
        .current_dir(&pack.0)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && text.contains("1 passed"),
        "{text}"
    );
}

/// `ModelConfig` asks with the one rule the loader follows (`vision_switched_on`): it plans the
/// tower of the pack exactly when a load holds it.
#[test]
fn model_config_plans_the_tower_exactly_when_the_load_holds_it() {
    let (model, pack) = glm_checkpoint_with_tower_blocks(crate::fixtures::GLM_TOWER_BLOCKS);
    write_processor_config(&model);
    let cfg = ModelConfig::from_engine_config(&EngineConfig {
        model_path: model.0.clone(),
        pack_dir: pack.0.clone(),
        ..EngineConfig::default()
    })
    .unwrap();
    assert_eq!(cfg.family, ModelFamily::Glm5Next);
    let (bytes, capacity) = planned_tower(&model, &pack.0, vision_switched_on()).unwrap();
    assert_eq!(
        (cfg.vision_tower_bytes, cfg.vision_workspace),
        (bytes, capacity)
    );
}

/// The process of stage 1 loads its own pack, which holds no vision tensor, and still plans the
/// same tower as the process of stage 0, so all stages agree on the first stage's weights and
/// scratch.
#[test]
fn a_stage_that_holds_no_tower_plans_the_same_tower_as_stage_0() {
    let (model, pack) = glm_checkpoint_with_tower_blocks(crate::fixtures::GLM_TOWER_BLOCKS);
    write_processor_config(&model);
    let later = TempDir::new("tower_pack_later");
    write_stage_pack(
        &later.0,
        1,
        &tower_tensors(crate::fixtures::GLM_TOWER_BLOCKS),
    );
    let first = planned_tower(&model, &pack.0, true).unwrap();
    assert!(first.0 > 0 && first.1.is_some());
    assert_eq!(planned_tower(&model, &later.0, true).unwrap(), first);
}

/// The pack, not `config.json`, says whether a GLM model has a tower: a pack that records an empty
/// tower is a text-only model, planned with no tower even though `config.json` declares a
/// `vision_config` and no `processor_config.json` exists.
#[test]
fn a_glm_pack_without_a_tower_is_planned_as_a_text_model() {
    let (model, _) = glm_checkpoint_with_tower_blocks(0);
    let pack = TempDir::new("tower_pack_text_only");
    write_pack(
        &pack.0,
        &[(TEXT_TENSOR.0.to_string(), TEXT_TENSOR.1)],
        &json!({"pp_stage": 0, STAGE_INFO_VISION_TOWER: VisionTowerInPack::default()}),
    );
    assert_eq!(planned_tower(&model, &pack.0, true).unwrap(), (0, None));
}

/// A pack that holds tower tensors must match `config.json` and have its processor config: a
/// missing `processor_config.json`, a block count that is not `vision_config.depth`, and a
/// `config.json` without `vision_config` are errors that name what is wrong.
#[test]
fn a_glm_pack_with_a_tower_that_does_not_match_its_config_is_refused_by_name() {
    let refusal = |model: &TempDir, pack: &TempDir| {
        format!("{:#}", planned_tower(model, &pack.0, true).unwrap_err())
    };
    let (model, pack) = glm_checkpoint_with_tower_blocks(crate::fixtures::GLM_TOWER_BLOCKS);
    let err = refusal(&model, &pack);
    assert!(err.contains("processor_config.json"), "{err}");

    let (model, pack) = glm_checkpoint_with_tower_blocks(crate::fixtures::GLM_TOWER_BLOCKS - 1);
    let err = refusal(&model, &pack);
    assert!(
        err.contains("23 vision tower blocks") && err.contains("depth is 24"),
        "{err}"
    );

    let (model, pack) = glm_checkpoint_with_tower_blocks(crate::fixtures::GLM_TOWER_BLOCKS);
    fs::write(
        model.0.join("config.json"),
        crate::fixtures::glm_config_json().to_string(),
    )
    .unwrap();
    let err = refusal(&model, &pack);
    assert!(err.contains("config.json has no vision_config"), "{err}");
}
